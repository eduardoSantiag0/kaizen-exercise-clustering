"""
Turns exercise_analysis.jsonl (raw KataGo criticalPoints, one line per game,
produced by submit_to_runpod.py) into a flat numeric table - one row per
critical point - ready for sklearn's KMeans.

This is a local, free transform: everything here is computed from the
before.moveInfos already present in exercise_analysis.jsonl, so it doesn't
touch RunPod and can be re-run any time the feature set changes, without
re-paying for GPU analysis.

Goal: cluster exercises by similarity in their possible move sequences,
regardless of what stage of the game they come from - so every feature below
is a relative/shape measure, never a raw move number, phase label, or
absolute score/winrate value.

Shape of the data this works from: for one critical point, KataGo gives a
set of candidate moves (moveInfos), each with its own principal variation
(pv) - a root with multiple linear branches, no further branching within
each branch. The structural/decision/spatial features are computed over the
FULL candidate set (every moveInfos entry with edgeVisits > 0), not just a
top-N subset, so they stay internally consistent with each other. The
positional features instead come from the actual board, replayed from
originalSgf.

Columns written (exercise_features.csv) - 29 total: 5 metadata + 24 features.
  Metadados (not features - kept for traceability, drop before KMeans):
    correlationId, criticalPointIndex, move, phase, winrateDrop

  Estruturais
    candidate_count   - how many candidate moves KataGo actually considered (edgeVisits > 0)
    mean_depth        - mean pv length across candidates (how far sequences typically go)
    max_depth         - longest pv length across candidates
    depth_std         - stdev of pv length across candidates (do all lines run similarly
                        deep, or do some end quickly while others force on?)

  Decisórios
    visit_entropy     - Shannon entropy of the edgeVisits distribution, normalized to [0,1]:
                        0 = all search went to one move (sharp/forced), 1 = spread evenly
    utility_gap       - |utility(1st) - utility(2nd)| by edgeVisits: how sharp the top choice is
    prior_visit_gap   - |prior(1st) - visitShare(1st)|: large = the deep search moved away
                        from the policy network's first instinct ("must calculate" puzzle);
                        small = the obvious-looking move held up ("intuitive" puzzle)

  Espaciais
    spatial_dispersion - combined stdev of x/y over every move in every candidate's pv
                         (not just the candidates themselves): small = one local skirmish,
                         large = play ranges over the whole board
    mean_move_distance - mean Euclidean distance between consecutive moves within each pv,
                         averaged across all candidates: local continuous fighting (small)
                         vs. jumping between unrelated areas move to move (large)
    pv_overlap         - mean pairwise Jaccard similarity (over the sets of board points each
                         candidate's pv visits) across all candidate pairs: do the alternatives
                         fight over the same area despite being different moves, or are they
                         about unrelated parts of the board?

  Posicionais (computed from the actual board position, replayed with captures from
  originalSgf up to the move being analyzed - not from the pv candidates)
    own_stone_density      - fraction of points within a fixed radius of the move that hold
                             a stone of the player to move
    opponent_stone_density - same, for the opponent's stones
    nearest_own_stone      - Euclidean distance from the move to the closest own stone
                             (board diagonal if there are none yet)
    nearest_opponent_stone - Euclidean distance from the move to the closest opponent stone
                             (board diagonal if there are none yet)
    edge_distance          - distance from the move to the nearest board edge

  Grupos/táticas (also from the replayed board - connected-group analysis via flood fill;
  0 when there is no stone of that color yet, board diagonal when a distance has nothing
  to measure to)
    nearest_own_group_liberties      - liberties of the connected group the nearest own
                                        stone belongs to: a small number here means the
                                        move is next to a group that's already in trouble
    nearest_own_group_size           - stone count of that same group
    nearest_opponent_group_liberties - liberties of the connected group the nearest
                                        opponent stone belongs to
    nearest_opponent_group_size      - stone count of that same group
    local_group_count                - number of distinct groups (either color) touching
                                        the same local window used for the density features:
                                        one group nearby = calm shape, several = a fight
    weakest_own_group_distance       - distance from the move to the nearest stone of the
                                        own-color group with the fewest liberties anywhere
                                        on the board (not just near the move) - small means
                                        this move is near the player's weakest group
    weakest_opponent_group_distance  - same, for the opponent's weakest group
    local_own_group_min_liberties    - fewest liberties among own-color groups that have a
                                        stone inside the same local window used for the
                                        density features (LOCAL_GROUP_SAFE_SENTINEL if none
                                        do) - unlike nearest_own_group_liberties, this only
                                        looks at groups actually touching the local area, so
                                        it should react to tactical contact right at the move
                                        rather than to whichever own stone happens to be
                                        closest even if it's healthy and the fight is elsewhere
    local_opponent_group_min_liberties - same, for the opponent's groups

Usage:
    python extract_features.py --input exercise_analysis.jsonl --output exercise_features.csv
"""

import argparse
import csv
import json
import math
import re
from itertools import combinations
from pathlib import Path

# Radius (in board points) of the local window used for the stone-density features.
LOCAL_DENSITY_RADIUS = 3

# Sentinel for local_own/opponent_group_min_liberties when no group of that color has a
# stone inside the local window - higher than any liberty count seen in practice, so it
# reads as "nothing to worry about nearby" rather than as a real (small) liberty count.
LOCAL_GROUP_SAFE_SENTINEL = 20

GTP_COLUMNS = "ABCDEFGHJKLMNOPQRST"  # skips "I", same convention KataGo's GTP output uses
COORD_PATTERN = re.compile(r"^([A-T])(\d{1,2})$")

# SGF parsing / GTP conversion below is copied from submit_to_runpod.py (itself copied
# from runpod-handler/batch_analyze_pool.py), not imported, so this script stays standalone
# and matches the same training-pool SGF shape: one linear move sequence, no sub-trees.
GTP_COLUMN_SHIFT = {"I": "J", "J": "K", "K": "L", "L": "M", "M": "N", "N": "O", "O": "P",
                     "P": "Q", "Q": "R", "R": "S", "S": "T", "T": "U", "U": "V", "V": "W", "W": "X"}
PROPERTY_HEAD_PATTERN = re.compile(r"([A-Z]+)((?:\[(?:[^\]\\]|\\.)*\])+)")
VALUE_PATTERN = re.compile(r"\[((?:[^\]\\]|\\.)*)\]")

NEIGHBOR_OFFSETS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def gtpToXY(coord: str):
    if not coord or coord.lower() == "pass":
        return None
    match = COORD_PATTERN.match(coord)
    if not match:
        return None
    col, row = match.groups()
    return GTP_COLUMNS.index(col), int(row)


def parseSgfProperties(segment: str) -> dict:
    properties: dict = {}
    for key, valuesBlob in PROPERTY_HEAD_PATTERN.findall(segment):
        properties.setdefault(key, []).extend(VALUE_PATTERN.findall(valuesBlob))
    return properties


def sgfCoordToGtp(sgfCoord: str, boardYSize: int) -> str:
    if not sgfCoord or sgfCoord == "tt":
        return "pass"
    colChar, rowChar = sgfCoord[0], sgfCoord[1]
    gtpCol = chr(ord("A") + (ord(colChar) - ord("a")))
    gtpCol = GTP_COLUMN_SHIFT.get(gtpCol, gtpCol)
    gtpRow = boardYSize - (ord(rowChar) - ord("a"))
    return f"{gtpCol}{gtpRow}"


def parseSgf(text: str) -> dict:
    body = text.strip()
    if body.startswith("(") and body.endswith(")"):
        body = body[1:-1]

    segments = [segment for segment in body.split(";") if segment.strip()]
    if not segments:
        raise ValueError("empty SGF")

    root: dict = {"AB": [], "AW": []}
    moves = []

    for segment in segments:
        properties = parseSgfProperties(segment)
        if "B" in properties:
            moves.append(("B", properties["B"][0]))
        elif "W" in properties:
            moves.append(("W", properties["W"][0]))
        else:
            root["AB"].extend(properties.get("AB", []))
            root["AW"].extend(properties.get("AW", []))
            for key, values in properties.items():
                if key not in ("AB", "AW") and key not in root:
                    root[key] = values

    return {"root": root, "moves": moves}


def boardDimensions(root: dict) -> tuple:
    size = root.get("SZ", ["19"])[0]
    dimensions = size.split(":")
    boardXSize = int(dimensions[0])
    boardYSize = int(dimensions[1]) if len(dimensions) > 1 else boardXSize
    return boardXSize, boardYSize


def stoneGroup(board: dict, origin: tuple) -> set:
    color = board[origin]
    visited = set()
    stack = [origin]
    while stack:
        point = stack.pop()
        if point in visited:
            continue
        visited.add(point)
        x, y = point
        for dx, dy in NEIGHBOR_OFFSETS:
            neighbor = (x + dx, y + dy)
            if neighbor not in visited and board.get(neighbor) == color:
                stack.append(neighbor)
    return visited


def groupHasLiberty(board: dict, group: set) -> bool:
    for x, y in group:
        for dx, dy in NEIGHBOR_OFFSETS:
            neighbor = (x + dx, y + dy)
            if neighbor not in board:
                return True
    return False


def onBoard(x: int, y: int, boardXSize: int, boardYSize: int) -> bool:
    return 0 <= x <= boardXSize - 1 and 1 <= y <= boardYSize


def groupLiberties(board: dict, group: set, boardXSize: int, boardYSize: int) -> int:
    """Liberty count for a group, bounded to the actual board - unlike groupHasLiberty
    (used only for capture checks during replay), this must not count off-board points
    as liberties, or edge/corner groups would look artificially safer than they are."""
    liberties = set()
    for x, y in group:
        for dx, dy in NEIGHBOR_OFFSETS:
            neighbor = (x + dx, y + dy)
            if not onBoard(neighbor[0], neighbor[1], boardXSize, boardYSize):
                continue
            if neighbor not in board:
                liberties.add(neighbor)
    return len(liberties)


def allGroups(board: dict) -> list:
    """Partitions every stone on the board into its connected group. Returns a list of
    (color, group) pairs - order is stable for a given board but otherwise arbitrary."""
    visited: set = set()
    groups = []
    for point, color in board.items():
        if point in visited:
            continue
        group = stoneGroup(board, point)
        visited.update(group)
        groups.append((color, group))
    return groups


def playStoneWithCaptures(board: dict, x: int, y: int, color: str) -> None:
    board[(x, y)] = color
    opponent = "W" if color == "B" else "B"
    for dx, dy in NEIGHBOR_OFFSETS:
        neighbor = (x + dx, y + dy)
        if board.get(neighbor) == opponent:
            group = stoneGroup(board, neighbor)
            if not groupHasLiberty(board, group):
                for point in group:
                    del board[point]
    ownGroup = stoneGroup(board, (x, y))
    if not groupHasLiberty(board, ownGroup):
        for point in ownGroup:
            del board[point]


def replayBoardSnapshots(originalSgf: str, neededTurns: set) -> tuple:
    """Replays originalSgf move by move (captures included) and returns
    (snapshots, boardXSize, boardYSize), where snapshots[turnNumber] is the
    board - a dict mapping (x, y) to 'B'/'W' - exactly as it stood after
    `turnNumber` moves, for every turnNumber requested in neededTurns."""
    parsed = parseSgf(originalSgf)
    boardXSize, boardYSize = boardDimensions(parsed["root"])

    board: dict = {}
    for key, color in (("AB", "B"), ("AW", "W")):
        for sgfCoord in parsed["root"].get(key, []):
            point = gtpToXY(sgfCoordToGtp(sgfCoord, boardYSize))
            if point is not None:
                board[point] = color

    snapshots = {}
    if 0 in neededTurns:
        snapshots[0] = dict(board)

    for turnNumber, (color, sgfCoord) in enumerate(parsed["moves"], start=1):
        point = gtpToXY(sgfCoordToGtp(sgfCoord, boardYSize))
        if point is not None:
            playStoneWithCaptures(board, point[0], point[1], color)
        if turnNumber in neededTurns:
            snapshots[turnNumber] = dict(board)

    return snapshots, boardXSize, boardYSize


def extractPositionalFeatures(board: dict, movePoint, ownColor: str,
                               boardXSize: int, boardYSize: int) -> dict:
    boardDiagonal = math.hypot(boardXSize - 1, boardYSize - 1)
    if movePoint is None:
        return {
            "own_stone_density": 0.0,
            "opponent_stone_density": 0.0,
            "nearest_own_stone": boardDiagonal,
            "nearest_opponent_stone": boardDiagonal,
            "edge_distance": 0,
            "nearest_own_group_liberties": 0,
            "nearest_own_group_size": 0,
            "nearest_opponent_group_liberties": 0,
            "nearest_opponent_group_size": 0,
            "local_group_count": 0,
            "weakest_own_group_distance": boardDiagonal,
            "weakest_opponent_group_distance": boardDiagonal,
            "local_own_group_min_liberties": LOCAL_GROUP_SAFE_SENTINEL,
            "local_opponent_group_min_liberties": LOCAL_GROUP_SAFE_SENTINEL,
        }

    x0, y0 = movePoint
    opponentColor = "W" if ownColor == "B" else "B"

    pointsInRadius = 0
    ownCount = 0
    opponentCount = 0
    nearestOwn = None
    nearestOwnPoint = None
    nearestOpponent = None
    nearestOpponentPoint = None
    for (x, y), color in board.items():
        distance = math.hypot(x - x0, y - y0)
        if color == ownColor:
            if nearestOwn is None or distance < nearestOwn:
                nearestOwn = distance
                nearestOwnPoint = (x, y)
        else:
            if nearestOpponent is None or distance < nearestOpponent:
                nearestOpponent = distance
                nearestOpponentPoint = (x, y)

    groups = allGroups(board)
    groupIndexByPoint = {}
    for index, (_, group) in enumerate(groups):
        for point in group:
            groupIndexByPoint[point] = index
    groupLibertiesByIndex = [
        groupLiberties(board, group, boardXSize, boardYSize) for _, group in groups
    ]

    localGroupIndices = set()
    for dx in range(-LOCAL_DENSITY_RADIUS, LOCAL_DENSITY_RADIUS + 1):
        for dy in range(-LOCAL_DENSITY_RADIUS, LOCAL_DENSITY_RADIUS + 1):
            if dx * dx + dy * dy > LOCAL_DENSITY_RADIUS * LOCAL_DENSITY_RADIUS:
                continue
            x, y = x0 + dx, y0 + dy
            if not onBoard(x, y, boardXSize, boardYSize):
                continue
            pointsInRadius += 1
            color = board.get((x, y))
            if color == ownColor:
                ownCount += 1
            elif color == opponentColor:
                opponentCount += 1
            groupIndex = groupIndexByPoint.get((x, y))
            if groupIndex is not None:
                localGroupIndices.add(groupIndex)

    edgeDistance = min(x0, boardXSize - 1 - x0, y0 - 1, boardYSize - y0)

    localOwnGroupLiberties = [
        groupLibertiesByIndex[index] for index in localGroupIndices
        if groups[index][0] == ownColor
    ]
    localOpponentGroupLiberties = [
        groupLibertiesByIndex[index] for index in localGroupIndices
        if groups[index][0] == opponentColor
    ]
    localOwnGroupMinLiberties = (
        min(localOwnGroupLiberties) if localOwnGroupLiberties else LOCAL_GROUP_SAFE_SENTINEL
    )
    localOpponentGroupMinLiberties = (
        min(localOpponentGroupLiberties) if localOpponentGroupLiberties else LOCAL_GROUP_SAFE_SENTINEL
    )

    if nearestOwnPoint is not None:
        ownGroupIndex = groupIndexByPoint[nearestOwnPoint]
        nearestOwnGroupLiberties = groupLibertiesByIndex[ownGroupIndex]
        nearestOwnGroupSize = len(groups[ownGroupIndex][1])
    else:
        nearestOwnGroupLiberties = 0
        nearestOwnGroupSize = 0

    if nearestOpponentPoint is not None:
        opponentGroupIndex = groupIndexByPoint[nearestOpponentPoint]
        nearestOpponentGroupLiberties = groupLibertiesByIndex[opponentGroupIndex]
        nearestOpponentGroupSize = len(groups[opponentGroupIndex][1])
    else:
        nearestOpponentGroupLiberties = 0
        nearestOpponentGroupSize = 0

    weakestOwnDistance = boardDiagonal
    weakestOpponentDistance = boardDiagonal
    minOwnLiberties = None
    minOpponentLiberties = None
    for index, (color, group) in enumerate(groups):
        liberties = groupLibertiesByIndex[index]
        distance = min(math.hypot(x - x0, y - y0) for x, y in group)
        if color == ownColor:
            if minOwnLiberties is None or liberties < minOwnLiberties:
                minOwnLiberties = liberties
                weakestOwnDistance = distance
        else:
            if minOpponentLiberties is None or liberties < minOpponentLiberties:
                minOpponentLiberties = liberties
                weakestOpponentDistance = distance

    return {
        "own_stone_density": ownCount / pointsInRadius if pointsInRadius else 0.0,
        "opponent_stone_density": opponentCount / pointsInRadius if pointsInRadius else 0.0,
        "nearest_own_stone": nearestOwn if nearestOwn is not None else boardDiagonal,
        "nearest_opponent_stone": nearestOpponent if nearestOpponent is not None else boardDiagonal,
        "edge_distance": edgeDistance,
        "nearest_own_group_liberties": nearestOwnGroupLiberties,
        "nearest_own_group_size": nearestOwnGroupSize,
        "nearest_opponent_group_liberties": nearestOpponentGroupLiberties,
        "nearest_opponent_group_size": nearestOpponentGroupSize,
        "local_group_count": len(localGroupIndices),
        "weakest_own_group_distance": weakestOwnDistance,
        "weakest_opponent_group_distance": weakestOpponentDistance,
        "local_own_group_min_liberties": localOwnGroupMinLiberties,
        "local_opponent_group_min_liberties": localOpponentGroupMinLiberties,
    }


def stdev(values: list) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / len(values)
    return math.sqrt(variance)


def shannonEntropyNormalized(counts: list) -> float:
    total = sum(counts)
    if total <= 0 or len(counts) <= 1:
        return 0.0
    entropy = 0.0
    for c in counts:
        if c <= 0:
            continue
        p = c / total
        entropy -= p * math.log(p)
    maxEntropy = math.log(len(counts))
    return entropy / maxEntropy if maxEntropy > 0 else 0.0


def jaccard(setA: set, setB: set) -> float:
    if not setA and not setB:
        return 0.0
    union = setA | setB
    if not union:
        return 0.0
    return len(setA & setB) / len(union)


def extractFeaturesForPoint(point: dict) -> dict:
    moveInfos = point.get("before", {}).get("moveInfos", [])
    candidates = sorted(
        (m for m in moveInfos if m.get("edgeVisits", 0) > 0),
        key=lambda m: m["edgeVisits"],
        reverse=True,
    )

    candidateCount = len(candidates)
    totalVisits = sum(m["edgeVisits"] for m in candidates)

    pvLengths = [len(m.get("pv", [])) for m in candidates]
    meanDepth = sum(pvLengths) / len(pvLengths) if pvLengths else 0.0
    maxDepth = max(pvLengths) if pvLengths else 0
    depthStd = stdev(pvLengths)

    visitEntropy = shannonEntropyNormalized([m["edgeVisits"] for m in candidates])

    if candidateCount >= 2:
        utilityGap = abs(candidates[0].get("utility", 0.0) - candidates[1].get("utility", 0.0))
    else:
        utilityGap = 0.0

    if candidateCount >= 1 and totalVisits > 0:
        visitShareTop1 = candidates[0]["edgeVisits"] / totalVisits
        priorVisitGap = abs(candidates[0].get("prior", 0.0) - visitShareTop1)
    else:
        priorVisitGap = 0.0

    # Coordinates of every move across every candidate's pv (not just the
    # candidates' own first move) - this is the full set of points play
    # actually passes through across all these variations.
    allCoords = []
    pvCoordSets = []
    moveDistances = []
    for m in candidates:
        coords = [gtpToXY(coord) for coord in m.get("pv", [])]
        coords = [c for c in coords if c is not None]
        allCoords.extend(coords)
        pvCoordSets.append(set(coords))
        for (x1, y1), (x2, y2) in zip(coords, coords[1:]):
            moveDistances.append(math.hypot(x2 - x1, y2 - y1))

    if allCoords:
        xs = [c[0] for c in allCoords]
        ys = [c[1] for c in allCoords]
        spatialDispersion = (stdev(xs) + stdev(ys)) / 2
    else:
        spatialDispersion = 0.0

    meanMoveDistance = sum(moveDistances) / len(moveDistances) if moveDistances else 0.0

    if len(pvCoordSets) >= 2:
        jaccards = [jaccard(a, b) for a, b in combinations(pvCoordSets, 2)]
        pvOverlap = sum(jaccards) / len(jaccards)
    else:
        pvOverlap = 0.0

    return {
        "candidate_count": candidateCount,
        "mean_depth": meanDepth,
        "max_depth": maxDepth,
        "depth_std": depthStd,
        "visit_entropy": visitEntropy,
        "utility_gap": utilityGap,
        "prior_visit_gap": priorVisitGap,
        "spatial_dispersion": spatialDispersion,
        "mean_move_distance": meanMoveDistance,
        "pv_overlap": pvOverlap,
    }


FEATURE_COLUMNS = [
    "candidate_count", "mean_depth", "max_depth", "depth_std",
    "visit_entropy", "utility_gap", "prior_visit_gap",
    "spatial_dispersion", "mean_move_distance", "pv_overlap",
    "own_stone_density", "opponent_stone_density",
    "nearest_own_stone", "nearest_opponent_stone", "edge_distance",
    "nearest_own_group_liberties", "nearest_own_group_size",
    "nearest_opponent_group_liberties", "nearest_opponent_group_size",
    "local_group_count",
    "weakest_own_group_distance", "weakest_opponent_group_distance",
    "local_own_group_min_liberties", "local_opponent_group_min_liberties",
]
IDENTIFIER_COLUMNS = ["correlationId", "criticalPointIndex", "move", "phase", "winrateDrop"]



def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    rows = []
    skipped = 0
    with args.input.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            criticalPoints = record.get("criticalPoints", [])
            neededTurns = {point.get("before", {}).get("turnNumber") for point in criticalPoints}
            neededTurns.discard(None)
            snapshots, boardXSize, boardYSize = replayBoardSnapshots(record["originalSgf"], neededTurns)

            for index, point in enumerate(criticalPoints):
                moveInfos = point.get("before", {}).get("moveInfos", [])
                if not moveInfos:
                    skipped += 1
                    continue
                features = extractFeaturesForPoint(point)

                boardBefore = snapshots.get(point.get("before", {}).get("turnNumber"), {})
                movePoint = gtpToXY(point.get("move"))
                ownColor = point.get("player")
                positionalFeatures = extractPositionalFeatures(
                    boardBefore, movePoint, ownColor, boardXSize, boardYSize
                )

                row = {
                    "correlationId": record["correlationId"],
                    "criticalPointIndex": index,
                    "move": point.get("move"),
                    "phase": point.get("phase"),
                    "winrateDrop": point.get("winrateDrop"),
                    **features,
                    **positionalFeatures,
                }
                rows.append(row)

    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=IDENTIFIER_COLUMNS + FEATURE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"{len(rows)} critical points written to {args.output} ({skipped} skipped - no moveInfos).")


if __name__ == "__main__":
    main()
