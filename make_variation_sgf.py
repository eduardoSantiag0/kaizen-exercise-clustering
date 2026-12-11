#!/usr/bin/env python3
"""Builds an SGF with KataGo's candidate branches at one critical point, for visual
inspection (e.g. in Sabaki) of how far apart the suggested variations actually are on
the board - the same signal behind spatial_dispersion/pv_overlap, seen directly.

Usage:
    python make_variation_sgf.py --correlation-id 307 --critical-point-index 1
    python make_variation_sgf.py --correlation-id 307 --critical-point-index 1 --top 5 --open
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

from extract_features import GTP_COLUMNS, gtpToXY, replayBoardSnapshots

CORRELATION_ID_PATTERN = re.compile(r'"correlationId":\s*"([^"]+)"')
DEFAULT_ANALYSIS_PATH = Path("results/exercise_analysis.jsonl")
DEFAULT_OUTPUT_DIR = Path("results/variation_sgfs")
SABAKI_PATH = Path("C:/Users/Du/AppData/Local/Programs/Sabaki/Sabaki.exe")


def loadRecord(analysisPath: Path, correlationId: int) -> dict:
    with analysisPath.open("r", encoding="utf-8") as handle:
        for line in handle:
            match = CORRELATION_ID_PATTERN.search(line[:80])
            if match and int(match.group(1)) == correlationId:
                return json.loads(line)
    raise KeyError(f"correlationId {correlationId} not found in {analysisPath}")


def sgfPoint(x: int, y: int, boardYSize: int) -> str:
    return f"{chr(ord('a') + x)}{chr(ord('a') + (boardYSize - y))}"


def gtpMoveToSgfCoord(gtpMove: str, boardYSize: int) -> str:
    xy = gtpToXY(gtpMove)
    if xy is None:
        return ""  # pass, in FF[4] notation (empty value, not the old FF[3] "tt")
    x, y = xy
    return sgfPoint(x, y, boardYSize)


def escapeSgfText(text: str) -> str:
    return text.replace("\\", "\\\\").replace("]", "\\]")


def buildVariationSgf(record: dict, criticalPointIndex: int, topN: int) -> tuple:
    point = record["criticalPoints"][criticalPointIndex]
    turnNumber = point["before"]["turnNumber"]
    snapshots, boardXSize, boardYSize = replayBoardSnapshots(record["originalSgf"], {turnNumber})
    board = snapshots[turnNumber]

    blackStones = [sgfPoint(x, y, boardYSize) for (x, y), color in board.items() if color == "B"]
    whiteStones = [sgfPoint(x, y, boardYSize) for (x, y), color in board.items() if color == "W"]

    toMove = point["player"]
    allMoveInfos = sorted(point["before"]["moveInfos"], key=lambda m: m["order"])
    shown = allMoveInfos[:topN]

    branches = []
    for info in shown:
        colorCycle = [toMove, "W" if toMove == "B" else "B"]
        nodes = []
        for i, gtpMove in enumerate(info["pv"]):
            color = colorCycle[i % 2]
            coord = gtpMoveToSgfCoord(gtpMove, boardYSize)
            node = f"{color}[{coord}]"
            if i == 0:
                comment = (
                    f"order={info['order']} move={info['move']} visits={info['visits']} "
                    f"winrate={info['winrate']:.3f} scoreLead={info.get('scoreLead', 0):.1f}"
                )
                node += f"C[{escapeSgfText(comment)}]"
            nodes.append(node)
        branches.append("(;" + ";".join(nodes) + ")")

    actualMove = point["move"]
    rootComment = (
        f"correlationId={record['correlationId']} criticalPointIndex={criticalPointIndex} "
        f"phase={point['phase']} winrateDrop={point['winrateDrop']:.4f} jogada real={actualMove} - "
        f"{len(shown)} de {len(allMoveInfos)} candidatos mostrados, um por ramo (clique nos ramos no Sabaki)"
    )

    sizeProp = f"{boardXSize}:{boardYSize}" if boardXSize != boardYSize else str(boardXSize)
    header = f"GM[1]FF[4]CA[UTF-8]SZ[{sizeProp}]PL[{toMove}]"
    setup = ""
    if blackStones:
        setup += "AB" + "".join(f"[{p}]" for p in blackStones)
    if whiteStones:
        setup += "AW" + "".join(f"[{p}]" for p in whiteStones)

    sgfText = f"(;{header}{setup}C[{escapeSgfText(rootComment)}]" + "".join(branches) + ")"
    return sgfText, len(allMoveInfos)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--correlation-id", type=int, required=True)
    parser.add_argument("--critical-point-index", type=int, required=True)
    parser.add_argument("--top", type=int, default=8, help="quantos candidatos mostrar como ramos (default: 8)")
    parser.add_argument("--analysis-path", type=Path, default=DEFAULT_ANALYSIS_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--open", action="store_true", help="abre o SGF gerado no Sabaki")
    args = parser.parse_args()

    record = loadRecord(args.analysis_path, args.correlation_id)
    sgfText, totalCandidates = buildVariationSgf(record, args.critical_point_index, args.top)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputPath = args.output_dir / f"{args.correlation_id:08d}_{args.critical_point_index}.sgf"
    outputPath.write_text(sgfText, encoding="utf-8")

    print(f"Salvo em: {outputPath}")
    print(f"{min(args.top, totalCandidates)} de {totalCandidates} candidatos mostrados como ramos.")

    if args.open:
        subprocess.Popen([str(SABAKI_PATH), str(outputPath.resolve())])


if __name__ == "__main__":
    main()
