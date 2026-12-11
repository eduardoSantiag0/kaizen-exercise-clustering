"""
Sends every SGF under --input-dir through the real RunPod Serverless KataGo
endpoint (POST .../run, then poll .../status/<id> until done) and saves the
resulting critical points as a JSONL file, for the exercise-clustering
project to build features from later (clustering itself is a separate step,
not done by this script).

SGF parsing / GTP conversion / katagoQuery building is copied from
runpod-handler/batch_analyze_pool.py (same training-pool SGF shape: one
linear move sequence, no sub-trees, no RU[] tag) rather than imported, so
this project stays standalone. See that file for the reasoning behind each
quirk (GTP column shift, AB/AW collected from every node, komi rounded to
the nearest half-integer, humanSLProfile omitted).

Unlike that script (which hits a local docker-compose KataGo container
synchronously via /runsync), this one calls the real RunPod cloud API:
POST {endpoint}/run returns a job id immediately, then this polls
GET {endpoint}/status/<id> until the job finishes - required because
analyzing a full game (two KataGo passes) can take longer than a sync
HTTP call is willing to block for. Several files are processed concurrently
(--concurrency) since most of the wall-clock time is spent waiting on
KataGo, not on this script.

Usage:
    RUNPOD_API_KEY=... python3 submit_to_runpod.py \\
        --input-dir exercises \\
        --endpoint https://api.runpod.ai/v2/5n3roaqxzpr8e6 \\
        --output exercise_analysis.jsonl \\
        --rules chinese \\
        --concurrency 8

Resumable: re-running with the same --output skips correlationIds already
present there. Timing summary written to <output>.timing.json (count/avg/
min/max/total, measuring submit-to-completion wall time per job - this is
what actually costs RunPod GPU-seconds). Failures logged to
<output>.failures.json.
"""

import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

GTP_COLUMN_SHIFT = {"I": "J", "J": "K", "K": "L", "L": "M", "M": "N", "N": "O", "O": "P",
                     "P": "Q", "Q": "R", "R": "S", "S": "T", "T": "U", "U": "V", "V": "W", "W": "X"}

PROPERTY_HEAD_PATTERN = re.compile(r"([A-Z]+)((?:\[(?:[^\]\\]|\\.)*\])+)")
VALUE_PATTERN = re.compile(r"\[((?:[^\]\\]|\\.)*)\]")


def parseProperties(segment: str) -> dict:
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
        properties = parseProperties(segment)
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


def roundToHalfInteger(komi: float) -> float:
    return round(komi * 2) / 2


def buildKatagoQuery(correlationId: str, parsed: dict, defaultRules: str) -> dict:
    root = parsed["root"]

    size = root.get("SZ", ["19"])[0]
    dimensions = size.split(":")
    boardXSize = int(dimensions[0])
    boardYSize = int(dimensions[1]) if len(dimensions) > 1 else boardXSize

    initialStone = []
    for key, color in (("AB", "B"), ("AW", "W")):
        for sgfCoord in root.get(key, []):
            initialStone.append([color, sgfCoordToGtp(sgfCoord, boardYSize)])

    moves = [[color, sgfCoordToGtp(coord, boardYSize)] for color, coord in parsed["moves"]]

    komi = float(root.get("KM", ["0"])[0] or "0")

    return {
        "id": correlationId,
        "moves": moves,
        "rules": root.get("RU", [defaultRules])[0],
        "komi": roundToHalfInteger(komi),
        "boardXSize": boardXSize,
        "boardYSize": boardYSize,
        "initialStone": initialStone,
    }


def submitJob(endpoint: str, apiKey: str, correlationId: str, katagoQuery: dict, timeoutSeconds: float) -> str:
    payload = {
        "input": {
            "analysisDTO": {"correlationId": correlationId, "chatId": 0},
            "katagoQuery": katagoQuery,
        }
    }
    request = urllib.request.Request(
        f"{endpoint.rstrip('/')}/run",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {apiKey}"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeoutSeconds) as response:
        body = json.loads(response.read().decode("utf-8"))
    jobId = body.get("id")
    if not jobId:
        raise ValueError(f"no job id in submit response: {json.dumps(body)[:500]}")
    return jobId


def pollJob(endpoint: str, apiKey: str, jobId: str, pollIntervalSeconds: float, maxWaitSeconds: float) -> dict:
    request = urllib.request.Request(
        f"{endpoint.rstrip('/')}/status/{jobId}",
        headers={"Authorization": f"Bearer {apiKey}"},
        method="GET",
    )
    deadline = time.monotonic() + maxWaitSeconds
    while True:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = json.loads(response.read().decode("utf-8"))
        status = body.get("status")
        if status in ("COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"):
            return body
        if time.monotonic() >= deadline:
            raise TimeoutError(f"job {jobId} still {status} after {maxWaitSeconds:.0f}s")
        time.sleep(pollIntervalSeconds)


def extractCriticalPoints(response: dict):
    node = response
    for _ in range(6):
        if isinstance(node, dict) and "criticalPoints" in node:
            return node["criticalPoints"]
        if isinstance(node, dict) and "output" in node:
            node = node["output"]
            continue
        break
    raise ValueError(f"no criticalPoints found in response: {json.dumps(response)[:500]}")


def loadDoneIds(outputPath: Path) -> set:
    if not outputPath.exists():
        return set()
    done = set()
    with outputPath.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(json.loads(line)["correlationId"])
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def processOne(args, sgfPath: Path, apiKey: str) -> dict:
    correlationId = sgfPath.stem
    originalSgf = sgfPath.read_text(encoding="utf-8")

    parsed = parseSgf(originalSgf)
    if not parsed["moves"]:
        raise ValueError("no moves in SGF")
    katagoQuery = buildKatagoQuery(correlationId, parsed, args.rules)

    started = time.monotonic()
    jobId = submitJob(args.endpoint, apiKey, correlationId, katagoQuery, args.submit_timeout)
    response = pollJob(args.endpoint, apiKey, jobId, args.poll_interval, args.max_wait)
    elapsed = time.monotonic() - started

    if response.get("status") != "COMPLETED":
        raise RuntimeError(f"job {jobId} ended with status {response.get('status')}: {json.dumps(response)[:500]}")

    criticalPoints = extractCriticalPoints(response)
    return {
        "correlationId": correlationId,
        "originalSgf": originalSgf,
        "criticalPoints": criticalPoints,
        "elapsed": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--endpoint", required=True, help="e.g. https://api.runpod.ai/v2/<endpoint-id> (no trailing /run or /runsync)")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rules", required=True, help="Used only for files with no RU[] tag.")
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None, help="Process at most N files - for a smoke test.")
    parser.add_argument("--submit-timeout", type=float, default=30.0)
    parser.add_argument("--poll-interval", type=float, default=3.0)
    parser.add_argument("--max-wait", type=float, default=900.0, help="Max seconds to wait for a single job to finish.")
    parser.add_argument("--timing-log", type=Path, default=None)
    args = parser.parse_args()

    apiKey = os.environ.get("RUNPOD_API_KEY")
    if not apiKey:
        print("RUNPOD_API_KEY environment variable is not set.", file=sys.stderr)
        sys.exit(1)

    timingLogPath = args.timing_log or args.output.with_suffix(args.output.suffix + ".timing.json")

    sgfFiles = sorted(args.input_dir.rglob("*.sgf"))
    if args.limit:
        sgfFiles = sgfFiles[: args.limit]
    if not sgfFiles:
        print(f"No .sgf files found under {args.input_dir}", file=sys.stderr)
        sys.exit(1)

    doneIds = loadDoneIds(args.output)
    pending = [p for p in sgfFiles if p.stem not in doneIds]
    print(f"{len(sgfFiles)} files found, {len(doneIds)} already done, {len(pending)} to submit now.", file=sys.stderr)

    durations = []
    failures = []
    writeLock = threading.Lock()
    runStarted = time.monotonic()

    def writeTimingLog() -> None:
        summary = {
            "requestsTimed": len(durations),
            "totalSeconds": sum(durations),
            "avgSeconds": (sum(durations) / len(durations)) if durations else None,
            "minSeconds": min(durations) if durations else None,
            "maxSeconds": max(durations) if durations else None,
            "wallClockSeconds": time.monotonic() - runStarted,
            "failures": len(failures),
        }
        timingLogPath.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Timing summary written to {timingLogPath}: {summary}", file=sys.stderr)

    outHandle = args.output.open("a", encoding="utf-8")
    completedCount = 0
    try:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = {pool.submit(processOne, args, sgfPath, apiKey): sgfPath for sgfPath in pending}
            try:
                for future in as_completed(futures):
                    sgfPath = futures[future]
                    correlationId = sgfPath.stem
                    completedCount += 1
                    try:
                        result = future.result()
                        elapsed = result.pop("elapsed")
                        with writeLock:
                            durations.append(elapsed)
                            outHandle.write(json.dumps(result) + "\n")
                            outHandle.flush()
                        avgSoFar = sum(durations) / len(durations)
                        remaining = len(pending) - completedCount
                        print(
                            f"[{completedCount}/{len(pending)}] {correlationId}: {elapsed:.1f}s "
                            f"({len(result['criticalPoints'])} critical points) - avg {avgSoFar:.1f}s/req, "
                            f"ETA {avgSoFar * remaining / max(args.concurrency, 1) / 60:.1f} min for {remaining} left",
                            file=sys.stderr,
                        )
                    except (urllib.error.URLError, ValueError, KeyError, TimeoutError, RuntimeError) as error:
                        with writeLock:
                            failures.append({"correlationId": correlationId, "error": str(error)})
                        print(f"[{completedCount}/{len(pending)}] {correlationId}: FAILED - {error}", file=sys.stderr)
            except KeyboardInterrupt:
                print("Interrupted - cancelling pending submissions, waiting for in-flight ones...", file=sys.stderr)
                for future in futures:
                    future.cancel()
                raise
    finally:
        outHandle.close()
        writeTimingLog()
        if failures:
            failuresPath = args.output.with_suffix(args.output.suffix + ".failures.json")
            failuresPath.write_text(json.dumps(failures, indent=2), encoding="utf-8")
            print(f"{len(failures)} failures logged to {failuresPath}", file=sys.stderr)


if __name__ == "__main__":
    main()
