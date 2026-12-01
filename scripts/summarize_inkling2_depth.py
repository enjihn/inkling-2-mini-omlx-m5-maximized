#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Summarize measured output throughput and speculative cycle cost by depth."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import statistics


CYCLE = re.compile(
    r"Speculative cycle: uid=(?P<uid>\d+) proposed=(?P<proposed>\d+) "
    r"accepted=(?P<accepted>\d+) queued=(?P<queued>\d+) "
    r"copy=(?P<copy>\S+) elapsed_ms=(?P<elapsed>[\d.]+)"
)


def summarize(results_dir, depth):
    name = f"pilot-4k-depth-{depth}"
    with (results_dir / f"{name}.jsonl").open() as stream:
        requests = [json.loads(line) for line in stream]
    cycles_by_uid = defaultdict(list)
    with (results_dir / f"{name}-server.log").open() as stream:
        for line in stream:
            if match := CYCLE.search(line):
                cycle = match.groupdict()
                cycles_by_uid[int(cycle["uid"])].append(cycle)

    cases = []
    for uid, request in enumerate(requests):
        cycles = cycles_by_uid[uid]
        result = {
            "case": request["case"],
            "committed_output_tokens": request["usage"]["completion_tokens"],
            "decode_tok_s": request["usage"]["generation_tokens_per_second"],
            "speculative_cycles": len(cycles),
        }
        if cycles:
            counts = {
                name: sum(int(cycle[name]) for cycle in cycles)
                for name in ("proposed", "accepted", "queued")
            }
            result.update({
                "mean_proposed": counts["proposed"] / len(cycles),
                "mean_accepted": counts["accepted"] / len(cycles),
                "mean_cycle_ms": statistics.mean(float(cycle["elapsed"]) for cycle in cycles),
                "provisional_tokens_queued": counts["queued"],
            })
        cases.append(result)
    if not cases:
        raise ValueError(f"{name} has no completed requests")
    return {
        "depth": depth,
        "median_decode_tok_s": statistics.median(case["decode_tok_s"] for case in cases),
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--depths", nargs="+", default=["1", "2", "3", "4", "5", "6", "7", "adaptive"])
    args = parser.parse_args()
    print(json.dumps([summarize(args.results_dir, depth) for depth in args.depths], indent=2))


if __name__ == "__main__":
    main()
