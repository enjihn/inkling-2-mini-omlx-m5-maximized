#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare greedy benchmark captures by rendered prompt and exact output IDs."""

import argparse
import json
from pathlib import Path


def load_cases(path):
    cases = {}
    with path.open() as stream:
        for line in stream:
            record = json.loads(line)
            key = (record["starting_context"], record["case"], record["repeat"], record["prompt_sha256"])
            ids = record["generated_token_ids"]
            if len(ids) != record["usage"]["completion_tokens"]:
                raise ValueError(f"{path}: incomplete capture for {key}")
            if key in cases:
                raise ValueError(f"{path}: duplicate case {key}")
            cases[key] = (ids, record["finish_reason"])
    return cases


def first_mismatch(reference, candidate):
    for position, (left, right) in enumerate(zip(reference, candidate)):
        if left != right:
            return position
    return min(len(reference), len(candidate)) if len(reference) != len(candidate) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--minimum-cases", type=int, default=3000,
        help="minimum number of distinct rendered prompts",
    )
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    baseline, candidate = load_cases(args.reference), load_cases(args.candidate)
    if baseline.keys() != candidate.keys():
        raise SystemExit(
            f"Unequal case sets ({len(baseline.keys()-candidate.keys())} missing, "
            f"{len(candidate.keys()-baseline.keys())} unexpected)"
        )
    distinct_prompts = len({key[3] for key in baseline})
    if distinct_prompts < args.minimum_cases:
        raise SystemExit(
            f"Only {distinct_prompts} of {args.minimum_cases} required distinct rendered prompts"
        )
    mismatches = []
    for key, (expected_ids, expected_finish) in baseline.items():
        actual_ids, actual_finish = candidate[key]
        position = first_mismatch(expected_ids, actual_ids)
        if position is not None or expected_finish != actual_finish:
            mismatches.append({
                "context": key[0], "case": key[1], "repeat": key[2], "prompt_sha256": key[3],
                "first_token_mismatch": position,
                "reference_finish": expected_finish, "candidate_finish": actual_finish,
            })
    print(json.dumps({
        "total": len(baseline), "distinct_prompts": distinct_prompts,
        "identical": len(baseline) - len(mismatches),
        "mismatches": mismatches,
    }, indent=2))
    return int(bool(mismatches))


if __name__ == "__main__":
    raise SystemExit(main())
