#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare the short NVFP4 expert projection against MLX on checkpoint weights."""

import argparse
import json
import os
from pathlib import Path
import statistics
import time

import mlx.core as mx

from omlx.patches.inkling2 import kernels, vlm
from omlx.utils.model_loading import maybe_apply_pre_load_patches


def timed_ms(function):
    started = time.perf_counter_ns()
    mx.eval(function())
    return (time.perf_counter_ns() - started) / 1e6


def compare(projection, rows, route_specific):
    trials = []
    width = projection.weight.shape[-1] * 8
    expert_count = projection.weight.shape[0]
    for _ in range(12):
        x = mx.random.normal((rows, 8 if route_specific else 1, 1, width)).astype(mx.bfloat16)
        normal, amax = kernels.nvfp4_gather_input(x)
        ids = mx.random.randint(0, expert_count, (rows, 8), dtype=mx.uint32)
        mx.eval(normal, amax, ids)
        trials.append((normal, amax, ids))

    def reference(normal, amax, ids):
        dot = projection(normal, ids, False)
        scale = (amax * projection.post_scale(ids)[..., None, None]) * (1.0 / 1536.0)
        return (dot * scale).astype(mx.bfloat16)

    def candidate(normal, amax, ids):
        return kernels.nvfp4_short_routed_projection(
            normal, amax, projection.weight, projection.scales, projection.global_scale, ids
        )

    for method in (reference, candidate):
        for trial in trials[:3]:
            mx.eval(method(*trial))

    ref_times, new_times = [], []
    changed, values, delta = 0, 0, 0.0
    for index, trial in enumerate(trials):
        if index % 2:
            ref_times.append(timed_ms(lambda: reference(*trial)))
            new_times.append(timed_ms(lambda: candidate(*trial)))
        else:
            new_times.append(timed_ms(lambda: candidate(*trial)))
            ref_times.append(timed_ms(lambda: reference(*trial)))
        ref = reference(*trial).astype(mx.float32)
        got = candidate(*trial).astype(mx.float32)
        changed += (got != ref).sum().item()
        values += ref.size
        delta = max(delta, mx.abs(got - ref).max().item())
    return {
        "rows": rows, "reference_ms": statistics.median(ref_times),
        "candidate_ms": statistics.median(new_times), "values": values,
        "changed_values": changed, "max_abs_delta": delta,
    }


def compare_dispatch(mlp, rows):
    experts = mlp.experts
    width = experts.w13.weight.shape[-1] * (32 // experts.w13.bits)
    trials = []
    for _ in range(12):
        inputs = mx.random.normal((rows, width)).astype(mx.bfloat16)
        indices, weights = mlp.route(inputs)
        mx.eval(inputs, indices, weights)
        trials.append((inputs, indices, weights))

    def make_path(sort):
        @mx.compile
        def run(inputs, indices, weights):
            return experts(inputs, indices, weights, sort=sort)
        return run

    unsorted, sorted_ = make_path(False), make_path(True)
    for trial in trials[:3]:
        mx.eval(unsorted(*trial), sorted_(*trial))
    unsorted_times, sorted_times = [], []
    changed, values, delta = 0, 0, 0.0
    for index, trial in enumerate(trials):
        if index % 2:
            unsorted_times.append(timed_ms(lambda: unsorted(*trial)))
            sorted_times.append(timed_ms(lambda: sorted_(*trial)))
        else:
            sorted_times.append(timed_ms(lambda: sorted_(*trial)))
            unsorted_times.append(timed_ms(lambda: unsorted(*trial)))
        ref = unsorted(*trial).astype(mx.float32)
        got = sorted_(*trial).astype(mx.float32)
        changed += (got != ref).sum().item()
        values += ref.size
        delta = max(delta, mx.abs(got - ref).max().item())
    return {
        "format": experts.w13.mode, "rows": rows,
        "unsorted_ms": statistics.median(unsorted_times),
        "sorted_ms": statistics.median(sorted_times), "values": values,
        "changed_values": changed, "max_abs_delta": delta,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sorted-dispatch", action="store_true")
    args = parser.parse_args()
    if os.environ.get("MLX_ENABLE_TF32") != "0":
        parser.error("start the comparison with MLX_ENABLE_TF32=0")
    os.environ["OMLX_INKLING2_SOURCE_PRECISION"] = "1"
    maybe_apply_pre_load_patches(str(args.model_directory), for_vlm=True)
    model, _ = vlm.load(args.model_directory)
    experts = model.model.layers[0].mlp.experts
    mx.random.seed(20261122)
    with args.output.open("x") as stream:
        if args.sorted_dispatch:
            final_experts = model.model.layers[-1].mlp
            for mlp in (model.model.layers[0].mlp, final_experts):
                for rows in range(1, 17):
                    result = compare_dispatch(mlp, rows)
                    print(json.dumps(result), file=stream, flush=True)
                    print(result, flush=True)
            return
        for label, projection, route_specific in (
            ("gate_up", experts.w13, False), ("down", experts.w2, True)
        ):
            for rows in (1, 2, 3, 4, 5, 6, 7, 8, 12, 16):
                result = compare(projection, rows, route_specific)
                print(json.dumps({"projection": label, **result}), file=stream, flush=True)
                print(label, rows, result["reference_ms"], result["candidate_ms"], result["changed_values"], flush=True)


if __name__ == "__main__":
    main()
