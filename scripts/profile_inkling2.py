#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Attribute Inkling's GPU work after a real prefill, outside throughput runs."""

import argparse
import functools
import json
import os
from pathlib import Path
import time
from contextlib import ExitStack
from unittest.mock import patch

import mlx.core as mx

from benchmark_inkling2 import EFFORT, request_for
from omlx.patches.inkling2 import model as inkling
from omlx.patches.inkling2 import vlm
from omlx.utils.model_loading import maybe_apply_pre_load_patches


class StageTimes:
    def __init__(self):
        self.visit = -1
        self.stages = []
        self.stack = []

    def wrap(self, function, label, *, visit=False):
        @functools.wraps(function)
        def timed(*args, **kwargs):
            if visit:
                self.visit += 1
            self.stack.append(0)
            started = time.perf_counter_ns()
            output = function(*args, **kwargs)
            mx.eval(output)
            elapsed = time.perf_counter_ns() - started
            child = self.stack.pop()
            if self.stack:
                self.stack[-1] += elapsed
            name = label(*args) if callable(label) else label
            self.stages.append({
                "visit": self.visit, "stage": name, "ms": (elapsed - child) / 1e6
            })
            return output

        return timed


def profile(model, inputs, cache):
    timing = StageTimes()
    # These boundaries force evaluation for attribution. The separate
    # unsplit capture retains the ordinary compiled submission schedule.
    mx.disable_compile()
    try:
        with ExitStack() as stack:
            targets = (
                (inkling.Inkling2Layer, "__call__", "layer remainder", True),
                (inkling.Inkling2Attention, "project", "attention and KV projections", False),
                (inkling.Inkling2Attention, "attend", "attention and KV", False),
                (inkling.Inkling2Attention, "output", "attention output projection", False),
                (inkling.Inkling2MoE, "route", "router", False),
                (inkling, "_mix_messages", "loop controllers", False),
                (inkling, "_static_conv", "static convolution", False),
                (inkling, "_dynamic_conv", "dynamic convolution", False),
                (inkling.Model, "logits_from_hidden", "vocabulary head", False),
                (inkling, "_softcapped_swiglu", "SwiGLU", False),
            )
            for owner, method, label, visit in targets:
                decorated = timing.wrap(getattr(owner, method), label, visit=visit)
                stack.enter_context(patch.object(owner, method, decorated))
            def expert_name(projection, *_args):
                which = "gate/up" if projection.group_size * projection.scales.shape[-1] == model.args.text.hidden_size else "down"
                return f"{projection.mode} {which}"
            decorated = timing.wrap(inkling.ExpertProj.source_forward, expert_name)
            stack.enter_context(patch.object(inkling.ExpertProj, "source_forward", decorated))
            mx.eval(model.forward(inputs, cache))
    finally:
        mx.enable_compile()
    return timing.stages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--widths", type=int, nargs="+", default=[1, 2, 3, 4, 8, 16])
    parser.add_argument("--metal-capture", type=Path)
    args = parser.parse_args()
    if os.environ.get("MLX_ENABLE_TF32") != "0":
        parser.error("start this diagnostic with MLX_ENABLE_TF32=0")
    os.environ["OMLX_INKLING2_SOURCE_PRECISION"] = "1"
    maybe_apply_pre_load_patches(str(args.model_directory), for_vlm=True)
    model, processor = vlm.load(args.model_directory)
    tokenizer = processor.tokenizer
    body, prompt_sha = request_for(tokenizer, "coding", args.context, 0, 128)
    prompt = tokenizer.apply_chat_template(
        body["messages"], reasoning_effort=EFFORT, add_generation_prompt=True, tokenize=False
    )
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    cache = model.make_cache()
    prompt_inputs = mx.array([ids])
    for start in range(0, len(ids), 1024):
        hidden = model.model(prompt_inputs[:, start:start + 1024], cache)
        mx.eval(hidden)
    next_token = mx.argmax(model.logits_from_hidden(hidden[:, -1:]), axis=-1)
    mx.eval(next_token)
    # Use real prompt tokens after the anchor at each verify width.
    with args.output.open("x") as output:
        for width in args.widths:
            inputs = mx.concatenate([next_token, prompt_inputs[:, :width - 1]], axis=1)
            # Warm the ordinary schedule for the shape before attributing stages.
            result = model.forward(inputs, cache)
            mx.eval(result)
            next_token = mx.argmax(result[:, -1:], axis=-1)
            if args.metal_capture and width == 4:
                mx.metal.start_capture(str(args.metal_capture.resolve()))
                try:
                    mx.eval(model.forward(inputs, cache))
                finally:
                    mx.metal.stop_capture()
            stages = profile(model, inputs, cache)
            print(json.dumps({
                "rows": width, "prompt_sha256": prompt_sha, "starting_context": args.context,
                "stages": stages,
            }), file=output, flush=True)
            print(f"{width} rows: {len(stages)} stage records", flush=True)


if __name__ == "__main__":
    main()
