#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare target logits on identical histories at a greedy DSpark divergence."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx

from benchmark_inkling2 import EFFORT, request_for
from compare_inkling2_greedy import first_mismatch
from omlx.patches.inkling2 import vlm
from omlx.utils.model_loading import maybe_apply_pre_load_patches


def capture(path, case):
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["case"] == case:
                return row
    raise ValueError(f"Missing {case} in {path}")


def prefill(model, tokens):
    cache = model.make_cache()
    for i in range(0, len(tokens), 1024):
        hidden = model.model(mx.array([tokens[i : i + 1024]]), cache)
        mx.eval(hidden)
    return cache


def trace_prelude_visit(model, tokens, cache, visit):
    layer = model.model.layers[visit]
    trace = {}

    def record_project(owner, *args):
        result = project(owner, *args)
        if owner is layer.attn:
            for label, value in zip(("query", "key", "value"), result[:3], strict=True):
                trace[label] = value[:, :, -1]
            trace["relative_logits"] = result[3][:, -1]
        return result

    def record_method(method, owner, label, time_axis):
        original = getattr(type(owner), method)

        def wrapped(instance, *args, **kwargs):
            result = original(instance, *args, **kwargs)
            if instance is owner:
                trace[label] = mx.take(result, result.shape[time_axis] - 1, axis=time_axis)
            return result

        return wrapped

    project = type(layer.attn).project
    mx.disable_compile()
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(type(layer.attn), "project", record_project))
            stages = [
                ("attend", layer.attn, "attention", 2),
                ("output", layer.attn, "attention_projection", 1),
                ("__call__", layer.mlp, "routed_experts", 1),
                ("__call__", layer, "visit_output", 1),
                ("__call__", layer.mlp_input, "mlp_residual_mix", 1),
            ]
            if hasattr(layer, "attn_input"):
                stages.append(("__call__", layer.attn_input, "attention_residual_mix", 1))
            for method, owner, label, axis in stages:
                stack.enter_context(
                    patch.object(type(owner), method, record_method(method, owner, label, axis))
                )
            for block in tokens:
                result = model.model(mx.array([block]), cache=cache)
                mx.eval(result, trace)
    finally:
        mx.enable_compile()
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-directory", type=Path, required=True)
    parser.add_argument("--direct", type=Path, required=True)
    parser.add_argument("--speculative", type=Path, required=True)
    parser.add_argument("--case", default="coding")
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--prelude-visit", type=int, choices=range(6))
    args = parser.parse_args()
    if os.environ.get("MLX_ENABLE_TF32") != "0":
        parser.error("start this diagnostic with MLX_ENABLE_TF32=0")
    os.environ["OMLX_INKLING2_SOURCE_PRECISION"] = "1"
    base, spec = capture(args.direct, args.case), capture(args.speculative, args.case)
    if base["prompt_sha256"] != spec["prompt_sha256"]:
        raise ValueError("Capture prompts differ")
    direct_ids, spec_ids = base["generated_token_ids"], spec["generated_token_ids"]
    mismatch = first_mismatch(direct_ids, spec_ids)
    if mismatch is None or mismatch >= min(len(direct_ids), len(spec_ids)):
        raise ValueError("Need a divergent target position present in both captures")

    maybe_apply_pre_load_patches(str(args.model_directory), for_vlm=True)
    model, processor = vlm.load(args.model_directory)
    tokenizer = processor.tokenizer
    body, digest = request_for(
        tokenizer, args.case, base["starting_context"], base["repeat"], 128
    )
    if digest != base["prompt_sha256"]:
        raise ValueError("Cannot reproduce the captured prompt")
    # The coding fixture uses a plain user message. The tokenizer receives
    # the same template and reasoning field as the request path.
    if body.get("tools"):
        raise ValueError("Use a case without tool schemas for this replay")
    text = tokenizer.apply_chat_template(
        body["messages"], reasoning_effort=EFFORT,
        add_generation_prompt=True, tokenize=False,
    )
    tokens = tokenizer.encode(text, add_special_tokens=False) + direct_ids[:mismatch]
    span = tokens[-args.width :]
    prefix = tokens[: -args.width]
    serial_cache, verify_cache = prefill(model, prefix), prefill(model, prefix)
    if args.prelude_visit is not None:
        serial = trace_prelude_visit(
            model, [[token] for token in span], serial_cache, args.prelude_visit
        )
        block = trace_prelude_visit(model, [span], verify_cache, args.prelude_visit)
        print(json.dumps({
            label: float(mx.max(mx.abs(a.astype(mx.float32) - block[label].astype(mx.float32))).item())
            for label, a in serial.items()
        }, indent=2))
        return
    taps = list(range(model.model.num_visits))
    for token in span:
        serial = model.forward(mx.array([[token]]), serial_cache, return_hidden=True,
                               capture_layer_ids=taps)
        mx.eval(serial.logits, serial.hidden_states)
    verify = model.forward(mx.array([span]), verify_cache, n_confirmed=1, return_hidden=True,
                           capture_layer_ids=taps)
    p = serial.logits[0, -1]
    q = verify.logits[0, -1]
    active_vocab = model.args.text.unpadded_vocab_size or p.size
    p, q = p[:active_vocab], q[:active_vocab]
    layer_deltas = [
        float(mx.max(mx.abs(a[0, -1].astype(mx.float32) - b[0, -1].astype(mx.float32))).item())
        for a, b in zip(serial.hidden_states, verify.hidden_states, strict=True)
    ]
    print(json.dumps({
        "case": args.case,
        "mismatch_token_index": mismatch,
        "served_direct_token": direct_ids[mismatch],
        "served_speculative_token": spec_ids[mismatch],
        "width": args.width,
        "serial_argmax": mx.argmax(p).item(),
        "block_argmax": mx.argmax(q).item(),
        "max_logit_delta": mx.max(mx.abs(p - q)).item(),
        "serial_logit_margin": (mx.max(mx.topk(p, 2)) - mx.min(mx.topk(p, 2))).item(),
        "served_direct_and_spec_logits": [
            [p[direct_ids[mismatch]].item(), p[spec_ids[mismatch]].item()],
            [q[direct_ids[mismatch]].item(), q[spec_ids[mismatch]].item()],
        ],
        "max_hidden_delta_by_visit": layer_deltas,
    }, indent=2))


if __name__ == "__main__":
    main()
