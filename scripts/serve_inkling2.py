#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Start a non-persistent, loopback-only Inkling experiment."""

import argparse
import os
from pathlib import Path
import sys

from omlx.model_settings import ModelSettings, ModelSettingsManager


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--memory-guard", choices=("safe", "balanced", "aggressive"))
    parser.add_argument("--source-precision", action="store_true")
    parser.add_argument("--fast-vocab", action="store_true")
    parser.add_argument("--fused-nvfp4", action="store_true")
    parser.add_argument("--short-nvfp4", action="store_true")
    parser.add_argument("--local-ring", action="store_true")
    parser.add_argument("--verify-row-attention", action="store_true")
    parser.add_argument("--tf32-default", action="store_true", help="use MLX's default TF32 setting")
    exact_verify = parser.add_mutually_exclusive_group()
    exact_verify.add_argument("--serial-verify", action="store_true")
    exact_verify.add_argument("--layerwise-verify", action="store_true")
    exact_verify.add_argument("--independent-verify", action="store_true")
    parser.add_argument("--selective-loop-projection", action="store_true")
    parser.add_argument("--shared-global-verify", action="store_true")
    parser.add_argument("--pipelined-global-verify", action="store_true")
    parser.add_argument("--compiled-ring-verify", action="store_true")
    parser.add_argument("--shared-nvfp4-verify", action="store_true")
    parser.add_argument("--shared-mxfp8-verify", action="store_true")
    parser.add_argument("--fused-verify-output", action="store_true")
    parser.add_argument("--masked-fourth-verify", action="store_true",
                        help="let the bundled DSpark draft select two or three proposals on-device")
    parser.add_argument("--fused-kv-verify", action="store_true")
    parser.add_argument("--fused-attention-inputs", action="store_true")
    parser.add_argument("--request-trace", type=Path)
    parser.add_argument("--trace-cycles", action="store_true")
    parser.add_argument("--prefix-cache", action="store_true", help="enable prefix reuse in the lab state")
    depth = parser.add_mutually_exclusive_group()
    depth.add_argument("--adaptive-depth", type=int, choices=range(1, 8))
    depth.add_argument("--fixed-depth", type=int, choices=range(1, 8))
    args = parser.parse_args()
    if args.fast_vocab and not args.source_precision:
        parser.error("--fast-vocab requires --source-precision")
    if args.fused_nvfp4 and not args.source_precision:
        parser.error("--fused-nvfp4 requires --source-precision")
    if args.short_nvfp4 and not args.source_precision:
        parser.error("--short-nvfp4 requires --source-precision")
    if args.local_ring and not args.source_precision:
        parser.error("--local-ring requires --source-precision")
    if args.independent_verify and not args.source_precision:
        parser.error("--independent-verify requires --source-precision")
    if args.selective_loop_projection and not args.independent_verify:
        parser.error("--selective-loop-projection requires --independent-verify")
    if args.shared_global_verify and not args.independent_verify:
        parser.error("--shared-global-verify requires --independent-verify")
    if args.pipelined_global_verify and (not args.shared_global_verify or args.tf32_default):
        parser.error("--pipelined-global-verify requires --shared-global-verify with TF32 disabled")
    if args.compiled_ring_verify and not (args.independent_verify and args.local_ring):
        parser.error("--compiled-ring-verify requires --independent-verify and --local-ring")
    if args.shared_nvfp4_verify and (not args.independent_verify or args.tf32_default):
        parser.error("--shared-nvfp4-verify requires --independent-verify with TF32 disabled")
    if args.shared_mxfp8_verify and (not args.independent_verify or args.tf32_default):
        parser.error("--shared-mxfp8-verify requires --independent-verify with TF32 disabled")
    if args.fused_verify_output and not args.shared_nvfp4_verify:
        parser.error("--fused-verify-output requires --shared-nvfp4-verify")
    if args.masked_fourth_verify and (args.fixed_depth != 3 or not args.fused_verify_output):
        parser.error("--masked-fourth-verify requires --fixed-depth 3 and --fused-verify-output")
    if args.fused_kv_verify and (not args.independent_verify or args.tf32_default):
        parser.error("--fused-kv-verify requires --independent-verify with TF32 disabled")
    if args.fused_attention_inputs and (not args.independent_verify or args.tf32_default):
        parser.error("--fused-attention-inputs requires --independent-verify with TF32 disabled")
    model_id = "inkling-mini-native"
    if not (args.model_root / model_id / "model.safetensors.index.json").is_file():
        raise SystemExit(f"Missing the official snapshot under {args.model_root}")

    settings = ModelSettings(
        is_pinned=True,
        max_context_window=131072 + 512,
        max_tokens=8192,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        min_p=0.0,
        repetition_penalty=1.0,
        mtp_enabled=bool(args.adaptive_depth or args.fixed_depth),
        mtp_adaptive_max_depth=args.adaptive_depth,
        mtp_fixed_depth=args.fixed_depth,
    )
    state_path = args.state.resolve()
    if state_path.is_relative_to(Path.home() / ".omlx"):
        raise SystemExit("Use a lab state directory outside the installed oMLX state")
    ModelSettingsManager(state_path).set_settings(model_id, settings)
    env = dict(os.environ, MLX_ENABLE_TF32="0")
    if args.tf32_default:
        env.pop("MLX_ENABLE_TF32")
    env["OMLX_INKLING2_SOURCE_PRECISION"] = "1" if args.source_precision else "0"
    env["OMLX_INKLING2_FAST_VOCAB"] = "1" if args.fast_vocab else "0"
    env["OMLX_INKLING2_FUSED_NVFP4"] = "1" if args.fused_nvfp4 else "0"
    env["OMLX_INKLING2_SHORT_NVFP4"] = "1" if args.short_nvfp4 else "0"
    env["OMLX_INKLING2_LOCAL_RING"] = "1" if args.local_ring else "0"
    env["OMLX_INKLING2_VERIFY_ROW_ATTENTION"] = "1" if args.verify_row_attention else "0"
    env["OMLX_INKLING2_SERIAL_VERIFY"] = "1" if args.serial_verify else "0"
    env["OMLX_INKLING2_LAYERWISE_VERIFY"] = "1" if args.layerwise_verify else "0"
    env["OMLX_INKLING2_INDEPENDENT_VERIFY"] = "1" if args.independent_verify else "0"
    env["OMLX_INKLING2_SELECTIVE_LOOP_PROJECTION"] = "1" if args.selective_loop_projection else "0"
    env["OMLX_INKLING2_SHARED_GLOBAL_VERIFY"] = "1" if args.shared_global_verify else "0"
    env["OMLX_INKLING2_PIPELINED_GLOBAL_VERIFY"] = "1" if args.pipelined_global_verify else "0"
    env["OMLX_INKLING2_COMPILED_RING_VERIFY"] = "1" if args.compiled_ring_verify else "0"
    env["OMLX_INKLING2_SHARED_NVFP4_VERIFY"] = "1" if args.shared_nvfp4_verify else "0"
    env["OMLX_INKLING2_SHARED_MXFP8_VERIFY"] = "1" if args.shared_mxfp8_verify else "0"
    env["OMLX_INKLING2_FUSED_VERIFY_OUTPUT"] = "1" if args.fused_verify_output else "0"
    env["OMLX_INKLING2_MASKED_FOURTH_VERIFY"] = "1" if args.masked_fourth_verify else "0"
    env["OMLX_INKLING2_FUSED_KV_VERIFY"] = "1" if args.fused_kv_verify else "0"
    env["OMLX_INKLING2_FUSED_ATTENTION_INPUTS"] = "1" if args.fused_attention_inputs else "0"
    env["OMLX_INKLING2_TRACE_CYCLES"] = "1" if args.trace_cycles else "0"
    if args.request_trace:
        args.request_trace.touch(exist_ok=True)
        env["OMLX_INKLING2_REQUEST_TRACE"] = str(args.request_trace.resolve())
    executable = Path(sys.executable).with_name("omlx")
    command = [
        str(executable), "serve", "--base-path", str(state_path),
        "--model-dir", str(args.model_root.resolve()), "--host", "127.0.0.1",
        "--port", str(args.port), "--max-concurrent-requests", "1",
    ]
    if not args.prefix_cache:
        command.append("--no-cache")
    if args.memory_guard:
        command.extend(["--memory-guard", args.memory_guard])
    os.execve(executable, command, env)


if __name__ == "__main__":
    main()
