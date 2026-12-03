"""Serve Inkling 2 Mini with native target weights on a loopback port."""

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
DEFAULT_DFLASH2_DRAFT = ROOT / "drafts/inkling-mini-dflash2"
PATCHES = (
    "copy-source-continuation",
    "mapped-nvfp4-verify-gate",
    "fused-prefill-nvfp4-down",
    "sliced-local-prefill-projection",
    "compact-expert-prefill",
    "upstream-flash-loop-unroll-d7ab881",
    "shared-dense-inputs",
    "native-mxfp8-simd-prefill",
    "long-mxfp8-prefill",
    "keep-dspark-prompt-tail",
    "cache-stable-speculation-boundary",
    "inline-global-prefill",
)


def run_server(command):
    """Forward shutdown to the child before releasing its runtime directory."""
    if not command[0].is_file():
        raise SystemExit("Run ./recipe/install to build the recipe environment.")
    with subprocess.Popen(command) as server:
        try:
            return server.wait()
        finally:
            if server.poll() is None:
                server.terminate()


def serve(port, trace, *, prefix_cache=False, ram_prefix_cache=False, auto_decode_profile=False,
          auto_profile=False, verify_all_three=False, fused_prefill=False, wide_verify=False,
          tiled_prefill_kv=False, fused_prefill_controller=False, retain_prefill_pool=False,
          weighted_prefill_gate=False, wordform_draft=False, extended_draft_history=False,
          no_mtp=False, terminal_prefill_experts=False, scoped_metal_prefill=False, dflash2_draft=None,
          compact_draft_index=False, terminal_kv_only_64k=False, fused_controller_inputs=False,
          terminal_kv_only_256k=False, last_prompt_cache=False, two_bank_global_decode=False,
          low_memory_256k=False):
    if last_prompt_cache and (
        dflash2_draft is None or no_mtp or prefix_cache or ram_prefix_cache
        or compact_draft_index or scoped_metal_prefill or terminal_kv_only_64k
        or wide_verify or fused_prefill or wordform_draft
        or not (auto_profile and tiled_prefill_kv and fused_prefill_controller
                and weighted_prefill_gate and terminal_prefill_experts
                and fused_controller_inputs and extended_draft_history
                and terminal_kv_only_256k)
        or os.environ.get("INKLING_ENCODE_WIDE_MXFP8", "1") != "1"
    ):
        raise SystemExit(
            "--last-prompt-cache requires the standard DFlash2 recipe "
            "with paged prefix caching and experimental profiles disabled."
        )
    if terminal_kv_only_64k:
        if dflash2_draft is None or prefix_cache or ram_prefix_cache or compact_draft_index or scoped_metal_prefill:
            raise SystemExit(
                "--terminal-kv-only-64k requires standard DFlash2 with prefix caching off and the pinned MLX build."
            )
        terminal_prefill_experts = True
        tiled_prefill_kv = True
        fused_prefill_controller = True
        weighted_prefill_gate = True
    if compact_draft_index and dflash2_draft is None:
        raise SystemExit("--compact-draft-index requires DFlash2.")
    if dflash2_draft is not None:
        from recipe.runtime.inkling_dflash2 import verify_draft
        if no_mtp:
            raise SystemExit("--dflash2-draft needs speculative decoding. Remove --no-mtp.")
        try:
            os.environ["INKLING_DFLASH2_PATH"] = str(verify_draft(dflash2_draft))
        except (OSError, ValueError) as exc:
            if dflash2_draft == DEFAULT_DFLASH2_DRAFT:
                raise SystemExit(
                    f"Cannot load the default DFlash2 draft: {exc}\n"
                    "Run ./recipe/install to install the pinned draft. "
                    "If its files are invalid, move drafts/inkling-mini-dflash2 aside first."
                ) from exc
            raise SystemExit(str(exc)) from exc
        verify_all_three = True
    auto_profile = auto_profile or terminal_prefill_experts
    retain_prefill_pool = retain_prefill_pool or weighted_prefill_gate or scoped_metal_prefill
    prefix_cache = prefix_cache or ram_prefix_cache
    auto_decode_profile = auto_decode_profile or auto_profile
    python = ROOT / ".venv/bin/python"
    helpers = ROOT / "recipe/runtime"
    scoped_lib = ROOT / ".scoped-mlx/lib"
    if scoped_metal_prefill and not (scoped_lib / "libmlx.dylib").is_file():
        raise SystemExit("Build the isolated MLX library with zsh recipe/build_scoped_mlx.zsh first.")
    with TemporaryDirectory(prefix="inkling-native-") as directory:
        runtime = Path(directory)
        # Each server gets a clean source tree. Include the locally built Metal
        # libraries beside their extension modules so the loader can resolve them.
        for folder in ("omlx", "scripts"):
            shutil.copytree(ROOT / folder, runtime / folder,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        server_script = runtime / "scripts/serve_inkling2.py"
        server_source = server_script.read_text()
        old_limit = "max_context_window=131072 + 512,"
        if server_source.count(old_limit) != 1:
            raise RuntimeError("Pinned runtime context setting changed unexpectedly")
        server_script.write_text(server_source.replace(old_limit, "max_context_window=262144 + 512,"))
        patches = list(PATCHES)
        if fused_prefill:
            patches.append("strided-prefill-output-gate")
        if prefix_cache:
            patches.append("seeded-prefix-reuse")
            patches.append("freeze-ring-snapshot")
        if ram_prefix_cache:
            patches.append("shared-ram-prefix-restore")
            state = runtime / "state"
            state.mkdir()
            settings = {"cache": {"enabled": True, "hot_cache_only": True, "hot_cache_max_size": "4GB"}}
            (state / "settings.json").write_text(json.dumps(settings))
        if auto_decode_profile or os.environ.get("INKLING_SHORT_CONV_VIEWS") == "1":
            patches.insert(0, "short-conv-state-views")
        if os.environ.setdefault("INKLING_DIRECT_ATTENTION_MERGE", "1") == "1":
            patches.append("direct-attention-merge")
        if os.environ.setdefault("INKLING_ROUTER_NVFP4_INPUTS", "1") == "1":
            patches.append("router-nvfp4-inputs")
        if os.environ.get("INKLING_COMPACT_MXFP8_OUTPUT") == "1":
            patches.append("compact-mxfp8-output")
        encode_wide_mxfp8 = os.environ.get("INKLING_ENCODE_WIDE_MXFP8", "1") == "1"
        if encode_wide_mxfp8:
            patches.append("encode-wide-mxfp8")
        if auto_profile or os.environ.get("INKLING_TERMINAL_CACHE_PREFILL") == "1":
            patches.append("terminal-cache-prefill")
        long_draft = auto_decode_profile or wordform_draft or os.environ.get("INKLING_PROMPT_DRAFT") == "1"
        history_draft = auto_decode_profile or os.environ.get("INKLING_HISTORY_DRAFT") == "1"
        if long_draft or history_draft or compact_draft_index:
            patches.append("request-draft-vocab")
        if long_draft:
            os.environ["INKLING_PROMPT_DRAFT_RANK"] = str(helpers / "inkling-draft-rank.npy")
        if history_draft:
            os.environ["INKLING_HISTORY_DRAFT_RANK"] = str(helpers / "inkling-history-rank.npy")
        if history_draft or compact_draft_index:
            patches.append("adaptive-short-draft")
        if wordform_draft:
            patches.append("draft-word-forms")
        if auto_decode_profile or os.environ.get("INKLING_EARLY_VERIFY") == "1":
            patches.append("enqueue-verify-visits")
        alternate_pool = auto_profile or os.environ.get("INKLING_ALTERNATE_PREFILL_POOL") == "1"
        if alternate_pool or retain_prefill_pool:
            patches.append("reuse-alternate-prefill-pool")
        if auto_decode_profile:
            patches.append("request-scoped-decode")
        if auto_profile:
            patches.append("automatic-64k-profile")
            patches.append("short-prompt-submit-4k")
        if tiled_prefill_kv:
            patches.append("tiled-kv-prefill")
        if fused_prefill_controller:
            patches.append("fused-prefill-controller")
            if not scoped_metal_prefill:
                patches.append("short-shared-controller-input")
        if retain_prefill_pool:
            patches.append("retain-prefill-pool")
        mid_native_prefill = (
            weighted_prefill_gate and auto_profile and tiled_prefill_kv and fused_prefill_controller
            and encode_wide_mxfp8 and not scoped_metal_prefill
        )
        if weighted_prefill_gate:
            patches.append("weighted-prefill-gate")
            patches.append("group-global-kv-reserve")
            if mid_native_prefill:
                patches.append("mid-prefill-mxfp8-encoder")
        if wide_verify:
            patches.append("wide-expert-verify")
        if extended_draft_history:
            patches.append("extended-middle-draft")
        if terminal_prefill_experts:
            patches.append("terminal-prefill-experts")
        if auto_profile:
            patches.append("ragged-final-global-prefill")
            if not scoped_metal_prefill:
                patches.append("short-global-virtual-sink")
                patches.append("upper-global-prefill")
            if retain_prefill_pool:
                patches.append("continue-long-prefill-pool")
        if scoped_metal_prefill:
            patches.append("scoped-metal-prefill")
        if mid_native_prefill and terminal_prefill_experts:
            patches.append("mid-terminal-prefill")
            patches.append("long-prefill-pool")
        if auto_profile:
            patches.append("submit-seven-token-copy")
        if dflash2_draft is not None:
            patches.append("indexed-dflash2-draft")
            if terminal_kv_only_64k:
                patches.append("terminal-interior-kv64")
            elif (
                terminal_kv_only_256k and mid_native_prefill and terminal_prefill_experts
                and fused_controller_inputs and extended_draft_history
                and not (prefix_cache or compact_draft_index or wide_verify or fused_prefill or wordform_draft)
            ):
                patches.extend((
                    "terminal-interior-kv64",
                    "terminal-interior-kv256",
                    "reclaim-private-prefill-pool",
                    "near-full-final-prefill",
                ))
        if compact_draft_index:
            patches.append("compact-dflash2-index")
        if fused_controller_inputs and mid_native_prefill:
            patches.append("fused-controller-inputs-084")
            patches.append("long-controller-inputs")
        if last_prompt_cache:
            patches.extend(("endpoint-snapshot", "cold-snapshot-reclaim"))
        if (
            two_bank_global_decode and dflash2_draft is not None and not no_mtp
            and not (scoped_metal_prefill or compact_draft_index or wide_verify
                     or fused_prefill or wordform_draft)
            and os.environ.get("INKLING_DIRECT_ATTENTION_MERGE", "1") == "1"
        ):
            patches.append("two-bank-global-decode")
        if "terminal-interior-kv256" in patches and not last_prompt_cache:
            patches.extend(("prefill-prompt-ranges", "final-capture-attention", "early-global-stagger", "release-final-pool-16k"))
            if low_memory_256k:
                patches.append("evaluate-exact-256k-final-capture")
        if "final-capture-attention" in patches:
            patches.append("submit-short-prefill-pass")
        for patch in patches:
            subprocess.run(["git", "apply", ROOT / "recipe/patches" / f"{patch}.patch"], cwd=runtime, check=True)
        os.environ.update(
            PYTHONPATH=os.pathsep.join(map(str, (runtime, helpers / "inkling_wide_copy_hook",
                                                runtime / "scripts", helpers))),
            INKLING_DFLASH2_COMPACT_INDEX="1" if compact_draft_index else "0",
            INKLING_FUSED_PREFILL="1" if fused_prefill else "0",
            INKLING_WIDE_EXPERT_VERIFY="1" if wide_verify else "0",
            MLX_ENABLE_TF32="0", MLX_MAX_OPS_PER_BUFFER="192", MLX_MAX_MB_PER_BUFFER="1024",
            OMLX_INKLING2_NAX_PREFILL="1", OMLX_INKLING2_WIDE_NVFP4_PREFILL="1",
            OMLX_INKLING2_SLICED_PREFILL_PROJECTION="1", OMLX_INKLING2_COMPACT_EXPERT_PREFILL="1",
            OMLX_INKLING2_SHARED_DENSE_INPUT="1", INKLING_EXPERT_ORDER_GATE="1", INKLING_WIDE_COPY="32",
            INKLING_WIDE_GLOBAL_TILES="1", INKLING_FUSED_PREFILL_GATE="1", INKLING_COMPACT_PREFILL_CONV="1",
            INKLING_COPY_SOURCE_CONTINUATION="1",
            OMLX_INKLING2_NATIVE_MXFP8_PREFILL="long",
        )
        os.environ.setdefault("INKLING_INLINE_GLOBAL_PREFILL", "long")
        draft_depth = [] if no_mtp else ["--fixed-depth", "3"]
        command = [python, runtime / "scripts/serve_inkling2.py", "--model-root", ROOT / "models",
                   "--state", runtime / "state", "--port", str(port), "--source-precision", "--fused-nvfp4",
                   "--fast-vocab", *draft_depth, "--independent-verify", "--selective-loop-projection",
                   "--shared-global-verify", "--local-ring", "--compiled-ring-verify", "--shared-nvfp4-verify",
                   "--fused-verify-output", "--pipelined-global-verify", "--shared-mxfp8-verify",
                   "--fused-kv-verify", "--fused-attention-inputs", "--memory-guard", "aggressive"]
        if not no_mtp and not verify_all_three:
            command.append("--masked-fourth-verify")
        if trace:
            command.extend(["--request-trace", trace.resolve()])
        if prefix_cache:
            command.append("--prefix-cache")
        if scoped_metal_prefill:
            command.extend(["--scoped-mlx-lib", str(scoped_lib)])
        return run_server(command)


def terminate(signum, _frame):
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18082)
    parser.add_argument("--request-trace", type=Path)
    parser.add_argument("--two-bank-global-decode", action=argparse.BooleanOptionalAction,
                        default=False, help="Use two-bank global attention for eligible long DFlash2 decode.")
    parser.add_argument("--low-memory-256k", action="store_true",
                        help="Reduce peak prefill memory for fresh 262,144-token text prompts with standard DFlash2.")
    parser.add_argument("--last-prompt-cache", action="store_true",
                        help="Reuse the most recent eligible text prompt boundary with standard DFlash2.")
    parser.add_argument("--prefix-cache", action="store_true",
                        help="Reuse prompt prefixes within this launcher's temporary state.")
    parser.add_argument("--ram-prefix-cache", action="store_true",
                        help="Reuse prompt prefixes in a 4 GiB RAM cache for this launch.")
    parser.add_argument("--fused-prefill", action="store_true",
                        help="Test compact NVFP4 inputs and strided attention gates on wide prefill chunks.")
    parser.add_argument("--tiled-prefill-kv", action="store_true",
                        help="Fuse key and value preparation on 2,047- and 2,048-row prompt chunks.")
    parser.add_argument("--terminal-prefill-experts", action="store_true",
                        help="Skip unused final-layer work during eligible fresh text prefills.")
    parser.add_argument("--fused-controller-inputs", action="store_true",
                        help="Fuse input normalization and rounding on eligible wide controller projections.")
    parser.add_argument("--no-fused-controller-inputs", dest="fused_controller_inputs", action="store_false",
                        help="Disable fused controller inputs and use the previous prefill profile.")
    parser.add_argument("--terminal-kv-only-256k", action=argparse.BooleanOptionalAction,
                        help="Skip unused final-layer work on eligible fresh text prompts from 81,921 through 262,144 tokens with standard DFlash2.")
    parser.add_argument("--terminal-kv-only-64k", action="store_true",
                        help="Test a shorter final-layer prefill on fresh 65,536-token prompts with standard DFlash2.")
    parser.add_argument("--scoped-metal-prefill", action="store_true",
                        help="Use the isolated MLX build with a smaller Metal command-buffer limit during fresh 4K to 16K text prefill.")
    parser.add_argument("--fused-prefill-controller", action="store_true",
                        help="Fuse FP32 loop-controller projections on fresh text prompts of 4,096 to 16,385 tokens.")
    parser.add_argument("--retain-prefill-pool", action="store_true",
                        help="Reuse buffers with a 32 GiB MLX cache limit on fresh text prompts of 4,096 to 16,385 tokens.")
    parser.add_argument("--weighted-prefill-gate", action="store_true",
                        help="Apply route weights in the NVFP4 gate and retain a 32 GiB pool on fresh text prompts of 4,096 to 24,577 tokens.")
    parser.add_argument("--wide-verify", action="store_true",
                        help="Test shared native expert and attention kernels on five to eight verification rows.")
    parser.add_argument("--verify-all-three", action="store_true",
                        help="Verify the third DSpark proposal regardless of draft confidence.")
    parser.add_argument("--default-dflash2", action="store_true", help=argparse.SUPPRESS)
    draft = parser.add_mutually_exclusive_group()
    draft.add_argument("--dspark", action="store_true", help="Use the bundled DSpark draft.")
    draft.add_argument("--dflash2-draft", type=Path, metavar="DIR",
                       help="Use the pinned DFlash2 draft from this directory.")
    parser.add_argument("--compact-draft-index", action="store_true",
                        help="With DFlash2, search a smaller draft vocabulary on 4,096 to 24,576 token prompts.")
    parser.add_argument("--no-mtp", action="store_true",
                        help="Generate each token directly with the target for parity comparisons.")
    parser.add_argument("--extended-draft-history", action="store_true",
                        help="Keep 2,047 positions in the middle DSpark layer and 1,023 in each local layer.")
    parser.add_argument("--wordform-draft", action="store_true",
                        help="Include one-token word forms from long prompts in the 32,768-row native draft head.")
    parser.add_argument("--auto-decode-profile", action="store_true",
                        help="Select draft vocabulary and GPU verification settings per prompt length.")
    parser.add_argument("--auto-profile", action="store_true",
                        help="Select measured decode settings and tune prefill for eligible fresh text prompts.")
    args = parser.parse_args()
    if args.default_dflash2 and args.dflash2_draft is None and not (args.dspark or args.no_mtp):
        args.dflash2_draft = DEFAULT_DFLASH2_DRAFT
    signal.signal(signal.SIGTERM, terminate)
    raise SystemExit(serve(args.port, args.request_trace, prefix_cache=args.prefix_cache,
                           ram_prefix_cache=args.ram_prefix_cache, verify_all_three=args.verify_all_three,
                           fused_prefill=args.fused_prefill, wide_verify=args.wide_verify, tiled_prefill_kv=args.tiled_prefill_kv,
                           fused_prefill_controller=args.fused_prefill_controller, retain_prefill_pool=args.retain_prefill_pool,
                           extended_draft_history=args.extended_draft_history,
                           weighted_prefill_gate=args.weighted_prefill_gate, wordform_draft=args.wordform_draft,
                           auto_decode_profile=args.auto_decode_profile, auto_profile=args.auto_profile,
                           no_mtp=args.no_mtp, terminal_prefill_experts=args.terminal_prefill_experts,
                           scoped_metal_prefill=args.scoped_metal_prefill, dflash2_draft=args.dflash2_draft,
                           compact_draft_index=args.compact_draft_index, terminal_kv_only_64k=args.terminal_kv_only_64k,
                           fused_controller_inputs=args.fused_controller_inputs,
                           terminal_kv_only_256k=args.terminal_kv_only_256k,
                           last_prompt_cache=args.last_prompt_cache,
                           two_bank_global_decode=args.two_bank_global_decode,
                           low_memory_256k=args.low_memory_256k))
