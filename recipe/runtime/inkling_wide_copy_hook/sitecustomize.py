"""Opt-in context-copy profiles for singleton source-precision Inkling."""

import logging
import os


def unanimous_three(ids, ends):
    """Three tokens agreed upon by completed occurrences in generated history."""
    if len(ends) < 3 or len(ends) > 32:
        return []
    for width in (6, 4, 3):
        suffix = ids[-width:]
        found = None
        count = 0
        for end in ends:
            if end + 4 > len(ids) or end + 1 < width or ids[end + 1 - width:end + 1] != suffix:
                continue
            candidate = ids[end + 1:end + 4]
            if found is not None and candidate != found:
                break
            found = candidate
            count += 1
        else:
            if count >= 2:
                return found
    return []


def install():
    from omlx.patches.inkling2 import dspark
    from omlx.patches.mlx_lm_mtp import batch_generator

    block_size = 8
    copy_width = block_size - 1
    original_wrap = dspark.wrap_inkling2_dspark
    original_copy = batch_generator._context_copy_drafts
    original_clip = batch_generator._clip_block_drafts

    def wrap(model, source_path, depth=None, fixed=False):
        drafter = original_wrap(model, source_path, depth, fixed)
        if model.config.block_size == block_size:
            drafter.context_copy = True
            drafter._inkling_wide_copy = True
        return drafter

    def copy_drafts(batch, state, committed, block=None):
        drafter = batch_generator._drafter_for(batch.model)
        if block is None or not getattr(drafter, "_inkling_wide_copy", False):
            return original_copy(batch, state, committed, block)
        if len(batch.tokens) != 1:
            return []
        copied = original_copy(batch, state, committed, copy_width)
        state._inkling_wide_copy = bool(copied)
        return copied

    def clip(state, limit):
        if (getattr(state, "_inkling_wide_copy", False) and state.copy_drafts
                and state.drafts is not None and state.drafts.shape[0] == copy_width):
            return
        original_clip(state, limit)

    dspark.wrap_inkling2_dspark = wrap
    batch_generator._context_copy_drafts = copy_drafts
    batch_generator._clip_block_drafts = clip


def install_wide(copy_rows):
    import mlx.core as mx

    from omlx.patches.inkling2 import dspark, kernels, model as inkling
    from omlx.patches.inkling2.cache import Inkling2LocalKVCache
    from omlx.patches.m5_gather_qmm import _on_nax_host
    from omlx.patches.mlx_lm_mtp import batch_generator as batch_mtp
    from omlx.patches.mlx_lm_mtp.context_copy import ContextCopy
    from selected_frontier_sampling import verify_tokens
    from verify_shapes import (
        install_sparse_nax_verify, install_wide_local_ring, reserve_verify_rows,
        supports_shared_global_tile, wide_independent_forward,
    )

    if mx.default_device() != mx.gpu or not _on_nax_host():
        return
    panel_rows = tuple(rows for rows in (24, 32, 48) if rows <= copy_rows)
    proposal_widths = (7, *(rows - 1 for rows in panel_rows))
    verify_widths = (5, 6, 7, 8) if os.environ.get("INKLING_WIDE_EXPERT_VERIFY") == "1" else (8,)
    install_wide_local_ring((*verify_widths, *panel_rows))
    install_sparse_nax_verify((8, *panel_rows))
    original_wrap = dspark.wrap_inkling2_dspark
    original_copy = batch_mtp._context_copy_drafts
    original_clip = batch_mtp._clip_block_drafts
    original_verify = batch_mtp._verify_stochastic
    original_cache = inkling.Model.make_cache
    original_forward = inkling.Model.forward
    logger = logging.getLogger(__name__)
    verified_wide = set()
    if os.environ.get("INKLING_EXPERT_ORDER_GATE") == "1":
        from inkling_expert_order import ordered_gate_up

        previous_projection = inkling.ExpertProj.source_forward
        reported_order = False

        def ordered_projection(bank, x, idx, sorted_indices, *, input_rows=None):
            nonlocal reported_order
            if idx.size == 64 and x.shape[-1] == 2304:
                result = ordered_gate_up(bank, x, idx, sorted_indices, input_rows=input_rows)
                if result is not None:
                    if not reported_order:
                        logger.info("Inkling eight-row expert-order gate activated")
                        reported_order = True
                    return result
            return previous_projection(bank, x, idx, sorted_indices, input_rows=input_rows)

        inkling.ExpertProj.source_forward = ordered_projection

    copy_settings = {"wide_window": True, "wide_limit": copy_rows - 1}
    short_consensus = os.environ.get("INKLING_CONSENSUS_COPY") == "1"
    if os.environ.get("INKLING_COPY_SOURCE_CONTINUATION") == "1":
        copy_settings["continue_source_span"] = True

    if os.environ.get("INKLING_WIDE_GLOBAL_TILES") == "1":
        native_attention = kernels.banded_sink_attention
        reported_shared = False

        def shared_attention(q, k, v, rel, sink, **options):
            nonlocal reported_shared
            if q.shape[2] not in verify_widths or not supports_shared_global_tile(q, k, v, rel, options):
                return native_attention(q, k, v, rel, sink, **options)
            if not reported_shared:
                reported_shared = True
                logger.info("Inkling shared global KV tile activated for %d rows", q.shape[2])
            return kernels.shared_global_attention(q, k, v, rel, sink, options["scale"])

        kernels.banded_sink_attention = shared_attention

    if os.environ.get("INKLING_FUSED_PREFILL_GATE") == "1":
        from nax_nvfp4_prefill import fused_prefill_gate

        native_projection = inkling.ExpertProj.source_forward
        reported_gate = False

        def gate_projection(bank, x, idx, sorted_indices, *, input_rows=None):
            nonlocal reported_gate
            result = fused_prefill_gate(bank, x, idx, sorted_indices, input_rows=input_rows)
            if result is None:
                return native_projection(bank, x, idx, sorted_indices, input_rows=input_rows)
            if not reported_gate:
                reported_gate = True
                logger.info("Inkling fused native NVFP4 prefill gate activated")
            return result

        inkling.ExpertProj.source_forward = gate_projection

    if os.environ.get("INKLING_COMPACT_PREFILL_CONV") == "1":
        from fused_static_conv import fused_prefill

        native_conv = inkling._static_conv
        reported_conv = False

        def prefill_conv(x, w, state, scale):
            nonlocal reported_conv
            batch, rows, width = x.shape
            # Verify keeps the whole window for rollback. Prefill needs its tail.
            if (
                batch != 1 or rows < 32 or rows <= inkling._COMPILED_MAX_TOKENS
                or x.dtype != mx.bfloat16 or w.dtype != mx.bfloat16
                or w.shape != (width, 4)
                or state.shape != (1, 3, width) or state.dtype != mx.float32
            ):
                return native_conv(x, w, state, scale)
            result = fused_prefill(x, w, state, scale)
            if not reported_conv:
                reported_conv = True
                logger.info("Inkling compact native prefill convolution activated")
            return result

        inkling._static_conv = prefill_conv

    def eligible(target):
        return (
            isinstance(target, inkling.Model)
            and target._source_precision and target._independent_verify
            and target._local_ring and target._fast_vocab
            and target.lm_head.weight.dtype == mx.bfloat16
            and target.model.num_visits == 48
            and (target.args.mtp_config or {}).get("block_size") == 8
        )

    def ready(target, cache):
        if not eligible(target) or cache is None or len(cache) != target.model.num_visits:
            return False
        return all(
            not target.args.text.is_sliding(layer) or (
                isinstance(entry[0], Inkling2LocalKVCache)
                and entry[0].capacity >= entry[0].window + copy_rows - 1
            )
            for (layer, _), entry in zip(target.model._schedule, cache, strict=True)
        )

    def make_cache(target):
        cache = original_cache(target)
        if eligible(target):
            reserve_verify_rows(cache, copy_rows)
        return cache

    def forward(target, inputs, cache=None, input_embeddings=None, **options):
        if (
            inputs is not None and inputs.shape[0] == 1 and inputs.shape[1] in panel_rows
            and input_embeddings is None
            and options.get("return_hidden") and options.get("n_confirmed") == 1
            and options.get("keep_fourth") is None and ready(target, cache)
        ):
            result = wide_independent_forward(target, inputs, cache, options.get("capture_layer_ids") or ())
            rows = inputs.shape[1]
            if rows not in verified_wide:
                verified_wide.add(rows)
                logger.info("Inkling source-precision %d-row target verifier activated", rows)
            return result
        return original_forward(target, inputs, cache, input_embeddings, **options)

    def wrap(model, source_path, depth=None, fixed=False):
        drafter = original_wrap(model, source_path, depth, fixed)
        if model.config.block_size == 8:
            drafter.context_copy = True
            drafter._inkling_wide_panel = True
        return drafter

    def copy_drafts(batch, state, committed, block=None):
        drafter = batch_mtp._drafter_for(batch.model)
        if block is None or not getattr(drafter, "_inkling_wide_panel", False):
            return original_copy(batch, state, committed, block)
        state._inkling_wide_panel = False
        if len(batch.tokens) != 1:
            return []
        target = batch_mtp._mtp_language_model(batch.model)
        target = getattr(target, "_model", target)
        if not ready(target, batch.prompt_cache):
            return []
        if state.context_copy is None:
            state.context_copy = ContextCopy(**copy_settings)
        copier = state.context_copy
        state.copy_untimed = copier.extend(batch.tokens[0], committed)
        room = batch.max_tokens[0] - batch._num_tokens[0] - len(committed) - 1
        try_short = short_consensus and room >= 3 and not copier._quiet and len(copier._ids) >= 6
        copied = copier.propose(min(room, copy_rows - 1))
        width = next((width for width in reversed(proposal_widths) if width <= len(copied)), 0)
        if width == 0:
            if try_short:
                from omlx.patches.mlx_lm_mtp.context_copy import _key

                ids = copier._ids
                short = unanimous_three(ids, copier._recent.get(_key(*ids[-3:]), ()))
                if short:
                    # The next round is independent of any earlier source-span pointer.
                    copier._proposal_start = None
                    if not getattr(copier, "_reported_consensus", False):
                        logger.info("Inkling unanimous three-token copy activated")
                        copier._reported_consensus = True
                    return short
            return []
        state._inkling_wide_panel = True
        return copied[:width]

    def clip(state, limit):
        if (
            getattr(state, "_inkling_wide_panel", False) and state.copy_drafts
            and state.drafts is not None and state.drafts.shape[0] in proposal_widths
        ):
            return
        original_clip(state, limit)

    def verify(sampler, combined_lp, drafts, q, *, allow_nucleus=True):
        if (
            isinstance(q, batch_mtp.SparseDraftQ) and drafts.shape[0] in proposal_widths
            and q.ids.shape == (drafts.shape[0], 1)
            and getattr(sampler, "temp", None) == 1.0 and sampler.top_p == 1.0
            and sampler.top_k == 0 and sampler.min_p == 0.0
            and getattr(sampler, "xtc_probability", 0.0) == 0.0
            and callable(getattr(sampler, "_mtp_sampling_logits", None))
        ):
            packet = verify_tokens(sampler, combined_lp, drafts, q)
            return mx.concatenate((packet, mx.ones((1,), dtype=mx.int32)))
        return original_verify(sampler, combined_lp, drafts, q, allow_nucleus=allow_nucleus)

    dspark.wrap_inkling2_dspark = wrap
    inkling.Model.make_cache = make_cache
    inkling.Model.forward = forward
    batch_mtp._context_copy_drafts = copy_drafts
    batch_mtp._clip_block_drafts = clip
    batch_mtp._verify_stochastic = verify
    if os.environ.get("INKLING_COPY_SKIP_PREDRAFT") == "1":
        original_predraft = batch_mtp._predraft

        def predraft(batch, state, drafter, captured, host, count, anchor):
            if getattr(state, "_inkling_wide_panel", False) and state.copy_drafts:
                return False
            return original_predraft(batch, state, drafter, captured, host, count, anchor)

        batch_mtp._predraft = predraft


if (os.environ.get("OMLX_INKLING2_SOURCE_PRECISION") == "1"
        and os.environ.get("OMLX_INKLING2_INDEPENDENT_VERIFY") == "1"
        and os.environ.get("MLX_ENABLE_TF32") == "0"):
    profile = os.environ.get("INKLING_WIDE_COPY")
    if profile in ("24", "32", "48"):
        install_wide(int(profile))
    elif profile == "1":
        install()
