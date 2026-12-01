"""Verify wide speculative panels and retain enough cache for rollback."""
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx

from omlx.patches.inkling2 import kernels, model as inkling, ring_verify
from omlx.patches.inkling2.cache import Inkling2LocalKVCache

ROW_EXACT_WIDTH = 8
WIDE_REPLAY_WIDTHS = (8, 24, 32, 48)


def reserve_verify_rows(cache, max_verify_width):
    """Reserve rollback slots before the local KV storage is populated."""
    if max_verify_width > ROW_EXACT_WIDTH:
        for kv, _ in cache:
            if isinstance(kv, Inkling2LocalKVCache):
                kv.capacity = max(kv.capacity, kv.window + max_verify_width - 1)


def supports_shared_global_tile(q, k, v, rel, options):
    return (
        options.get("verify_row_attention")
        and not options.get("window") and options.get("left_padding") is None
        and options.get("keep_fourth") is None and q.shape[0] == 1
        and q.shape[1] == 24 and k.shape[1] == 8 and q.shape[3] == 128
        and q.dtype == k.dtype == v.dtype == mx.bfloat16 and rel.shape[-1] == 1024
        and k.shape[2] >= 4096 and kernels.supports_shared_global_verify()
    )


def wide_independent_forward(model, inputs, cache, taps, *, shared_global_tiles=None):
    """Share the layer pass while reusing the existing row-exact attention and head."""
    width = inputs.shape[1]
    native_attention = kernels.banded_sink_attention

    def attend(q, k, v, rel, sink, **options):
        rows = q.shape[2]
        if not options.get("verify_row_attention"):
            return native_attention(q, k, v, rel, sink, **options)
        share_global = (
            shared_global_tiles is not None and rows in WIDE_REPLAY_WIDTHS
            and supports_shared_global_tile(q, k, v, rel, options)
        )
        if rows <= ROW_EXACT_WIDTH and not share_global:
            return native_attention(q, k, v, rel, sink, **options)
        prefix = k.shape[2] - rows
        output = []
        for start in range(0, rows, ROW_EXACT_WIDTH):
            stop = min(start + ROW_EXACT_WIDTH, rows)
            tile = (
                q[:, :, start:stop], k[:, :, :prefix + stop], v[:, :, :prefix + stop],
                rel[:, start:stop], sink[:, start:stop],
            )
            if share_global:
                shared_global_tiles.add((rows, tile[1].shape[2]))
                output.append(kernels.shared_global_attention(*tile, options["scale"]))
            else:
                output.append(native_attention(*tile, **options))
        return mx.concatenate(output, axis=2)

    capture = dict.fromkeys(taps)
    with (
        patch.object(inkling, "_COMPILED_MAX_TOKENS", max(width, inkling._COMPILED_MAX_TOKENS)),
        patch.object(kernels, "banded_sink_attention", attend),
    ):
        if width <= ROW_EXACT_WIDTH:
            return model.forward(inputs, cache, n_confirmed=1, return_hidden=True,
                                 capture_layer_ids=taps)
        hidden = model.model(inputs, cache, capture=capture, independent=True)
    logits = mx.concatenate([
        model.logits_from_hidden(hidden[:, start:start + ROW_EXACT_WIDTH], independent=True)
        for start in range(0, width, ROW_EXACT_WIDTH)
    ], axis=1)
    return SimpleNamespace(logits=logits, hidden_states=[*capture.values(), hidden])


def wide_ring_attention(ring, q, k, v, rel, sink, scale):
    """Append a verifier panel once and share local KV reads in eight-row tiles."""
    _, heads, rows, dim = q.shape
    indices = ((ring.past + mx.arange(rows)) % ring.keys.shape[2]).reshape(1, 1, rows, 1)
    ring.keys = mx.put_along_axis(ring.keys, indices, k, axis=2)
    ring.values = mx.put_along_axis(ring.values, indices, v, axis=2)
    rel, sink = rel.astype(q.dtype), sink.astype(q.dtype)
    scale = mx.array(scale, dtype=mx.float32)
    results = []
    for first in range(0, rows, ROW_EXACT_WIDTH):
        stop = min(first + ROW_EXACT_WIDTH, rows)
        query = q[:, :, first:stop]
        tile_rows = stop - first
        partial_shape = (heads, tile_rows, 64)
        partials = ring_verify._make_ring_kernel()(
            inputs=[query, ring.keys, ring.values, rel[:, first:stop], sink[:, first:stop],
                    scale, ring.past + first],
            template=[("ROWS", tile_rows), ("REL", rel.shape[-1])],
            grid=(32 * ring.keys.shape[1], 3 * 64, 1), threadgroup=(32, 3, 1),
            output_shapes=[(*partial_shape, dim), partial_shape, partial_shape],
            output_dtypes=[q.dtype, mx.float32, mx.float32],
        )
        results.append(ring_verify.merge_verify_partials(partials, query.shape, q.dtype))
    return mx.concatenate(results, axis=2)


def install_wide_local_ring(widths=(8, 24)):
    ring_widths = set()
    native_layer = inkling.Inkling2Layer.__call__

    class WideRing(ring_verify.VerifyRing):
        def attend(self, q, k, v, rel, sink, scale, *, keep_fourth=None):
            if q.shape[2] in widths and keep_fourth is None:
                ring_widths.add(q.shape[2])
                return wide_ring_attention(self, q, k, v, rel, sink, scale)
            return super().attend(q, k, v, rel, sink, scale, keep_fourth=keep_fourth)

    def wide_layer(layer, h, blocks, cache=None, bank=None, independent=False, keep_fourth=None):
        if (
            h.shape[0] == 1 and h.shape[1] in widths and h.dtype == mx.bfloat16
            and independent and layer._compile_ring_verify and keep_fourth is None
            and cache is not None and isinstance(cache[0], Inkling2LocalKVCache)
            and cache[0].offset >= cache[0].window
        ):
            return layer._run_compiled_ring_visit(h, blocks, *cache[:2], bank)
        return native_layer(layer, h, blocks, cache, bank, independent, keep_fourth)

    inkling.VerifyRing = WideRing
    inkling.Inkling2Layer.__call__ = wide_layer
    return ring_widths


def install_sparse_nax_verify(widths=(8, 24), *, mapped_shapes=None):
    from nax_nvfp4_prefill import sparse_verify_projection

    source_forward = inkling.ExpertProj.source_forward
    sparse_shapes = set()
    wide_routes = tuple(rows * 8 for rows in widths if rows > ROW_EXACT_WIDTH)

    def sparse_forward(bank, x, idx, sorted_indices, *, input_rows=None):
        projected = sparse_verify_projection(
            bank, x, idx, sorted_indices, input_rows=input_rows, wide_routes=wide_routes,
        )
        if projected is None:
            return source_forward(bank, x, idx, sorted_indices, input_rows=input_rows)
        sparse_shapes.add((idx.size, x.shape[-1]))
        if mapped_shapes is not None and input_rows is not None:
            mapped_shapes.add((x.shape[0], idx.size, x.shape[-1]))
        return projected

    inkling.ExpertProj.source_forward = sparse_forward
    return sparse_shapes
