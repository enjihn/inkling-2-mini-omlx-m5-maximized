# SPDX-License-Identifier: Apache-2.0
"""Fixed-shape local KV used inside Inkling's compiled verification visit."""

from functools import lru_cache

import mlx.core as mx

from .global_attention import _PARTIAL_HEADER, mask_fourth_partial, merge_verify_partials


_RING_SOURCE = r"""
    const uint head = threadgroup_position_in_grid.x * 3 + simdgroup_index_in_threadgroup;
    const uint part = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const uint first_key = uint(past[0]) + 1 - REL;
    const uint kh = head / 3;
    const long key_base = kh * k_strides[1] + 4 * lane;
    const long val_base = kh * v_strides[1] + 4 * lane;
    const device bfloat4* keys = reinterpret_cast<const device bfloat4*>(k + key_base);
    const device bfloat4* vals = reinterpret_cast<const device bfloat4*>(v + val_base);
    const uint kstep = k_strides[2] / 4;
    const uint vstep = v_strides[2] / 4;

    float4 query[ROWS];
    float4 output[ROWS] = {};
    float maximum[ROWS];
    float sum_exp[ROWS];
    #pragma unroll
    for (uint row = 0; row < ROWS; ++row) {
        const device bfloat* qp = q + head * q_strides[1] + row * q_strides[2] + 4 * lane * q_strides[3];
        #pragma unroll
        for (uint j = 0; j < 4; ++j) query[row][j] = scale * float(qp[j * q_strides[3]]);
        const bool has_sink = part == row;
        maximum[row] = has_sink ? float(sink[row * sink_strides[1] + head * sink_strides[2]])
                               : Limits<float>::finite_min;
        sum_exp[row] = has_sink ? 1.0f : 0.0f;
    }

    // Each row's parts rotate with that row's causal window, so every
    // singleton partial receives exactly the same keys in the same order.
    for (uint pos = part; pos < REL + ROWS - 1; pos += 64) {
        const uint slot = (first_key + pos) % k_shape[2];
        const auto key = float4(keys[slot * kstep]);
        const auto value = float4(vals[slot * vstep]);
        #pragma unroll
        for (uint row = 0; row < ROWS; ++row) {
            if (pos < row || pos >= row + REL) continue;
            const uint distance = row + REL - 1 - pos;
            const bfloat bias = rel[row * rel_strides[1] + head * rel_strides[2] + distance * rel_strides[3]];
            if (!(bias >= Limits<bfloat>::finite_min)) continue;
            update_attention(query[row], key, value, float(bias), maximum[row], sum_exp[row], output[row]);
        }
    }

    #pragma unroll
    for (uint row = 0; row < ROWS; ++row) {
        const uint relative_part = (part + 64 - row) & 63;
        const uint partial = (head * ROWS + row) * 64 + relative_part;
        if (lane == 0) {
            sums[partial] = sum_exp[row];
            maxes[partial] = maximum[row];
        }
        #pragma unroll
        for (uint j = 0; j < 4; ++j) partials[partial * 128 + lane * 4 + j] = bfloat(output[row][j]);
    }
"""

@lru_cache(maxsize=2)
def _make_ring_kernel(masked=False):
    inputs = ["q", "k", "v", "rel", "sink", "scale", "past"]
    if masked:
        inputs.append("keep_fourth")
    return mx.fast.metal_kernel(
        name="inkling_compiled_physical_ring_masked" if masked else "inkling_compiled_physical_ring",
        input_names=inputs,
        output_names=["partials", "sums", "maxes"],
        header=_PARTIAL_HEADER,
        source=mask_fourth_partial(_RING_SOURCE) if masked else _RING_SOURCE,
        ensure_row_contiguous=False,
    )


class VerifyRing:
    """Temporary ring state inside a compiled visit with a dynamic frontier."""

    def __init__(self, keys, values, past):
        self.keys = keys
        self.values = values
        self.past = past

    def attend(self, q, k, v, rel, sink, scale, *, keep_fourth=None):
        _, heads, rows, dim = q.shape
        indices = ((self.past + mx.arange(rows)) % self.keys.shape[2]).reshape(1, 1, rows, 1)
        self.keys = mx.put_along_axis(self.keys, indices, k, axis=2)
        self.values = mx.put_along_axis(self.values, indices, v, axis=2)
        partial_shape = (heads, rows, 64)
        inputs = [q, self.keys, self.values, rel.astype(q.dtype), sink.astype(q.dtype),
                  mx.array(scale, dtype=mx.float32), self.past]
        if keep_fourth is None:
            partial = _make_ring_kernel()
        else:
            partial = _make_ring_kernel(True)
            inputs.append(keep_fourth)
        parts = partial(
            inputs=inputs,
            template=[("ROWS", rows), ("REL", rel.shape[-1])],
            grid=(32 * self.keys.shape[1], 3 * 64, 1),
            threadgroup=(32, 3, 1),
            output_shapes=[(*partial_shape, dim), partial_shape, partial_shape],
            output_dtypes=[q.dtype, mx.float32, mx.float32],
        )
        if keep_fourth is None:
            return merge_verify_partials(parts, q.shape, q.dtype)
        return merge_verify_partials(parts, q.shape, q.dtype, keep_fourth=keep_fourth)
