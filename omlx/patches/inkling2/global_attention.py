# SPDX-License-Identifier: MIT
# The merge reduction follows MLX's Metal SDPA implementation.
# Copyright © 2024 Apple Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
"""Global verification attention for short Inkling blocks on M5 Max."""

from functools import lru_cache

import mlx.core as mx


_PARTIAL_HEADER = r"""
inline float attention_score(float4 q, float4 k, float bias) {
    float score = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 4; ++j) score += q[j] * k[j];
    score = simd_sum(score);
    score += bias;
    return score;
}

inline void reduce_attention(float score, float4 v, thread float& maximum,
                             thread float& normalizer, thread float4& output) {
    const float next_max = max(maximum, score);
    const float keep = fast::exp(maximum - next_max);
    const float weight = fast::exp(score - next_max);
    maximum = next_max;
    normalizer = normalizer * keep + weight;
    output = output * keep + v * weight;
}

inline void update_attention(float4 q, float4 k, float4 v, float bias,
                             thread float& maximum, thread float& normalizer,
                             thread float4& output) {
    reduce_attention(attention_score(q, k, bias), v, maximum, normalizer, output);
}
"""

_PARTIAL_SOURCE = r"""
    const uint head = threadgroup_position_in_grid.x * 3 + simdgroup_index_in_threadgroup;
    const uint part = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const uint last = k_shape[2];
    const uint first_end = last - ROWS + 1;
    const uint kh = head / 3;
    const device bfloat* keys = k + kh * k_strides[1] + 4 * lane * k_strides[3];
    const device bfloat* values = v + kh * v_strides[1] + 4 * lane * v_strides[3];

    float4 query[ROWS];
    float4 output[ROWS] = {};
    float maximum[ROWS];
    float sum_exp[ROWS];
    #pragma unroll
    for (uint row = 0; row < ROWS; ++row) {
        const device bfloat* qp = q + head * q_strides[1] + row * q_strides[2] + 4 * lane * q_strides[3];
        #pragma unroll
        for (uint j = 0; j < 4; ++j) query[row][j] = scale * float(qp[j * q_strides[3]]);
        maximum[row] = part == 0 ? float(sink[row * sink_strides[1] + head * sink_strides[2]])
                                 : Limits<float>::finite_min;
        sum_exp[row] = part == 0 ? 1.0f : 0.0f;
    }

    const device bfloat4* packed_k = reinterpret_cast<const device bfloat4*>(keys);
    const device bfloat4* packed_v = reinterpret_cast<const device bfloat4*>(values);
    const uint stride_k = k_strides[2] / 4;
    const uint stride_v = v_strides[2] / 4;
    // Every query sees this prefix with zero relative bias. Preserve the
    // position order inside each partial while using one K/V read for all rows.
    const uint unbiased_end = first_end - REL;
    uint pos = part;
    for (; pos < unbiased_end; pos += 64) {
        const auto key = float4(packed_k[pos * stride_k]);
        const auto value = float4(packed_v[pos * stride_v]);
        #pragma unroll
        for (uint row = 0; row < ROWS; ++row) {
            update_attention(query[row], key, value, 0.0f, maximum[row], sum_exp[row], output[row]);
        }
    }
    for (; pos < last; pos += 64) {
        const auto key = float4(packed_k[pos * stride_k]);
        const auto value = float4(packed_v[pos * stride_v]);
        #pragma unroll
        for (uint row = 0; row < ROWS; ++row) {
            const uint end = first_end + row;
            if (pos >= end) continue;
            const uint distance = end - 1 - pos;
            const auto bias = distance < REL
                ? rel[row * rel_strides[1] + head * rel_strides[2] + distance * rel_strides[3]]
                : bfloat(0.0f);
            if (!(bias >= Limits<bfloat>::finite_min)) continue;
            update_attention(query[row], key, value, float(bias), maximum[row], sum_exp[row], output[row]);
        }
    }

    #pragma unroll
    for (uint row = 0; row < ROWS; ++row) {
        const uint partial = (head * ROWS + row) * 64 + part;
        if (lane == 0) {
            sums[partial] = sum_exp[row];
            maxes[partial] = maximum[row];
        }
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            partials[partial * 128 + lane * 4 + j] = bfloat(output[row][j]);
        }
    }
"""


_SCORE_PIPELINE = r"""
    // Compute two independent score steps ahead. Apply the online
    // softmax and values in their original position order.
    for (; pos + 64 < unbiased_end; pos += 128) {
        float scores[2][ROWS];
        #pragma unroll
        for (uint step = 0; step < 2; ++step) {
            const auto key = float4(packed_k[(pos + 64 * step) * stride_k]);
            #pragma unroll
            for (uint row = 0; row < ROWS; ++row) {
                scores[step][row] = attention_score(query[row], key, 0.0f);
            }
        }
        #pragma unroll
        for (uint step = 0; step < 2; ++step) {
            const auto value = float4(packed_v[(pos + 64 * step) * stride_v]);
            #pragma unroll
            for (uint row = 0; row < ROWS; ++row) {
                reduce_attention(scores[step][row], value, maximum[row], sum_exp[row], output[row]);
            }
        }
    }
"""


_MERGE_SOURCE = r"""
    constexpr uint elements = DIM / 32;
    const uint head = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const uint group = simdgroup_index_in_threadgroup;
    const uint base = (head * ROWS + row) * 64;
    threadgroup float tile[32 * 32];
    const float maximum = simd_max(max(maxes[base + lane], maxes[base + lane + 32]));
    float sum_exp = 0.0f;
    float output[elements] = {};
    for (uint pass = 0; pass < 2; ++pass) {
        const uint start = base + pass * 32;
        sum_exp += fast::exp(maxes[start + lane] - maximum) * sums[start + lane];
        const float factor = fast::exp(maxes[start + group] - maximum);
        const device T* subtotal = partials + (start + group) * DIM + lane * elements;
        for (uint j = 0; j < elements; ++j) {
            output[j] += factor * static_cast<float>(subtotal[j]);
        }
    }
    sum_exp = simd_sum(sum_exp);
    for (uint j = 0; j < elements; ++j) {
        tile[lane * 32 + group] = output[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        output[j] = simd_sum(tile[group * 32 + lane]);
        output[j] = sum_exp == 0 ? output[j] : output[j] / sum_exp;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) {
        device T* dst = y + (head * ROWS + row) * DIM + group * elements;
        for (uint j = 0; j < elements; ++j) dst[j] = static_cast<T>(output[j]);
    }
"""

_ZERO_INACTIVE_ROW = r"""
    if (row == 3 && !keep_fourth[0]) {
        if (lane == 0) {
            device T* dst = y + (head * ROWS + row) * DIM + group * elements;
            for (uint j = 0; j < elements; ++j) dst[j] = static_cast<T>(0);
        }
        return;
    }
"""


def mask_fourth_partial(source):
    """Keep the four-row storage strides and specialize the compute loops."""
    clipped = source.replace(
        "for (uint row = 0; row < ROWS; ++row) {",
        "for (uint row = 0; row < 3; ++row) {",
    )
    return "if (keep_fourth[0]) {\n" + source + "\n} else {\n" + clipped + "\n}\n"



@lru_cache(maxsize=1)
def _metal_kernels():
    partial = _partial_kernel(False)
    merge = mx.fast.metal_kernel(
        name="inkling_global_shared_verify_merge",
        input_names=["partials", "sums", "maxes"],
        output_names=["y"],
        source=_MERGE_SOURCE,
    )
    return partial, merge


@lru_cache(maxsize=1)
def _masked_merge_kernel():
    marker = "    const uint base = (head * ROWS + row) * 64;"
    return mx.fast.metal_kernel(
        name="inkling_masked_attention_merge",
        input_names=["partials", "sums", "maxes", "keep_fourth"],
        output_names=["y"],
        source=_MERGE_SOURCE.replace(marker, _ZERO_INACTIVE_ROW + marker),
    )


@lru_cache(maxsize=3)
def _partial_kernel(pipelined, masked=False):
    source = _PARTIAL_SOURCE
    name = "inkling_global_shared_prefix_verify"
    inputs = ["q", "k", "v", "rel", "sink", "scale"]
    if pipelined:
        remaining = "    for (; pos < unbiased_end; pos += 64) {"
        source = source.replace(remaining, _SCORE_PIPELINE + remaining)
        name = "inkling_global_pipelined_verify"
    if masked:
        source = mask_fourth_partial(source)
        name += "_masked"
        inputs.append("keep_fourth")
    return mx.fast.metal_kernel(
        name=name, input_names=inputs,
        output_names=["partials", "sums", "maxes"], header=_PARTIAL_HEADER,
        source=source, ensure_row_contiguous=False,
    )


def shared_global_attention(q, k, v, rel, sink, scale, *, pipeline_scores=False, keep_fourth=None):
    """Apply the original 64-part singleton reduction to each causal row."""
    _, heads, rows, dim = q.shape
    partial_shape = (heads, rows, 64)
    inputs = [q, k, v, rel.astype(q.dtype), sink.astype(q.dtype), mx.array(scale, dtype=mx.float32)]
    if keep_fourth is not None:
        inputs.append(keep_fourth)
        partial = _partial_kernel(pipeline_scores, True)
    else:
        partial = _partial_kernel(pipeline_scores)
    parts = partial(
        inputs=inputs,
        template=[("ROWS", rows), ("REL", rel.shape[-1])],
        grid=(32 * k.shape[1], 3 * 64, 1), threadgroup=(32, 3, 1),
        output_shapes=[(*partial_shape, dim), partial_shape, partial_shape],
        output_dtypes=[q.dtype, mx.float32, mx.float32],
    )
    if keep_fourth is None:
        return merge_verify_partials(parts, q.shape, q.dtype)
    return merge_verify_partials(parts, q.shape, q.dtype, keep_fourth=keep_fourth)


def merge_verify_partials(parts, shape, dtype, *, keep_fourth=None):
    """Merge the 64 native singleton partitions for every query."""
    _, heads, rows, dim = shape
    if keep_fourth is None:
        _, merge = _metal_kernels()
    else:
        merge = _masked_merge_kernel()
        parts = [*parts, keep_fourth]
    return merge(
        inputs=parts, template=[("T", dtype), ("ROWS", rows), ("DIM", dim)],
        grid=(heads * 1024, rows, 1), threadgroup=(1024, 1, 1),
        output_shapes=[shape], output_dtypes=[dtype],
    )[0]
