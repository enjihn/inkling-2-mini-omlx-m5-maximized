# SPDX-License-Identifier: Apache-2.0
"""Fuse verification output stages with their causal history."""

from functools import lru_cache

import mlx.core as mx


_DEPTHWISE_CONV = r"""
inline bfloat depthwise_conv(const thread float* x, float4 w, float scale) {
    #pragma clang fp contract(off)
    const float sum = ((x[0] * w.x + x[1] * w.y) + x[2] * w.z) + x[3] * w.w;
    return bfloat((float(bfloat(sum)) + x[3]) * scale);
}
"""


# Preserve the BF16 singleton projection's FP32 reduction order, matching
# MLX 0.32.4's MIT-licensed Gemv kernel (Copyright Apple).
_ATTENTION_OUTPUT = r"""
    const uint channel = thread_position_in_grid.x / 32;
    const uint lane = thread_index_in_simdgroup;
    if (channel >= N) return;
    const device bfloat4* w = reinterpret_cast<const device bfloat4*>(weight)
        + ulong(channel) * (K / 4);
    const device bfloat4* a = reinterpret_cast<const device bfloat4*>(x);
    float sums[ROWS] = {};

    for (uint position = lane; position < K / 4; position += 32) {
        const auto packed_w = float4(w[position]);
        #pragma unroll
        for (uint row = 0; row < ROWS; ++row) {
            const auto packed_a = float4(a[ulong(row) * (K / 4) + position]);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) sums[row] += packed_w[j] * packed_a[j];
        }
    }

    #pragma unroll
    for (uint row = 0; row < ROWS; ++row) {
        #pragma unroll
        for (ushort offset = 16; offset > 0; offset >>= 1) {
            sums[row] += simd_shuffle_down(sums[row], offset);
        }
    }

    if (lane == 0) {
        float raw[ROWS + 3];
        #pragma unroll
        for (uint t = 0; t < 3; ++t) {
            raw[t] = history[t * N + channel];
        }
        #pragma unroll
        for (uint t = 0; t < ROWS; ++t) raw[3 + t] = float(bfloat(sums[t]));
        #pragma unroll
        for (uint t = 0; t < ROWS + 3; ++t) window[t * N + channel] = raw[t];

        const auto taps = float4(reinterpret_cast<const device bfloat4*>(conv)[channel]);
        #pragma unroll
        for (uint t = 0; t < ROWS; ++t) {
            const float filtered = float(depthwise_conv(raw + t, taps, scale));
            const uint i = t * N + channel;
            residual[i] = BOUNDARY ? filtered : float(hidden[i]) + filtered;
        }
    }
"""


_EXPERT_OUTPUT = r"""
    const uint column = thread_position_in_grid.x;
    if (column >= WIDTH) return;
    float raw[ROWS + 3];
    #pragma unroll
    for (uint row = 0; row < 3; ++row) raw[row] = previous[row * WIDTH + column];
    #pragma unroll
    for (uint row = 0; row < ROWS; ++row) {
        float dot = 0.0f;
        #pragma unroll
        for (uint route = 0; route < 8; ++route) {
            dot += float(down[(row * 8 + route) * WIDTH + column]);
        }
        raw[3 + row] = float(bfloat(dot));
    }
    #pragma unroll
    for (uint pos = 0; pos < ROWS + 3; ++pos) window[pos * WIDTH + column] = raw[pos];

    const auto w = float4(reinterpret_cast<const device bfloat4*>(taps)[column]);
    #pragma unroll
    for (uint row = 0; row < ROWS; ++row) {
        const uint at = row * WIDTH + column;
        output[at] = bfloat(residual[at] + float(depthwise_conv(raw + row, w, scale)));
    }
"""

_SORTED_EXPERT_OUTPUT = r"""
    const uint column = thread_position_in_grid.x;
    if (column >= WIDTH) return;
    constexpr uint TILE = 8;
    const uint first = threadgroup_position_in_grid.y * TILE;
    float raw[TILE + 3];
    #pragma unroll
    for (uint pos = 0; pos < TILE + 3; ++pos) {
        const uint history_row = first + pos;
        if (history_row < 3) {
            raw[pos] = previous[history_row * WIDTH + column];
            window[history_row * WIDTH + column] = raw[pos];
        } else if (history_row < ROWS + 3) {
            const uint row = history_row - 3;
            float dot = 0.0f;
            #pragma unroll
            for (uint route = 0; route < 8; ++route) {
                const uint sorted_route = inverse[row * 8 + route];
                dot += float(down[sorted_route * WIDTH + column]);
            }
            raw[pos] = float(bfloat(dot));
        }
    }
    const auto w = float4(reinterpret_cast<const device bfloat4*>(taps)[column]);
    #pragma unroll
    for (uint row = 0; row < TILE; ++row) {
        if (first + row < ROWS) {
            const uint at = (first + row) * WIDTH + column;
            window[at + 3 * WIDTH] = raw[row + 3];
            output[at] = bfloat(residual[at] + float(depthwise_conv(raw + row, w, scale)));
        }
    }
"""


@lru_cache(maxsize=1)
def _sorted_expert_kernel():
    return mx.fast.metal_kernel(
        name="inkling_sorted_expert_reduce_conv",
        input_names=["down", "inverse", "previous", "taps", "residual", "scale"],
        output_names=["output", "window"],
        source=_SORTED_EXPERT_OUTPUT,
        header=_DEPTHWISE_CONV,
    )


@lru_cache(maxsize=1)
def _attention_kernel():
    return mx.fast.metal_kernel(
        name="inkling_attention_output_conv_residual",
        input_names=["x", "weight", "history", "conv", "hidden", "scale"],
        output_names=["residual", "window"],
        source=_ATTENTION_OUTPUT,
        header=_DEPTHWISE_CONV,
    )


@lru_cache(maxsize=1)
def _expert_kernel():
    return mx.fast.metal_kernel(
        name="inkling_expert_down_reduce_conv",
        input_names=["down", "previous", "taps", "residual", "scale"],
        output_names=["output", "window"],
        source=_EXPERT_OUTPUT,
        header=_DEPTHWISE_CONV,
    )


def project_residual(x, weight, history, conv, h, scale, boundary):
    """Project and filter the rows, retaining the pre-conv history."""
    n, k = weight.shape
    rows = h.shape[1]
    return _attention_kernel()(
        inputs=[x, weight, history, conv, h, mx.array(scale, dtype=mx.float32)],
        template=[("ROWS", rows), ("K", k), ("N", n), ("BOUNDARY", boundary)],
        grid=(((n + 3) // 4) * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[h.shape, (1, rows + 3, n)],
        output_dtypes=[mx.float32, mx.float32],
    )


def reduce_expert_output(down, history, taps, residual, scale):
    """Sum routed BF16 projections in order, filter and add the residual."""
    _, rows, width = residual.shape
    return _expert_kernel()(
        inputs=[down, history, taps, residual, mx.array(scale, dtype=mx.float32)],
        template=[("ROWS", rows), ("WIDTH", width)],
        grid=(((width + 127) // 128) * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[residual.shape, (1, rows + 3, width)],
        output_dtypes=[mx.bfloat16, mx.float32],
    )


def reduce_sorted_expert_output(down, inverse, history, taps, residual, scale):
    """Reduce sorted routes in token order and keep their causal conv history."""
    _, rows, width = residual.shape
    return _sorted_expert_kernel()(
        inputs=[down, inverse, history, taps, residual, mx.array(scale, dtype=mx.float32)],
        template=[("ROWS", rows), ("WIDTH", width)],
        grid=(((width + 127) // 128) * 128, (rows + 7) // 8, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[residual.shape, (1, rows + 3, width)],
        output_dtypes=[mx.bfloat16, mx.float32],
    )
