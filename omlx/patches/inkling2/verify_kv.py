# SPDX-License-Identifier: Apache-2.0
"""Fused K/V depthwise convolutions for Inkling verification."""

from functools import lru_cache

import mlx.core as mx


CLIP_HEADER = r"""
#pragma clang fp contract(off)
inline float l2_multiplier(float square, float threshold) {
    const float clipped = threshold / (precise::sqrt(square) + 1e-6f);
    return isnan(clipped) ? clipped : min(clipped, 1.0f);
}
"""

_HEADER = CLIP_HEADER + r"""
template <uint Rows, bool Keys, bool Dynamic>
inline void convolve(
    uint head, uint lane, float scale, float threshold,
    const device bfloat* input, const device bfloat* taps, const device float* history,
    const constant int64_t* strides, const constant int64_t* tap_strides,
    const constant int64_t* history_strides, device bfloat* output, device float* window
) {
    constexpr uint width = 1024;
    constexpr uint head_width = 128;
    constexpr uint elements_per_lane = 4;
    float data[Rows][elements_per_lane];
    #pragma unroll
    for (uint element = 0; element < elements_per_lane; ++element) {
        const uint column = head * head_width + lane * elements_per_lane + element;
        float x[Rows + 3];
        #pragma unroll
        for (uint row = 0; row < 3; ++row) {
            x[row] = history[row * history_strides[1] + column * history_strides[2]];
            window[row * width + column] = x[row];
        }
        #pragma unroll
        for (uint row = 0; row < Rows; ++row) {
            x[row + 3] = float(input[row * strides[1] + column * strides[2]]);
            window[(row + 3) * width + column] = x[row + 3];
        }
        if constexpr (Dynamic) {
            #pragma unroll
            for (uint row = 0; row < Rows; ++row) {
                float sum = 0.0f;
                #pragma unroll
                for (uint lag = 0; lag < 4; ++lag) {
                    const auto tail = row * strides[1] + (width + head * 4 + lag) * strides[2];
                    const float tap = float(taps[lag * tap_strides[0] + column * tap_strides[1]])
                                      + float(input[tail]);
                    const float term = x[row + 3 - lag] * tap;
                    sum = lag == 0 ? term : sum + term;
                }
                data[row][element] = float(bfloat((sum + x[row + 3]) * scale));
            }
        } else {
            float w[4];
            #pragma unroll
            for (uint lag = 0; lag < 4; ++lag) {
                w[lag] = float(taps[column * tap_strides[0] + lag * tap_strides[1]]);
            }
            #pragma unroll
            for (uint row = 0; row < Rows; ++row) {
                const float sum = ((w[0] * x[row] + w[1] * x[row + 1])
                                   + w[2] * x[row + 2]) + w[3] * x[row + 3];
                data[row][element] = float(bfloat((float(bfloat(sum)) + x[row + 3]) * scale));
            }
        }
    }
    #pragma unroll
    for (uint row = 0; row < Rows; ++row) {
        // Four consecutive values per lane match MLX's singleton FP32 sums.
        float squared = 0.0f;
        #pragma unroll
        for (uint element = 0; element < elements_per_lane; ++element) {
            squared += data[row][element] * data[row][element];
        }
        squared = simd_sum(squared);
        float multiplier;
        if constexpr (Keys) {
            multiplier = l2_multiplier(squared, threshold);
        } else {
            multiplier = precise::rsqrt(squared * (1.0f / head_width) + 1e-6f);
        }
        #pragma unroll
        for (uint element = 0; element < elements_per_lane; ++element) {
            const uint column = head * head_width + lane * elements_per_lane + element;
            output[row * width + column] = bfloat(data[row][element] * multiplier);
        }
    }
}
"""

_SOURCE = r"""
    const uint head = threadgroup_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    if (threadgroup_position_in_grid.y == 0) {
        convolve<ROWS, true, DYNAMIC>(head, lane, scale, threshold, key, kw, ks,
                                      key_strides, kw_strides, ks_strides, ko, k_window);
    } else {
        convolve<ROWS, false, DYNAMIC>(head, lane, scale, threshold, value, vw, vs,
                                       value_strides, vw_strides, vs_strides, vo, v_window);
    }
"""


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="inkling_kv_verify", source=_SOURCE, header=_HEADER,
        input_names=["key", "value", "kw", "vw", "ks", "vs", "scale", "threshold"],
        output_names=["ko", "vo", "k_window", "v_window"], ensure_row_contiguous=False,
    )


def convolve(key, value, kw, vw, ks, vs, scale, threshold, *, dynamic=False):
    """Return clipped keys, normalized values and both raw rollback windows."""
    rows = key.shape[1]
    output_shape = (1, rows, 1024)
    window_shape = (1, rows + 3, 1024)
    return _kernel()(
        inputs=[key, value, kw, vw, ks, vs, mx.array(scale, dtype=mx.float32), threshold],
        template=[("ROWS", rows), ("DYNAMIC", dynamic)],
        grid=(8 * 32, 2, 1), threadgroup=(32, 1, 1),
        output_shapes=[output_shape, output_shape, window_shape, window_shape],
        output_dtypes=[mx.bfloat16, mx.bfloat16, mx.float32, mx.float32],
    )
