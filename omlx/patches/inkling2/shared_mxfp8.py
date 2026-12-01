# SPDX-License-Identifier: Apache-2.0
"""Share packed MXFP8 weight reads across Inkling verification rows."""

from functools import lru_cache

import mlx.core as mx

from . import kernels
from .shared_experts import _MATCH_ROUTES, _ROUTE_GROUPS, _ROUTE_LOCATION, _fp8_scale_bits, _metal_uint_table


_ENCODER = r"""
    const uint column = thread_position_in_grid.x;
    const float value = float(x[column]);
    if (simd_any(isnan(value))) {
        normal[column] = isfinite(value) ? NAN : INFINITY;
        return;
    }
    const float raw = simd_max(abs(value)) * (1.0f / 448.0f);
    if (isinf(value)) {
        normal[column] = INFINITY;
        return;
    }
    const uint rounded = ((as_type<uint>(raw) + 0x007fffffu) & 0x7f800000u) >> 23;
    const uint exponent = raw <= 0x1p-127f ? 0u : min(rounded, 254u);
    const float scale = as_type<float>(exponent ? exponent << 23 : 0x00400000u);
    const float inverse = exponent == 0 ? 0x1p127f : precise::divide(1.0f, scale);
    const float magnitude = min(abs(value * inverse), 448.0f);
    normal[column] = copysign(round_positive_e4m3(magnitude), value) * scale;
"""

_PROJECT = r"""
template <uint Count, uint K, uint N, bool Shared, bool Swiglu>
inline void project(
    uint4 routes, uint expert, uint channel, uint lane,
    const device float* normal, const device uint* weights, const device uchar* scales,
    const device float* gamma, float gcap, float ucap, device bfloat* out
) {
    constexpr uint words_per_lane = K % 256 == 0 ? 2 : 1;
    constexpr uint channels = 4;
    float result[Count][channels] = {};
    for (uint block = 0; block < K / 4; block += 32 * words_per_lane) {
        const uint word = block + lane * words_per_lane;
        float4 activations[Count][words_per_lane];
        #pragma unroll
        for (uint r = 0; r < Count; ++r) {
            const uint input = Shared ? routes[r] / 8 : routes[r];
            const auto data = reinterpret_cast<const device float4*>(normal + input * K);
            #pragma unroll
            for (uint i = 0; i < words_per_lane; ++i) activations[r][i] = data[word + i];
        }
        #pragma unroll
        for (uint c = 0; c < channels; ++c) {
            const uint row = expert * N + channel + c;
            const uint exponent = scales[row * (K / 32) + word / 8];
            const float scale = as_type<float>(exponent ? exponent << 23 : 0x00400000u);
            float dot[Count] = {};
            #pragma unroll
            for (uint i = 0; i < words_per_lane; ++i) {
                const uint codes = weights[row * (K / 4) + word + i];
                #pragma unroll
                for (uint n = 0; n < 4; ++n) {
                    const float w = as_type<float>(e4m3_values[(codes >> (n * 8)) & 255]);
                    #pragma unroll
                    for (uint r = 0; r < Count; ++r) dot[r] += activations[r][i][n] * w;
                }
            }
            #pragma unroll
            for (uint r = 0; r < Count; ++r) result[r][c] += dot[r] * scale;
        }
    }
    #pragma unroll
    for (uint r = 0; r < Count; ++r) {
        #pragma unroll
        for (uint c = 0; c < channels; ++c) result[r][c] = simd_sum(result[r][c]);
        if (lane != 0) continue;
        const uint output = routes[r] * N + channel;
        if constexpr (Swiglu) {
            #pragma unroll
            for (uint c = 0; c < channels; c += 2) {
                const float gate = float(bfloat(result[r][c]));
                const float up = float(bfloat(result[r][c + 1]));
                const float opposite = 1.0f / (1.0f + precise::exp(abs(gate)));
                const float sigmoid = gate < 0.0f ? opposite : 1.0f - opposite;
                const float a = precise::tanh(gate / gcap) * gcap * sigmoid;
                const float b = precise::tanh(up / ucap) * ucap;
                out[(output + c) / 2] = bfloat(a * b * gamma[routes[r]]);
            }
        } else {
            #pragma unroll
            for (uint c = 0; c < channels; ++c) out[output + c] = bfloat(result[r][c]);
        }
    }
}
"""

_CHANNEL = r"""
    const uint channel = threadgroup_position_in_grid.x * 8 + simdgroup_index_in_threadgroup * 4;
"""

_GROUP_PROJECTION = r"""
    if constexpr (ROWS == 4) {
        if (count == 4) {
            project<4, K, N, SHARED, SWIGLU>(
                routes, expert, channel, lane, normal, weights, scales, gamma, gcap, ucap, out
            );
            return;
        }
    }
    if (count == 3) {
        project<3, K, N, SHARED, SWIGLU>(
            routes, expert, channel, lane, normal, weights, scales, gamma, gcap, ucap, out
        );
    } else if (count == 2) {
        project<2, K, N, SHARED, SWIGLU>(
            routes, expert, channel, lane, normal, weights, scales, gamma, gcap, ucap, out
        );
    } else {
        project<1, K, N, SHARED, SWIGLU>(
            routes, expert, channel, lane, normal, weights, scales, gamma, gcap, ucap, out
        );
    }
"""

_SOURCE = _ROUTE_GROUPS + _CHANNEL + _GROUP_PROJECTION
_MASKED_SOURCE = _ROUTE_LOCATION + _CHANNEL + r"""
    const uint active = keep_fourth[0] ? 32u : 24u;
    if (route >= active) {
        if (lane == 0) {
            constexpr uint channels = SWIGLU ? 2 : 4;
            const uint start = SWIGLU ? (route * N + channel) / 2 : (route * N + channel);
            #pragma unroll
            for (uint i = 0; i < channels; ++i) out[start + i] = bfloat(0.0f);
        }
        return;
    }
""" + _MATCH_ROUTES.replace("ROUTE_LIMIT", "active") + _GROUP_PROJECTION


@lru_cache(maxsize=1)
def _encode_kernel():
    return mx.fast.metal_kernel(
        name="inkling_mxfp8_encode_fused", input_names=["x"], output_names=["normal"],
        source=_ENCODER, header=kernels._NVFP4_INPUT_HEADER,
    )


def encode(x):
    """Round each 32-value BF16 block to the checkpoint's MXFP8 grid."""
    return _encode_kernel()(
        inputs=[x], grid=(x.size, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[x.shape], output_dtypes=[mx.float32],
    )[0]


@lru_cache(maxsize=2)
def _project_kernel(masked=False):
    table = _metal_uint_table("e4m3_values", map(_fp8_scale_bits, range(256)))
    inputs = ["normal", "weights", "scales", "indices", "gamma", "gcap", "ucap"]
    if masked:
        inputs.append("keep_fourth")
    return mx.fast.metal_kernel(
        name="inkling_mxfp8_mask_fourth_row" if masked else "inkling_mxfp8_shared_rows",
        source=_MASKED_SOURCE if masked else _SOURCE,
        header="#pragma clang fp contract(off)\n" + table + _PROJECT,
        input_names=inputs,
        output_names=["out"],
    )


def _project(projection, x, indices, gamma, gcap, ucap, swiglu, *, keep_fourth=None):
    outputs, width = projection.weight.shape[1], x.shape[-1]
    inputs = [encode(x), projection.weight, projection.scales, indices, gamma, gcap, ucap]
    if keep_fourth is not None:
        inputs.append(keep_fourth)
    return _project_kernel(keep_fourth is not None)(
        inputs=inputs,
        template=[("K", width), ("N", outputs), ("ROWS", indices.shape[0]),
                  ("SHARED", x.shape[1] == 1), ("SWIGLU", swiglu)],
        grid=(outputs // 8 * 64, indices.size, 1), threadgroup=(64, 1, 1),
        output_shapes=[(*indices.shape, 1, outputs // 2 if swiglu else outputs)],
        output_dtypes=[mx.bfloat16],
    )[0]


def shared_down(bank, x, indices, gamma, *, keep_fourth=None):
    """Return BF16 down-projections in the original top-8 route order."""
    inputs = mx.expand_dims(x, (-2, -3))
    caps = bank._gcap, bank._ucap
    activated = _project(bank.w13, inputs, indices, gamma, *caps, True, keep_fourth=keep_fourth)
    return _project(bank.w2, activated, indices, gamma, *caps, False, keep_fourth=keep_fourth)
