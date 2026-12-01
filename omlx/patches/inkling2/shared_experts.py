# SPDX-License-Identifier: Apache-2.0
"""Share NVFP4 expert weight reads across Inkling verification rows."""

from functools import lru_cache
import struct

import mlx.core as mx

from . import kernels


def _fp4_value(code):
    magnitude = (0, 1, 2, 3, 4, 6, 8, 12)[code & 7]
    return -magnitude if code & 8 else magnitude


def _fp8_scale_bits(code):
    exponent, mantissa = (code >> 3) & 15, code & 7
    if exponent == 15 and mantissa == 7:
        return 0x7FC00000
    if exponent:
        magnitude = ((exponent + 120) << 23) | (mantissa << 20)
    else:
        magnitude = struct.unpack("<I", struct.pack("<f", mantissa / 512.0))[0]
    return magnitude | ((code & 128) << 24)


def _metal_uint_table(name, values):
    entries = [f"0x{value:08x}u" for value in values]
    rows = [", ".join(entries[i:i + 8]) for i in range(0, len(entries), 8)]
    return f"constant uint {name}[256] = {{\n    " + ",\n    ".join(rows) + "\n};\n"


# Each byte expands into two FP4 values using the existing doubled E2M1
# representation. Both values widen to FP32 before arithmetic.
_FP4_PAIRS = _metal_uint_table("fp4_pairs", (
    struct.unpack("<I", struct.pack("<ee", _fp4_value(code), _fp4_value(code >> 4)))[0]
    for code in range(256)
))
_FP8_SCALES = _metal_uint_table("fp8_values", map(_fp8_scale_bits, range(256)))

# Keep the packed weights, group scaling and per-route accumulation order.
_HEADER = _FP4_PAIRS + _FP8_SCALES + r"""
inline float4 decode_four(uint packed) {
    const auto first = as_type<half2>(fp4_pairs[packed & 255]);
    const auto second = as_type<half2>(fp4_pairs[(packed >> 8) & 255]);
    return float4(float2(first), float2(second));
}

inline float dot_four(float4 a, float4 b) {
    const float4 products = a * b;
    return ((products.x + products.y) + products.z) + products.w;
}

template <uint Count, uint K, uint N, bool Shared, bool Swiglu>
inline void project(
    uint4 routes, uint expert, uint channel, uint lane,
    const device float* normal, float4 maxima,
    const device uint* weights, const device uchar* scales,
    const device float* global_scale, const device float* gamma,
    float gcap, float ucap, device bfloat* out
) {
    constexpr uint channels = 2;
    uint inputs[Count];
    float result[Count][channels] = {};
    #pragma unroll
    for (uint r = 0; r < Count; ++r) inputs[r] = Shared ? routes[r] / 8 : routes[r];

    const uint bank = expert * N + channel;
    for (uint block = 0; block < K / 8; block += 32) {
        const uint word = block + lane;
        if (word >= K / 8) break;
        float4 first[Count], second[Count];
        #pragma unroll
        for (uint r = 0; r < Count; ++r) {
            const auto v = reinterpret_cast<const device float4*>(normal + inputs[r] * K);
            first[r] = v[word * 2];
            second[r] = v[word * 2 + 1];
        }
        #pragma unroll
        for (uint j = 0; j < channels; ++j) {
            const uint packed = weights[(bank + j) * (K / 8) + word];
            const uchar scale_code = scales[(bank + j) * (K / 16) + word / 2];
            const float scale = as_type<float>(fp8_values[scale_code]) * 0.5f;
            const float4 a = decode_four(packed);
            const float4 b = decode_four(packed >> 16);
            #pragma unroll
            for (uint r = 0; r < Count; ++r) {
                result[r][j] += (dot_four(first[r], a) + dot_four(second[r], b)) * scale;
            }
        }
    }
    #pragma unroll
    for (uint r = 0; r < Count; ++r) {
        #pragma unroll
        for (uint j = 0; j < channels; ++j) {
            result[r][j] = simd_sum(result[r][j]);
        }
    }
    if (lane != 0) return;
    const float scale = global_scale[expert] * (1.0f / 2688.0f);
    #pragma unroll
    for (uint r = 0; r < Count; ++r) {
        const uint route = routes[r];
        const float outer = (maxima[r] * scale) * (1.0f / 1536.0f);
        if constexpr (Swiglu) {
            #pragma unroll
            for (uint j = 0; j < channels; j += 2) {
                const float gate = float(bfloat(result[r][j] * outer));
                const float up = float(bfloat(result[r][j + 1] * outer));
                const float opposite = 1.0f / (1.0f + precise::exp(abs(gate)));
                const float sigmoid = gate < 0.0f ? opposite : 1.0f - opposite;
                const float a = precise::tanh(gate / gcap) * gcap * sigmoid;
                const float b = precise::tanh(up / ucap) * ucap;
                out[(route * N + channel + j) / 2] = bfloat(a * b * gamma[route]);
            }
        } else {
            #pragma unroll
            for (uint j = 0; j < channels; ++j) {
                out[route * N + channel + j] = bfloat(result[r][j] * outer);
            }
        }
    }
}
"""

_ROUTE_LOCATION = r"""
    const uint route = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
"""

_MATCH_ROUTES = r"""
    const uint expert = indices[route];
    // Each top-8 row selects distinct experts. The first route for an
    // expert owns its weights and writes all matching routes.
    const bool matches = lane < ROUTE_LIMIT && indices[lane] == expert;
    uint members = simd_sum(matches ? 1u << lane : 0u);
    if (ctz(members) != route) return;

    const uint count = popcount(members);
    uint4 routes;
    #pragma unroll
    for (uint member = 0; member < ROWS; ++member) {
        routes[member] = members ? ctz(members) : route;
        members &= members - 1;
    }
    if constexpr (ROWS == 3) routes.w = route;
"""

_ROUTE_GROUPS = _ROUTE_LOCATION + _MATCH_ROUTES.replace("ROUTE_LIMIT", "ROWS * 8")
_CHANNEL = r"""
    const uint channel = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup * 2;
    if (channel >= N) return;
"""
_PROJECT = r"""
    const uint4 rows = SHARED ? routes / 8 : routes;
    const float4 maxima(amax[rows.x], count > 1 ? amax[rows.y] : 0.0f,
                        count > 2 ? amax[rows.z] : 0.0f,
                        ROWS == 4 && count > 3 ? amax[rows.w] : 0.0f);
    if constexpr (ROWS == 4) {
        if (count == 4) {
            project<4, K, N, SHARED, SWIGLU>(
                routes, expert, channel, lane, normal, maxima, weights, scales,
                global_scale, gamma, gcap, ucap, out
            );
            return;
        }
    }
    if (count == 3) {
        project<3, K, N, SHARED, SWIGLU>(
            routes, expert, channel, lane, normal, maxima, weights, scales,
            global_scale, gamma, gcap, ucap, out
        );
    } else if (count == 2) {
        project<2, K, N, SHARED, SWIGLU>(
            routes, expert, channel, lane, normal, maxima, weights, scales,
            global_scale, gamma, gcap, ucap, out
        );
    } else {
        project<1, K, N, SHARED, SWIGLU>(
            routes, expert, channel, lane, normal, maxima, weights, scales,
            global_scale, gamma, gcap, ucap, out
        );
    }
"""

_SOURCE = _ROUTE_GROUPS + _CHANNEL + _PROJECT
_MASKED_SOURCE = _ROUTE_LOCATION + _CHANNEL + r"""
    const uint active = keep_fourth[0] ? 32u : 24u;
    if (route >= active) {
        if (lane == 0) {
            if constexpr (SWIGLU) out[(route * N + channel) / 2] = bfloat(0.0f);
            else {
                out[route * N + channel] = bfloat(0.0f);
                out[route * N + channel + 1] = bfloat(0.0f);
            }
        }
        return;
    }
""" + _MATCH_ROUTES.replace("ROUTE_LIMIT", "active") + _PROJECT


@lru_cache(maxsize=2)
def _kernel(masked=False):
    input_names = ["normal", "amax", "weights", "scales", "global_scale", "indices",
                   "gamma", "gcap", "ucap"]
    if masked:
        input_names.append("keep_fourth")
    return mx.fast.metal_kernel(
        name="inkling_nvfp4_mask_fourth_row" if masked else "inkling_nvfp4_unsorted_shared_rows",
        source=_MASKED_SOURCE if masked else _SOURCE,
        header="#pragma clang fp contract(off)\n" + _HEADER,
        input_names=input_names,
        output_names=["out"],
    )


def project(projection, x, inds, gamma, gcap, ucap, swiglu, *, keep_fourth=None):
    """Project the top-8 routes and optionally fuse the gate/up activation."""
    normal, amax = kernels.nvfp4_gather_input_fused(x)
    n, k = projection.weight.shape[1], normal.shape[-1]
    inputs = [normal, amax, projection.weight, projection.scales,
              projection.global_scale, inds, gamma, gcap, ucap]
    if keep_fourth is not None:
        inputs.append(keep_fourth)
    return _kernel(keep_fourth is not None)(
        inputs=inputs,
        template=[("K", k), ("N", n), ("ROWS", inds.shape[0]),
                  ("SHARED", normal.shape[1] == 1), ("SWIGLU", swiglu)],
        grid=((n + 3) // 4 * 64, inds.size, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(*inds.shape, 1, n // 2 if swiglu else n)],
        output_dtypes=[mx.bfloat16],
    )[0]


def shared_down(bank, x, inds, gamma, *, keep_fourth=None):
    """Return the rounded down projections in the original routing order."""
    source = mx.expand_dims(x, (-2, -3))
    caps = bank._gcap, bank._ucap
    act = project(bank.w13, source, inds, gamma, *caps, True, keep_fourth=keep_fourth)
    return project(bank.w2, act, inds, gamma, *caps, False, keep_fourth=keep_fourth)


def shared_experts(bank, x, inds, gamma):
    down = shared_down(bank, x, inds, gamma)
    return mx.sum(down.squeeze(-2).astype(mx.float32), axis=-2).astype(x.dtype)
