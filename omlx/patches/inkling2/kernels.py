# Modified for Inkling 2 Mini on M5 Max by enjihn, 2026. See THIRD_PARTY_NOTICES.md.
# SPDX-License-Identifier: Apache-2.0
"""Attention and attention-residual primitives for Inkling 2."""

from __future__ import annotations

from functools import lru_cache
import os

import mlx.core as mx

from ...custom_kernels.nax import is_nax_available
from .global_attention import shared_global_attention

_E2M1_MAGNITUDES = mx.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=mx.float32)
_FP32_MAX = 3.4028234663852886e38


def supports_local_loop_projection() -> bool:
    """Limit the decode rounding contract to the measured dispatcher."""
    return (
        mx.__version__ == "0.32.4" and mx.metal.is_available()
        and mx.device_info().get("architecture") == "applegpu_g17s"
    )


def supports_shared_global_verify() -> bool:
    return supports_local_loop_projection() and os.environ.get(
        "MLX_SDPA_BLOCKS", "0"
    ) in ("0", "64")


# Match the FP32 lane reductions of MLX 0.32.4's MIT-licensed GemvWide
# (Copyright Apple). Each output channel consumes only its assigned input.
_LOCAL_LOOP_PROJECTION = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint channel = threadgroup_position_in_grid.y * 4 + simdgroup_index_in_threadgroup;
    if (channel >= N) return;
    const uint group = channel < CUT0 || channel >= CUT2 ? 0 : channel < CUT1 ? 1 : 2;
    const uint first = threadgroup_position_in_grid.z * TILE;
    const device bfloat4* w = (const device bfloat4*)weight + ulong(channel) * (K / 4);
    const device bfloat4* a = (const device bfloat4*)inputs + ulong(group * ROWS) * (K / 4);
    float sums[TILE] = {};
    constexpr uint vector_count = K / 4;
    constexpr uint complete = vector_count - vector_count % 256;
    for (uint start = 0; start < complete; start += 256) {
        float4 packed_weights[8];
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            packed_weights[i] = float4(w[start + i * 32 + lane]);
        }
        #pragma unroll
        for (uint token = 0; token < TILE; ++token) {
            const uint vector = min(first + token, uint(ROWS - 1));
            const device bfloat4* v = a + ulong(vector) * vector_count;
            float partial = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                partial += dot(packed_weights[i], float4(v[start + i * 32 + lane]));
            }
            sums[token] += partial;
        }
    }
    for (uint idx = complete + lane; idx < vector_count; idx += 32) {
        const float4 wf = float4(w[idx]);
        #pragma unroll
        for (uint token = 0; token < TILE; ++token) {
            const uint vector = min(first + token, uint(ROWS - 1));
            sums[token] += dot(wf, float4(a[ulong(vector) * vector_count + idx]));
        }
    }
    #pragma unroll
    for (uint token = 0; token < TILE; ++token) {
        #pragma unroll
        for (ushort step = 16; step > 0; step >>= 1) {
            sums[token] += simd_shuffle_down(sums[token], step);
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (uint token = 0; token < TILE; ++token) {
            if (first + token < ROWS) y[(first + token) * N + channel] = bfloat(sums[token]);
        }
    }
"""


@lru_cache(maxsize=1)
def _local_loop_projection_kernel():
    return mx.fast.metal_kernel(
        name="inkling_local_selected_rows",
        input_names=["inputs", "weight"],
        output_names=["y"],
        source=_LOCAL_LOOP_PROJECTION,
    )


def local_loop_projection(xq, xk, xv, weight, cuts):
    """BF16 local projection with the one-token loop's M=3 rounding."""
    inputs = mx.concatenate((xq, xk, xv), axis=0)
    rows = xq.shape[1]
    tile = rows if rows <= 5 else (rows + 1) // 2
    n, k = weight.shape
    return _local_loop_projection_kernel()(
        inputs=[inputs, weight],
        template=[
            ("K", k), ("N", n), ("ROWS", rows), ("TILE", tile),
            ("CUT0", cuts[0]), ("CUT1", cuts[1]), ("CUT2", cuts[2]),
        ],
        grid=(128, (n + 3) // 4, (rows + tile - 1) // tile),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, rows, n)],
        output_dtypes=[mx.bfloat16],
    )[0]


def _e2m1_codes(values: mx.array) -> mx.array:
    magnitude = mx.abs(values)
    # Alternate strict and inclusive boundaries for round-to-nearest-even.
    result = (magnitude > 0.25).astype(mx.uint8)
    for cutoff, odd in ((0.75, True), (1.25, False), (1.75, True),
                        (2.5, False), (3.5, True), (5.0, False)):
        crossed = magnitude >= cutoff if odd else magnitude > cutoff
        result = result + crossed.astype(mx.uint8)
    signs = (values.view(mx.uint32) >> 31).astype(mx.uint8)
    return result | (signs << 3)


def _decode_e2m1(codes: mx.array) -> mx.array:
    magnitude = _E2M1_MAGNITUDES[codes & 7]
    return mx.where((codes & 8) == 0, magnitude, -magnitude)


def _nvfp4_candidate(blocks, block_max, encoder, decoder, outer, divisor):
    scale_codes = mx.to_fp8(mx.minimum(block_max * (encoder * divisor), 448.0))
    scales = mx.from_fp8(scale_codes, dtype=mx.float32)
    inverse = mx.minimum(1.0 / (scales * decoder), _FP32_MAX)
    codes = _e2m1_codes(blocks * inverse[..., None])
    reconstructed = (_decode_e2m1(codes) * scales[..., None]) * outer[..., None]
    error = mx.abs(reconstructed - blocks)
    # Match the reference's pairwise MAE reduction and keep the 6-based
    # candidate on ties.
    for _ in range(4):
        error = error[..., ::2] + error[..., 1::2]
    return scale_codes, codes, error[..., 0]


@mx.compile
def nvfp4_activation(x: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    """Unpacked E2M1 codes, E4M3 block scales and the FP32 per-row amax."""
    xf = x.astype(mx.float32)
    amax = mx.max(mx.abs(xf), axis=-1, keepdims=True)
    encoder = mx.minimum(1536.0 / amax, _FP32_MAX)
    decoder = 1.0 / encoder
    outer = amax * (1.0 / 1536.0)
    blocks = xf.reshape(*xf.shape[:-1], -1, 16)
    block_max = mx.max(mx.abs(blocks), axis=-1)
    scale6, codes6, error6 = _nvfp4_candidate(
        blocks, block_max, encoder, decoder, outer, 1.0 / 6.0
    )
    scale4, codes4, error4 = _nvfp4_candidate(
        blocks, block_max, encoder, decoder, outer, 0.25
    )
    choose_four = error4 < error6
    return mx.where(choose_four[..., None], codes4, codes6), mx.where(
        choose_four, scale4, scale6
    ), amax


def _ue8m0_scale(exponent: mx.array) -> mx.array:
    bits = exponent.astype(mx.uint32) << 23
    return mx.where(exponent == 0, 2.0**-127, bits.view(mx.float32))


@mx.compile
def mxfp8_activation(x: mx.array) -> tuple[mx.array, mx.array]:
    """E4M3 codes and round-up UE8M0 block exponents."""
    xf = x.astype(mx.float32)
    blocks = xf.reshape(*xf.shape[:-1], -1, 32)
    raw = mx.max(mx.abs(blocks), axis=-1) * (1.0 / 448.0)
    rounded = ((raw.view(mx.uint32) + 0x007FFFFF) & 0x7F800000) >> 23
    exponent = mx.where(raw <= 2.0**-127, 0, mx.minimum(rounded, 254))
    exponent = mx.where(mx.isnan(raw), 255, exponent).astype(mx.uint8)
    inverse = mx.where(exponent == 0, 2.0**127, 1.0 / _ue8m0_scale(exponent))
    codes = mx.to_fp8(mx.clip(blocks * inverse[..., None], -448.0, 448.0))
    return codes, exponent


@mx.compile
def nvfp4_gather_input(x: mx.array) -> tuple[mx.array, mx.array]:
    codes, scale_codes, amax = nvfp4_activation(x)
    values = _decode_e2m1(codes) * mx.from_fp8(scale_codes, dtype=mx.float32)[..., None]
    return values.reshape(x.shape), amax


_NVFP4_INPUT_HEADER = r"""
    #pragma clang fp contract(off)

    inline float round_positive_e4m3(float value) {
        const int exponent = int((as_type<uint>(value) >> 23) & 255) - 127;
        const int shift = max(-6, exponent) - 3;
        return ldexp(rint(ldexp(value, -shift)), shift);
    }

    inline float round_e2m1(float value) {
        const float a = abs(value);
        const float rounded =
            a <= 0.25f ? 0.0f : a < 0.75f ? 0.5f :
            a <= 1.25f ? 1.0f : a < 1.75f ? 1.5f :
            a <= 2.5f ? 2.0f : a < 3.5f ? 3.0f :
            a <= 5.0f ? 4.0f : 6.0f;
        return copysign(rounded, value);
    }

    inline float candidate(float value, float scale, float decoder) {
        const float reciprocal = min(precise::divide(1.0f, scale * decoder), FLT_MAX);
        return round_e2m1(value * reciprocal) * scale;
    }
"""

_NVFP4_INPUT = r"""
    constexpr uint THREADS = 128;
    const uint tid = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    const ulong base = ulong(row) * WIDTH;
    threadgroup float row_maxima[THREADS / 32];
    float largest = 0.0f;
    for (uint column = tid; column < WIDTH; column += THREADS) {
        largest = max(largest, abs(float(x[base + column])));
    }
    largest = simd_max(largest);
    if (lane == 0) row_maxima[tid / 32] = largest;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float maximum = 0.0f;
    for (uint group = 0; group < THREADS / 32; ++group) {
        maximum = max(maximum, row_maxima[group]);
    }
    if (tid == 0) amax[row] = maximum;

    const float encoder = min(precise::divide(1536.0f, maximum), FLT_MAX);
    const float decoder = precise::divide(1.0f, encoder);
    const float outer = maximum * (1.0f / 1536.0f);
    for (uint start = 0; start < WIDTH; start += THREADS) {
        const uint column = start + tid;
        const float value = column < WIDTH ? float(x[base + column]) : 0.0f;
        float block_max = abs(value);
        for (ushort pair = 1; pair < 16; pair *= 2) {
            block_max = max(block_max, simd_shuffle_xor(block_max, pair));
        }
        const float scale6 = round_positive_e4m3(min(block_max * (encoder * (1.0f / 6.0f)), 448.0f));
        const float scale4 = round_positive_e4m3(min(block_max * (encoder * 0.25f), 448.0f));
        const float value6 = candidate(value, scale6, decoder);
        const float value4 = candidate(value, scale4, decoder);
        float error6 = abs(value6 * outer - value);
        float error4 = abs(value4 * outer - value);
        for (ushort pair = 1; pair < 16; pair *= 2) {
            error6 += simd_shuffle_xor(error6, pair);
            error4 += simd_shuffle_xor(error4, pair);
        }
        if (column < WIDTH) normal[base + column] = error4 < error6 ? value4 : value6;
    }
"""
_nvfp4_input_kernel = None


def nvfp4_gather_input_fused(x: mx.array, *, wide_down: bool = False) -> tuple[mx.array, mx.array]:
    """Fuse activation preparation for short rows or opted-in wide down inputs."""
    global _nvfp4_input_kernel
    width = x.shape[-1]
    rows = x.size // width
    if (
        mx.default_device() != mx.gpu
        or x.dtype != mx.bfloat16
        or width not in (1152, 2304)
        or rows < 1
        or (rows > 128 and not (wide_down and width == 1152))
    ):
        return nvfp4_gather_input(x)
    if _nvfp4_input_kernel is None:
        _nvfp4_input_kernel = mx.fast.metal_kernel(
            name="omlx_inkling2_nvfp4_input",
            input_names=["x"],
            output_names=["normal", "amax"],
            source=_NVFP4_INPUT,
            header=_NVFP4_INPUT_HEADER,
        )
    normal, amax = _nvfp4_input_kernel(
        inputs=[x],
        template=[("WIDTH", width)],
        grid=(rows * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[x.shape, (*x.shape[:-1], 1)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return normal, amax


_NVFP4_ROUTED_HEADER = r"""
    #pragma clang fp contract(off)
    inline float decode_e4m3(uchar code) {
        const uint exponent = (code >> 3) & 15;
        const uint mantissa = code & 7;
        float value = exponent ? ldexp(float(8 + mantissa), int(exponent) - 10)
                               : ldexp(float(mantissa), -9);
        if (exponent == 15 && mantissa == 7) value = NAN;
        return code & 128 ? -value : value;
    }
"""

_NVFP4_ROUTED_SOURCE = r"""
    const uint group = thread_position_in_grid.x / 32;
    const uint route = group / OUTPUT_WIDTH;
    if (route >= ROUTES) return;
    const uint channel = group % OUTPUT_WIDTH;
    const uint lane = thread_index_in_simdgroup;
    const uint expert = indices[route];
    const uint xrow = SHARED_INPUT ? route / 8 : route;
    constexpr uint WORDS = WIDTH / 8;
    // E2M1 positive magnitudes in half-unit increments.
    constexpr uint DOUBLE_E2M1 = 0xC8643210u;
    const uint bank_row = expert * OUTPUT_WIDTH + channel;
    const device uint* weights = weight + ulong(bank_row) * WORDS;
    const device uchar* scales = scale + ulong(bank_row) * (WIDTH / 16);
    const device float* inputs = normal + ulong(xrow) * WIDTH;
    float sum = 0.0f;
    for (uint word = lane; word < WORDS; word += 32) {
        uint codes = weights[word];
        const float factor = decode_e4m3(scales[word / 2]);
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            const uint magnitude = (DOUBLE_E2M1 >> ((codes & 7) * 4)) & 15;
            const float w = float(magnitude) * (codes & 8 ? -0.5f : 0.5f) * factor;
            sum = fma(inputs[word * 8 + j], w, sum);
            codes >>= 4;
        }
    }
    const float dot = simd_sum(sum);
    if (lane == 0) {
        const float outer = (amax[xrow] * (global_scale[expert] * (1.0f / 2688.0f)))
                            * (1.0f / 1536.0f);
        y[group] = bfloat(dot * outer);
    }
"""
_nvfp4_routed_kernel = None


def nvfp4_short_routed_projection(normal, amax, weight, scale, global_scale, indices):
    """Project routed rows from packed NVFP4 with a fused outer scale."""
    global _nvfp4_routed_kernel
    width = normal.shape[-1]
    output_width = weight.shape[1]
    routes = indices.size
    if _nvfp4_routed_kernel is None:
        _nvfp4_routed_kernel = mx.fast.metal_kernel(
            name="omlx_inkling2_nvfp4_short_routed",
            input_names=["normal", "amax", "weight", "scale", "global_scale", "indices"],
            output_names=["y"],
            source=_NVFP4_ROUTED_SOURCE,
            header=_NVFP4_ROUTED_HEADER,
        )
    groups = routes * output_width
    return _nvfp4_routed_kernel(
        inputs=[normal, amax, weight, scale, global_scale, indices],
        template=[
            ("WIDTH", width), ("OUTPUT_WIDTH", output_width), ("ROUTES", routes),
            ("SHARED_INPUT", normal.shape[1] == 1),
        ],
        grid=(((groups + 3) // 4) * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(*indices.shape, 1, output_width)],
        output_dtypes=[mx.bfloat16],
    )[0]


@mx.compile
def mxfp8_gather_input(x: mx.array) -> mx.array:
    codes, exponent = mxfp8_activation(x)
    values = mx.from_fp8(codes, dtype=mx.float32) * _ue8m0_scale(exponent)[..., None]
    return values.reshape(x.shape)


_BF16_VOCAB = r"""
    const uint group = thread_position_in_grid.x / 32;
    const uint lane = thread_index_in_simdgroup;
    if (group >= VOCAB) return;
    if (group >= ACTIVE_VOCAB) {
        if (lane == 0) {
            #pragma unroll
            for (uint token = 0; token < ROWS; ++token) {
                logits[token * VOCAB + group] = -INFINITY;
            }
        }
        return;
    }
    const device T* row = weight + group * WIDTH;
    float accum[ROWS] = {};
    #pragma unroll 4
    for (uint column = lane; column < WIDTH; column += 32) {
        float w = float(row[column]);
        #pragma unroll
        for (uint token = 0; token < ROWS; ++token) {
            accum[token] = fma(w, float(hidden[token * WIDTH + column]), accum[token]);
        }
    }
    #pragma unroll
    for (uint token = 0; token < ROWS; ++token) {
        float dot = simd_sum(accum[token]);
        if (lane == 0) {
            if (APPLY_SOFTCAP) {
                dot = tanh(dot / softcap) * softcap;
            }
            logits[token * VOCAB + group] = dot;
        }
    }
"""
_bf16_vocab_kernel = None


def bf16_vocab_projection(
    hidden: mx.array, weight: mx.array, *, softcap=None, active_vocab=None
) -> mx.array:
    """Stream the BF16 head into FP32 logits with an optional fused epilogue."""
    global _bf16_vocab_kernel
    width = hidden.shape[-1]
    vocab = weight.shape[0]
    active_vocab = vocab if active_vocab is None else active_vocab
    rows = hidden.size // width
    shape = (*hidden.shape[:-1], vocab)
    if (
        mx.default_device() != mx.gpu
        or hidden.dtype != mx.bfloat16
        or weight.dtype != mx.bfloat16
        or not 1 <= rows <= 8
    ):
        logits = hidden.astype(mx.float32) @ weight.astype(mx.float32).T
        if softcap is not None:
            logits = mx.tanh(logits / softcap) * softcap
        if active_vocab < vocab:
            logits = mx.where(mx.arange(vocab) < active_vocab, logits, -mx.inf)
        return logits
    if _bf16_vocab_kernel is None:
        _bf16_vocab_kernel = mx.fast.metal_kernel(
            name="omlx_inkling2_bf16_vocab",
            input_names=["hidden", "weight", "softcap"],
            output_names=["logits"],
            source=_BF16_VOCAB,
        )
    simdgroups_per_threadgroup = 4
    rounded_vocab = (vocab + simdgroups_per_threadgroup - 1) // simdgroups_per_threadgroup
    return _bf16_vocab_kernel(
        inputs=[hidden, weight, mx.array(1.0 if softcap is None else softcap, mx.float32)],
        template=[
            ("T", mx.bfloat16), ("ROWS", rows), ("WIDTH", width), ("VOCAB", vocab),
            ("ACTIVE_VOCAB", active_vocab), ("APPLY_SOFTCAP", softcap is not None),
        ],
        grid=(rounded_vocab * simdgroups_per_threadgroup * 32, 1, 1),
        threadgroup=(simdgroups_per_threadgroup * 32, 1, 1),
        output_shapes=[shape],
        output_dtypes=[mx.float32],
    )[0]


# Upper bound on one additive mask block (elements) in the general attention
# path; queries are split into sub-blocks so the mask stays below it.
_MASK_BUDGET = 1 << 29


_ATTN_RES_TG = 256
_attn_res_kernels: dict = {}


def _attn_res_kernel(blocks: int, queries: int):
    """Fused depth mixing for ``blocks`` completed blocks plus the partial sum.

    One threadgroup per token row: dot products of every source with every
    query, softmax over sources, then the weighted sum, without stacking the
    sources.
    """
    key = (blocks, queries)
    kernel = _attn_res_kernels.get(key)
    if kernel is not None:
        return kernel
    srcs = [f"b{i}" for i in range(blocks)] + ["p"]
    loads = "\n".join(
        f"        float s{i} = {name}[base + h];" for i, name in enumerate(srcs)
    )
    dots = "\n".join(
        f"        acc[{i} * Q + qi] += s{i} * qv;" for i in range(len(srcs))
    )
    mix = " + ".join(f"w[{i} * Q + qi] * s{i}" for i in range(len(srcs)))
    source = f"""
    constexpr uint NS = {len(srcs)};
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    size_t base = (size_t)row * H;
    float acc[NS * Q];
    for (uint i = 0; i < NS * Q; ++i) acc[i] = 0.0f;
    for (uint h = tid; h < H; h += TG) {{
{loads}
        for (uint qi = 0; qi < Q; ++qi) {{
            float qv = query[qi * H + h];
{dots}
        }}
    }}
    threadgroup float red[NS * Q][TG / 32];
    for (uint i = 0; i < NS * Q; ++i) {{
        float v = simd_sum(acc[i]);
        if (lane == 0) red[i][sg] = v;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float w[NS * Q];
    for (uint i = 0; i < NS * Q; ++i) {{
        float t = 0.0f;
        for (uint j = 0; j < TG / 32; ++j) t += red[i][j];
        w[i] = t * scale[0];
    }}
    for (uint qi = 0; qi < Q; ++qi) {{
        float m = -INFINITY;
        for (uint n = 0; n < NS; ++n) m = max(m, w[n * Q + qi]);
        float z = 0.0f;
        for (uint n = 0; n < NS; ++n) {{
            w[n * Q + qi] = metal::exp(w[n * Q + qi] - m);
            z += w[n * Q + qi];
        }}
        for (uint n = 0; n < NS; ++n) w[n * Q + qi] /= z;
    }}
    for (uint h = tid; h < H; h += TG) {{
{loads}
        for (uint qi = 0; qi < Q; ++qi) {{
            out[((size_t)row * Q + qi) * H + h] = {mix};
        }}
    }}
"""
    kernel = mx.fast.metal_kernel(
        name=f"omlx_inkling2_attn_res_{blocks}_{queries}",
        input_names=[*srcs, "query", "scale"],
        output_names=["out"],
        source=source,
    )
    _attn_res_kernels[key] = kernel
    return kernel


def attn_res_mix(blocks: list, partial_n: mx.array, query: mx.array, scale: float):
    """Mix unit-RMS depth sources with learned queries.

    ``blocks`` holds [B, L, H] FP32 sources, ``partial_n`` is the current
    partial sum (also unit-RMS) and ``query`` is [Q, H]. Returns [B, L, Q, H].
    """
    if mx.default_device() != mx.gpu:
        src = mx.stack([*blocks, partial_n], axis=-2)
        logits = (src @ query.T) * scale
        w = mx.softmax(logits, axis=-2, precise=True)
        return w.swapaxes(-1, -2) @ src
    b, length, hidden = partial_n.shape
    nq = query.shape[0]
    rows = b * length
    kernel = _attn_res_kernel(len(blocks), nq)
    out = kernel(
        inputs=[
            *[x.astype(mx.float32) for x in blocks],
            partial_n.astype(mx.float32),
            query.astype(mx.float32),
            mx.array([scale], dtype=mx.float32),
        ],
        template=[("H", hidden), ("Q", nq), ("TG", _ATTN_RES_TG)],
        grid=(rows * _ATTN_RES_TG, 1, 1),
        threadgroup=(_ATTN_RES_TG, 1, 1),
        output_shapes=[(b, length, nq, hidden)],
        output_dtypes=[mx.float32],
    )[0]
    return out


def _decode_attention(q, k, v, rel, sink, scale, window):
    s = k.shape[2]
    lo = max(0, s - window) if window else 0
    if lo:
        k = k[:, :, lo:]
        v = v[:, :, lo:]
    sv = s - lo
    r = rel.shape[-1]
    n = min(r, sv)
    hq = q.shape[1]
    tail = rel[0, 0, :, :n][:, ::-1]
    if n < sv:
        tail = mx.concatenate([mx.zeros((hq, sv - n), dtype=tail.dtype), tail], -1)
    mask = tail.reshape(1, hq, 1, sv).astype(q.dtype)
    return mx.fast.scaled_dot_product_attention(
        q, k, v, scale=scale, mask=mask, sinks=sink[0, 0].astype(q.dtype)
    )


# Flash attention with the relative-bias band and per-query sinks, for
# prefill-sized BF16 query blocks. One threadgroup runs 32 queries of one head
# in four simdgroups (8 rows each) over 16-key tiles staged in half. Scores
# live in the log2 domain; each row's online softmax starts from its sink
# logit, so the zero-value sink is exact without an extra key.
_FLASH_SOURCE = """
    constexpr int BQ = 32;
    constexpr int BK = 16;
    constexpr int NT = 128;
    constexpr float LOG2E = 1.4426950408889634f;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    const int qt = threadgroup_position_in_grid.x;
    const int h = threadgroup_position_in_grid.y;
    const int b = threadgroup_position_in_grid.z;
    const int L = dims[0];
    const int S = dims[1];
    const int lp = dims[2 + b];
    const int hk = h / (HQ / HKV);
    const int q0 = qt * BQ;
    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;
    const int row = q0 + int(sg) * 8 + fm;
    const bool row_ok = row < L;
    const int a_row = S - L + row;
    const float qscale = scale[0] * LOG2E;

    // Q, K and V are BF16 values within half's range (L2-clipped q/k,
    // unit-RMS v), so staging them in half is exact; scores accumulate in
    // FP32 and the softmax scale is applied there. K is stored transposed
    // and both tiles are padded by 16 bytes per row against bank conflicts.
    constexpr int LDK = BK + 8;
    constexpr int LDV = D + 8;
    threadgroup half Ks[D * LDK];
    threadgroup half Vs[BK * LDV];

    simdgroup_half8x8 Qf[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        float2 qv = float2(0.0f);
        if (row_ok) {
            const device T* qp = q + b * q_strides[0] + h * q_strides[1]
                + row * q_strides[2] + (db * 8 + fn) * q_strides[3];
            qv = float2(float(qp[0]), float(qp[q_strides[3]]));
        }
        Qf[db].thread_elements()[0] = half(qv.x);
        Qf[db].thread_elements()[1] = half(qv.y);
    }
    simdgroup_float8x8 Of[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        Of[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float m = row_ok ? float(sink[(b * L + row) * HQ + h]) * LOG2E : 0.0f;
    float l = 1.0f;
    const device T* relp = rel + ((size_t)(b * L + (row_ok ? row : 0)) * HQ + h) * R;

    const int a_first = S - L + q0;
    const int a_last = S - L + min(q0 + BQ, L) - 1;
    int lo = WINDOW > 0 ? max(0, a_first - WINDOW + 1) : 0;
    lo = max(lo, lp);
    const int k_begin = (lo / BK) * BK;
    const device T* kb_ptr = k + b * k_strides[0] + hk * k_strides[1];
    const device T* vb_ptr = v + b * v_strides[0] + hk * v_strides[1];
    const bool vec_kv = k_strides[3] == 1 && v_strides[3] == 1;

    for (int k0 = k_begin; k0 <= a_last; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (vec_kv) {
            // 8 BF16 values (16 bytes) per load.
            for (int c = tid; c < BK * D / 8; c += NT) {
                const int r = c / (D / 8);
                const int col = (c % (D / 8)) * 8;
                const int key = k0 + r;
                uint4 kw = uint4(0);
                uint4 vw = uint4(0);
                if (key < S) {
                    kw = *(const device uint4*)(kb_ptr + key * k_strides[2] + col);
                    vw = *(const device uint4*)(vb_ptr + key * v_strides[2] + col);
                }
                threadgroup half* kd = Ks + col * LDK + r;
                threadgroup half* vd = Vs + r * LDV + col;
                for (int j = 0; j < 4; ++j) {
                    kd[(2 * j) * LDK] = half(as_type<float>(kw[j] << 16));
                    kd[(2 * j + 1) * LDK] = half(as_type<float>(kw[j] & 0xFFFF0000u));
                    vd[2 * j] = half(as_type<float>(vw[j] << 16));
                    vd[2 * j + 1] = half(as_type<float>(vw[j] & 0xFFFF0000u));
                }
            }
        } else {
            for (int c = tid; c < BK * D; c += NT) {
                const int r = c / D;
                const int col = c % D;
                const int key = k0 + r;
                float kv = 0.0f;
                float vv = 0.0f;
                if (key < S) {
                    kv = float(kb_ptr[key * k_strides[2] + col * k_strides[3]]);
                    vv = float(vb_ptr[key * v_strides[2] + col * v_strides[3]]);
                }
                Ks[col * LDK + r] = half(kv);
                Vs[r * LDV + col] = half(vv);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (q0 + int(sg) * 8 >= L) {
            continue;
        }

        simdgroup_float8x8 Sf[BK / 8];
        for (int kb = 0; kb < BK / 8; ++kb) {
            Sf[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int db = 0; db < D / 8; ++db) {
                simdgroup_half8x8 Kt;
                simdgroup_load(Kt, Ks + db * 8 * LDK + kb * 8, LDK);
                simdgroup_multiply_accumulate(Sf[kb], Qf[db], Kt, Sf[kb]);
            }
        }

        float rmax = -INFINITY;
        for (int kb = 0; kb < BK / 8; ++kb) {
            for (int e = 0; e < 2; ++e) {
                const int key = k0 + kb * 8 + fn + e;
                const int d = a_row - key;
                const bool vis = row_ok && d >= 0 && key >= lp
                    && (WINDOW == 0 || d < WINDOW);
                float s = Sf[kb].thread_elements()[e] * qscale;
                if (vis) {
                    if (d < R) {
                        s += float(relp[d]) * LOG2E;
                    }
                } else {
                    s = -INFINITY;
                }
                Sf[kb].thread_elements()[e] = s;
                rmax = max(rmax, s);
            }
        }
        rmax = max(rmax, simd_shuffle_xor(rmax, 1));
        rmax = max(rmax, simd_shuffle_xor(rmax, 8));
        const float m_new = max(m, rmax);
        const float factor = fast::exp2(m - m_new);
        float rsum = 0.0f;
        simdgroup_half8x8 Pf[BK / 8];
        for (int kb = 0; kb < BK / 8; ++kb) {
            for (int e = 0; e < 2; ++e) {
                const float p = fast::exp2(Sf[kb].thread_elements()[e] - m_new);
                Pf[kb].thread_elements()[e] = half(p);
                rsum += p;
            }
        }
        rsum += simd_shuffle_xor(rsum, 1);
        rsum += simd_shuffle_xor(rsum, 8);
        l = l * factor + rsum;
        m = m_new;
        for (int db = 0; db < D / 8; ++db) {
            Of[db].thread_elements()[0] *= factor;
            Of[db].thread_elements()[1] *= factor;
            for (int kb = 0; kb < BK / 8; ++kb) {
                simdgroup_half8x8 Vm;
                simdgroup_load(Vm, Vs + kb * 8 * LDV + db * 8, LDV);
                simdgroup_multiply_accumulate(Of[db], Pf[kb], Vm, Of[db]);
            }
        }
    }

    if (row_ok) {
        const float inv = 1.0f / l;
        device T* op = out + ((size_t)(b * L + row) * HQ + h) * D;
        for (int db = 0; db < D / 8; ++db) {
            op[db * 8 + fn] = T(Of[db].thread_elements()[0] * inv);
            op[db * 8 + fn + 1] = T(Of[db].thread_elements()[1] * inv);
        }
    }
"""
_flash_kernel = None
# Query blocks shorter than this keep the SDPA path (decode and verify).
_FLASH_MIN_QUERIES = 32


def _use_flash(length: int, window: int) -> bool:
    """Prefill blocks take the flash kernel on the GPU.

    On hosts with tensor units (NAX) MLX's masked SDPA runs on them, which
    this kernel does not; there only sliding layers, whose cost is dominated
    by building the mask, switch to it.
    """
    if length < _FLASH_MIN_QUERIES or mx.default_device() != mx.gpu:
        return False
    return bool(window) or not is_nax_available()


def flash_banded_attention(q, k, v, rel, sink, *, scale, window, left_padding=None):
    """``banded_sink_attention`` for BF16 prefill blocks; same arguments and result."""
    global _flash_kernel
    b, hq, length, d = q.shape
    hkv, s = k.shape[1], k.shape[2]
    if _flash_kernel is None:
        _flash_kernel = mx.fast.metal_kernel(
            name="omlx_inkling2_flash_banded",
            input_names=["q", "k", "v", "rel", "sink", "dims", "scale"],
            output_names=["out"],
            source=_FLASH_SOURCE,
            ensure_row_contiguous=False,
        )
    lp = (
        left_padding.astype(mx.int32)
        if left_padding is not None
        else mx.zeros((b,), dtype=mx.int32)
    )
    dims = mx.concatenate([mx.array([length, s], dtype=mx.int32), lp])
    out = _flash_kernel(
        inputs=[
            q,
            k,
            v,
            mx.contiguous(rel),
            mx.contiguous(sink.astype(mx.float32)),
            dims,
            mx.array([scale], dtype=mx.float32),
        ],
        template=[
            ("T", q.dtype),
            ("D", d),
            ("HQ", hq),
            ("HKV", hkv),
            ("R", rel.shape[-1]),
            ("WINDOW", int(window)),
        ],
        grid=(((length + 31) // 32) * 128, hq, b),
        threadgroup=(128, 1, 1),
        output_shapes=[(b, length, hq, d)],
        output_dtypes=[q.dtype],
    )[0]
    return out.transpose(0, 2, 1, 3)


def banded_sink_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    rel: mx.array,
    sink: mx.array,
    *,
    scale: float,
    window: int = 0,
    left_padding=None,
    verify_row_attention: bool = False,
    shared_global_verify: bool = False,
    pipelined_global_verify: bool = False,
    keep_fourth=None,
) -> mx.array:
    """Attention with a relative bias band and per-query sink logits.

    q: [B, Hq, L, D]; k, v: [B, Hkv, S, D] (queries are the last L keys);
    rel: [B, L, Hq, R] bias by backward distance d (applied for d < R);
    sink: [B, L, Hq] logits of a zero-value sink. ``window`` > 0 limits
    keys to d < window (sliding layers use window == R).
    """
    b, length = q.shape[0], q.shape[2]
    if b == 1 and length == 1 and left_padding is None:
        return _decode_attention(q, k, v, rel, sink, scale, window)
    if verify_row_attention and b == 1 and 1 < length <= 8 and left_padding is None:
        keys = k.shape[2]
        short_pipeline = pipelined_global_verify and length == 3 and 4096 <= keys < 8192
        four_row_minimum = 4096 if keep_fourth is not None else 16384
        pipeline_four_rows = (
            pipelined_global_verify and length == 4 and four_row_minimum <= keys <= 20480
        )
        if (
            shared_global_verify and not window and 3 <= length <= 5
            and q.shape[1] == 24 and q.shape[3] == 128
            and k.shape[1] == 8
            and (keys >= 8192 or short_pipeline or pipeline_four_rows)
            and rel.shape[-1] == 1024
            and q.dtype == k.dtype == v.dtype == mx.bfloat16
            and supports_shared_global_verify()
        ):
            mask_four_rows = (
                keep_fourth is not None and length == 4 and pipelined_global_verify
                and (pipeline_four_rows or keys >= 65536)
            )
            return shared_global_attention(
                q, k, v, rel, sink, scale,
                pipeline_scores=short_pipeline or pipeline_four_rows,
                keep_fourth=keep_fourth if mask_four_rows else None,
            )
        prefix = k.shape[2] - length
        rows = [
            _decode_attention(
                q[:, :, row : row + 1],
                k[:, :, : prefix + row + 1],
                v[:, :, : prefix + row + 1],
                rel[:, row : row + 1],
                sink[:, row : row + 1],
                scale,
                window,
            )
            for row in range(length)
        ]
        return mx.concatenate(rows, axis=2)
    if q.dtype == mx.bfloat16 and _use_flash(length, window):
        return flash_banded_attention(
            q, k, v, rel, sink, scale=scale, window=window, left_padding=left_padding
        )
    return _masked_attention(q, k, v, rel, sink, scale, window, left_padding)


def _masked_attention(q, k, v, rel, sink, scale, window, left_padding):
    """MLX SDPA over an additive mask that carries the bias band and sinks."""
    b, hq, length, d = q.shape
    s = k.shape[2]
    r = rel.shape[-1]
    if window:
        assert window == r, "sliding layers expect rel_extent == window"
    lo = max(0, s - length - window + 1) if window else 0
    hkv = k.shape[1]
    # A zero key/value row carries the sink: its logit comes from the mask.
    zero = mx.zeros((b, hkv, 1, d), dtype=k.dtype)
    kz = mx.concatenate([zero, k[:, :, lo:]], axis=2)
    vz = mx.concatenate([zero, v[:, :, lo:]], axis=2)
    nk = s - lo
    qb = max(16, min(length, _MASK_BUDGET // max(1, b * hq * (nk + 1))))
    neg = mx.array(-mx.inf, dtype=q.dtype)
    lp_ok = None
    if left_padding is not None:
        lp_ok = (lo + mx.arange(nk))[None, :] >= left_padding[:, None]
        lp_ok = mx.concatenate([mx.ones((b, 1), dtype=mx.bool_), lp_ok], axis=1)
        lp_ok = lp_ok[:, None, None, :]

    outs = []
    for i0 in range(0, length, qb):
        i1 = min(length, i0 + qb)
        nq = i1 - i0
        a0 = s - length + i0
        hi = s - length + i1
        f = max(lo, a0 - r + 1)
        near = hi - f
        dist = (a0 - f) + mx.arange(nq)[:, None] - mx.arange(near)[None, :]
        relq = rel[:, i0:i1].transpose(0, 2, 1, 3)
        gidx = mx.broadcast_to(mx.clip(dist, 0, r - 1), (b, hq, nq, near))
        bias = mx.take_along_axis(relq, gidx, axis=-1)
        vis = dist >= 0
        if window:
            vis = vis & (dist < window)
        near_mask = mx.where(vis, mx.where(dist < r, bias, 0), neg)
        parts = [sink[:, i0:i1].transpose(0, 2, 1)[..., None].astype(q.dtype)]
        if f > lo:
            fill = neg if window else mx.array(0, dtype=q.dtype)
            parts.append(mx.broadcast_to(fill, (b, hq, nq, f - lo)))
        parts.append(near_mask.astype(q.dtype))
        if hi < s:
            parts.append(mx.broadcast_to(neg, (b, hq, nq, s - hi)))
        mask = mx.concatenate(parts, axis=-1)
        if lp_ok is not None:
            mask = mx.where(lp_ok, mask, neg)
        out = mx.fast.scaled_dot_product_attention(
            q[:, :, i0:i1], kz, vz, scale=scale, mask=mask
        )
        if qb < length:
            # A lazy graph would hold every block's mask at once (12 GiB at
            # 64K keys); evaluated block by block, one mask is alive.
            mx.eval(out)
        outs.append(out)
    return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=2)


_ROUTER_SOURCE = """
    uint row = threadgroup_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;
    constexpr uint PER = E / 32;
    float sc[PER];
    float key[PER];
    for (uint j = 0; j < PER; ++j) {
        uint e = lane + 32 * j;
        float s = 1.0f / (1.0f + metal::exp(-logits[row * E + e]));
        sc[j] = s;
        key[j] = s + bias[e];
    }
    float picked[K];
    uint chosen[K];
    float total = 0.0f;
    for (uint k = 0; k < K; ++k) {
        float best = -INFINITY;
        uint bj = 0;
        for (uint j = 0; j < PER; ++j) {
            if (key[j] > best) {
                best = key[j];
                bj = j;
            }
        }
        float top = simd_max(best);
        uint mine = (best == top) ? (lane + 32 * bj) : 0xFFFFFFFFu;
        uint win = simd_min(mine);
        float s = (lane == win % 32) ? sc[win / 32] : 0.0f;
        s = simd_sum(s);
        if (lane == win % 32) key[win / 32] = -INFINITY;
        picked[k] = s;
        chosen[k] = win;
        total += s;
    }
    if (lane == 0) {
        float norm = route_scale[0] / (total + 1e-20f);
        for (uint k = 0; k < K; ++k) {
            inds[row * K + k] = chosen[k];
            weights[row * K + k] = picked[k] * norm;
        }
    }
"""
_router_kernel = None


def route_topk(logits: mx.array, bias: mx.array, top_k: int, route_scale: float):
    """Sigmoid scores, top-k by ``score + bias``, renormalized unbiased weights.

    ``logits``: [N, E] FP32. Returns ([N, K] uint32 indices, [N, K] FP32).
    """
    global _router_kernel
    rows, experts = logits.shape
    if mx.default_device() != mx.gpu or experts % 32:
        scores = mx.sigmoid(logits)
        inds = mx.argpartition(-(scores + bias), kth=top_k - 1, axis=-1)[..., :top_k]
        w = mx.take_along_axis(scores, inds, axis=-1)
        w = w / (mx.sum(w, axis=-1, keepdims=True) + 1e-20) * route_scale
        return inds, w
    if _router_kernel is None:
        _router_kernel = mx.fast.metal_kernel(
            name="omlx_inkling2_route_topk",
            input_names=["logits", "bias", "route_scale"],
            output_names=["inds", "weights"],
            source=_ROUTER_SOURCE,
        )
    inds, weights = _router_kernel(
        inputs=[
            logits.astype(mx.float32),
            bias.astype(mx.float32),
            mx.array([route_scale], dtype=mx.float32),
        ],
        template=[("E", experts), ("K", top_k)],
        grid=(rows * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(rows, top_k), (rows, top_k)],
        output_dtypes=[mx.uint32, mx.float32],
    )
    return inds, weights
