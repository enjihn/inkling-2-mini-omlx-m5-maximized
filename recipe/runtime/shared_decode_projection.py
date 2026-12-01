"""Reuse BF16 dense weights across verify rows with singleton GEMV arithmetic."""

from functools import lru_cache

import mlx.core as mx


# Preserve MLX 0.32.4's non-transposed GEMV sequence, with 4 scalars per
# lane per iteration and the same explicit SIMD shuffle-down reduction.
DOT_PRODUCT = r"""
    const uint lane = thread_index_in_simdgroup;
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
        if (lane == 0) y[row * columns + channel] = bfloat(sums[row]);
    }
"""


SOURCE = """
    const uint channel = thread_position_in_grid.x / 32;
    const uint columns = N;
    if (channel >= columns) return;
""" + DOT_PRODUCT


@lru_cache(maxsize=1)
def make_global_input_kernel():
    # Select a projection by output channel. Each simdgroup reads one weight
    # row and one of the three normalized residual inputs.
    prefix = """
        const uint output = thread_position_in_grid.x / 32;
        if (output >= Q + 2 * KV) return;
        const bool query = output < Q;
        const bool value = output >= Q + KV;
        const uint channel = query ? output : output - (value ? Q + KV : Q);
        const uint columns = query ? Q : KV;
        const auto* x = query ? xq : (value ? xv : xk);
        const auto* weight = query ? wq : (value ? wv : wk);
        auto* y = query ? q : (value ? v : k);
    """
    return mx.fast.metal_kernel(
        name="inkling_shared_global_qkv", input_names=["xq", "xk", "xv", "wq", "wk", "wv"],
        output_names=["q", "k", "v"], source=prefix + DOT_PRODUCT,
    )


def shared_global_inputs(xq, xk, xv, wq, wk, wv):
    rows = xq.shape[1]
    q, width = wq.shape
    kv = wk.shape[0]
    return make_global_input_kernel()(
        inputs=[xq, xk, xv, wq, wk, wv],
        template=[("ROWS", rows), ("K", width), ("Q", q), ("KV", kv)],
        grid=(32 * (q + 2 * kv), 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(1, rows, n) for n in (q, kv, kv)], output_dtypes=[mx.bfloat16] * 3,
    )


@lru_cache(maxsize=1)
def make_kernel():
    return mx.fast.metal_kernel(
        name="inkling_shared_dense_verify", input_names=["x", "weight"],
        output_names=["y"], source=SOURCE,
    )


def shared_decode_projection(x, weight):
    rows = x.shape[1]
    n, k = weight.shape
    return make_kernel()(
        inputs=[x, weight],
        template=[("ROWS", rows), ("K", k), ("N", n)],
        grid=(((n + 3) // 4) * 128, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(1, rows, n)], output_dtypes=[mx.bfloat16],
    )[0]
