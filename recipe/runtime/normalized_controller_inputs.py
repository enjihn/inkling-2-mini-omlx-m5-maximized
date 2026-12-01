# SPDX-License-Identifier: Apache-2.0
"""Prepare BF16-rounded Inkling controller inputs in a single Metal dispatch.

Adapted from loop_message_inputs in jundot/omlx v0.8.4, PR #5557.
Inputs are strided [controller, batch=1, row, feature] views. The output
keeps the FP32 layout used by the recipe's existing down projection.
"""
from functools import cache
import mlx.core as mx

_RMS_HEADER = r"""
inline float omlx_inkling2_rms_inv(
    float acc,
    threadgroup float* local_sums,
    threadgroup float* inv_mean,
    uint lane,
    uint sg,
    float width,
    float eps) {
    acc = simd_sum(acc);
    if (sg == 0) {
        local_sums[lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        local_sums[sg] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        acc = simd_sum(local_sums[lane]);
        if (lane == 0) {
            inv_mean[0] = metal::precise::rsqrt(acc / width + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return inv_mean[0];
}
"""

_SOURCE = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row = threadgroup_position_in_grid.x;
    const uint j = threadgroup_position_in_grid.y;
    const uint i = j / 2;
    constexpr int width = H;
    constexpr uint rows = ROWS;
    const bool input = (j % 2 == 0);
    const device float* src = input
        ? x + i * x_strides[0] + row * x_strides[2]
        : m + i * m_strides[0] + row * m_strides[2];
    const long stride = input ? x_strides[3] : m_strides[3];
    threadgroup float local_sums[32];
    threadgroup float inv_mean[1];
    float xv[4];
    float acc = 0.0f;
    if (tid < TGR) {
        for (uint e = 0; e < 4; ++e) {
            const uint h = tid * 4 + e;
            xv[e] = h < H ? src[h * stride] : 0.0f;
            acc = metal::fma(xv[e], xv[e], acc);
        }
    }
    const float inv = omlx_inkling2_rms_inv(acc, local_sums, inv_mean, lane, sg, width, 1e-6f);
    if (tid < TGR) {
        device float* dst = z + ((size_t)j * rows + row) * H;
        for (uint e = 0; e < 4; ++e) {
            const uint h = tid * 4 + e;
            if (h < H) {
                const float u = 1.0f * (xv[e] * inv);
                dst[h] = float(bfloat16_t(u));
            }
        }
    }
"""


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="inkling_prefill_controller_inputs",
        input_names=["x", "m"],
        output_names=["z"],
        source=_SOURCE,
        header=_RMS_HEADER,
        ensure_row_contiguous=False,
    )


def normalized_inputs(x, message):
    controllers, _, rows, width = message.shape
    threads = ((width + 127) // 128) * 32
    return _kernel()(
        inputs=[x, message],
        template=[("H", width), ("ROWS", rows), ("TGR", threads)],
        grid=(rows * threads, 2 * controllers, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(2 * controllers, rows, width)],
        output_dtypes=[mx.float32],
    )[0]

_LOW_SOURCE = r"""
    const uint idx = thread_position_in_grid.x;
    const uint n = low_shape[0] / 2;
    const uint per = low_shape[1] * low_shape[2];
    if (idx >= n * per) {
        return;
    }
    const uint i = idx / per;
    const uint rest = idx % per;
    const float a0 = low[(size_t)(2 * i) * per + rest] + 0.0f;
    const float a1 = low[(size_t)(2 * i + 1) * per + rest] + 0.0f;
    const float s = a1 + a0;
    out[idx] = float(bfloat16_t(s));
"""

@cache
def _low_kernel():
    return mx.fast.metal_kernel(
        name="inkling_prefill_controller_low", input_names=["low"],
        output_names=["out"], source=_LOW_SOURCE,
    )


def rounded_low(low):
    halves, rows, rank = low.shape
    count = halves // 2 * rows * rank
    return _low_kernel()(
        inputs=[low], grid=(count, 1, 1), threadgroup=(min(256, count), 1, 1),
        output_shapes=[(halves // 2, rows, rank)], output_dtypes=[mx.float32],
    )[0]
