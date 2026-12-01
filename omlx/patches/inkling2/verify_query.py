# SPDX-License-Identifier: Apache-2.0
"""Clip local query and relative-state rows in one verification dispatch."""

from functools import lru_cache

import mlx.core as mx

from .verify_kv import CLIP_HEADER


_SOURCE = r"""
    const uint group = thread_position_in_grid.x / 32;
    const uint lane = thread_index_in_simdgroup;
    const uint row = group / 24;
    const uint head = group % 24;
    float data[4];
    float square = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uint column = lane * 4 + i;
        const float x = float(q[row * q_strides[1] + (head * 128 + column) * q_strides[2]]);
        const float gamma = float(q_gamma[head * q_gamma_strides[0] + column * q_gamma_strides[1]]);
        data[i] = x * gamma;
        square += data[i] * data[i];
    }
    const float q_limit = l2_multiplier(simd_sum(square), q_threshold);
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        q_out[group * 128 + lane * 4 + i] = bfloat(data[i] * q_limit);
    }

    const device bfloat* r_head = r + row * r_strides[1] + head * 16 * r_strides[2];
    const device bfloat* r_scale = r_gamma + head * r_gamma_strides[0];
    // MLX reduces this 16-element row serially in one thread.
    float r_sum = 0.0f;
    if (lane == 0) {
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            const float x = float(r_head[i * r_strides[2]]) * float(r_scale[i * r_gamma_strides[1]]);
            r_sum += x * x;
        }
        r_sum = l2_multiplier(r_sum, r_threshold);
    }
    const float r_limit = simd_broadcast_first(r_sum);
    if (lane < 16) {
        const float x = float(r_head[lane * r_strides[2]]) * float(r_scale[lane * r_gamma_strides[1]]);
        r_out[group * 16 + lane] = bfloat(x * r_limit);
    }
"""


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="inkling_paired_query_clip", source=_SOURCE, header=CLIP_HEADER,
        input_names=["q", "r", "q_gamma", "r_gamma", "q_threshold", "r_threshold"],
        output_names=["q_out", "r_out"], ensure_row_contiguous=False,
    )


def clip_query_and_relative(q, r, q_gamma, r_gamma, q_threshold, r_threshold):
    rows = q.shape[1]
    return _kernel()(
        inputs=[q, r, q_gamma, r_gamma, q_threshold, r_threshold],
        grid=(32 * rows * 24, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(1, rows, 24, 128), (1, rows, 24, 16)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )
