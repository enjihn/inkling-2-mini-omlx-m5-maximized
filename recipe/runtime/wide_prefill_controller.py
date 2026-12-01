"""FP32 gain and forget projection for wide Inkling prompt chunks."""
from contextvars import ContextVar
from functools import cache
import logging

import mlx.core as mx

fresh_controller_prefill = ContextVar("fresh_controller_prefill", default=False)

# Each SIMD group covers 16 rows and 16 output features. The two projections
# share the 64-wide input tile. Each accumulator retains its own FP32 order.
_PRODUCT = r"""
    uint lane = thread_index_in_simdgroup;
    uint quadrant = lane / 4;
    uint rm = (quadrant & 4) + (lane / 2) % 4;
    uint cn = (quadrant & 2) * 2 + (lane % 2) * 2;
    uint group = threadgroup_position_in_grid.z;
    uint row0 = threadgroup_position_in_grid.y * MR * 8;
    uint feature0 = (threadgroup_position_in_grid.x * 4
                     + simdgroup_index_in_threadgroup) * NC * 8;
    if (feature0 >= WIDTH) return;
    simdgroup_float8x8 gain[MR][NC], forget[MR][NC];
    #pragma unroll
    for (uint i=0; i<MR; ++i) {
        #pragma unroll
        for (uint j=0; j<NC; ++j) {
            gain[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
            forget[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        }
    }
    #pragma unroll
    for (uint kk=0; kk<64; kk+=8) {
        simdgroup_float8x8 a[MR], g[NC], f[NC];
        #pragma unroll
        for (uint i=0; i<MR; ++i) {
            const uint row = min(row0 + 8*i + rm, uint(ROWS-1));
            const auto offset = group*low_strides[0] + row*low_strides[1] + (kk+cn)*low_strides[2];
            a[i].thread_elements()[0] = low[offset];
            a[i].thread_elements()[1] = low[offset+low_strides[2]];
        }
        #pragma unroll
        for (uint j=0; j<NC; ++j) {
            const auto feature = feature0 + 8*j + cn;
            const auto offset = group*w_strides[0] + (kk+rm)*w_strides[1] + feature*w_strides[2];
            const auto other = offset + WIDTH*w_strides[2];
            g[j].thread_elements()[0] = w[offset];
            g[j].thread_elements()[1] = w[offset+w_strides[2]];
            f[j].thread_elements()[0] = w[other];
            f[j].thread_elements()[1] = w[other+w_strides[2]];
        }
        #pragma unroll
        for (uint i=0; i<MR; ++i) {
            #pragma unroll
            for (uint j=0; j<NC; ++j) {
                simdgroup_multiply_accumulate(gain[i][j],a[i],g[j],gain[i][j]);
                simdgroup_multiply_accumulate(forget[i][j],a[i],f[j],forget[i][j]);
            }
        }
    }
    #pragma unroll
    for (uint i=0; i<MR; ++i) {
        uint row = row0 + 8*i + rm;
        if (row < ROWS) {
            #pragma unroll
            for (uint j=0; j<NC; ++j) {
                #pragma unroll
                for (uint c=0; c<2; ++c) {
                    uint feature = feature0 + 8*j + cn + c;
                    auto ix = group*x_strides[0]+row*x_strides[2]+feature*x_strides[3];
                    auto im = group*msg_strides[0]+row*msg_strides[2]+feature*msg_strides[3];
                    const float retained = (1.0f - precise::tanh(forget[i][j].thread_elements()[c])) * float(x[ix]);
                    const float added = precise::tanh(gain[i][j].thread_elements()[c]) * float(msg[im]);
                    out[(group*ROWS + row)*WIDTH + feature] = retained + added;
                }
            }
        }
    }
"""


@cache
def _kernel():
    logging.getLogger(__name__).info("Using fused FP32 prefill controller")
    return mx.fast.metal_kernel(
        name="inkling_wide_controller_gain_and_mix",
        input_names=["low", "w", "x", "msg"],
        output_names=["out"],
        source=_PRODUCT,
        header="#include <metal_simdgroup_matrix>\n#pragma clang fp contract(off)\n",
        ensure_row_contiguous=False,
    )


def mix(low, weights, x, message):
    controllers, _, rows, width = x.shape
    return _kernel()(
        inputs=[low, weights, x, message],
        template=[("ROWS", rows), ("WIDTH", width), ("MR", 2), ("NC", 2)],
        grid=(width // 64 * 128, (rows + 15) // 16, controllers),
        threadgroup=(128, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[mx.float32],
    )[0]
