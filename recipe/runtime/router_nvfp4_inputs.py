"""Compute Inkling's FP32 router and native NVFP4 input codes in one dispatch."""

from functools import cache
import logging

import mlx.core as mx
from omlx.patches.inkling2 import kernels, model


ROUTER = """
    const uint expert = threadgroup_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    const uint stripe = simdgroup_index_in_threadgroup;
    float total[ROWS] = {};
    // MLX's 128-output FP32 GEMV uses eight 128-column stripes per block.
    for (uint word = stripe * 32 + lane; word < WIDTH / 4; word += 256) {
        const float4 w = reinterpret_cast<const device float4*>(weight)[expert * (WIDTH / 4) + word];
        #pragma unroll
        for (uint row = 0; row < ROWS; ++row) {
            const float4 v = float4(reinterpret_cast<const device bfloat4*>(x)[row * (WIDTH / 4) + word]);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) total[row] = fma(w[j], v[j], total[row]);
        }
    }
    threadgroup float sums[ROWS][8];
    #pragma unroll
    for (uint row = 0; row < ROWS; ++row) {
        for (ushort span = 16; span > 0; span >>= 1)
            total[row] += simd_shuffle_down(total[row], span);
        if (lane == 0) sums[row][stripe] = total[row];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (stripe == 0 && lane < ROWS) {
        float s = sums[lane][0];
        #pragma unroll
        for (uint p = 1; p < 8; ++p) s += sums[lane][p];
        logits[lane * 128 + expert] = s;
    }
"""


@cache
def kernel():
    logging.getLogger(__name__).info("Initializing shared FP32 router and NVFP4 input preparation")
    original = kernels._NVFP4_INPUT
    init = "const uint row = threadgroup_position_in_grid.x;"
    assert original.count(init) == original.count("THREADS = 128;") == 1
    prepare = original.replace(init, "const uint row = threadgroup_position_in_grid.x - 128;")
    prepare = prepare.replace("THREADS = 128;", "THREADS = 256;")
    return mx.fast.metal_kernel(
        name="inkling_router_and_nvfp4_input", input_names=["x", "weight"],
        output_names=["logits", "normal", "amax"], header=kernels._NVFP4_INPUT_HEADER,
        source="if (threadgroup_position_in_grid.x >= 128) {\n" + prepare + "\n} else {\n" + ROUTER + "\n}",
    )


def combined(x, weight):
    rows, width = x.shape
    return kernel()(inputs=[x, weight], template=[("WIDTH", width), ("ROWS", rows)],
                    grid=((128 + rows) * 256, 1, 1), threadgroup=(256, 1, 1),
                    output_shapes=[(rows, 128), (rows, 1, 1, width), (rows, 1, 1, 1)],
                    output_dtypes=[mx.float32] * 3)
