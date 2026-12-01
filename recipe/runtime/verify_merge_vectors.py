"""Compare exact SIMD and threadgroup reductions of the 64 attention partials."""

from functools import cache
import logging

import mlx.core as mx


SOURCE = """
    // Each SIMD group produces four adjacent output channels. A lane
    // combines its two partials before the same 32-lane sum as MLX.
    const uint head = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const uint local = simdgroup_index_in_threadgroup;
    const uint tile_start = threadgroup_position_in_grid.z * GROUPS;
    const uint group = local + tile_start;
    const uint base = (head * ROWS + row) * 64;
    const uint dst = (head * ROWS + row) * 32 + group;
    if (row == 3 && !keep[0]) {
        if (lane == 0) reinterpret_cast<device bfloat4*>(y)[dst] = bfloat4(0);
        return;
    }
    const float maximum = simd_max(max(maxes[base + lane], maxes[base + lane + 32]));
    float norm = 0.0f;
    float4 output = 0.0f;
    #pragma unroll
    for (uint pass = 0; pass < 2; ++pass) {
        const uint start = base + pass * 32;
        const float lane_factor = fast::exp(maxes[start + lane] - maximum);
        norm += lane_factor * sums[start + lane];
        const uint part = TRANSPOSE ? (lane / GROUPS) * GROUPS + local : lane;
        const uint column = TRANSPOSE ? tile_start + lane % GROUPS : group;
        const uint index = (start + part) * 32 + column;
        const float factor = TRANSPOSE ? simd_shuffle(lane_factor, ushort(part)) : lane_factor;
        output += factor * float4(reinterpret_cast<const device bfloat4*>(partials)[index]);
    }
    norm = simd_sum(norm);
    if constexpr (TRANSPOSE) {
        // Coalesced reads span GROUPS channel packets. Swap channels
        // and partitions here so the final reduction retains its order.
        threadgroup float4 tile[GROUPS * 32];
        tile[(lane % GROUPS) * 32 + (lane / GROUPS) * GROUPS + local] = output;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        output = tile[local * 32 + lane];
    }
    output = simd_sum(output);
    if (lane == 0) reinterpret_cast<device bfloat4*>(y)[dst] = bfloat4(norm == 0 ? output : output / norm);
"""


@cache
def kernel():
    logging.getLogger(__name__).info("Initializing vector attention partial merge")
    return mx.fast.metal_kernel(name="inkling_merge_vector_partials", input_names=["partials", "sums", "maxes", "keep"],
                                output_names=["y"], source=SOURCE)


def merge(parts, shape, dtype, *, keep_fourth=None, transpose=True, groups=32):
    _, heads, rows, dim = shape
    assert dim == 128 and groups in (4, 8, 32)
    keep = keep_fourth if keep_fourth is not None else mx.array([True])
    return kernel()(inputs=[*parts, keep], template=[("ROWS", rows), ("TRANSPOSE", transpose), ("GROUPS", groups)],
                    grid=(heads * groups * 32, rows, 32 // groups), threadgroup=(groups * 32, 1, 1),
                    output_shapes=[shape], output_dtypes=[dtype])[0]
