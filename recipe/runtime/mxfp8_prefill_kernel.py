"""Sorted expert projection with FP32 8-wide SIMD matrix accumulation."""

from functools import cache
import logging
import os

import mlx.core as mx
from omlx.patches import m5_gather_qmm_nax as gather


@cache
def product_kernel(packed, mapped=False):
    input_names = ["x", "w", "tiles", "count"]
    if packed:
        input_names.extend(["scales", "lut"])
    if mapped:
        input_names.append("row_map")
    mapped_rows = """
    size_t row_offsets[MR];
    #pragma clang loop unroll(full)
    for (uint m = 0; m < MR; ++m) {
        uint sorted_row = tile.x + min(m * 8 + fm, tile.z - 1);
        row_offsets[m] = size_t(row_map[sorted_row]) * K;
    }
    """ if mapped else ""
    input_offset = "row_offsets[m]" if mapped else "size_t(tile.x + min(r,tile.z-1)) * K"
    return mx.fast.metal_kernel(
        name="inkling_mxfp8_mapped_simd" if mapped else "inkling_mxfp8_compact_simd", input_names=input_names,
        output_names=["y"], header="#include <metal_simdgroup_matrix>\n", source=r"""
    const uint tile_id = threadgroup_position_in_grid.y;
    if (tile_id >= count[0]) return;
    const uint4 tile = reinterpret_cast<const device uint4*>(tiles)[tile_id];
    const uint col = threadgroup_position_in_grid.x * (NC * 8 * GROUPS)
                   + simdgroup_index_in_threadgroup * NC * 8;
    if (col >= N) return;
    const uint lane = thread_index_in_simdgroup;
    const uint qid = lane / 4;
    const uint fm = (qid & 4) + ((lane / 2) % 4);
    const uint fn = (qid & 2) * 2 + (lane % 2) * 2;
    const auto* weights = w + size_t(tile.y) * K * N;
""" + mapped_rows + r"""
    simdgroup_float8x8 acc[MR][NC];
    #pragma clang loop unroll(full)
    for (uint m=0; m<MR; ++m) {
        #pragma clang loop unroll(full)
        for (uint n=0; n<NC; ++n) {
            acc[m][n].thread_elements()[0] = 0.0f;
            acc[m][n].thread_elements()[1] = 0.0f;
        }
    }
    for (uint k=0; k<K; k+=8) {
        simdgroup_matrix<OPERAND, 8, 8> a[MR], b[NC];
        #pragma clang loop unroll(full)
        for (uint m=0; m<MR; ++m) {
            uint r = m*8 + fm;
            const auto* ap = x + """ + input_offset + r""" + k + fn;
            a[m].thread_elements()[0] = OPERAND(ap[0]);
            a[m].thread_elements()[1] = OPERAND(ap[1]);
        }
        #pragma clang loop unroll(full)
        for (uint n=0; n<NC; ++n) {
            const auto* bp = weights + size_t(k+fm) * N + col+n*8+fn;
""" + (r"""
            const uint column = col+n*8+fn;
            const auto* scale = scales + size_t(tile.y) * (K / 32) * N;
            if constexpr (NATIVE) {
                bp = weights + size_t(column) * K + k+fm;
                scale += size_t(column) * (K/32) + k/32;
                if constexpr (TILED_CODES)
                    bp = weights + (size_t(column / 8) * (K / 8) + k / 8) * 64
                                 + fm * 8 + (column % 8);
            } else {
                scale += (k/32) * N + column;
            }
            for (uint j=0; j<2; j++) {
                const uint exp = uint(scale[NATIVE ? j*(K/32) : j]);
                const float factor = as_type<float>(exp == 0 ? 0x00400000u : exp << 23);
                const uchar code = bp[NATIVE && !TILED_CODES ? j*K : j];
                float value;
                if constexpr (BIT_DECODE) {
                    const ushort mag = code & 127;
                    const ushort sign = ushort(code & 128) << 8;
                    const ushort bits = (mag << 7) | (((mag + 1) >> 7) << 14) | sign;
                    value = float(as_type<half>(bits) * 256.0h);
                } else {
                    value = lut[code];
                }
                b[n].thread_elements()[j] = OPERAND(value * factor);
            }
""" if packed else r"""
            b[n].thread_elements()[0] = OPERAND(bp[0]);
            b[n].thread_elements()[1] = OPERAND(bp[1]);
""") + r"""
        }
        #pragma clang loop unroll(full)
        for (uint m=0; m<MR; ++m) {
            #pragma clang loop unroll(full)
            for (uint n=0; n<NC; ++n)
                simdgroup_multiply_accumulate(acc[m][n],a[m],b[n],acc[m][n]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint m=0; m<MR; ++m) {
        const uint r=m*8+fm;
        if (r < tile.z) {
            #pragma clang loop unroll(full)
            for (uint n=0; n<NC; ++n) {
                device OUT* dst=y+size_t(tile.x+r)*N+col+n*8+fn;
                dst[0]=OUT(acc[m][n].thread_elements()[0]);
                dst[1]=OUT(acc[m][n].thread_elements()[1]);
            }
        }
    }
""")


def compact_product(
    x, w, idx, mr, nc, *, output=mx.float32, scales=None, lut=None,
    native=False, operand=mx.float32, bit_decode=False, row_map=None, tiled_codes=False,
):
    """Multiply sorted routes in row tiles that each belong to one expert."""
    rows = idx.size
    if native:
        experts, columns, width = w.shape
    else:
        experts, width, columns = w.shape
    tile_rows = mr * 8
    groups = 4
    assert width % 8 == 0 and columns % (nc * 8) == 0
    max_tiles = (rows + tile_rows - 1) // tile_rows + experts
    tiles, count = gather._get_kernel("scan")(
        inputs=[idx, mx.array([rows, experts, max_tiles], dtype=mx.int32)],
        template=[("BM", tile_rows), ("MAXE", gather._MAX_EXPERTS)],
        grid=(1024, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(max_tiles * 4,), (1,)],
        output_dtypes=[mx.uint32, mx.uint32],
    )
    tile_columns = groups * 8 * nc
    column_groups = (columns + tile_columns - 1) // tile_columns
    inputs = [x, w, tiles, count]
    if scales is not None:
        inputs.extend([scales, lut])
    if row_map is not None:
        inputs.append(row_map)
    kernel = product_kernel(scales is not None, row_map is not None)
    return kernel(
        inputs=inputs,
        template=[("K", width), ("N", columns), ("MR", mr), ("NC", nc),
                  ("GROUPS", groups), ("OUT", output), ("NATIVE", native),
                  ("OPERAND", operand), ("BIT_DECODE", bit_decode), ("TILED_CODES", tiled_codes)],
        grid=(column_groups * 32 * groups, max_tiles, 1),
        threadgroup=(32 * groups, 1, 1),
        output_shapes=[(rows, 1, columns)],
        output_dtypes=[output],
    )[0]


@cache
def fp8_lookup():
    logging.getLogger(__name__).info("Initializing native MXFP8 SIMD prefill lookup")
    return mx.from_fp8(mx.arange(256, dtype=mx.uint8), dtype=mx.float32)


def pack_codes(codes):
    """Lay each 8x8 (input, output) fragment in one 64-byte tile."""
    experts, channels, width = codes.shape
    tiles = codes.reshape(experts, channels // 8, 8, width // 8, 8)
    return mx.contiguous(tiles.transpose(0, 1, 3, 4, 2)).reshape(codes.shape)


def native_product(proj, rows, indices, row_map=None):
    codes = proj.weight.view(mx.uint8)
    tiled = rows.shape[-1] == 1152 and os.environ.get("INKLING_TILED_MXFP8_DOWN") == "1"
    if tiled:
        cached = getattr(proj, "_tiled_prefill_codes", None)
        if cached is None:
            cached = pack_codes(codes)
            object.__setattr__(proj, "_tiled_prefill_codes", cached)
        codes = cached
    return compact_product(rows, codes, indices, 4, 4,
                           output=mx.bfloat16, scales=proj.scales, lut=fp8_lookup(),
                           native=True, row_map=row_map, tiled_codes=tiled)
