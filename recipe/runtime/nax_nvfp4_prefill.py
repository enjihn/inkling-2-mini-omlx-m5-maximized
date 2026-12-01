"""Compare sorted NVFP4 tensor-unit prefill with the official MLX projection."""

from functools import cache
import os

import mlx.core as mx

from omlx.patches import m5_gather_qmm_nax as nax
from omlx.patches.inkling2 import kernels, model as inkling, vlm
from unique_nvfp4_prefill import project_experts


_FUSED_PREFILL = os.environ.get("INKLING_FUSED_PREFILL") == "1"
_COMPACT_PREFILL_GATE = os.environ.get("INKLING_COMPACT_PREFILL_GATE") == "1"


@cache
def wide_input_kernel(compact=False):
    source = kernels._NVFP4_INPUT
    if compact:
        store = "normal[base + column] = error4 < error6 ? value4 : value6;"
        if source.count(store) != 1:
            raise RuntimeError("The NVFP4 activation store has changed")
        source = source.replace(store, "normal[base + column] = bfloat(error4 < error6 ? value4 : value6);")
    return mx.fast.metal_kernel(
        name="inkling_compact_prefill_gate_input" if compact else "inkling_nvfp4_wide_input",
        input_names=["x"], output_names=["normal", "amax"],
        source=source, header=kernels._NVFP4_INPUT_HEADER,
    )


def supports_wide_down_input(x):
    return (x.shape[-1] == 1152 and x.size > 128 * 1152
            and x.dtype == mx.bfloat16 and mx.default_device() == mx.gpu)


def wide_nvfp4_input(x, *, compact=False):
    """Run the source-precision preparation shader over all supplied rows."""
    width = x.shape[-1]
    rows = x.size // width
    normal, amax = wide_input_kernel(compact)(
        inputs=[x], template=[("WIDTH", width)],
        grid=(rows * 128, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[x.shape, (*x.shape[:-1], 1)],
        output_dtypes=[mx.bfloat16 if compact else mx.float32, mx.float32],
    )
    return normal, amax


def fp32_store_header():
    """Keep the existing NAX loader and matrix loop, widening only the store."""
    header = nax._MM_HEADER
    for name in ("gather_seg", "gather_db"):
        old = f"bool SPLIT = false>\nMETAL_FUNC void {name}("
        new = f"bool SPLIT = false, typename Output = T>\nMETAL_FUNC void {name}("
        before, delimiter, tail = header.partition(old)
        if not delimiter:
            raise RuntimeError(f"The installed NAX header changed the {name} template")
        tail = tail.replace("device T* y,", "device Output* y,", 1)
        if name == "gather_db":
            tail = tail.replace("device T* yb =", "device Output* yb =", 1)
        header = before + new + tail
    return header


def fp32_store_source():
    source = nax._FP_SOURCE.replace("x, tiles,", "x, row_map,")
    source = source.replace("gather_db<T, Q, G>", "gather_db<T, Q, G, 0, MAP, false, float>")
    return source.replace(
        "gather_seg<T, Q, G, ALIGN_N, ALIGN_K>",
        "gather_seg<T, Q, G, ALIGN_N, ALIGN_K, 0, MAP, false, float>",
    )


@cache
def make_kernel():
    mlx_header = nax._read_mlx_headers(nax._MLX_MM_HEADERS)
    if mlx_header is None:
        raise RuntimeError("MLX tensor-unit headers are missing")
    return mx.fast.metal_kernel(
        name="inkling_nvfp4_sorted_nax_fp32",
        input_names=["x", "w", "scales", "tiles", "tile_count", "params", "row_map"],
        output_names=["y"], source=fp32_store_source(), header=mlx_header + fp32_store_header(),
    )


_SCALE_ACCUMULATORS = r"""
template <typename DTile>
METAL_FUNC void scale_accumulators(
    thread DTile& tile, const device float* scale, const int rows) {
  const short2 sc = BaseNAXFrag::get_coord();
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < DTile::kTileRows; ++i) {
    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < BaseNAXFrag::kElemRows; ++h) {
      const int row = i * BaseNAXFrag::kFragRows +
          h * BaseNAXFrag::kElemRowsJump + sc.y;
      if (row < rows) {
        const float outer = scale[row];
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < DTile::kTileCols; ++j) {
          STEEL_PRAGMA_UNROLL
          for (short c = 0; c < BaseNAXFrag::kElemCols; ++c) {
            tile.frag_at(i, j)[h * BaseNAXFrag::kElemCols + c] *= outer;
          }
        }
      }
    }
  }
}

"""


@cache
def make_scaled_store_kernel():
    """Apply the original FP32 row scale before the existing BF16 store."""
    mlx_header = nax._read_mlx_headers(nax._MLX_MM_HEADERS)
    if mlx_header is None:
        raise RuntimeError("MLX tensor-unit headers are missing")
    header = nax._MM_HEADER
    edits = (
        ("// seg: mlx's segmented", _SCALE_ACCUMULATORS + "// seg: mlx's segmented", 1),
        ("const ActArgs<T> args = ActArgs<T>{}) {",
         "const device float* outer, const ActArgs<T> args = ActArgs<T>{}) {", 2),
        ("    if constexpr (kPair) {\n      if (sg_active)",
         "    if (!kPair && sg_active) {\n"
         "      scale_accumulators(Dtile, outer + row_start + tm, sgp_sm);\n"
         "    }\n    if constexpr (kPair) {\n      if (sg_active)", 1),
        ("  if constexpr (kPair) {\n    if (rows > 0)",
         "  if (!kPair && rows > 0) {\n"
         "    scale_accumulators(D, outer + row_start + m0, rows);\n"
         "  }\n  if constexpr (kPair) {\n    if (rows > 0)", 1),
    )
    for old, new, count in edits:
        if header.count(old) != count:
            raise RuntimeError(f"The NAX store insertion point changed: {old}")
        header = header.replace(old, new)
    source = nax._NVFP4_F32_SOURCE.replace(", MAP, false, float>", ", MAP, false, T>")
    source = source.replace("thread_index_in_simdgroup);", "thread_index_in_simdgroup, outer);")
    return mx.fast.metal_kernel(
        name="inkling_nvfp4_sorted_nax_scaled_store",
        input_names=["x", "w", "scales", "tiles", "tile_count", "params", "row_map", "outer"],
        output_names=["y"], source=source, header=mlx_header + header,
    )


@cache
def make_mapped_scaled_store_kernel():
    """Keep one prepared activation per token while scaling each routed result."""
    mlx_header = nax._read_mlx_headers(nax._MLX_MM_HEADERS)
    if mlx_header is None:
        raise RuntimeError("MLX tensor-unit headers are missing")
    source = nax._MM_SOURCE_TMPL.format(
        q_type="using Q = omlx_gqmm::Fp4Q<GS>;",
        q_init="Q q{scales};",
        db_tail=", 0, MAP, false, T, true",
        seg_tail=", 0, MAP, false, T, true",
        row_map="row_map",
        store_tail=", omlx_gqmm::ActArgs<T>{}, outer",
    )
    return mx.fast.metal_kernel(
        name="inkling_nvfp4_mapped_scaled_store",
        input_names=["x", "w", "scales", "tiles", "tile_count", "params", "row_map", "outer"],
        output_names=["y"], source=source, header=mlx_header + nax._MM_HEADER,
    )


def project(kernel, bank, x, indices, row_map=None, *, outer=None, plan=None):
    """Return FP32 accumulators or scaled BF16 output for the fused store."""
    rows, width = indices.size, x.shape[-1]
    experts, columns = bank.weight.shape[:2]
    if plan is None:
        plan = nax._plan(rows, experts, width, columns)
    tile_rows = plan.bm
    max_tiles = (rows + tile_rows - 1) // tile_rows + min(experts, rows)
    tiles, count = nax._get_kernel("scan")(
        inputs=[indices, mx.array([rows, experts, max_tiles], dtype=mx.int32)],
        template=[("BM", tile_rows), ("MAXE", nax._MAX_EXPERTS)],
        grid=(1024, 1, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(max_tiles * 4,), (1,)],
        output_dtypes=[mx.uint32, mx.uint32],
    )
    column_tiles = (columns + nax._BN - 1) // nax._BN
    grid = (column_tiles, max_tiles)
    if plan.gx:
        grid = (plan.gx, ((max_tiles + plan.gx - 1) // plan.gx) * column_tiles)
    inputs = [x, bank.weight, bank.scales, tiles, count,
              mx.array([columns, width], dtype=mx.int32), indices if row_map is None else row_map]
    if outer is not None:
        inputs.append(outer)
    return kernel(
        inputs=inputs,
        template=[("T", x.dtype), ("GS", bank.group_size), ("MAP", row_map is not None),
                  ("SCHED", int(plan.sched)), ("ALIGN_N", columns % nax._BN == 0),
                  ("ALIGN_K", width % plan.bk == 0), ("BM", tile_rows),
                  ("BK", plan.bk), ("GX", plan.gx), ("PAD", plan.pad)],
        grid=(grid[0] * 32, grid[1] * nax._WN, tile_rows // 32),
        threadgroup=(32, nax._WN, tile_rows // 32),
        output_shapes=[(rows, 1, columns)],
        output_dtypes=[mx.float32 if outer is None else x.dtype],
    )[0]


def fused_prefill_gate(bank, x, indices, sorted_indices, *, input_rows=None):
    """Prepare each native gate input once and scale before its BF16 store."""
    if (
        not sorted_indices or input_rows is None or indices.size < 2048
        or bank.mode != "nvfp4" or not bank._nax_prefill or not bank._fused_nvfp4
        or x.dtype != mx.bfloat16 or x.shape[-1] != 2304
        or bank.weight.shape != (128, 2304, 288) or mx.default_device() != mx.gpu
    ):
        return None
    compact = _COMPACT_PREFILL_GATE or (_FUSED_PREFILL and x.size // x.shape[-1] in (2047, 2048))
    normal, amax = wide_nvfp4_input(x, compact=compact)
    outer = (amax[input_rows] * bank.post_scale(indices)[..., None, None]) * (1.0 / 1536.0)
    return project(make_mapped_scaled_store_kernel(), bank, normal.astype(mx.bfloat16),
                   indices, row_map=input_rows, outer=outer)


def project_experts_nax(experts, x, indices, weights, *, sort=None):
    """Opt into the tensor-unit path for the source checkpoint's wide NVFP4 rows."""
    accumulator = None
    if (
        mx.default_device() == mx.gpu and os.environ.get("MLX_ENABLE_TF32") == "0"
        and x.dtype == mx.bfloat16 and x.shape[-1] == 2304
        and experts.w13.weight.shape[:2] == experts.w2.weight.shape[:2] == (128, 2304)
    ):
        def accumulator(bank, compact, routed, row_map):
            return project(make_kernel(), bank, compact, routed, row_map)
    return project_experts(experts, x, indices, weights, sort=sort, accumulator=accumulator)


def sparse_verify_projection(
    bank, x, indices, sorted_indices, *, input_rows=None, wide_routes=(192,),
):
    """Apply the faster measured sparse tile only to matching verifier shapes."""
    if (
        bank.mode != "nvfp4" or not bank._fused_nvfp4 or not sorted_indices
        or x.dtype != mx.bfloat16 or bank.weight.shape[:2] != (128, 2304)
    ):
        return None
    width = x.shape[-1]
    if indices.size == 64 and width == 1152:
        tile_rows = 32
    elif indices.size in wide_routes and width in (1152, 2304):
        tile_rows = 64
    else:
        return None
    normal, amax = kernels.nvfp4_gather_input_fused(x)
    plan = nax.Plan(nax._SCHED_DB, tile_rows, 64, 0, 0)
    accum = nax._launch(
        normal.astype(mx.bfloat16), bank.weight, bank.scales, None,
        indices, 16, 4, "nvfp4", plan, None, row_map=input_rows, fp32_output=True,
    )
    if accum is None:
        raise RuntimeError("The sparse NAX projection did not launch")
    if input_rows is not None:
        amax = amax[input_rows]
    outer = (amax * bank.post_scale(indices)[..., None, None]) * (1.0 / 1536.0)
    return (accum * outer).astype(mx.bfloat16)
