"""Apply Inkling's relative bias inside the installed MLX 0.32.4 NAX attention."""

from functools import cache
import logging
import re

import mlx.core as mx
from omlx.patches.m5_gather_qmm_nax import _read_mlx_headers


BIAS = """
    STEEL_PRAGMA_UNROLL
    for (short ik = 0; ik < TK; ++ik) {
      thread auto& scores = Stile.frag_at(0, ik);
      STEEL_PRAGMA_UNROLL
      for (short ii = 0; ii < stile_t::kFragThrRows; ++ii) {
        const int row = tid.x * BQ + tm + ii * stile_t::kFragRowsJump + sm;
        if (row >= qlen) continue;
        const int profile = row * 24 + tid.y;
        STEEL_PRAGMA_UNROLL
        for (short jj = 0; jj < stile_t::kFragThrCols; ++jj) {
          const int col = kb * BK + ik * kU + sn + jj;
          if (col >= klen) continue;
          const int distance = klen - qlen + row - col;
          float bias = 0.0f;
          if (col == 0) bias = float(sink[profile]);
          else if (distance < 0) bias = -INFINITY;
          else if (distance < 1024) bias = float(rel[profile * 1024 + distance]);
          scores[ii * stile_t::kFragThrCols + jj] += M_LOG2E_F * bias;
        }
      }
    }
"""


def _virtual_sink_source(body):
    """Put zero in the first K/V fragment row and read subsequent rows from KVCache."""
    for bank, array in (("K", "keys"), ("V", "values")):
        # Logical column zero is the sink. The second tile starts at real row 31.
        advance = f"{bank} += BK * int(params->{bank}_strides[2]);"
        load = f"if (!align_K && is_last_k) {{\n            {bank}tile.load_rows("
        assert body.count(advance) == body.count(load) == 1
        body = body.replace(advance, advance.replace("BK *", "(kb == 0 ? BK - 1 : BK) *"))
        body = body.replace(load, f"""if (kb == 0 || {array}_strides[3] != 1) {{
            using tile_t = decltype({bank}tile);
            STEEL_PRAGMA_UNROLL
            for (short ir = 0; ir < tile_t::kTileRows; ++ir) {{
              STEEL_PRAGMA_UNROLL
              for (short ic = 0; ic < tile_t::kTileCols; ++ic) {{
                thread auto& frag = {bank}tile.frag_at(ir, ic);
                STEEL_PRAGMA_UNROLL
                for (short ii = 0; ii < tile_t::kFragThrRows; ++ii) {{
                  int row = (ik + ir) * kU + sm + ii * tile_t::kFragRowsJump;
                  bool valid = (kb != 0 || row != 0) && (align_K || !is_last_k || row < lim_rows_k);
                  STEEL_PRAGMA_UNROLL
                  for (short jj = 0; jj < tile_t::kFragThrCols; ++jj) {{
                    int col = (id + ic) * kU + sn + jj;
                    frag[ii * tile_t::kFragThrCols + jj] = valid
                        ? {bank}[(row - int(kb == 0)) * int({array}_strides[2]) + col * int({array}_strides[3])]
                        : T(0);
                  }}
                }}
              }}
            }}
          }} else """ + load)
    return body


@cache
def kernel(preload_query=False, split_sink=False, virtual_sink=False, stagger_query_loads=False):
    logging.getLogger(__name__).info("Initializing Inkling NAX global prefill with inline bias")
    path = "mlx/backend/metal/kernels/steel/attn/kernels/steel_attention_nax.h"
    source = _read_mlx_headers((path,))
    constants = source.index("constant bool align_Q [[function_constant")
    helpers = source.index("template <typename T>\nstruct TransformScale", constants)
    signature = source.index("// clang-format off\ntemplate <", helpers)
    header = source[:constants] + source[helpers:signature]
    body = source.split("uint3 lid [[thread_position_in_threadgroup]]) { // clang-format on", 1)[1]
    body = body.split("\n}\n", 1)[0]
    begin = body.index("    // Other masking as needed")
    end = body.index("    // Do softmax", begin)
    # For an old key block every live score has zero bias. The first
    # block still carries the sink. A wholly future block has zero mass.
    bias = ("if (!SKIP_EMPTY || kb == 0 || klen-qlen + int(tid.x)*BQ "
            "- ((kb+1)*BK-1) < 1024) {\n" + BIAS + "\n}\n")
    body = body[:begin] + bias + body[end:]
    limit = "int kb_lim = params->NK;"
    assert body.count(limit) == 1
    body = body.replace(limit, limit + """
        if constexpr (SKIP_EMPTY)
            kb_lim = (klen-qlen + min(qlen, int(tid.x+1)*BQ) + BK-1) / BK;
    """)
    if stagger_query_loads:
        # Keep the same QK fragments and accumulation order. Stagger loads
        # so the compiler does not keep all eight fragments live at once.
        loop = "#pragma clang loop unroll_count(4)\n        for (short id = 0; id < TD; id++) {"
        assert body.count(loop) == 1
        body = body.replace(loop, """#pragma clang loop unroll_count(8)
        for (short id = 0; id < TD; id++) {
          if (id == 4) {
            simdgroup_barrier(mem_flags::mem_none);
          }""")
    if preload_query:
        # With TQ == 1 each SIMD group's query fragments are reused for
        # every key block. Keep their original BF16 values across the loop.
        begin = body.index("          if (!align_Q && is_last_q)")
        end = body.index("          if (!align_K && is_last_k)", begin)
        body = body[:begin] + body[end:]
        body = body.replace("NAXTile<T, 1, 1> Qtile;", "")
        body = body.replace("Qtile.frag_at(0, 0)", "query_tiles[id].frag_at(0, 0)")
        begin = body.index("  // Loop over KV seq length")
        body = body[:begin] + """
            NAXTile<T, 1, 1> query_tiles[TD];
            STEEL_PRAGMA_UNROLL
            for (short id = 0; id < TD; ++id) {
                if (!align_Q && is_last_q)
                    query_tiles[id].load_rows(Q + id*kU, int(params->Q_strides[2]), lim_rows_q);
                else
                    query_tiles[id].load(Q + id*kU, int(params->Q_strides[2]));
            }
        """ + body[begin:]
    # The synthetic sink stays in key slot zero, as in the serving reference.
    for unused in ("save_lse", "has_mask", "has_sinks", "save_lse && sn == 0"):
        body = re.sub(r"  if \(" + re.escape(unused) + r"\) \{.*?\n  \}", "", body,
                      flags=re.DOTALL)
    body = body.replace("make_uniform(params->scale)", "make_uniform(float(0.08838834764831845f))")
    fields = dict(NK="((klen+31)/32)", NK_aligned="(klen/32)", NQ_aligned="(qlen/BQ)",
                  qL_rem="(qlen%BQ)", kL_rem="(klen%32)", qL_off="(klen-qlen)",
                  qL="qlen", kL="klen", gqa_factor="3")
    # Pass the native kernel the contiguous singleton strides produced by
    # metal_kernel, and its usual block counts for 64-query, 32-key tiles.
    if virtual_sink:
        body = _virtual_sink_source(body)
    for name, length in (("Q", "qlen"), ("K", "klen"), ("V", "klen"), ("O", "qlen")):
        strides = ("0", f"(128 * {length})", "128")
        if virtual_sink and name in ("K", "V"):
            bank = "keys" if name == "K" else "values"
            strides = tuple(f"{bank}_strides[{i}]" for i in range(3))
        for idx, stride in enumerate(strides):
            body = body.replace(f"params->{name}_strides[{idx}]", stride)
    body = re.sub(r"params->(\w+)", lambda match: fields[match[1]], body)
    declarations = """
        using T=bfloat; using AccumType=float;
        constexpr int WM=QUERY_WARPS, BQ=16*WM, BK=32, BD=128, BV=128, WN=1;
        constexpr bool do_causal=false;
        const int qlen=queries_shape[2], klen=keys_shape[2];
        uint3 tid=threadgroup_position_in_grid;
        const uint3 lid=thread_position_in_threadgroup;
        const uint simd_group_id=simdgroup_index_in_threadgroup % WM;
        tid.y=tid.y*HEADS_PER_GROUP + simdgroup_index_in_threadgroup / WM;
        const uint simd_lane_id=thread_index_in_simdgroup;
        const device T* Q=queries; const device T* K=keys; const device T* V=values;
        device T* O=out;
    """
    name = "inkling_native_global_bias_sdpa" + ("_resident_q" if preload_query else "")
    if stagger_query_loads:
        name += "_stagger_qk_loads"
    names = ["queries", "keys", "values", "rel", "sink"]
    if virtual_sink:
        declarations = declarations.replace("klen=keys_shape[2]", "klen=keys_shape[2]+1")
        name += "_virtual_sink"
    elif split_sink:
        # Tile zero holds the sink followed by 31 real positions. Later
        # tiles read the native KVCache, which stores each 128-value row
        # contiguously. Its head stride includes unused cache capacity.
        logging.getLogger(__name__).info("Using native KV cache after the first global attention tile")
        names.extend(["first_keys", "first_values"])
        name += "_sink_tile"
        declarations = declarations.replace("klen=keys_shape[2]", "klen=keys_shape[2]+1")
        for variable, array in (("K", "keys"), ("V", "values")):
            declarations = declarations.replace(f"T* {variable}={array};", f"T* {variable}=first_{array};")
            position = f"{variable} += BK * int(128);"
            assert body.count(position) == 1
            body = body.replace(position, f"""
                if (kb == 0)
                    {variable} = {array} + kv_head_idx * {array}_strides[1] + 31 * 128;
                else
                    {position}
            """)
        assert body.count("(128 * klen)") == 2
        body = body.replace("(128 * klen)", "(32 * 128)")
    return mx.fast.metal_kernel(name=name, header=header, input_names=names, output_names=["out"],
                                source=declarations + body, ensure_row_contiguous=not (split_sink or virtual_sink))


def attend(q, k, v, rel, sink, *, skip_empty=False, grouped=False, preload_query=False, query_warps=4, split_sink=False, virtual_sink=False,
           stagger_query_loads=False):
    _, heads, rows, dim = q.shape
    assert heads == 24 and dim == 128 and k.shape[1] == 8 and rel.shape[-1] == 1024
    rel, sink = rel.astype(q.dtype), sink.astype(q.dtype)
    if virtual_sink:
        inputs = [mx.contiguous(q), k, v, mx.contiguous(rel), mx.contiguous(sink)]
    elif split_sink:
        zero = mx.zeros((1, 8, 1, dim), dtype=k.dtype)
        prefix = [mx.contiguous(mx.concatenate([zero, bank[:, :, :31]], axis=2)) for bank in (k, v)]
        inputs = [mx.contiguous(q), k, v, mx.contiguous(rel), mx.contiguous(sink), *prefix]
    else:
        zero = mx.zeros((1, 8, 1, dim), dtype=k.dtype)
        inputs = [q, mx.concatenate([zero, k], axis=2), mx.concatenate([zero, v], axis=2), rel, sink]
    group_heads = 3 if grouped else 1
    tile_rows = 16 * query_warps
    return kernel(preload_query, split_sink, virtual_sink, stagger_query_loads)(inputs=inputs, output_shapes=[q.shape],
                    output_dtypes=[q.dtype], template=[("align_Q", rows % tile_rows == 0),
                    ("align_K", (k.shape[2] + 1) % 32 == 0), ("SKIP_EMPTY", skip_empty),
                    ("HEADS_PER_GROUP", group_heads), ("QUERY_WARPS", query_warps)],
                    grid=(((rows + tile_rows - 1)//tile_rows * 32), heads*query_warps, 1),
                    threadgroup=(32, query_warps*group_heads, 1))[0]


def attend_with_reference_tail(q, k, v, rel, sink, *, skip_empty=False, grouped=False,
                              preload_query=False, query_warps=4, split_sink=False, virtual_sink=False,
                              stagger_query_loads=False):
    from omlx.patches.inkling2 import kernels

    rows = q.shape[2]
    tile = max(16, min(rows, kernels._MASK_BUDGET // (q.shape[1] * (k.shape[2] + 1))))
    tail = rows % tile
    full = attend(q, k, v, rel, sink, skip_empty=skip_empty, grouped=grouped,
                  preload_query=preload_query, query_warps=query_warps, split_sink=split_sink,
                  virtual_sink=virtual_sink, stagger_query_loads=stagger_query_loads)
    if 0 < tail <= 8:
        # MLX selects another reduction for a short final tile. Preserve
        # that tile's actual key bank, absolute positions and sink.
        end = kernels._masked_attention(q[:, :, -tail:], k, v, rel[:, -tail:], sink[:, -tail:],
                                        q.shape[-1] ** -0.5, 0, None)
        return mx.concatenate([full[:, :, :-tail], end], axis=2)
    return full
