# SPDX-License-Identifier: Apache-2.0
"""Expert-order NVFP4 gate/up for the official checkpoint's eight-row verifier.

The Metal dot products are adapted from oMLX's verify_experts.py at 8ab5f80
(jundot/omlx PR #5572, iggerask and jundot). The caller already gathers the
rows in expert order. Each source projection applies its FP32 outer scale
before storing in BF16.
"""

from functools import cache

import mlx.core as mx

from omlx.patches.inkling2 import kernels

_HEADER = r"""
using namespace metal;

constant constexpr int SIMD_SIZE = 32;
constant constexpr int GS = 16;
constant constexpr int VALUES_PER_THREAD = 8;
constant constexpr int BLOCK_SIZE = VALUES_PER_THREAD * SIMD_SIZE;
constant constexpr int SCALE_STEP_PER_THREAD = GS / VALUES_PER_THREAD;
constant constexpr int RESULTS_PER_SIMDGROUP = 4;
constant constexpr int BN = 8;

// fp4_e2m1 -> float, as fp4.h converts it (through half).
inline float fp4_value(uint8_t bits) {
  half converted = as_type<half>(ushort((bits & 7) << 9));
  converted *= 16384.0;
  return static_cast<float>(bits & 8 ? -converted : converted);
}

// fp8_e4m3 -> float, as fp8.h converts it (through half).
inline float fp8_value(uint8_t bits) {
  uint16_t v = bits & 127;
  uint16_t sign_bit = ((uint16_t)((bits >> 7) & 1)) << 15;
  uint16_t u = (v << 7) | (((v + 1) >> 7) << 14) | sign_bit;
  half converted = as_type<half>(u);
  return static_cast<float>(converted * 256.0);
}

// qdot / qdot_safe of fp_quantized.h at bits == 4 over the first n values.
inline float qdot_n(
    const device uint8_t* w, const thread float* x_thread, float scale, int n) {
  float accum = 0;
  const device uint16_t* ws = (const device uint16_t*)w;
  for (int i = 0; i < (n / 4); i++) {
    accum +=
        (x_thread[4 * i] * fp4_value(ws[i]) +
         x_thread[4 * i + 1] * fp4_value(ws[i] >> 4) +
         x_thread[4 * i + 2] * fp4_value(ws[i] >> 8) +
         x_thread[4 * i + 3] * fp4_value(ws[i] >> 12));
  }
  return scale * accum;
}
"""

_SOURCE = r"""
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int pair = int(threadgroup_position_in_grid.y);
    // An expert stack can pass 2 GiB, so its offsets need 64 bits.
    const size_t expert = size_t(rhs[pair]);

    const int in_vec_size_w = K_SIZE / 2;
    const int in_vec_size_g = K_SIZE / GS;
    const int out_row = int(threadgroup_position_in_grid.z) * BN +
        int(simd_gid) * RESULTS_PER_SIMDGROUP;

    const device uint8_t* ws = (const device uint8_t*)w +
        expert * (size_t(N_SIZE) * in_vec_size_w) + out_row * in_vec_size_w +
        int(simd_lid) * 4;
    const device uint8_t* sc = scales +
        expert * (size_t(N_SIZE) * in_vec_size_g) + out_row * in_vec_size_g +
        int(simd_lid) / SCALE_STEP_PER_THREAD;
    const device float* xp = normal + pair * K_SIZE +
        int(simd_lid) * VALUES_PER_THREAD;

    float x_thread[VALUES_PER_THREAD];
    float result[RESULTS_PER_SIMDGROUP] = {0};

    int k = 0;
    for (; k < K_SIZE - BLOCK_SIZE; k += BLOCK_SIZE) {
      for (int i = 0; i < VALUES_PER_THREAD; i++) {
        x_thread[i] = xp[i];
      }
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
        const device uint8_t* wl = ws + row * in_vec_size_w;
        float s = fp8_value(sc[row * in_vec_size_g]);
        result[row] += qdot_n(wl, x_thread, s, VALUES_PER_THREAD);
      }
      ws += BLOCK_SIZE / 2;
      sc += BLOCK_SIZE / GS;
      xp += BLOCK_SIZE;
    }
    const int remaining = clamp(
        int(K_SIZE - k - int(simd_lid) * VALUES_PER_THREAD),
        0,
        VALUES_PER_THREAD);
    if (remaining > 0) {
      for (int i = 0; i < remaining; i++) {
        x_thread[i] = xp[i];
      }
      for (int i = remaining; i < VALUES_PER_THREAD; i++) {
        x_thread[i] = 0;
      }
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
        const device uint8_t* wl = ws + row * in_vec_size_w;
        float s = fp8_value(sc[row * in_vec_size_g]);
        result[row] += qdot_n(wl, x_thread, s, remaining);
      }
    }

    for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
      float v = simd_sum(result[row]);
      if (simd_lid == 0) {
        y[pair * N_SIZE + out_row + row] = bfloat(v * outer[pair]);
      }
    }
"""


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="inkling_source_expert_order_gate",
        input_names=["normal", "w", "scales", "rhs", "outer"],
        output_names=["y"], header=_HEADER, source=_SOURCE,
    )


def ordered_gate_up(bank, x, indices, sorted_indices, *, input_rows=None):
    """Project the already sorted 64 routes of an eight-row panel."""
    if (
        not sorted_indices or input_rows is not None
        or bank.mode != "nvfp4" or (bank.bits, bank.group_size) != (4, 16)
        or bank.weight.shape != (128, 2304, 288) or bank.weight.dtype != mx.uint32
        or bank.scales.shape != (128, 2304, 144) or bank.scales.dtype != mx.uint8
        or x.shape != (64, 1, 2304) or x.dtype != mx.bfloat16
        or indices.shape != (64,) or indices.dtype != mx.uint32
        or mx.default_device() != mx.gpu or not kernels.supports_local_loop_projection()
    ):
        return None
    prepare = kernels.nvfp4_gather_input_fused if bank._fused_nvfp4 else kernels.nvfp4_gather_input
    normal, amax = prepare(x)
    outer = (amax * bank.post_scale(indices)[..., None, None]) * (1.0 / 1536.0)
    return _kernel()(
        inputs=[normal, bank.weight, bank.scales, indices, outer],
        template=[("K_SIZE", 2304), ("N_SIZE", 2304)],
        grid=(32, 128, 288), threadgroup=(32, 2, 1),
        output_shapes=[(64, 1, 2304)], output_dtypes=[mx.bfloat16],
    )[0]
