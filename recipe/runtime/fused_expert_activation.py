"""Fuse exact BF16 SwiGLU and NVFP4 down-projection input preparation."""

from functools import lru_cache
import os

import mlx.core as mx

from omlx.patches.inkling2 import kernels, model, vlm


SOURCE = kernels._NVFP4_INPUT.replace(
    "    float largest = 0.0f;\n"
    "    for (uint column = tid; column < WIDTH; column += THREADS) {\n"
    "        largest = max(largest, abs(float(x[base + column])));\n"
    "    }",
    """    float largest = 0.0f;
    float activations[WIDTH / THREADS];
    const float route_scale = gamma[row];
    #pragma unroll
    for (uint tile = 0; tile < WIDTH / THREADS; ++tile) {
        const uint col = tid + tile * THREADS;
        const float gate = float(gate_up[2 * (base + col)]);
        const float up = float(gate_up[2 * (base + col) + 1]);
        const float opposite = 1.0f / (1.0f + precise::exp(abs(gate)));
        const float sigmoid = gate < 0.0f ? opposite : 1.0f - opposite;
        const float swiglu = precise::tanh(gate / gcap) * gcap * sigmoid
                             * (precise::tanh(up / ucap) * ucap);
        const float value = float(bfloat(swiglu * route_scale));
        activations[tile] = value;
        largest = max(largest, abs(value));
    }""",
).replace(
    "const float value = column < WIDTH ? float(x[base + column]) : 0.0f;",
    "const float value = activations[start / THREADS];",
).replace(
    "normal[base + column] = error4 < error6 ? value4 : value6;",
    "normal[base + column] = NORMAL(error4 < error6 ? value4 : value6);",
)


_FUSED_PREFILL = os.environ.get("INKLING_FUSED_PREFILL") == "1"


@lru_cache(maxsize=2)
def make_kernel(parallel=False):
    source = SOURCE
    if parallel:
        from wide_prefill_kernels import parallel_scales
        source = parallel_scales(source)
    return mx.fast.metal_kernel(
        name="inkling_prefill_parallel_nvfp4_scales" if parallel else "inkling_fused_expert_activation",
        input_names=["gate_up", "gamma", "gcap", "ucap"],
        output_names=["normal", "amax"], source=source,
        header=kernels._NVFP4_INPUT_HEADER,
    )


def fused(gate_up, gamma, gcap, ucap, *, compact=False):
    width = gate_up.shape[-1] // 2
    rows = gate_up.size // (width * 2)
    dtype = mx.bfloat16 if compact else mx.float32
    parallel = _FUSED_PREFILL and compact and width == 1152 and rows in (2047 * 8, 2048 * 8)
    return make_kernel(parallel)(
        inputs=[gate_up, gamma.reshape(-1), gcap, ucap],
        template=[("WIDTH", width), ("NORMAL", dtype)],
        grid=(rows * 128, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(*gate_up.shape[:-1], width), (*gate_up.shape[:-1], 1)],
        output_dtypes=[dtype, mx.float32],
    )


def project_prefill_down(bank, gate_up, gamma, gcap, ucap, indices):
    """Feed fused SwiGLU and native activation preparation into the NAX down store."""
    if (
        bank.mode != "nvfp4" or not bank._nax_prefill or not bank._wide_nvfp4_prefill
        or not bank._fused_nvfp4 or mx.default_device() != mx.gpu
        or gate_up.dtype != mx.bfloat16 or gate_up.shape != (indices.size, 1, 2304)
        or bank.weight.shape != (128, 2304, 144) or indices.size < 2048
    ):
        return None
    from omlx.patches.m5_gather_qmm_nax import sorted_nvfp4_scaled_bf16

    normal, amax = fused(gate_up, gamma, gcap, ucap, compact=True)
    outer = (amax * bank.post_scale(indices)[..., None, None]) * (1.0 / 1536.0)
    return sorted_nvfp4_scaled_bf16(normal, bank.weight, bank.scales, indices, outer)


@mx.compile
def reference(gate_up, gamma, gcap, ucap):
    activated = model._softcapped_swiglu(
        gate_up[..., 0::2], gate_up[..., 1::2], gcap, ucap, gamma[..., None, None],
    )
    return kernels.nvfp4_gather_input_fused(activated)
