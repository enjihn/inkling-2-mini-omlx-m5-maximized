# Modified for Inkling 2 Mini on M5 Max by enjihn, 2026. See THIRD_PARTY_NOTICES.md.
# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 model (mlx-lm module registered as ``inkling2``).

- Attention residuals: layers exchange a partial block sum, which becomes a
  completed block every ``n_layers_per_attn_res_block`` layers. Attention and
  MLP inputs are learned softmax mixtures over the RMS-normalized blocks.
- No RoPE: position comes from short causal convolutions and a relative bias
  over the last ``rel_extent`` keys. Every attention row has a sink logit.
- Routed experts keep the checkpoint's NVFP4 and MXFP8 codes in MLX's native
  carriers; the NVFP4 tensor scale is applied after the matmul.
- Looped checkpoints (``loop_config``) run the core layers several times per
  token. Every later pass restarts from the prelude output and reads the
  previous pass's blocks only through gated messages. Each layer visit owns
  its cache entry, so caches and draft taps count visits, not layers.
"""

from __future__ import annotations

import math
import os
import weakref
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import BaseModelArgs
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache

from . import kernels, source_precision_enabled
from .cache import Inkling2LocalKVCache
from .loader import is_original_layout, sanitize_weights
from .ring_verify import VerifyRing
from .shared_experts import shared_down
from .shared_experts import shared_experts as shared_nvfp4_experts
from .shared_mxfp8 import shared_down as shared_mxfp8_down
from .verify_kv import convolve as convolve_verify_kv
from .verify_output import project_residual, reduce_expert_output, reduce_sorted_expert_output
from .verify_query import clip_query_and_relative
from .vision import VisionArgs, VisionTower

_NVFP4 = {"group_size": 16, "bits": 4, "mode": "nvfp4"}
_MXFP8 = {"group_size": 32, "bits": 8, "mode": "mxfp8"}
# ModelOpt NVFP4 tensor scale: amax / (FP8 E4M3 max * FP4 E2M1 max).
_NVFP4_DENOMINATOR = 448.0 * 6.0


@dataclass
class TextArgs:
    hidden_size: int = 4608
    num_hidden_layers: int = 48
    vocab_size: int = 201024
    unpadded_vocab_size: int = 200058
    num_attention_heads: int = 48
    num_key_value_heads: int = 8
    head_dim: int = 128
    swa_num_attention_heads: int = 48
    swa_num_key_value_heads: int = 8
    swa_head_dim: int = 128
    sliding_window_size: int = 1024
    d_rel: int = 16
    rel_extent: int = 1024
    log_scaling_n_floor: int = 128000
    log_scaling_alpha: float = 0.1
    rms_norm_eps: float = 1e-6
    qk_l2_clip_threshold: float = 22.627416997969522
    rel_l2_clip_threshold: float = 8.0
    local_layer_ids: list | None = None
    layer_types: list | None = None
    sconv_kernel_size: int = 4
    n_layers_per_attn_res_block: int = 6
    n_routed_experts: int = 384
    num_experts_per_tok: int = 8
    intermediate_size: int = 2304
    mlp_gate_softcap: float = 4.0
    mlp_up_softcap: float = 25.0
    route_scale: float = 8.0
    final_logit_softcapping: float = 30.0
    # Per-layer expert carrier: "nvfp4", "mxfp8" or "affine" (oQ output).
    expert_formats: list | None = None
    loop_config: dict | None = None

    @classmethod
    def from_dict(cls, params: dict) -> TextArgs:
        names = cls.__dataclass_fields__
        args = cls(**{k: v for k, v in params.items() if k in names})
        if "moe_intermediate_size" in params:
            args.intermediate_size = int(params["moe_intermediate_size"])
        if "conv_kernel_size" in params:
            args.sconv_kernel_size = int(params["conv_kernel_size"])
        return args

    def is_sliding(self, i: int) -> bool:
        if self.layer_types is not None:
            return self.layer_types[i] == "hybrid_sliding"
        if self.local_layer_ids is not None:
            return i in set(self.local_layer_ids)
        return bool((i + 1) % 6)

    @property
    def loop_core(self) -> range:
        loop = self.loop_config
        return range(loop["core_start"], loop["core_end"]) if loop else range(0)

    def layer_schedule(self) -> list[tuple[int, int]]:
        """``(layer, pass)`` for every layer visit in execution order."""
        n = self.num_hidden_layers
        if not self.loop_config:
            return [(i, 0) for i in range(n)]
        core = self.loop_core
        block = self.n_layers_per_attn_res_block
        passes = int(self.loop_config["num_passes"])
        if (
            not 0 < core.start < core.stop <= n
            or core.start % block
            or core.stop % block
            or passes < 2
        ):
            # The message bank is the blocks one pass writes, so the core must
            # start and end on attention-residual block boundaries.
            raise ValueError(f"Unsupported Inkling 2 loop_config: {self.loop_config}")
        return (
            [(i, 0) for i in range(core.start)]
            + [(i, p) for p in range(passes) for i in core]
            + [(i, 0) for i in range(core.stop, n)]
        )


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "inkling2"
    text_config: dict = field(default_factory=dict)
    vision_config: dict | None = None
    mtp_config: dict | None = None
    eos_token_id: Any = 200006
    image_token_id: int = 200054
    quantization: dict | None = None

    def __post_init__(self):
        self.text = TextArgs.from_dict(self.text_config or {})
        self.vision = (
            VisionArgs.from_dict(self.vision_config) if self.vision_config else None
        )


def _unit_rms(x: mx.array, eps: float = 1e-6) -> mx.array:
    return mx.fast.rms_norm(x, None, eps)


def _softcap(x: mx.array, cap: float) -> mx.array:
    return mx.tanh(x / cap) * cap


@mx.compile
def _l2_clip(x: mx.array, scale: mx.array, threshold: mx.array) -> mx.array:
    xf = x.astype(mx.float32) * scale
    norm = mx.sqrt(mx.sum(xf * xf, axis=-1, keepdims=True))
    return (xf * mx.minimum(threshold / (norm + 1e-6), 1.0)).astype(x.dtype)


@mx.compile
def _softcapped_swiglu(
    gate: mx.array, up: mx.array, gcap: mx.array, ucap: mx.array, gamma=None
):
    dtype = gate.dtype
    gate = gate.astype(mx.float32)
    up = up.astype(mx.float32)
    out = mx.tanh(gate / gcap) * gcap * mx.sigmoid(gate) * (mx.tanh(up / ucap) * ucap)
    if gamma is not None:
        out = out * gamma
    return out.astype(dtype)


def _gather_sort(x, indices, *, gather_inputs=True):
    *_, m = indices.shape
    indices = indices.flatten()
    order = mx.argsort(indices)
    inv_order = mx.argsort(order)
    rows = x.flatten(0, -3)
    if gather_inputs:
        rows = rows[order // m]
    return rows, indices[order], inv_order, order


def _scatter_unsort(x, inv_order, shape):
    return mx.unflatten(x[inv_order], 0, shape)


def _decode_row_matmul(x, weight):
    """Keep the decode row count in each batch, with zero-stride weights."""
    weight = mx.broadcast_to(weight[..., None, :, :], (*x.shape[:-1], *weight.shape[-2:]))
    return (x[..., None, :] @ weight).squeeze(-2)


def _decode_linear(projection, x, independent):
    if independent:
        return _decode_row_matmul(x, projection.weight.T)
    return projection(x)


def expert_quant_spec(fmt) -> dict:
    """Normalize an expert carrier spec ("nvfp4", "mxfp8" or an oQ dict)."""
    if isinstance(fmt, dict):
        mode = fmt.get("mode", "affine")
        if mode in ("nvfp4", "mxfp8"):
            return expert_quant_spec(mode)
        return {
            "mode": mode,
            "group_size": int(fmt.get("group_size", 64)),
            "bits": int(fmt.get("bits", 4)),
        }
    if fmt == "nvfp4":
        return dict(_NVFP4)
    if fmt == "mxfp8":
        return dict(_MXFP8)
    raise ValueError(f"Unsupported Inkling 2 expert format: {fmt!r}")


def _expert_specs(args: TextArgs, quantization: dict | None, idx: int):
    """Carrier specs for layer ``idx``'s (w13, w2).

    A converted (oQ) checkpoint declares them in ``quantization``; the source
    checkpoint is NVFP4 except the last MXFP8 layers, and ``sanitize``
    re-checks that against the tensors it receives.
    """
    if quantization:
        default = {
            k: quantization[k]
            for k in ("group_size", "bits", "mode")
            if k in quantization
        }
        specs = []
        for which in ("w13", "w2"):
            entry = quantization.get(f"model.layers.{idx}.mlp.experts.{which}")
            specs.append(
                expert_quant_spec(entry if isinstance(entry, dict) else default)
            )
        return tuple(specs)
    if args.expert_formats:
        fmt = args.expert_formats[idx]
    else:
        fmt = "mxfp8" if idx >= args.num_hidden_layers - 8 else "nvfp4"
    return expert_quant_spec(fmt), expert_quant_spec(fmt)


class ExpertProj(nn.Module):
    """Stacked expert projection on an MLX quantized carrier.

    ``global_scale`` (NVFP4 only) is the per-expert tensor amax in MLX's
    convention; the source scale ``global_scale / (6 * 448)`` is applied after
    the matmul so the packed codes and E4M3 block scales stay unchanged.
    """

    def __init__(self, experts: int, out_dims: int, in_dims: int, spec: dict):
        super().__init__()
        self.mode = spec["mode"]
        self.bits = spec["bits"]
        self.group_size = spec["group_size"]
        self._fused_nvfp4 = os.environ.get("OMLX_INKLING2_FUSED_NVFP4") == "1"
        self._short_nvfp4 = os.environ.get("OMLX_INKLING2_SHORT_NVFP4") == "1"
        self._nax_prefill = (
            os.environ.get("OMLX_INKLING2_NAX_PREFILL") == "1"
            and os.environ.get("MLX_ENABLE_TF32") == "0"
        )
        self._wide_nvfp4_prefill = os.environ.get("OMLX_INKLING2_WIDE_NVFP4_PREFILL") == "1"
        self._scaled_nvfp4_store = os.environ.get("OMLX_INKLING2_SCALED_NVFP4_DOWN_STORE") == "1"
        packed_dims = in_dims * self.bits // 32
        groups = in_dims // self.group_size
        self.weight = mx.zeros((experts, out_dims, packed_dims), dtype=mx.uint32)
        if self.mode == "affine":
            self.scales = mx.zeros((experts, out_dims, groups), dtype=mx.bfloat16)
            self.biases = mx.zeros((experts, out_dims, groups), dtype=mx.bfloat16)
        else:
            self.scales = mx.zeros((experts, out_dims, groups), dtype=mx.uint8)
        if self.mode == "nvfp4":
            self.global_scale = mx.full((experts,), _NVFP4_DENOMINATOR, mx.float32)

    def to_quantized(self, **kwargs):
        # Already a quantized carrier; mlx-lm offers the per-path spec of a
        # converted checkpoint here, which __init__ has applied.
        return self

    def post_scale(self, idx):
        if self.mode != "nvfp4":
            return None
        return self.global_scale[idx] * (1.0 / _NVFP4_DENOMINATOR)

    def __call__(self, x, idx, sorted_indices):
        return mx.gather_qmm(
            x,
            self.weight,
            self.scales,
            self.get("biases"),
            rhs_indices=idx,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
            sorted_indices=sorted_indices,
        )

    def source_forward(self, x, idx, sorted_indices, *, input_rows=None):
        """Quantize activations and round once, after the projection scales."""
        if self.mode == "nvfp4":
            use_nax = (
                self._nax_prefill and sorted_indices and idx.size >= 2048
                and x.dtype == mx.bfloat16 and x.shape[-1] in (1152, 2304)
                and self.weight.shape[:2] == (128, 2304)
            )
            prepare = (
                kernels.nvfp4_gather_input_fused if self._fused_nvfp4
                else kernels.nvfp4_gather_input
            )
            wide_down = use_nax and self._wide_nvfp4_prefill and self._fused_nvfp4 and x.shape[-1] == 1152
            if wide_down:
                normalized_rows, amax = prepare(x, wide_down=True)
            else:
                normalized_rows, amax = prepare(x)
            y = None
            if use_nax:
                from omlx.patches.m5_gather_qmm_nax import sorted_nvfp4_f32, sorted_nvfp4_scaled_bf16

                # The normalized NVFP4 values fit exactly in BF16. Keep the
                # dot products in FP32 until after both outer scales.
                compact = normalized_rows.astype(mx.bfloat16)
                if wide_down and self._scaled_nvfp4_store and input_rows is None:
                    outer = (amax * self.post_scale(idx)[..., None, None]) * (1.0 / 1536.0)
                    scaled = sorted_nvfp4_scaled_bf16(compact, self.weight, self.scales, idx, outer)
                    if scaled is not None:
                        return scaled
                y = sorted_nvfp4_f32(
                    compact, self.weight, self.scales, idx, row_map=input_rows,
                )
            if input_rows is not None:
                amax = amax[input_rows]
                if y is None:
                    normalized_rows = normalized_rows[input_rows]
            if (
                self._short_nvfp4
                and not sorted_indices
                and mx.default_device() == mx.gpu
                and x.dtype == mx.bfloat16
                and x.ndim == 4
                and x.shape[1] in (1, 8)
                and x.shape[-1] in (1152, 2304)
                and idx.shape == (1, 8)
            ):
                return kernels.nvfp4_short_routed_projection(
                    normalized_rows, amax, self.weight, self.scales, self.global_scale, idx
                )
            if y is None:
                y = self(normalized_rows, idx, sorted_indices)
            # The input and weight outer scales both belong to this GEMM.
            w_outer = self.post_scale(idx)[..., None, None]
            outer = (amax * w_outer) * (1.0 / 1536.0)
            return (y * outer).astype(x.dtype)
        quantized_rows = kernels.mxfp8_gather_input(x)
        return self(quantized_rows, idx, sorted_indices).astype(x.dtype)


class Inkling2Experts(nn.Module):
    """Routed experts. ``w13`` keeps the checkpoint's interleaved
    [gate0, up0, gate1, up1, ...] rows; the activation reads the even and odd
    columns."""

    def __init__(self, args: TextArgs, w13_spec: dict, w2_spec: dict):
        super().__init__()
        e, h, i = args.n_routed_experts, args.hidden_size, args.intermediate_size
        self.w13 = ExpertProj(e, 2 * i, h, w13_spec)
        self.w2 = ExpertProj(e, h, i, w2_spec)
        self._gcap = mx.array(args.mlp_gate_softcap, dtype=mx.float32)
        self._ucap = mx.array(args.mlp_up_softcap, dtype=mx.float32)
        self._source_precision = False

    def _source_down(self, x, inds, weights, *, sort):
        """Return down-projection rows before restoring their original order."""
        xe = mx.expand_dims(x, (-2, -3))
        idx = inds
        inv = None
        input_rows = None
        # Each sorted gate/up route from a token shares its NVFP4 activation.
        # Keep the existing short-row preparation path for decode and verify.
        prepare_once = (
            sort and self.w13.mode == "nvfp4"
            and x.shape[-2] >= 256
        )
        if sort:
            xe, idx, inv, order = _gather_sort(xe, inds, gather_inputs=not prepare_once)
            if prepare_once:
                input_rows = order // inds.shape[-1]
        y = self.w13.source_forward(xe, idx, sort, input_rows=input_rows)
        gamma = weights.reshape(-1)[order] if sort else weights
        act = _softcapped_swiglu(
            y[..., 0::2], y[..., 1::2], self._gcap, self._ucap,
            gamma[..., None, None],
        )
        return self.w2.source_forward(act, idx, sort), inv

    def __call__(
        self, x: mx.array, inds: mx.array, weights: mx.array, *, sort: bool | None = None
    ) -> mx.array:
        do_sort = inds.size >= 64 if sort is None else sort
        if self._source_precision:
            z, inv = self._source_down(x, inds, weights, sort=do_sort)
            if do_sort:
                z = _scatter_unsort(z, inv, inds.shape)
            return mx.sum(z.squeeze(-2).astype(mx.float32), axis=-2).astype(x.dtype)
        xe = mx.expand_dims(x, (-2, -3))
        idx = inds
        if do_sort:
            xe, idx, inv, _ = _gather_sort(xe, inds)
        y = self.w13(xe, idx, do_sort)
        s13 = self.w13.post_scale(idx)
        if s13 is not None:
            y = y * s13[..., None, None].astype(y.dtype)
        act = _softcapped_swiglu(y[..., 0::2], y[..., 1::2], self._gcap, self._ucap)
        z = self.w2(act, idx, do_sort)
        if do_sort:
            z = _scatter_unsort(z, inv, inds.shape)
        z = z.squeeze(-2)
        s2 = self.w2.post_scale(inds)
        if s2 is not None:
            weights = weights * s2
        out = mx.sum(z.astype(mx.float32) * weights[..., None], axis=-2)
        return out.astype(x.dtype)


class Inkling2MoE(nn.Module):
    def __init__(self, args: TextArgs, w13_spec: dict, w2_spec: dict):
        super().__init__()
        self.top_k = args.num_experts_per_tok
        self.route_scale = args.route_scale
        self.router_weight = mx.zeros(
            (args.n_routed_experts, args.hidden_size), dtype=mx.float32
        )
        self.router_bias = mx.zeros((args.n_routed_experts,), dtype=mx.float32)
        self.experts = Inkling2Experts(args, w13_spec, w2_spec)
        nvfp4 = os.environ.get("OMLX_INKLING2_SHARED_NVFP4_VERIFY") == "1"
        mxfp8 = os.environ.get("OMLX_INKLING2_SHARED_MXFP8_VERIFY") == "1"
        shared_verify = (
            (nvfp4 or mxfp8) and os.environ.get("MLX_ENABLE_TF32") == "0"
            and (args.hidden_size, args.intermediate_size, args.n_routed_experts, self.top_k)
            == (2304, 1152, 128, 8)
            and kernels.supports_local_loop_projection()
        )
        self._shared_nvfp4_verify = nvfp4 and shared_verify
        self._shared_mxfp8_verify = mxfp8 and shared_verify

    def route(self, x: mx.array, independent=False):
        x = x.astype(mx.float32)
        weight = self.router_weight.T
        logits = _decode_row_matmul(x, weight) if independent else x @ weight
        return kernels.route_topk(
            logits, self.router_bias, self.top_k, self.route_scale
        )

    def _can_share_experts(self, x, independent, mode):
        return (
            independent and x.shape in ((1, 3, 2304), (1, 4, 2304))
            and x.dtype == mx.bfloat16 and mx.default_device() == mx.gpu
            and self.experts._source_precision
            and self.experts.w13.mode == self.experts.w2.mode == mode
        )

    def can_share_nvfp4(self, x, independent):
        return self._shared_nvfp4_verify and self._can_share_experts(x, independent, "nvfp4")

    def can_share_mxfp8(self, x, independent):
        return self._shared_mxfp8_verify and self._can_share_experts(x, independent, "mxfp8")

    def __call__(self, x: mx.array, independent=False) -> mx.array:
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        inds, w = self.route(flat, independent)
        if self.can_share_nvfp4(x, independent):
            return shared_nvfp4_experts(self.experts, flat, inds, w).reshape(shape)
        if self.can_share_mxfp8(x, independent):
            down = shared_mxfp8_down(self.experts, flat, inds, w)
            return mx.sum(down.squeeze(-2).astype(mx.float32), axis=-2).astype(x.dtype).reshape(shape)
        return self.experts(flat, inds, w).reshape(shape)


class AttnResQuery(nn.Module):
    """Softmax over depth sources with learned queries (attention residual)."""

    def __init__(self, hidden: int, num_queries: int = 1):
        super().__init__()
        self.query = mx.zeros((num_queries, hidden), dtype=mx.float32)
        self.scale = hidden**-0.5

    def __call__(self, blocks: list, partial_n: mx.array) -> mx.array:
        """``blocks``/``partial_n`` are unit-RMS FP32 sources [B, L, H].

        Returns [B, L, Q, H] FP32 mixtures.
        """
        return kernels.attn_res_mix(blocks, partial_n, self.query, self.scale)


def _mix_messages(x, message, down, gain_forget, independent=False):
    """Loop controllers: ``(1 - tanh(forget)) * x + tanh(gain) * message``.

    ``x`` and ``message`` are [N, B, L, H] FP32, one row per controlled input.
    ``down`` is [N, 2, H, r] (the x and message halves) and ``gain_forget``
    [N, r, 2H], both FP32 copies of BF16 weights.
    """
    n, b, length, hidden = x.shape
    rows = b * length
    # Like the reference, the down projection takes BF16-rounded inputs,
    # accumulates in FP32 and rounds once. It runs as a batched matmul over
    # the halves: a single [rows, 2H] x [2H, r] matmul gets a row-count
    # dependent kernel, so prefill chunking would change the result.
    z = mx.stack([_unit_rms(x), _unit_rms(message)], axis=1)
    z = z.astype(mx.bfloat16).astype(mx.float32).reshape(2 * n, rows, hidden)
    down = down.reshape(2 * n, hidden, -1)
    low = _decode_row_matmul(z, down) if independent else z @ down
    low = low.reshape(n, 2, rows, -1).sum(axis=1)
    low = low.astype(mx.bfloat16).astype(mx.float32)
    gates = _decode_row_matmul(low, gain_forget) if independent else low @ gain_forget
    gates = gates.reshape(n, b, length, 2 * hidden)
    gain = mx.tanh(gates[..., :hidden])
    forget = mx.tanh(gates[..., hidden:])
    return (1.0 - forget) * x + gain * message


def _static_conv(x, w, state, scale):
    """Depthwise causal conv (taps: ``w[:, K-1]`` is the current token).

    Returns the output and the padded input window ``[state, x]``; its last
    ``K - 1`` rows are the next state.
    """
    xf = x.astype(mx.float32)
    k = w.shape[-1]
    xp = mx.concatenate([state, xf], axis=1)
    length = xf.shape[1]
    out = w[:, 0] * xp[:, 0:length]
    for j in range(1, k):
        out = out + w[:, j] * xp[:, j : j + length]
    # The reference rounds the depthwise conv to the weight dtype before the
    # residual add.
    out = (out.astype(w.dtype).astype(mx.float32) + xf) * scale
    return out.astype(x.dtype), xp


def _dynamic_conv(x, dyn, static_w, state, heads, scale):
    """Per-token taps ``static_w[lag] + dyn[head, lag]`` over k/v channels."""
    xf = x.astype(mx.float32)
    b, length, c = xf.shape
    k = static_w.shape[0]
    xp = mx.concatenate([state, xf], axis=1)
    dyn = dyn.astype(mx.float32).reshape(b, length, heads, 1, k)
    out = None
    for lag in range(k):
        start = k - 1 - lag
        window = xp[:, start : start + length].reshape(b, length, heads, c // heads)
        tap = static_w[lag].reshape(heads, c // heads) + dyn[..., lag]
        term = window * tap
        out = term if out is None else out + term
    out = (out.reshape(b, length, c) + xf) * scale
    return out.astype(x.dtype), xp


class Inkling2Attention(nn.Module):
    def __init__(self, args: TextArgs, layer_idx: int):
        super().__init__()
        self.sliding = args.is_sliding(layer_idx)
        self.head_dim = args.swa_head_dim if self.sliding else args.head_dim
        self.n_heads = (
            args.swa_num_attention_heads if self.sliding else args.num_attention_heads
        )
        self.n_kv = (
            args.swa_num_key_value_heads if self.sliding else args.num_key_value_heads
        )
        self.window = args.sliding_window_size if self.sliding else 0
        self._verify_row_attention = os.environ.get("OMLX_INKLING2_VERIFY_ROW_ATTENTION") == "1"
        self._shared_global_verify = (
            not self.sliding and os.environ.get("OMLX_INKLING2_SHARED_GLOBAL_VERIFY") == "1"
        )
        self._pipelined_global_verify = (
            self._shared_global_verify
            and os.environ.get("OMLX_INKLING2_PIPELINED_GLOBAL_VERIFY") == "1"
            and os.environ.get("MLX_ENABLE_TF32") == "0"
        )
        self.rel_extent = args.sliding_window_size if self.sliding else args.rel_extent
        self.d_rel = args.d_rel
        self.scale = self.head_dim**-0.5
        self.log_floor = None if self.sliding else args.log_scaling_n_floor
        self.log_alpha = args.log_scaling_alpha
        self.conv_k = args.sconv_kernel_size
        h = args.hidden_size
        dq = self.n_heads * self.head_dim
        self.dkv = self.n_kv * self.head_dim
        dr = self.n_heads * self.d_rel
        if self.sliding:
            # q | k | v | r | gate | sink share one input.
            splits = (dq, self.dkv, self.dkv, dr, dq, self.n_heads)
            self.in_proj = nn.Linear(h, sum(splits), bias=False)
            self.k_conv = mx.zeros((self.dkv, self.conv_k))
            self.v_conv = mx.zeros((self.dkv, self.conv_k))
        else:
            # q | r | gate | sink from the q input; k and v (plus their dynamic
            # conv taps) from their own attention-residual inputs.
            splits = (dq, dr, dq, self.n_heads)
            self.q_proj = nn.Linear(h, sum(splits), bias=False)
            self.k_proj = nn.Linear(h, self.dkv + self.n_kv * self.conv_k, bias=False)
            self.v_proj = nn.Linear(h, self.dkv + self.n_kv * self.conv_k, bias=False)
            self.k_static = mx.zeros((self.conv_k, self.dkv))
            self.v_static = mx.zeros((self.conv_k, self.dkv))
        self._cuts = list(_cumsum(splits[:-1]))
        self._selective_loop_projection = (
            self.sliding
            and os.environ.get("OMLX_INKLING2_SELECTIVE_LOOP_PROJECTION") == "1"
            and kernels.supports_local_loop_projection()
        )
        self._fused_kv_verify = (
            self.sliding and (self.n_kv, self.head_dim, self.conv_k) == (8, 128, 4)
            and os.environ.get("OMLX_INKLING2_FUSED_KV_VERIFY") == "1"
            and os.environ.get("MLX_ENABLE_TF32") == "0"
            and kernels.supports_local_loop_projection()
        )
        self._fused_attention_inputs = (
            (self.n_heads, self.n_kv, self.head_dim, self.d_rel, self.conv_k) == (24, 8, 128, 16, 4)
            and os.environ.get("OMLX_INKLING2_FUSED_ATTENTION_INPUTS") == "1"
            and os.environ.get("MLX_ENABLE_TF32") == "0"
            and kernels.supports_local_loop_projection()
        )
        self.o_proj = nn.Linear(dq, h, bias=False)
        self.q_scale = mx.ones((self.n_heads, self.head_dim))
        self.r_scale = mx.ones((self.n_heads, self.d_rel))
        self.rel_proj = mx.zeros((self.d_rel, self.rel_extent))
        self._qk_clip = mx.array(args.qk_l2_clip_threshold, dtype=mx.float32)
        self._r_clip = mx.array(args.rel_l2_clip_threshold, dtype=mx.float32)
        self._one = mx.array(1.0, dtype=mx.float32)
        self._sconv_scale = 1.0 / math.sqrt(self.conv_k + 1)
        self._dconv_scale = 1.0 / math.sqrt(2 * self.conv_k + 1)

    def log_tau(self, kv, length: int):
        """Query/relative-state log scaling for long positions (full layers)."""
        if self.log_floor is None:
            return None
        offset = kv.offset if kv is not None else 0
        if isinstance(offset, mx.array):
            offset = offset.reshape(-1, 1)
        pos = mx.arange(length) + offset
        tau = 1.0 + self.log_alpha * mx.log(
            mx.maximum((pos + 1).astype(mx.float32) / self.log_floor, 1.0)
        )
        return tau.reshape(-1, length, 1, 1)

    def project(self, xq, xk, xv, ks, vs, tau, independent=False):
        """Projections, short convs and clips. Returns head-major q/k/v, the
        relative bias [B, L, H, R], gate, sink and the next conv states."""
        b, length, _ = xq.shape
        dkv = self.dkv
        fused_kv = False
        fuse_inputs = (
            self._fused_attention_inputs and independent and b == 1 and mx.default_device() == mx.gpu
        )
        if self.sliding:
            if xk is None:
                projected = _decode_linear(self.in_proj, xq, independent)
                q, k, v, r, gate, sink = mx.split(projected, self._cuts, axis=-1)
            elif (
                self._selective_loop_projection and independent and b == 1
                and 2 <= length <= 8 and xq.dtype == mx.bfloat16
                and isinstance(self.in_proj, nn.Linear)
                and self.in_proj.weight.dtype == mx.bfloat16
                and self.in_proj.weight.shape == (8600, 2304)
                and self._cuts[:3] == [3072, 4096, 5120]
            ):
                projected = kernels.local_loop_projection(
                    xq, xk, xv, self.in_proj.weight, self._cuts
                )
                q, k, v, r, gate, sink = mx.split(projected, self._cuts, axis=-1)
            else:
                # Looped passes give q, k and v their own inputs; one stacked
                # projection serves all three.
                x = mx.concatenate([xq, xk, xv], axis=0)
                if independent:
                    # The one-token loop projects its three inputs as one M=3 matmul.
                    weight = self.in_proj.weight.T
                    weight = mx.broadcast_to(weight, (length, *weight.shape))
                    projected = (x.swapaxes(0, 1) @ weight).swapaxes(0, 1)
                else:
                    projected = self.in_proj(x)
                pq, pk, pv = mx.split(projected, 3, axis=0)
                q, _, _, r, gate, sink = mx.split(pq, self._cuts, axis=-1)
                k = pk[..., self._cuts[0] : self._cuts[1]]
                v = pv[..., self._cuts[1] : self._cuts[2]]
            fused_kv = (
                self._fused_kv_verify and independent and b == 1 and length in (3, 4)
                and mx.default_device() == mx.gpu and xq.dtype == k.dtype == v.dtype == mx.bfloat16
                and self.k_conv.dtype == self.v_conv.dtype == mx.bfloat16
                and ks is not None and vs is not None
                and ks.shape == vs.shape == (1, 3, 1024) and ks.dtype == vs.dtype == mx.float32
            )
            if fused_kv:
                k, v, ks, vs = convolve_verify_kv(
                    k, v, self.k_conv, self.v_conv, ks, vs, self._sconv_scale, self._qk_clip,
                )
            else:
                k, ks = _static_conv(k, self.k_conv, ks, self._sconv_scale)
                v, vs = _static_conv(v, self.v_conv, vs, self._sconv_scale)
        else:
            projected = _decode_linear(self.q_proj, xq, independent)
            q, r, gate, sink = mx.split(projected, self._cuts, axis=-1)
            kp = _decode_linear(self.k_proj, xk, independent)
            vp = _decode_linear(self.v_proj, xv, independent)
            fused_kv = (
                fuse_inputs and length in (3, 4)
                and kp.dtype == vp.dtype == self.k_static.dtype == self.v_static.dtype == mx.bfloat16
                and ks is not None and vs is not None
                and ks.shape == vs.shape == (1, 3, dkv) and ks.dtype == vs.dtype == mx.float32
            )
            if fused_kv:
                k, v, ks, vs = convolve_verify_kv(
                    kp, vp, self.k_static, self.v_static, ks, vs, self._dconv_scale,
                    self._qk_clip, dynamic=True,
                )
            else:
                k, ks = _dynamic_conv(
                    kp[..., :dkv], kp[..., dkv:], self.k_static, ks, self.n_kv, self._dconv_scale,
                )
                v, vs = _dynamic_conv(
                    vp[..., :dkv], vp[..., dkv:], self.v_static, vs, self.n_kv, self._dconv_scale,
                )
        fused_query = (
            fuse_inputs and self.sliding and length in (3, 4)
            and q.dtype == r.dtype == self.q_scale.dtype == self.r_scale.dtype == mx.bfloat16
        )
        if fused_query:
            q, r = clip_query_and_relative(q, r, self.q_scale, self.r_scale, self._qk_clip, self._r_clip)
        else:
            q = _l2_clip(q.reshape(b, length, self.n_heads, self.head_dim), self.q_scale, self._qk_clip)
        k = k.reshape(b, length, self.n_kv, self.head_dim)
        v = v.reshape(b, length, self.n_kv, self.head_dim)
        if not fused_kv:
            k = _l2_clip(k, self._one, self._qk_clip)
            v = _unit_rms(v.astype(mx.float32)).astype(xq.dtype)
        if not fused_query:
            r = _l2_clip(r.reshape(b, length, self.n_heads, self.d_rel), self.r_scale, self._r_clip)
        if tau is not None:
            q = (q.astype(mx.float32) * tau).astype(q.dtype)
            r = (r.astype(mx.float32) * tau).astype(r.dtype)
        rel_weight = self.rel_proj.astype(r.dtype)
        if independent:
            rel_weight = mx.broadcast_to(rel_weight, (b, length, *rel_weight.shape))
        rel = r @ rel_weight
        return (
            q.transpose(0, 2, 1, 3),
            k.transpose(0, 2, 1, 3),
            v.transpose(0, 2, 1, 3),
            rel,
            gate,
            sink,
            ks,
            vs,
        )

    def attend(self, q, k, v, rel, sink, kv, independent=False, keep_fourth=None):
        if isinstance(kv, VerifyRing):
            if keep_fourth is not None:
                return kv.attend(q, k, v, rel, sink, self.scale, keep_fourth=keep_fourth)
            return kv.attend(q, k, v, rel, sink, self.scale)
        if kv is not None:
            k, v = kv.update_and_fetch(k, v)
        left_padding = getattr(kv, "left_padding", None) if kv is not None else None
        return kernels.banded_sink_attention(
            q,
            k,
            v,
            rel,
            sink,
            scale=self.scale,
            window=self.window,
            left_padding=left_padding,
            verify_row_attention=self._verify_row_attention or independent,
            shared_global_verify=self._shared_global_verify and independent,
            pipelined_global_verify=self._pipelined_global_verify and independent,
            **({"keep_fourth": keep_fourth} if keep_fourth is not None else {}),
        )

    @staticmethod
    def gated_output(out, gate):
        b, _, length, _ = out.shape
        out = out.transpose(0, 2, 1, 3).reshape(b, length, -1)
        return (out.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(
            gate.dtype
        )

    def output(self, out, gate, independent=False):
        return _decode_linear(self.o_proj, self.gated_output(out, gate), independent)


def _cumsum(xs):
    total = 0
    for x in xs:
        total += x
        yield total


# Inputs up to this many tokens per row (decode and speculative verify) run
# the layer through compiled stages; longer prefill chunks stay eager, since
# every new chunk length would otherwise retrace all layers.
_COMPILED_MAX_TOKENS = 16


class Inkling2Layer(nn.Module):
    def __init__(self, args: TextArgs, layer_idx: int, w13_spec: dict, w2_spec: dict):
        super().__init__()
        self.layer_idx = layer_idx
        self.sliding = args.is_sliding(layer_idx)
        self.is_boundary = layer_idx % args.n_layers_per_attn_res_block == 0
        eps = args.rms_norm_eps
        h = args.hidden_size
        if layer_idx > 0:
            self.attn_input = AttnResQuery(h, 1 if self.sliding else 3)
        self.mlp_input = AttnResQuery(h, 1)
        if layer_idx in args.loop_core:
            # Message queries and controllers for the q, k, v and MLP inputs,
            # in that order. Only passes after the first use them.
            rank = int(args.loop_config["gate_rank"])
            self.loop_message = AttnResQuery(h, 4)
            self.loop_down = mx.zeros((4, 2, h, rank), dtype=mx.float32)
            self.loop_gain_forget = mx.zeros((4, rank, 2 * h), dtype=mx.float32)
        self.attn = Inkling2Attention(args, layer_idx)
        self.mlp = Inkling2MoE(args, w13_spec, w2_spec)
        self._fuse_verify_output = (
            self.mlp._shared_nvfp4_verify
            and os.environ.get("OMLX_INKLING2_FUSED_VERIFY_OUTPUT") == "1"
        )
        self._fuse_sorted_verify_output = (
            os.environ.get("OMLX_INKLING2_SORTED_VERIFY_OUTPUT") == "1"
            and os.environ.get("MLX_ENABLE_TF32") == "0"
        )
        if self.sliding:
            self.attn_norm = nn.RMSNorm(h, eps=eps)
        else:
            self.q_input_norm = nn.RMSNorm(h, eps=eps)
            self.k_input_norm = nn.RMSNorm(h, eps=eps)
            self.v_input_norm = nn.RMSNorm(h, eps=eps)
        self.mlp_norm = nn.RMSNorm(h, eps=eps)
        self.attn_conv = mx.zeros((h, args.sconv_kernel_size))
        self.mlp_conv = mx.zeros((h, args.sconv_kernel_size))
        self._conv_scale = 1.0 / math.sqrt(args.sconv_kernel_size + 1)
        self._conv_k = args.sconv_kernel_size
        # A weak proxy: compiled bound methods would make each layer a
        # reference cycle, so a released model would wait for the cyclic GC.
        layer = weakref.proxy(self)
        self._pre_compiled = mx.compile(lambda *a: Inkling2Layer._pre(layer, *a))
        self._post_compiled = mx.compile(lambda *a: Inkling2Layer._post(layer, *a))
        self._compile_ring_verify = (
            self.sliding and self.attn.window == 1024
            and (self.attn.n_heads, self.attn.n_kv, self.attn.head_dim) == (24, 8, 128)
            and os.environ.get("OMLX_INKLING2_COMPILED_RING_VERIFY") == "1"
            and kernels.supports_shared_global_verify()
        )
        self._ring_verify_program = None

    def _pre(self, h, blocks, ks, vs, tau=None, messages=None, independent=False):
        dtype = h.dtype
        h_n = _unit_rms(h.astype(mx.float32))
        if self.layer_idx == 0:
            xq = xk = xv = h
        else:
            mixed = self.attn_input(blocks, h_n)
            if self.sliding:
                xq = xk = xv = mixed[:, :, 0]
            else:
                xq, xk, xv = mixed[:, :, 0], mixed[:, :, 1], mixed[:, :, 2]
        if messages is not None:
            xq, xk, xv = _mix_messages(
                mx.stack([xq, xk, xv]),
                messages[:, :, :3].transpose(2, 0, 1, 3),
                self.loop_down[:3],
                self.loop_gain_forget[:3],
                independent,
            )
        if self.sliding and messages is None:
            xq = self.attn_norm(xq).astype(dtype)
            xk = xv = None
        elif self.sliding:
            xq, xk, xv = (self.attn_norm(x).astype(dtype) for x in (xq, xk, xv))
        else:
            xq = self.q_input_norm(xq).astype(dtype)
            xk = self.k_input_norm(xk).astype(dtype)
            xv = self.v_input_norm(xv).astype(dtype)
        return (*self.attn.project(xq, xk, xv, ks, vs, tau, independent), h_n)

    def _post(
        self, out, gate, h, mlp_blocks, s2, s3, messages=None, independent=False,
        keep_fourth=None,
    ):
        fuse_output = (
            self._fuse_verify_output and independent and h.shape in ((1, 3, 2304), (1, 4, 2304))
            and h.dtype == mx.bfloat16 and mx.default_device() == mx.gpu
            and self.mlp.experts._source_precision
            and isinstance(self.attn.o_proj, nn.Linear)
            and self.attn.o_proj.weight.dtype == mx.bfloat16
            and self.attn.o_proj.weight.shape == (2304, 3072)
            and self.attn_conv.dtype == mx.bfloat16 and self.attn_conv.shape == (2304, 4)
        )
        if fuse_output:
            residual, s2 = project_residual(
                self.attn.gated_output(out, gate), self.attn.o_proj.weight,
                s2, self.attn_conv, h, self._conv_scale, self.is_boundary,
            )
        else:
            a = self.attn.output(out, gate, independent)
            a, s2 = _static_conv(a, self.attn_conv, s2, self._conv_scale)
            residual = a.astype(mx.float32)
            if not self.is_boundary:
                residual = h.astype(mx.float32) + residual
        y = self.mlp_input(mlp_blocks, _unit_rms(residual))[:, :, 0]
        if messages is not None:
            y = _mix_messages(
                y[None],
                messages[None, :, :, 3],
                self.loop_down[3:],
                self.loop_gain_forget[3:],
                independent,
            )[0]
        mlp_input = self.mlp_norm(y).astype(h.dtype)
        project_down = None
        if fuse_output and self.mlp_conv.dtype == mx.bfloat16 and self.mlp_conv.shape == (2304, 4):
            if self.mlp.can_share_nvfp4(mlp_input, independent):
                project_down = shared_down
            elif self.mlp.can_share_mxfp8(mlp_input, independent):
                project_down = shared_mxfp8_down
        if project_down is not None:
            flat = mlp_input.reshape(-1, 2304)
            ids, routing_weights = self.mlp.route(flat, independent)
            if keep_fourth is not None:
                down = project_down(self.mlp.experts, flat, ids, routing_weights, keep_fourth=keep_fourth)
            else:
                down = project_down(self.mlp.experts, flat, ids, routing_weights)
            result, s3 = reduce_expert_output(
                down, s3, self.mlp_conv, residual, self._conv_scale,
            )
            return result, s2, s3
        if (
            self._fuse_sorted_verify_output and independent and h.shape == (1, 24, 2304)
            and h.dtype == mx.bfloat16 and mx.default_device() == mx.gpu
            and self.mlp.top_k == 8 and self.mlp.experts._source_precision
            and self.mlp.experts.w13.mode == self.mlp.experts.w2.mode == "nvfp4"
            and self.mlp_conv.dtype == mx.bfloat16 and self.mlp_conv.shape == (2304, 4)
        ):
            flat = mlp_input.reshape(-1, 2304)
            ids, routing_weights = self.mlp.route(flat, independent)
            down, inverse = self.mlp.experts._source_down(flat, ids, routing_weights, sort=True)
            result, s3 = reduce_sorted_expert_output(
                down, inverse, s3, self.mlp_conv, residual, self._conv_scale,
            )
            return result, s2, s3
        m = self.mlp(mlp_input, independent)
        m, s3 = _static_conv(m, self.mlp_conv, s3, self._conv_scale)
        return (residual + m.astype(mx.float32)).astype(h.dtype), s2, s3

    def __call__(self, h, blocks, cache=None, bank=None, independent=False, keep_fourth=None):
        """``h``: partial block sum [B, L, H] bf16. ``blocks``: list of unit-RMS
        FP32 completed blocks; extended in place at a block boundary.
        ``bank``: the previous loop pass's ``(blocks, partial_n)`` messages."""
        b, length, hidden = h.shape
        kv = cache[0] if cache is not None else None
        conv = cache[1] if cache is not None else None
        if (
            self._compile_ring_verify and independent and b == 1 and length in (3, 4)
            and h.dtype == mx.bfloat16 and isinstance(kv, Inkling2LocalKVCache)
            and kv.offset >= kv.window
        ):
            return self._run_compiled_ring_visit(h, blocks, kv, conv, bank, keep_fourth)
        dkv = self.attn.dkv
        states = []
        for slot, width in ((0, dkv), (1, dkv), (2, hidden), (3, hidden)):
            s = conv[slot] if conv is not None else None
            if s is None:
                s = mx.zeros((b, self._conv_k - 1, width), dtype=mx.float32)
            states.append(s)
        tau = self.attn.log_tau(kv, length)
        compiled = length <= _COMPILED_MAX_TOKENS
        pre = self._pre_compiled if compiled else self._pre
        post = self._post_compiled if compiled else self._post
        messages = self.loop_message(*bank) if bank is not None else None
        q, k, v, rel, gate, sink, ks, vs, h_n = pre(
            h, blocks, states[0], states[1], tau, messages, independent
        )
        out = self.attn.attend(
            q, k, v, rel, sink, kv, independent,
            **({"keep_fourth": keep_fourth} if keep_fourth is not None else {}),
        )
        if self.is_boundary:
            blocks.append(h_n)
        post_args = (out, gate, h, blocks, states[2], states[3], messages, independent)
        h, s2, s3 = post(*post_args) if keep_fourth is None else post(*post_args, keep_fourth)
        if conv is not None:
            windows = (ks, vs, s2, s3)
            if 1 < length <= _COMPILED_MAX_TOKENS:
                # Speculative verify rollback re-cuts the states from these.
                conv._omlx_verify_xp = dict(enumerate(windows))
            keep = self._conv_k - 1
            for slot, window in enumerate(windows):
                # A small copy, so the state does not pin the chunk's window.
                conv[slot] = window[:, -keep:] * 1.0
        return h

    def _run_compiled_ring_visit(self, h, blocks, kv, conv, bank, keep_fourth=None):
        if self._ring_verify_program is None:
            layer = weakref.proxy(self)

            def visit(h, previous_blocks, keys, values, states, bank, past, keep_fourth):
                # A new wrapper belongs to the trace. Real caches are only
                # updated after the program returns the new arrays.
                ring = VerifyRing(keys, values, past)
                local_conv = ArraysCache(4)
                for slot, state in enumerate(states):
                    local_conv[slot] = state
                local_blocks = list(previous_blocks)
                out = Inkling2Layer.__call__(
                    layer, h, local_blocks, [ring, local_conv], bank, True, keep_fourth,
                )
                return (
                    out, ring.keys, ring.values, [local_conv[slot] for slot in range(4)],
                    list(local_conv._omlx_verify_xp.values()), local_blocks[len(previous_blocks):],
                )

            self._ring_verify_program = mx.compile(visit)

        out, keys, values, states, windows, completed = self._ring_verify_program(
            h, blocks, kv.keys, kv.values, [conv[slot] for slot in range(4)],
            bank, mx.array([kv.offset], dtype=mx.int32), keep_fourth,
        )
        kv.keys, kv.values = keys, values
        kv.offset += h.shape[1]
        kv._oldest = max(kv._oldest, kv.offset - kv.capacity)
        for slot, state in enumerate(states):
            conv[slot] = state
        conv._omlx_verify_xp = dict(enumerate(windows))
        blocks.extend(completed)
        return out


class Inkling2TextModel(nn.Module):
    def __init__(self, args: TextArgs, quant: dict | None = None):
        super().__init__()
        self.args = args
        self.embed = nn.Embedding(args.vocab_size, args.hidden_size)
        self.embed_norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.layers = [
            Inkling2Layer(args, i, *_expert_specs(args, quant, i))
            for i in range(args.num_hidden_layers)
        ]
        self.final_input = AttnResQuery(args.hidden_size, 1)
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self._schedule = tuple(args.layer_schedule())
        self._core_start = args.loop_core.start if args.loop_config else None

    @property
    def num_visits(self) -> int:
        if self._core_start is None:
            # The prefill helper keeps only the first layers of a plain model.
            return len(self.layers)
        return len(self._schedule)

    def _begin_loop_pass(self, h, blocks, prelude, bank):
        if prelude is None:
            return h, blocks, (h, list(blocks)), bank
        # Each repeat starts at the prelude, with messages from the last pass.
        bank = (blocks[len(prelude[1]) + 1 :], _unit_rms(h.astype(mx.float32)))
        return prelude[0], list(prelude[1]), prelude, bank

    def _finalize_hidden(self, h, blocks):
        x = self.final_input(blocks, _unit_rms(h.astype(mx.float32)))[:, :, 0]
        return self.norm(x).astype(h.dtype)

    def __call__(
        self, inputs, cache=None, input_embeddings=None, capture=None, independent=False,
        keep_fourth=None,
    ):
        """``capture`` maps draft feature ids to fill: ``i`` < num visits is
        the partial block sum entering layer visit ``i``; ``num visits`` is
        the final-norm output."""
        if input_embeddings is not None:
            h = input_embeddings
        else:
            h = self.embed_norm(self.embed(inputs))
        if cache is None:
            cache = [None] * self.num_visits
        elif len(cache) != self.num_visits:
            # A per-layer cache would silently skip the later loop passes.
            raise ValueError(
                f"Inkling 2 needs one cache entry per layer visit "
                f"({self.num_visits}), got {len(cache)}"
            )
        blocks: list = []
        prelude = bank = None
        for visit, ((idx, loop_pass), c) in enumerate(zip(self._schedule, cache)):
            if idx == self._core_start:
                h, blocks, prelude, bank = self._begin_loop_pass(h, blocks, prelude, bank)
            if capture is not None and visit in capture:
                capture[visit] = h
            h = self.layers[idx](
                h, blocks, cache=c, bank=bank if loop_pass else None, independent=independent,
                keep_fourth=keep_fourth,
            )
        out = self._finalize_hidden(h, blocks)
        if capture is not None and self.num_visits in capture:
            capture[self.num_visits] = out
        return out


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self._source_precision = False
        self._fast_vocab = os.environ.get("OMLX_INKLING2_FAST_VOCAB") == "1"
        self._local_ring = os.environ.get("OMLX_INKLING2_LOCAL_RING") == "1"
        self._serial_verify = os.environ.get("OMLX_INKLING2_SERIAL_VERIFY") == "1"
        self._layerwise_verify = os.environ.get("OMLX_INKLING2_LAYERWISE_VERIFY") == "1"
        self._independent_verify = os.environ.get("OMLX_INKLING2_INDEPENDENT_VERIFY") == "1"
        self._masked_fourth_verify = os.environ.get("OMLX_INKLING2_MASKED_FOURTH_VERIFY") == "1"
        quant = args.quantization
        self.model = Inkling2TextModel(args.text, quant)
        self.lm_head = nn.Linear(
            args.text.hidden_size, args.text.vocab_size, bias=False
        )
        if args.vision is not None:
            self.vision_tower = VisionTower(args.vision, args.text.hidden_size)
        self._softcap = args.text.final_logit_softcapping
        vocab = args.text.vocab_size
        unpadded = args.text.unpadded_vocab_size
        self._vocab_bias = None
        if unpadded and unpadded < vocab:
            self._vocab_bias = mx.where(
                mx.arange(vocab) < unpadded, 0.0, -mx.inf
            ).astype(mx.float32)

    def logits_from_hidden(self, h, independent=False):
        if self._source_precision and getattr(self, "_fast_vocab", False):
            return kernels.bf16_vocab_projection(
                h, self.lm_head.weight, softcap=self._softcap,
                active_vocab=self.args.text.unpadded_vocab_size or None,
            )
        if self._source_precision:
            x = h.astype(mx.float32)
            weight = self.lm_head.weight.astype(mx.float32).T
            logits = _decode_row_matmul(x, weight) if independent else x @ weight
        else:
            logits = _decode_linear(self.lm_head, h, independent).astype(mx.float32)
        logits = _softcap(logits, self._softcap)
        if self._vocab_bias is not None:
            logits = logits + self._vocab_bias
        return logits

    def encode_image(self, pixel_values: mx.array, image_grid_thw) -> mx.array:
        """Image-token embeddings for the processor's pixel blocks."""
        if getattr(self, "vision_tower", None) is None:
            raise ValueError("This Inkling 2 checkpoint has no vision tower.")
        return self.vision_tower(pixel_values, image_grid_thw)

    def embed_inputs(
        self, inputs, pixel_values=None, image_grid_thw=None, features=None
    ):
        """Normalized token embeddings with the image features at the image
        tokens (the features themselves are not normalized)."""
        embeds = self.model.embed_norm(self.model.embed(inputs))
        if pixel_values is None and features is None:
            return embeds
        if features is None:
            features = self.encode_image(pixel_values, image_grid_thw)
        mask = inputs == self.args.image_token_id
        count = int(mask.sum().item())
        if count != features.shape[0]:
            raise ValueError(
                "Image features and image tokens do not match: "
                f"tokens={count}, features={features.shape[0]}"
            )
        # The feature row of an image token: the image tokens before it.
        rows = mx.cumsum(mask.flatten()).reshape(mask.shape) - 1
        rows = features[mx.maximum(rows, 0)].astype(embeds.dtype)
        return mx.where(mask[..., None], rows, embeds)

    def __call__(
        self,
        inputs,
        cache=None,
        input_embeddings=None,
        pixel_values=None,
        image_grid_thw=None,
        **kwargs,
    ):
        if pixel_values is not None:
            input_embeddings = self.embed_inputs(inputs, pixel_values, image_grid_thw)
        return self.forward(
            inputs,
            cache,
            input_embeddings,
            drafter=getattr(self, "_omlx_drafter", None),
            **kwargs,
        )

    def forward(
        self,
        inputs,
        cache=None,
        input_embeddings=None,
        *,
        drafter=None,
        return_hidden: bool = False,
        capture_layer_ids=None,
        n_confirmed: int = 0,
        keep_fourth=None,
        **kwargs,
    ):
        """Text forward; ``drafter`` is the block drafter attached to whichever
        object the generator calls (this model or its VLM language model)."""
        has_verify_rows = bool(
            n_confirmed
            and return_hidden
            and cache is not None
            and inputs is not None
            and inputs.shape[0] == 1
            and inputs.shape[1] > 1
        )
        independent = bool(
            has_verify_rows and self._independent_verify and self._source_precision
            and inputs.shape[1] <= 8 and mx.default_device() == mx.gpu
            and self.lm_head.weight.dtype == mx.bfloat16
        )
        if has_verify_rows:
            if self._layerwise_verify:
                return self._verify_layerwise(inputs, cache, input_embeddings, capture_layer_ids)
            if self._serial_verify or (self._independent_verify and not independent):
                return self._verify_serially(inputs, cache, input_embeddings, capture_layer_ids)
        scope = getattr(drafter, "scope_uids", None)
        # An ordinary decode step keeps the committed token in the drafter
        # context.
        observe = bool(
            capture_layer_ids is None
            and not return_hidden
            and scope
            and inputs is not None
            and inputs.ndim == 2
            and tuple(inputs.shape) == (len(scope), 1)
        )
        if observe:
            capture_layer_ids = list(drafter.target_layer_ids)
        if not capture_layer_ids and not return_hidden:
            return self.logits_from_hidden(self.model(inputs, cache, input_embeddings))
        capture = {int(i): None for i in capture_layer_ids or ()}
        if keep_fourth is not None and (not independent or inputs.shape[1] != 4):
            raise ValueError("Masked experts require four-row independent verification")
        h = self.model(
            inputs, cache, input_embeddings, capture=capture, independent=independent,
            keep_fourth=keep_fourth,
        )
        logits = self.logits_from_hidden(h, independent=independent)
        captures = [capture[int(i)] for i in capture_layer_ids or ()]
        if observe:
            drafter.observe(scope, captures)
            return logits
        if return_hidden:
            return SimpleNamespace(
                logits=logits, hidden_states=captures + [h], gdn_states=None
            )
        return SimpleNamespace(logits=logits, hidden_states=captures)

    def _verify_serially(self, inputs, cache, input_embeddings, capture_layer_ids):
        """Use ordinary one-token forwards as a correctness reference."""
        convs = [entry[1] for entry in cache]
        prefixes = [[conv[slot] for slot in range(4)] for conv in convs]
        conv_inputs = [[[] for _ in range(4)] for _ in convs]
        outputs = []
        for index in range(inputs.shape[1]):
            embeddings = None if input_embeddings is None else input_embeddings[:, index : index + 1]
            outputs.append(self.forward(
                inputs[:, index : index + 1], cache, embeddings,
                return_hidden=True, capture_layer_ids=capture_layer_ids,
            ))
            for conv, visit in zip(convs, conv_inputs, strict=True):
                for slot, block in enumerate(visit):
                    block.append(conv[slot][:, -1:])

        for conv, old_states, visit in zip(convs, prefixes, conv_inputs, strict=True):
            self._store_verify_conv_windows(conv, old_states, visit)
        return SimpleNamespace(
            logits=mx.concatenate([output.logits for output in outputs], axis=1),
            hidden_states=[
                mx.concatenate(rows, axis=1)
                for rows in zip(*(output.hidden_states for output in outputs), strict=True)
            ],
            gdn_states=None,
        )

    @staticmethod
    def _store_verify_conv_windows(conv, old_states, conv_inputs):
        # Partial rollback restores the prefix plus the accepted inputs.
        conv._omlx_verify_xp = {
            slot: mx.concatenate(
                [old if old is not None else mx.zeros_like(conv[slot]), *block],
                axis=1,
            )
            for slot, (old, block) in enumerate(zip(old_states, conv_inputs, strict=True))
        }

    def _verify_layerwise(self, inputs, cache, input_embeddings, capture_layer_ids):
        """Run consecutive one-token forwards through each visit before advancing."""
        model = self.model
        if len(cache) != model.num_visits:
            raise ValueError(f"Inkling 2 needs {model.num_visits} cache entries, got {len(cache)}")
        rows = []
        for index in range(inputs.shape[1]):
            if input_embeddings is None:
                h = model.embed_norm(model.embed(inputs[:, index : index + 1]))
            else:
                h = input_embeddings[:, index : index + 1]
            rows.append((h, [], None, None))
        captures = {int(i): [] for i in capture_layer_ids or ()}
        for visit, ((idx, loop_pass), entry) in enumerate(zip(model._schedule, cache)):
            conv = entry[1]
            old_states = [conv[slot] for slot in range(4)]
            conv_inputs = [[] for _ in old_states]
            for index, (h, blocks, prelude, bank) in enumerate(rows):
                if idx == model._core_start:
                    h, blocks, prelude, bank = model._begin_loop_pass(h, blocks, prelude, bank)
                if visit in captures:
                    captures[visit].append(h)
                h = model.layers[idx](h, blocks, cache=entry, bank=bank if loop_pass else None)
                rows[index] = (h, blocks, prelude, bank)
                for slot, values in enumerate(conv_inputs):
                    values.append(conv[slot][:, -1:])
            self._store_verify_conv_windows(conv, old_states, conv_inputs)
        final = [model._finalize_hidden(h, blocks) for h, blocks, _, _ in rows]
        captures[model.num_visits] = final
        return SimpleNamespace(
            logits=mx.concatenate([self.logits_from_hidden(h) for h in final], axis=1),
            hidden_states=[
                mx.concatenate(captures[int(i)], axis=1) for i in capture_layer_ids or ()
            ] + [mx.concatenate(final, axis=1)],
            gdn_states=None,
        )

    # Rows that accept different counts would need a ragged conv rollback.
    _omlx_drafter_single_row = True

    def mtp_partial_rollback(self, cache, accepted: int, num_drafts: int) -> bool:
        """Drop the rejected drafts of a ``num_drafts + 1``-token verify."""
        rejected = int(num_drafts) - int(accepted)
        if rejected <= 0:
            return True
        keep = int(accepted) + 1
        width = self.args.text.sconv_kernel_size - 1
        for entry in cache:
            kv, conv = entry[0], entry[1]
            windows = getattr(conv, "_omlx_verify_xp", None)
            if windows is None or kv.trim(rejected) != rejected:
                return False
            for slot, window in windows.items():
                conv[slot] = window[:, keep : keep + width] * 1.0
            conv._omlx_verify_xp = None
        return True

    def rollback_speculative_cache(self, caches, gdn_states, accepted, block_size):
        accepted = int(accepted)
        if not self.mtp_partial_rollback(caches, accepted, int(block_size) - 1):
            raise RuntimeError("Inkling 2 verify rollback found no conv windows")
        return accepted

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        # One entry per layer visit: each loop pass keeps its own KV and conv
        # states.
        if self._source_precision and self._local_ring:
            rollback_margin = max(0, (self.args.mtp_config or {}).get("block_size", 8) - 1)
            return [
                CacheList(
                    Inkling2LocalKVCache(self.args.text.sliding_window_size, rollback_margin)
                    if self.args.text.is_sliding(layer) else KVCache(),
                    ArraysCache(4),
                )
                for layer, _ in self.model._schedule
            ]
        return [
            CacheList(KVCache(), ArraysCache(4)) for _ in range(self.model.num_visits)
        ]

    def sanitize(self, weights: dict) -> dict:
        self._source_precision = (
            source_precision_enabled(self.model_type) and is_original_layout(weights)
        )
        out, formats = sanitize_weights(self, weights)
        args = self.args.text
        hidden, inter = args.hidden_size, args.intermediate_size
        experts = args.n_routed_experts
        for idx, fmt in formats.items():
            mod = self.model.layers[idx].mlp.experts
            spec = expert_quant_spec(fmt)
            if mod.w13.mode != spec["mode"]:
                mod.w13 = ExpertProj(experts, 2 * inter, hidden, spec)
                mod.w2 = ExpertProj(experts, hidden, inter, spec)
            mod._source_precision = self._source_precision
        return out

    @property
    def cast_predicate(self):
        def predicate(key: str) -> bool:
            # Attention-residual and loop message queries, router and NVFP4
            # tensor scales are FP32 in the source checkpoint and stay FP32.
            # The loop controller weights are widened to FP32 at load.
            return not (
                key.endswith(".query")
                or key.endswith("router_weight")
                or key.endswith("router_bias")
                or key.endswith(".global_scale")
                or key.endswith("loop_down")
                or key.endswith("loop_gain_forget")
            )

        return predicate
