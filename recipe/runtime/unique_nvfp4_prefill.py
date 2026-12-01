"""Reuse gate/up activation preparation across an Inkling token's routes."""

import mlx.core as mx

from omlx.patches.inkling2 import kernels, model


_ordinary_experts = model.Inkling2Experts.__call__


def _apply_outer(product, amax, bank, indices, dtype):
    scale = bank.post_scale(indices)[..., None, None]
    return (product * ((amax * scale) * (1.0 / 1536.0))).astype(dtype)


def project_experts(experts, x, indices, weights, *, sort=None, accumulator=None):
    """Prepare the input once per token in the sorted NVFP4 prefill path."""
    gate = experts.w13
    if not experts._source_precision or gate.mode != "nvfp4" or x.shape[-2] < 256 or sort is False:
        return _ordinary_experts(experts, x, indices, weights, sort=sort)

    routed = indices.flatten()
    order = mx.argsort(routed)
    experts_by_route = routed[order]
    token_by_route = order // indices.shape[-1]
    normal, amax = kernels.nvfp4_gather_input(x.reshape(-1, 1, x.shape[-1]))
    if accumulator is None:
        product = gate(normal[token_by_route], experts_by_route, True)
    else:
        product = accumulator(gate, normal.astype(mx.bfloat16), experts_by_route, token_by_route)
    y = _apply_outer(product, amax[token_by_route], gate, experts_by_route, x.dtype)
    gamma = weights.reshape(-1)[order]
    act = model._softcapped_swiglu(
        y[..., 0::2], y[..., 1::2], experts._gcap, experts._ucap, gamma[..., None, None],
    )
    down = experts.w2
    if accumulator is None or down.mode != "nvfp4":
        routed_output = down.source_forward(act, experts_by_route, True)
    else:
        normal, amax = kernels.nvfp4_gather_input(act)
        product = accumulator(down, normal.astype(mx.bfloat16), experts_by_route, None)
        routed_output = _apply_outer(product, amax, down, experts_by_route, act.dtype)
    output = model._scatter_unsort(routed_output, mx.argsort(order), indices.shape)
    return mx.sum(output.squeeze(-2).astype(mx.float32), axis=-2).astype(x.dtype)
