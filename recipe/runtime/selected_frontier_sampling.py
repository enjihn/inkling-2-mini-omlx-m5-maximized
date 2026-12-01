"""Draw only the correction or bonus token selected by the verifier."""


import mlx.core as mx

from omlx.patches.mlx_lm_mtp import batch_generator as mtp


def verify_tokens(sampler, combined_lp, drafts, draft_accept_lps):
    k = drafts.shape[0]
    filtered = sampler._mtp_sampling_logits(combined_lp)
    density = filtered.astype(mx.float32)
    logp = density - mx.logsumexp(density, axis=-1, keepdims=True)
    ids = drafts.astype(mx.int32)
    p_at = mx.take_along_axis(logp[:k], ids[:, None], axis=-1).squeeze(-1)
    copy_support = (
        isinstance(draft_accept_lps, mtp.SparseDraftQ) and draft_accept_lps.ids.shape == (k, 1)
    )
    if copy_support:
        q_at = mx.where(
            draft_accept_lps.ids[:, 0] == ids, draft_accept_lps.logq[:, 0], -float("inf"),
        )
    else:
        logq = mx.stack(draft_accept_lps)
        q_at = mx.take_along_axis(logq, ids[:, None], axis=-1).squeeze(-1)
    ratio = p_at - q_at
    u = mx.random.uniform(shape=(k,))
    accepted = mx.logical_or(ratio >= 0, mx.log(u) < ratio)
    frontier = mx.cumprod(accepted.astype(mx.int32)).sum().reshape(1)

    rejection = mx.minimum(frontier, k - 1)
    p = mx.exp(mx.take(logp, rejection, axis=0))
    if copy_support:
        support = mx.take(draft_accept_lps.ids, rejection, axis=0)
        weight = mx.exp(mx.take(draft_accept_lps.logq, rejection, axis=0))
        q = mx.put_along_axis(mx.zeros_like(p), support, weight, axis=-1)
    else:
        q = mx.exp(mx.take(logq, rejection, axis=0))
    residual = mx.maximum(p - q, 0.0)
    correction = mx.log(mx.where(residual.sum() > 0, residual, p))
    selected = mx.where(frontier < k, correction, filtered[k : k + 1])
    token = mx.random.categorical(selected).reshape(1).astype(mx.int32)
    # The existing packet reads exactly one sample at the realized frontier.
    # The verifier reads the corrected or bonus token at the selected frontier.
    return mx.concatenate([frontier.astype(mx.int32), ids, mx.broadcast_to(token, (k + 1,))])
