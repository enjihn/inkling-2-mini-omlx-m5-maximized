# SPDX-License-Identifier: Apache-2.0
"""Device-side fourth-row selection for the bundled Inkling drafter."""

import math

import mlx.core as mx

from ..mlx_lm_mtp import batch_generator as mtp


_CONFIDENCE_CUTOFF = math.log(0.54)


def keep_fourth(drafts, draft_lps):
    """Decide before reading the third sample, using its distribution's peak."""
    first = mx.take(draft_lps[0], drafts[0])
    second = mx.take(draft_lps[1], drafts[1])
    return (first + second + draft_lps[2].max()) >= _CONFIDENCE_CUTOFF


def verify_masked_tokens(sampler, target_lps, drafts, draft_lps, keep):
    """Keep the four-row packet while shifting the bonus for a clipped block."""
    bonus_row = mx.where(keep, target_lps[3:4], target_lps[2:3])
    rows = mx.concatenate((target_lps[:3], bonus_row), axis=0)
    packet = mtp._stochastic_verify_tokens(sampler, rows, drafts, draft_lps)
    accepted = mx.where(keep, packet[:1], mx.minimum(packet[:1], 2))
    # To the host a clipped block looks like a rejection of draft three,
    # with the genuine bonus token in the corresponding correction slot.
    correction = mx.where(keep, packet[6:7], packet[7:8])
    return mx.concatenate((accepted, packet[1:6], correction, packet[7:8]))
