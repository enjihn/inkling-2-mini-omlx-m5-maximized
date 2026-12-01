"""Read the final attention tile when a prompt chunk only updates its caches."""

import logging
from functools import lru_cache

import mlx.core as mx
import nax_global_prefill as attention
from omlx.patches.inkling2 import kernels


@lru_cache(maxsize=1)
def log_use():
    logging.getLogger(__name__).info("Computing the final global query tile for cache-only prefill")


def tail_attention(q, k, v, rel, sink, **options):
    log_use()
    rows = q.shape[2]
    first = (rows - 6) // 64 * 64
    # Cache-only output depends on the three most recent MLP conv inputs.
    # Those inputs can read three earlier attention conv inputs.
    retained = attention.attend(q[:, :, first:], k, v, rel[:, first:], sink[:, first:], **options)
    reference_tile = max(16, min(rows, kernels._MASK_BUDGET // (q.shape[1] * (k.shape[2] + 1))))
    tail = rows % reference_tile
    if 0 < tail <= 8:
        end = kernels._masked_attention(q[:, :, -tail:], k, v, rel[:, -tail:], sink[:, -tail:],
                                        q.shape[-1] ** -0.5, 0, None)
        retained = mx.concatenate([retained[:, :, :-tail], end], axis=2)
    return mx.pad(retained, [(0, 0), (0, 0), (first, 0), (0, 0)])
