"""Build a request-local vocabulary for the three-row DFlash2 proposal search."""

import logging
from pathlib import Path

import mlx.core as mx
import numpy as np

from omlx.utils.sampling import top_k_indices


MAX_EXTRA = 2048
REFRESH_TOKENS = 64


def _score(hidden, packed):
    return mx.quantized_matmul(hidden, *packed, transpose=True, group_size=64, bits=8)


class CompactDraftIndex:
    def __init__(self, packed, valid):
        rank = np.load(Path(__file__).with_name("inkling-history-rank.npy"), allow_pickle=False)
        if (rank.dtype != np.uint32 or rank.shape != (32768,) or np.unique(rank).size != rank.size
                or int(rank.max()) >= valid):
            raise ValueError("Invalid compact DFlash2 vocabulary rank")
        self.base = set(rank.tolist())
        self.valid = valid
        self.packed = packed
        self.base_ids = mx.array(sorted(self.base), mx.int32)
        self.base_packed = tuple(mx.contiguous(w[self.base_ids]) for w in packed)
        mx.eval(*self.base_packed)

    def bind(self, prompt, output):
        if output is None or not 4096 <= len(prompt) <= 24576:
            return None
        extra = {token for token in prompt if 0 <= token < self.valid and token not in self.base}
        if len(extra) > MAX_EXTRA:
            return None
        return RequestIndex(self, extra, output)


class RequestIndex:
    def __init__(self, index, extra, output):
        self.index = index
        self.extra = extra
        self.output = output
        self.seen = 0
        self.logged = False
        self.rebuild()

    def rebuild(self):
        ids = sorted(self.extra)
        n = len(ids)
        ids.extend([0] * (-n % 128))
        extra_ids = mx.array(ids, mx.int32)
        self.ids = mx.concatenate((self.index.base_ids, extra_ids))
        self.mask = mx.arange(len(ids)) < n
        self.extra_packed = tuple(mx.contiguous(w[extra_ids]) for w in self.index.packed) if ids else ()

    def candidates(self, hidden):
        # The scheduler owns this list. It appends only emitted tokens.
        if self.extra is None:
            return None
        end = len(self.output) // REFRESH_TOKENS * REFRESH_TOKENS
        if end > self.seen:
            previous = len(self.extra)
            for token in self.output[self.seen:end]:
                if 0 <= token < self.index.valid and token not in self.index.base:
                    self.extra.add(token)
                    if len(self.extra) > MAX_EXTRA:
                        self.extra = None
                        self.extra_packed = ()
                        return None
            self.seen = end
            if len(self.extra) != previous:
                self.rebuild()

        if not self.logged:
            logging.getLogger(__name__).info("Causal compact Q8 draft used: base=32768 extra=%d", len(self.extra))
            self.logged = True
        scores = _score(hidden, self.index.base_packed)
        if self.extra_packed:
            extra_scores = mx.where(self.mask, _score(hidden, self.extra_packed), -mx.inf)
            scores = mx.concatenate((scores, extra_scores), axis=-1)
        return self.ids[top_k_indices(scores, 64)]
