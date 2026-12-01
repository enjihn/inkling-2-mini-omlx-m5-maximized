"""Reuse recently generated vocabulary in a bounded native draft projection."""

from collections import Counter

import mlx.core as mx
import numpy as np

from prompt_draft_vocabulary import DraftVocabulary


class HistoryDraftVocabulary:
    def __init__(self, head, markov, prompt, ranked, output, width=16384):
        tokens, counts = np.unique(prompt, return_counts=True)
        if len(tokens) > width // 2:
            tokens = tokens[np.argsort(-counts, kind="stable")[:width // 2]]
        base = np.concatenate([tokens, ranked[~np.isin(ranked, tokens)]])[:width]
        self.core = frozenset(map(int, base[:-256]))
        self.tail = list(map(int, base[-256:]))
        self.output = output
        self.position = 0
        self.history = Counter()
        self.head = head
        self.markov = markov
        self.active = set()
        self.refresh(self.tail)

    def refresh(self, tail):
        active = self.core.union(tail)
        if active == self.active:
            return
        chosen = mx.array(sorted(active), dtype=mx.uint32)
        self.value = DraftVocabulary(chosen, self.head[chosen], self.markov._fold_weight[chosen],
                                     self.markov._fold_bias[chosen], self.head.shape[0])
        self.active = active

    def current(self):
        boundary = len(self.output) // 256 * 256
        if boundary > self.position:
            self.history.update(t for t in self.output[self.position:boundary] if t not in self.core)
            self.position = boundary
            additions = [t for t, _ in self.history.most_common(256)]
            self.refresh(list(dict.fromkeys(additions + self.tail))[:256])
        return self.value


def history_builder(rank_path, head, markov, valid):
    rank = np.load(rank_path, allow_pickle=False)
    if (rank.dtype != np.uint32 or rank.shape != (32768,) or np.unique(rank).size != rank.size
            or int(rank.max()) >= valid or head.dtype != mx.bfloat16):
        raise ValueError("Expected a calibrated rank and native BF16 draft head")

    def build(prompt, output):
        if len(prompt) < 4096:
            return None
        return HistoryDraftVocabulary(head, markov, [t for t in prompt if 0 <= t < valid], rank, output)
    return build
