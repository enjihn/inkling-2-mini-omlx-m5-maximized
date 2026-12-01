"""Build a request's proposal head from exact rows of the native vocabulary head."""

from dataclasses import dataclass
import logging
from time import perf_counter

import mlx.core as mx
import numpy as np


@dataclass(frozen=True)
class DraftVocabulary:
    ids: mx.array
    head: mx.array
    folded: mx.array
    bias: mx.array
    full_size: int


def _prompt_word_forms(tokenizer, token_ids):
    """Find single-token space and case variants using the active model's tokenizer."""
    words = set()
    for text in tokenizer.decode_batch([[int(i)] for i in token_ids], skip_special_tokens=False):
        word = text.strip(" ")
        if word.isascii() and word.isalpha():
            words.update((word, word.lower(), word.capitalize()))
    texts = sorted({text for word in words for text in (word, " " + word)})
    candidates = set()
    for encoded in tokenizer.encode_batch(texts, add_special_tokens=False):
        # The shared request tokenizer can have batch padding enabled.
        mask = encoded.attention_mask
        if sum(mask) == 1:
            candidates.add(encoded.ids[mask.index(1)])
    return candidates


def vocabulary_builder(rank_path, head, markov, valid, *, min_prompt_tokens=16384, tokenizer=None):
    ranked = np.load(rank_path, allow_pickle=False)
    width = 32768
    if (ranked.dtype != np.uint32 or ranked.shape != (width,) or
            np.unique(ranked).size != width or int(ranked.max()) >= valid):
        raise ValueError("Expected 32,768 unique valid token IDs in proposal rank order")
    if head.dtype != mx.bfloat16:
        raise ValueError("Prompt vocabulary requires the native BF16 head")

    def build(prompt):
        if len(prompt) < min_prompt_tokens:
            return None
        ids, counts = np.unique(prompt, return_counts=True)
        valid_ids = (ids >= 0) & (ids < valid)
        ids, counts = ids[valid_ids], counts[valid_ids]
        if ids.size > width // 2:
            ids = ids[np.argsort(-counts, kind="stable")[:width // 2]]
        backfill = ranked[~np.isin(ranked, ids)][:width - ids.size]
        if tokenizer is not None:
            started = perf_counter()
            included = set(ids) | set(backfill)
            additions = sorted(
                i for i in _prompt_word_forms(tokenizer, ids) if 0 <= i < valid and i not in included
            )
            added = np.asarray(additions[:len(backfill)], dtype=ranked.dtype)
            backfill = np.concatenate((added, backfill[:len(backfill) - added.size]))
            wordform_ms = 1000 * (perf_counter() - started)
        selected = np.sort(np.r_[ids, backfill]).astype(np.uint32)
        if tokenizer is not None and (
            selected.shape != (width,) or selected[-1] >= valid
            or np.any(selected[1:] <= selected[:-1])
        ):
            raise ValueError("Word-form draft vocabulary must contain 32,768 sorted unique valid IDs")
        chosen = mx.array(selected)
        result = DraftVocabulary(chosen, head[chosen], markov._fold_weight[chosen],
                                 markov._fold_bias[chosen], head.shape[0])
        mx.eval(chosen, result.head, result.folded, result.bias)
        logger = logging.getLogger(__name__)
        if tokenizer is None:
            logger.info("Bound %d prompt tokens and %d ranked tokens to the native draft", ids.size, backfill.size)
        else:
            logger.info(
                "Bound %d prompt tokens, %d word forms and %d ranked tokens to the native draft in %.2f ms "
                "(word forms %.2f ms)", ids.size, added.size, backfill.size - added.size,
                1000 * (perf_counter() - started), wordform_ms,
            )
        return result

    return build
