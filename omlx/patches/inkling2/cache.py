# SPDX-License-Identifier: Apache-2.0
"""Bounded singleton storage for Inkling's local-attention visits."""

from __future__ import annotations

import mlx.core as mx
from mlx_lm.models.cache import KVCache


# Keep the absolute grouping of the existing flash attention's key tiles.
PREFILL_KEY_TILE = 16
PREFILL_MIN_QUERIES = 32


class Inkling2LocalKVCache(KVCache):
    """Store the causal window and enough older positions to undo a verify.

    The physical slot is absolute position modulo capacity. Rollback moves
    only the logical frontier. Retrieval keeps keys in chronological order
    for Inkling's relative position bias.
    """

    preserve_auxiliary_kv_state = True

    def __init__(self, window: int, rollback_margin: int):
        super().__init__()
        self.window = window
        self.capacity = window + rollback_margin
        self._oldest = 0

    def _slice(self, buffer, start, end):
        size = end - start
        first = start % self.capacity
        contiguous = min(size, self.capacity - first)
        span = buffer[..., first : first + contiguous, :]
        if contiguous == size:
            return span
        return mx.concatenate((span, buffer[..., : size - contiguous, :]), axis=2)

    def _write(self, buffer, block, end):
        count = min(block.shape[2], self.capacity)
        block = block[..., -count:, :]
        first = (end - count) % self.capacity
        contiguous = min(count, self.capacity - first)
        buffer[..., first : first + contiguous, :] = block[..., :contiguous, :]
        if contiguous < count:
            buffer[..., : count - contiguous, :] = block[..., contiguous:, :]

    def update_and_fetch(self, keys, values):
        steps = keys.shape[2]
        if keys.shape[0] != 1 or not steps:
            raise ValueError("Inkling local KV requires a nonempty singleton update")
        if self.keys is None:
            self.keys = mx.zeros((*keys.shape[:2], self.capacity, keys.shape[-1]), keys.dtype)
            self.values = mx.zeros((*values.shape[:2], self.capacity, values.shape[-1]), values.dtype)

        start = max(0, self.offset - self.window + 1)
        end = self.offset + steps
        if end - start > self.capacity:
            # The earliest query in a large prefill chunk still needs the
            # preceding window, even when that history is about to be evicted.
            key_result = mx.concatenate((self._slice(self.keys, start, self.offset), keys), axis=2)
            value_result = mx.concatenate((self._slice(self.values, start, self.offset), values), axis=2)

        self._write(self.keys, keys, end)
        self._write(self.values, values, end)
        self.offset = end
        self._oldest = max(self._oldest, end - self.capacity)
        if end - start <= self.capacity:
            key_result = self._slice(self.keys, start, end)
            value_result = self._slice(self.values, start, end)

        padding = start % PREFILL_KEY_TILE if steps >= PREFILL_MIN_QUERIES else 0
        if padding:
            # These keys precede the first query's window, so the window mask
            # excludes them for every query. They restore the stock tile origin.
            key_result = mx.pad(key_result, ((0, 0), (0, 0), (padding, 0), (0, 0)))
            value_result = mx.pad(value_result, ((0, 0), (0, 0), (padding, 0), (0, 0)))
        return key_result, value_result

    def keys_and_values(self):
        start = max(self._oldest, self.offset - self.window)
        return self._slice(self.keys, start, self.offset), self._slice(self.values, start, self.offset)

    def trim(self, n):
        steps = min(n, self.offset)
        end = self.offset - steps
        if max(0, end - self.window) < self._oldest:
            return 0
        self.offset = end
        return steps

    @property
    def state(self):
        return self.keys, self.values, self.offset, self.window, self.capacity, self._oldest

    @state.setter
    def state(self, state):
        self.keys, self.values, self.offset, self.window, self.capacity, self._oldest = state

    def filter(self, batch_indices):
        if len(batch_indices) == 0:
            self.keys = self.values = None
            self.offset = self._oldest = 0
        elif len(batch_indices) != 1:
            raise ValueError("Inkling local KV supports one row")

    def extract(self, index):
        if index != 0:
            raise IndexError(index)
        return self

    @classmethod
    def merge(cls, caches):
        if len(caches) != 1:
            raise ValueError("Inkling local KV supports one active request")
        return caches[0]
