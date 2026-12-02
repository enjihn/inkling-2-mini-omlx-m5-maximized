"""Keep one immutable text-prompt boundary in the native Inkling target and drafter."""
import copy
from dataclasses import dataclass

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache


def descriptor(array):
    return None if array is None else mx.array(array)


def freeze_visits(visits, defer_global=False):
    independent = []
    for kv, conv in visits:
        # The two KV classes store their full physical arrays, including ring slack.
        saved = copy.copy(kv)
        if defer_global and type(kv) is KVCache:
            # Global banks append after offset. Bind these to the final prompt buffers below.
            saved.keys = saved.values = None
        else:
            saved.keys, saved.values = descriptor(kv.keys), descriptor(kv.values)
        history = ArraysCache(len(conv.cache))
        history.cache = [descriptor(array) for array in conv.cache]
        history.left_padding = descriptor(conv.left_padding)
        history.lengths = descriptor(conv.lengths)
        independent.append(CacheList(saved, history))
    return independent


@dataclass
class LastPrompt:
    tokens: list
    visits: list
    raw_taps: mx.array | None
    drafter: object
    aligned: object = None

    @classmethod
    def capture(cls, request, cache, drafter, end=None):
        defer_global = end is not None
        if end is None:
            end = len(request.prompt_token_ids) - 1
        if len(cache) != 48 or any(pair[0].offset != end for pair in cache):
            return None
        if not all(isinstance(pair[0], KVCache) and isinstance(pair[1], ArraysCache) for pair in cache):
            return None
        parts = drafter._request_seeds.get(request.request_id, ())
        count = sum(int(array.shape[1]) for array in parts)
        needed = max(0, end - max(0, len(request.prompt_token_ids) - drafter.window))
        taps = None
        if needed:
            if count < needed or drafter._request_starts.get(request.request_id) != end - count:
                return None
            taps = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)
            taps = mx.contiguous(taps[:, -needed:])
            mx.eval(taps)
        return cls(request.prompt_token_ids[:end], freeze_visits(cache, defer_global), taps, drafter)

    def matches(self, request, drafter):
        end = len(self.tokens)
        ids = request.prompt_token_ids
        return (len(ids) > end and self.drafter is drafter and ids[:end] == self.tokens
                and request.request_id not in drafter._request_starts)

    def attach_aligned(self, earlier):
        if earlier is None:
            return
        for (kv, _), (final, _) in zip(earlier.visits, self.visits):
            if type(kv) is KVCache:
                kv.keys = descriptor(final.keys)
                kv.values = descriptor(final.values)
        self.aligned = earlier

    def select(self, request, drafter):
        count = len(request.prompt_token_ids)
        if count <= len(self.tokens):
            return None
        if count == len(self.tokens) + 1 and self.matches(request, drafter):
            return self
        if self.aligned is not None and self.aligned.matches(request, drafter):
            return self.aligned
        return None

    def restore(self, request, drafter):
        boundary = self.select(request, drafter)
        if boundary is None:
            return False
        request._inkling_reused_aligned = boundary is not self
        return boundary._restore_boundary(request, drafter)

    def _restore_boundary(self, request, drafter):
        ids = request.prompt_token_ids
        end = len(self.tokens)
        keep = max(0, end - max(0, len(ids) - drafter.window))
        if keep and (self.raw_taps is None or keep > self.raw_taps.shape[1]):
            return False
        if keep:
            drafter._request_seeds[request.request_id] = [self.raw_taps[:, -keep:]]
            drafter._request_starts[request.request_id] = end - keep
        request.prompt_cache = self.visits
        request.cached_tokens = end
        request.remaining_tokens = ids[end:]
        return True


def retain_restored_endpoint(scheduler, request):
    """Fork the working state for an exact repeat if copy-on-write fits."""
    if (request._inkling_reused_aligned or request.prefill_eviction_retries
            or request.prefill_offload_pauses or scheduler.config.max_num_seqs != 1
            or scheduler._prefill_shares_memory(request.request_id)):
        return False
    # A single remaining token skips the prefill estimator. Budget the mutable
    # KV banks and convolution arrays before pinning their previous versions.
    caps = (scheduler._admission_limit_bytes(), scheduler._prefill_peak_target())
    limit = min((cap for cap in caps if cap > 0), default=0)
    if not limit:
        return False  # No known budget for optional retention. The request still uses the hit.
    copy_bytes = sum(
        array.nbytes
        for kv, conv in request.prompt_cache
        for array in (kv.keys, kv.values, *conv.cache, conv.left_padding, conv.lengths)
        if array is not None
    )
    if scheduler._current_usage_bytes() + copy_bytes > limit:
        return False
    request.prompt_cache = freeze_visits(request.prompt_cache)
    return True

def eligible_drafter(scheduler, request, drafter):
    """Only the singleton, text-only DFlash2 route owns this cache."""
    if (drafter is None or drafter.kind != "dflash2"
            or scheduler.block_aware_cache is not None or request.vlm_inputs_embeds is not None
            or request.vlm_extra_keys_for_cache or request.skip_cache_store or request.memory_requeues
            or request.specprefill_indices is not None or len(request.prompt_token_ids) < 4096):
        return None
    return drafter
