"""Regression checks for the retained Inkling prompt boundary."""
from types import SimpleNamespace
import unittest

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache

from recipe.runtime.inkling_last_prompt import LastPrompt, retain_restored_endpoint


def request(name, tokens):
    return SimpleNamespace(request_id=name, prompt_token_ids=tokens)


def state(offset):
    visits = []
    for index in range(48):
        kv = KVCache()
        values = mx.arange(offset).reshape(1, 1, offset, 1)
        kv.update_and_fetch(values, values)
        conv = ArraysCache(1)
        conv.cache[0] = mx.array([index + offset])
        visits.append(CacheList(kv, conv))
    return visits


class LastPromptTest(unittest.TestCase):
    def setUp(self):
        self.device = mx.default_device()
        mx.set_default_device(mx.cpu)
        self.drafter = SimpleNamespace(window=5, _request_seeds={}, _request_starts={})
        original = request("original", list(range(24)))
        earlier = LastPrompt.capture(original, state(16), self.drafter, end=16)
        self.assertIsNotNone(earlier)
        self.drafter._request_seeds["original"] = [mx.arange(4).reshape(1, 4, 1)]
        self.drafter._request_starts["original"] = 19
        self.snapshot = LastPrompt.capture(original, state(23), self.drafter)
        self.assertIsNotNone(self.snapshot)
        self.snapshot.attach_aligned(earlier)

    def tearDown(self):
        mx.set_default_device(self.device)

    def test_aligned_resume_without_taps_allows_next_capture(self):
        followup = request("followup", list(range(26)))
        self.assertTrue(self.snapshot.restore(followup, self.drafter))
        self.assertEqual(followup.cached_tokens, 16)
        self.assertNotIn("followup", self.drafter._request_starts)
        self.assertNotIn("followup", self.drafter._request_seeds)

        # The first later tap starts at 21. Match the recorder's setdefault behavior.
        self.drafter._request_starts.setdefault("followup", 21)
        self.drafter._request_seeds["followup"] = [mx.arange(4).reshape(1, 4, 1)]
        captured = LastPrompt.capture(followup, state(25), self.drafter)
        self.assertIsNotNone(captured)
        self.assertEqual(self.drafter._request_starts["followup"], 21)

    def test_tail_edit_reuses_only_the_matching_boundary(self):
        tokens = list(range(24))
        tokens[20] = 99
        edited = request("edited", tokens)
        self.assertTrue(self.snapshot.restore(edited, self.drafter))
        self.assertEqual(edited.cached_tokens, 16)
        self.assertEqual(edited.remaining_tokens, tokens[16:])
        self.assertNotIn("edited", self.drafter._request_seeds)

        tokens[15] = 98
        self.assertFalse(self.snapshot.restore(request("earlier_edit", tokens), self.drafter))

    def test_two_exact_repeats_keep_their_own_working_cache(self):
        scheduler = SimpleNamespace(
            config=SimpleNamespace(max_num_seqs=1),
            _prefill_shares_memory=lambda uid: False,
            _admission_limit_bytes=lambda: 1 << 30,
            _prefill_peak_target=lambda: 1 << 30,
            _current_usage_bytes=lambda: 0,
        )
        for name in ("first", "second"):
            repeat = request(name, list(range(24)))
            repeat.prefill_eviction_retries = repeat.prefill_offload_pauses = 0
            self.assertTrue(self.snapshot.restore(repeat, self.drafter))
            self.assertEqual(repeat.cached_tokens, 23)
            self.assertTrue(retain_restored_endpoint(scheduler, repeat))
            kv, conv = repeat.prompt_cache[0]
            self.assertEqual(kv.offset, 23)
            self.assertEqual(conv.cache[0].item(), 23)
            self.assertEqual(self.drafter._request_seeds[name][0].tolist(), [[[0], [1], [2], [3]]])
            token = mx.array([[[[99]]]])
            kv.update_and_fetch(token, token)
            conv.cache[0][0] = 99
            self.drafter._request_seeds[name][0][:] = 99
        self.assertEqual(self.snapshot.visits[0][0].offset, 23)
        self.assertEqual(self.snapshot.visits[0][1].cache[0].item(), 23)
        self.assertEqual(self.snapshot.raw_taps.tolist(), [[[0], [1], [2], [3]]])

    def test_exact_repeat_and_changed_prefix(self):
        repeat = request("repeat", list(range(24)))
        self.assertTrue(self.snapshot.restore(repeat, self.drafter))
        self.assertEqual(repeat.cached_tokens, 23)
        self.assertEqual(self.drafter._request_starts["repeat"], 19)
        self.assertEqual(self.drafter._request_seeds["repeat"][0].shape[1], 4)
        changed = request("changed", [99, *range(1, 26)])
        self.assertFalse(self.snapshot.restore(changed, self.drafter))
        self.assertNotIn("changed", self.drafter._request_starts)


if __name__ == "__main__":
    unittest.main()
