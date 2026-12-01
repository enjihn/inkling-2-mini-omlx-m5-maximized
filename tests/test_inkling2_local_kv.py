"""The bounded cache preserves the chronological window through speculation."""

import mlx.core as mx
import pytest

from omlx.patches.inkling2.cache import Inkling2LocalKVCache, PREFILL_KEY_TILE


@pytest.fixture(autouse=True)
def cpu():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


def append(cache, start, end):
    keys = mx.arange(start, end).reshape(1, 1, -1, 1)
    got_keys, got_values = cache.update_and_fetch(keys, keys + 100)
    keys = got_keys.reshape(-1).tolist()
    values = got_values.reshape(-1).tolist()
    return keys, values


def test_single_token_window_keeps_chronological_order_after_wrap():
    cache = Inkling2LocalKVCache(window=4, rollback_margin=3)
    append(cache, 0, 7)
    for position in range(7, 25):
        keys, values = append(cache, position, position + 1)
        assert keys == list(range(position - 3, position + 1))
        assert values == [key + 100 for key in keys]
        assert cache.keys.shape[2] == 7
        assert cache.offset == position + 1


@pytest.mark.parametrize("accepted", range(4))
def test_verify_rollback_restores_older_keys_without_replaying_them(accepted):
    cache = Inkling2LocalKVCache(window=4, rollback_margin=3)
    append(cache, 0, 10)
    assert append(cache, 10, 14)[0] == list(range(7, 14))
    assert cache.trim(3 - accepted) == 3 - accepted
    confirmed = 11 + accepted
    assert cache.offset == confirmed
    keys, _ = append(cache, 90, 91)
    assert keys == list(range(confirmed - 3, confirmed)) + [90]


def test_long_prefill_retains_only_bounded_storage_and_preserves_tile_alignment():
    cache = Inkling2LocalKVCache(window=8, rollback_margin=7)
    append(cache, 0, 103)
    assert cache.keys.shape[2] == 15
    keys, values = append(cache, 103, 167)
    first_visible = 103 - 7
    padding = first_visible % PREFILL_KEY_TILE
    assert keys == [0] * padding + list(range(first_visible, 167))
    assert values == [0] * padding + list(range(first_visible + 100, 267))
    assert cache.nbytes == 2 * 15 * 4
    assert append(cache, 167, 168)[0] == list(range(160, 168))


def test_trim_returns_zero_if_slots_needed_at_the_new_offset_were_overwritten():
    cache = Inkling2LocalKVCache(window=4, rollback_margin=3)
    append(cache, 0, 12)
    assert cache.trim(5) == 0
    assert cache.offset == 12
    assert append(cache, 12, 13)[0] == [9, 10, 11, 12]


def test_prefix_snapshot_preserves_wrapped_local_kv_and_conv_state():
    from mlx_lm.models.cache import ArraysCache, CacheList

    from omlx.cache.type_registry import CacheTypeRegistry

    original = Inkling2LocalKVCache(window=4, rollback_margin=3)
    append(original, 0, 12)
    assert original.trim(2) == 2
    conv = ArraysCache(4)
    for slot in range(4):
        conv[slot] = mx.full((1, 3, 1), slot, dtype=mx.float32)
    wrapped = CacheList(original, conv)
    handler = CacheTypeRegistry.get_handler_for_object(wrapped)
    stored = handler.serialize_state(wrapped)
    metadata = handler.serialize_meta_state(wrapped)
    restored = handler.deserialize_state(stored, metadata)
    assert isinstance(restored[0], Inkling2LocalKVCache)
    assert restored[0].state[2:] == original.state[2:]
    for slot in range(4):
        assert mx.array_equal(restored[1][slot], conv[slot]).item()
    assert append(restored[0], 70, 71) == append(original, 70, 71)
    assert restored[0].trim(1) == original.trim(1) == 1


@pytest.mark.parametrize("accepted", [0, 3, 7])
def test_looped_model_ring_matches_growing_kv_after_verify_rollback(accepted):
    from test_inkling_vlm_mtp import _TINY_LOOP, _inkling2_tiny

    model = _inkling2_tiny(**_TINY_LOOP)
    model._source_precision = True
    reference = model.make_cache()
    model._local_ring = True
    candidate = model.make_cache()
    for (layer, _), entry in zip(model.model._schedule, candidate, strict=True):
        assert isinstance(entry[0], Inkling2LocalKVCache) == model.args.text.is_sliding(layer)

    ids = mx.random.randint(0, 300, (1, 64))
    for start, end in ((0, 21), (21, 23), (23, 36)):
        expected = model(ids[:, start:end], cache=reference)
        actual = model(ids[:, start:end], cache=candidate)
        assert mx.array_equal(actual, expected).item()
    expected = model(ids[:, 36:44], cache=reference)
    actual = model(ids[:, 36:44], cache=candidate)
    assert mx.array_equal(actual, expected).item()
    assert model.mtp_partial_rollback(reference, accepted, 7)
    assert model.mtp_partial_rollback(candidate, accepted, 7)

    end = 37 + accepted
    expected = model(ids[:, end : end + 1], cache=reference)
    actual = model(ids[:, end : end + 1], cache=candidate)
    assert mx.array_equal(actual, expected).item()
    for expected, actual in zip(reference, candidate, strict=True):
        assert actual[0].offset == expected[0].offset
        for slot in range(4):
            assert mx.array_equal(actual[1][slot], expected[1][slot]).item()
