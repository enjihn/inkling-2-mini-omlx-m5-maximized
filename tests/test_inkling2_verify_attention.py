"""Verify rows can opt into the target's one-row attention arithmetic."""

import mlx.core as mx
import pytest

from omlx.patches.inkling2 import kernels
from omlx.patches.inkling2.kernels import banded_sink_attention


@pytest.mark.parametrize("window", [0, 16])
def test_verify_rows_match_one_row_attention_with_relative_bias_and_sinks(window):
    with mx.stream(mx.cpu):
        mx.random.seed(7)
        q = mx.random.normal((1, 4, 4, 32)).astype(mx.bfloat16)
        k = mx.random.normal((1, 2, 37, 32)).astype(mx.bfloat16)
        v = mx.random.normal(k.shape).astype(mx.bfloat16)
        rel = mx.random.normal((1, 4, 4, 16)).astype(mx.bfloat16)
        sink = mx.random.normal((1, 4, 4)).astype(mx.bfloat16)
        scale = 32**-0.5
        expected = mx.concatenate([
            banded_sink_attention(
                q[:, :, i:i+1], k[:, :, :34+i], v[:, :, :34+i], rel[:, i:i+1],
                sink[:, i:i+1], scale=scale, window=window,
            )
            for i in range(4)
        ], axis=2)
        actual = banded_sink_attention(
            q, k, v, rel, sink, scale=scale, window=window, verify_row_attention=True
        )
        assert mx.array_equal(actual, expected).item()


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal decode is required")
@pytest.mark.parametrize("rows, rejected", [(3, 0), (3, 1), (3, 2), (4, 0), (4, 1), (4, 2), (4, 3)])
def test_compiled_attention_reads_the_wrapped_ring_after_rollback(rows, rejected):
    from omlx.patches.inkling2.cache import Inkling2LocalKVCache
    from omlx.patches.inkling2.ring_verify import VerifyRing

    if not kernels.supports_shared_global_verify():
        pytest.skip("MLX 0.32.4 on M5 Max with 64-part SDPA is required")
    with mx.stream(mx.gpu):
        mx.random.seed(20261127)
        ref = Inkling2LocalKVCache(window=1024, rollback_margin=7)
        seed_k, seed_v = (
            mx.random.normal((1, 8, ref.capacity - 1, 128)).astype(mx.bfloat16)
            for _ in range(2)
        )
        ref.update_and_fetch(seed_k, seed_v)
        keys, values = mx.array(ref.keys), mx.array(ref.values)

        @mx.compile
        def step(q, k, v, rel, sink, old_keys, old_values, past, keep_fourth=None):
            ring = VerifyRing(old_keys, old_values, past)
            out = ring.attend(q, k, v, rel, sink, 128**-0.5, keep_fourth=keep_fourth)
            return out, ring.keys, ring.values

        for rollback in (rejected, 0):
            q = mx.random.normal((1, rows, 24, 128)).astype(mx.bfloat16).swapaxes(1, 2)
            k, v = (mx.random.normal((1, 8, rows, 128)).astype(mx.bfloat16) for _ in range(2))
            rel = (mx.random.normal((1, rows, 24, 1024)) * 0.2).astype(mx.bfloat16)
            sink = mx.random.normal((1, rows, 24)).astype(mx.bfloat16)
            past = mx.array([ref.offset], dtype=mx.int32)
            k_full, v_full = ref.update_and_fetch(k, v)
            expected = banded_sink_attention(
                q, k_full, v_full, rel, sink, scale=128**-0.5,
                window=1024, verify_row_attention=True,
            )
            inputs = (q, k, v, rel, sink, keys, values, past)
            actual, keys, values = step(*inputs)
            assert mx.array_equal(actual, expected).item()
            assert mx.array_equal(keys, ref.keys).item()
            assert mx.array_equal(values, ref.values).item()
            if rows == 4:
                for keep in (True, False):
                    masked, masked_k, masked_v = step(*inputs, mx.array([keep]))
                    active = 4 if keep else 3
                    assert mx.array_equal(masked[:, :, :active], expected[:, :, :active]).item()
                    assert mx.all(masked[:, :, active:] == 0).item()
                    assert mx.array_equal(masked_k, keys).item()
                    assert mx.array_equal(masked_v, values).item()
            assert ref.trim(rollback) == rollback


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal decode is required")
@pytest.mark.parametrize("context, rows, pipelined", [
    (4096, 3, True), (4096, 3, False), (4096, 4, True),
    (8192, 3, False), (8192, 4, True), (8192, 5, False),
    (16384, 3, True), (16384, 4, False), (16384, 4, True),
    (65536, 3, False), (65536, 4, True), (65536, 5, False),
])
def test_shared_global_verify_matches_singleton_decode(monkeypatch, context, rows, pipelined):
    if not kernels.supports_shared_global_verify():
        pytest.skip("MLX 0.32.4 on M5 Max with 64-part SDPA is required")
    with mx.stream(mx.gpu):
        mx.random.seed(20261125)
        length = context + rows
        q = mx.random.normal((1, rows, 24, 128)).astype(mx.bfloat16).swapaxes(1, 2)
        k, v = (
            mx.random.normal((1, 8, length + 253, 128)).astype(mx.bfloat16)[:, :, :length]
            for _ in range(2)
        )
        rel = (mx.random.normal((1, rows, 24, 1024)) * 0.2).astype(mx.bfloat16)
        rel[..., 0] = -float("inf")
        sink = mx.random.normal((1, rows, 24)).astype(mx.bfloat16)
        scale = 128**-0.5
        expected = banded_sink_attention(
            q, k, v, rel, sink, scale=scale, verify_row_attention=True,
        )
        called = []
        shared = kernels.shared_global_attention

        def record(*args, **opts):
            called.append(opts.get("pipeline_scores", False))
            return shared(*args, **opts)

        monkeypatch.setattr(kernels, "shared_global_attention", record)
        actual = banded_sink_attention(
            q, k, v, rel, sink, scale=scale,
            verify_row_attention=True, shared_global_verify=True,
            pipelined_global_verify=pipelined,
        )
        short_pipeline = pipelined and context == 4096 and rows == 3
        long_pipeline = pipelined and context == 16384 and rows == 4
        assert called == ([short_pipeline or long_pipeline] if context >= 8192 or short_pipeline else [])
        assert mx.array_equal(actual, expected).item()
        if pipelined and rows == 4 and context in (4096, 8192, 16384, 65536):
            for keep in (True, False):
                masked = banded_sink_attention(
                    q, k, v, rel, sink, scale=scale, verify_row_attention=True,
                    shared_global_verify=True, pipelined_global_verify=True,
                    keep_fourth=mx.array([keep]),
                )
                active = 4 if keep else 3
                assert mx.array_equal(masked[:, :, :active], expected[:, :, :active]).item()
                assert mx.all(masked[:, :, active:] == 0).item()
                assert called[-1] == (context < 65536)
