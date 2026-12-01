"""Compare the serial verification reference to direct decoding and rollback."""

import mlx.core as mx
import pytest
from test_inkling_vlm_mtp import _TINY_LOOP, _inkling2_tiny

from omlx.patches.inkling2 import kernels
from omlx.patches.inkling2.model import _decode_row_matmul


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal decode is required")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
def test_independent_projection_matches_metal_decode_rows(dtype):
    with mx.stream(mx.gpu):
        mx.random.seed(771)
        x = mx.random.normal((1, 5, 2304)).astype(dtype)
        weight = (mx.random.normal((128, 2304)) * 0.02).astype(dtype).T
        expected = mx.concatenate([x[:, i:i+1] @ weight for i in range(x.shape[1])], axis=1)
        assert mx.array_equal(_decode_row_matmul(x, weight), expected).item()


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal decode is required")
@pytest.mark.parametrize("rows", [2, 3, 5, 8])
def test_selective_loop_projection_matches_single_token_metal_gemv(rows):
    with mx.stream(mx.gpu):
        if not kernels.supports_local_loop_projection():
            pytest.skip("MLX 0.32.4 on M5 Max is required")
        mx.random.seed(20261124)
        weight = mx.random.normal((8600, 2304)).astype(mx.bfloat16)
        q, k, v = [
            mx.random.normal((1, rows, 2304)).astype(mx.bfloat16)
            for _ in range(3)
        ]
        cuts = (3072, 4096, 5120)
        expected = []
        for row in range(rows):
            inputs = mx.concatenate([q[:, row], k[:, row], v[:, row]], axis=0)
            full = inputs @ weight.T
            a, b, c = cuts
            expected.append(mx.concatenate((full[0, :a], full[1, a:b], full[2, b:c], full[0, c:])))
        actual = kernels.local_loop_projection(q, k, v, weight, cuts)
        assert mx.array_equal(actual[0], mx.stack(expected)).item()


@pytest.mark.parametrize("ring", [False, True])
@pytest.mark.parametrize("order", ["SERIAL", "LAYERWISE", "INDEPENDENT"])
def test_serial_verify_preserves_every_row_and_rollback(monkeypatch, ring, order):
    monkeypatch.setenv(f"OMLX_INKLING2_{order}_VERIFY", "1")
    mx.random.seed(7701)
    with mx.stream(mx.cpu):
        model = _inkling2_tiny(**_TINY_LOOP)
        model._source_precision = True
        model._local_ring = ring
        ids = mx.random.randint(0, 300, (1, 32))
        direct_cache = model.make_cache()
        verify_cache = model.make_cache()
        for cache in (direct_cache, verify_cache):
            mx.eval(model(ids[:, :20], cache=cache))
        taps = [0, 5, model.model.num_visits]
        direct = []
        for step in range(20, 24):
            row = model.forward(ids[:, step:step + 1], direct_cache,
                                return_hidden=True, capture_layer_ids=taps)
            mx.eval(row.logits, row.hidden_states)
            direct.append(row)
        verify = model.forward(ids[:, 20:24], verify_cache, n_confirmed=1,
                               return_hidden=True, capture_layer_ids=taps)
        mx.eval(verify.logits, verify.hidden_states)
        expected = mx.concatenate([row.logits for row in direct], axis=1)
        assert mx.array_equal(verify.logits, expected).item()
        for index, actual in enumerate(verify.hidden_states):
            expected = mx.concatenate([row.hidden_states[index] for row in direct], axis=1)
            assert mx.array_equal(actual, expected).item()

        committed = model.make_cache()
        mx.eval(model(ids[:, :20], cache=committed))
        for step in (20, 21):
            mx.eval(model(ids[:, step:step + 1], cache=committed))
        assert model.mtp_partial_rollback(verify_cache, 1, 3)
        actual = model(ids[:, 25:26], cache=verify_cache)
        expected = model(ids[:, 25:26], cache=committed)
        assert mx.array_equal(actual, expected).item()
