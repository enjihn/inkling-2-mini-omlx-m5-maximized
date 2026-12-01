"""Check the original Inkling Mini checkpoint's activation and head boundaries."""
import os
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import pytest

from omlx.patches.inkling2 import kernels
from omlx.patches.inkling2.dspark import load_inkling2_dspark_model
from omlx.patches.inkling2.model import Model, ModelArgs


def test_nvfp4_selects_the_lower_mae_scale_and_preserves_the_per_row_amax():
    block = [0, 0.75, 1.5, 2.25, 3, 4.5, 6, -6] * 2
    tie_block = [0, 6, -6, 0] * 4
    row = block + tie_block + [1536] * 16
    codes, scales, amax = kernels.nvfp4_activation(mx.array([row, [x / 2 for x in row]]))
    assert scales.tolist() == [[60, 56, 120], [60, 56, 120]]
    assert amax.reshape(-1).tolist() == [1536.0, 768.0]
    assert codes[0, 0].tolist() == [0, 1, 2, 3, 4, 5, 6, 14] * 2
    assert codes[0, 1].tolist() == [0, 7, 15, 0] * 4


def test_nvfp4_zero_row_is_finite():
    codes, scales, amax = kernels.nvfp4_activation(mx.zeros((1, 16)))
    assert codes.tolist() == [[[0] * 16]]
    assert scales.tolist() == [[0]]
    assert amax.item() == 0


def test_mxfp8_rounds_scale_up_and_values_to_nearest_even():
    row = [17, -17, 448] + [0] * 29 + [450, -450] + [0] * 30
    codes, scales = kernels.mxfp8_activation(mx.array([row]))
    assert scales.tolist() == [[127, 128]]
    assert mx.from_fp8(codes[0, 0, :3], dtype=mx.float32).tolist() == [16, -16, 448]
    assert mx.from_fp8(codes[0, 1, :2], dtype=mx.float32).tolist() == [224, -224]


def test_official_head_emits_fp32_before_softcap(monkeypatch):
    monkeypatch.setenv("OMLX_INKLING2_SOURCE_PRECISION", "1")
    args = ModelArgs(
        model_type="inkling2_loop", text_config={"hidden_size": 2, "vocab_size": 2}
    )
    model = Model.__new__(Model)
    mx_nn = pytest.importorskip("mlx.nn")
    mx_nn.Module.__init__(model)
    model.args = args
    model._source_precision = True
    model.lm_head = mx_nn.Linear(2, 2, bias=False)
    model.lm_head.weight = mx.array([[1, 1], [2, 3]], dtype=mx.bfloat16)
    model._softcap = 30.0
    model._vocab_bias = mx.array([0.0, -mx.inf])
    hidden = mx.array([[1, 2**-9]], dtype=mx.bfloat16)
    actual = model.logits_from_hidden(hidden)
    expected = mx.tanh(mx.array((1 + 2**-9) / 30, dtype=mx.float32)) * 30
    assert actual[0, 0].item() == pytest.approx(expected.item(), abs=1e-6)
    assert actual[0, 1].item() == -float("inf")


def test_official_draft_projections_remain_bf16(monkeypatch):
    path = os.environ.get("INKLING_OFFICIAL_MODEL")
    if not path or not (Path(path) / "mtp.safetensors").is_file():
        pytest.skip("set INKLING_OFFICIAL_MODEL to the pinned snapshot")
    monkeypatch.setenv("OMLX_INKLING2_SOURCE_PRECISION", "1")
    draft = load_inkling2_dspark_model(path)
    projection = draft.layers[0].mlp.down_proj
    assert projection.weight.dtype == mx.bfloat16
    assert "scales" not in projection


@pytest.mark.parametrize("rows", [1, 2, 8, 16])
@pytest.mark.parametrize("mode", ["nvfp4", "mxfp8"])
def test_source_expert_projection_matches_dequantized_reference(rows, mode):
    from omlx.patches.inkling2.model import ExpertProj, expert_quant_spec

    # One repeated weight value in each bank. The second bank uses twice
    # the first bank's block scale. These are raw bytes, with known decoded
    # values, so the expected dot product is independent of MLX quantization.
    spec = expert_quant_spec(mode)
    width = 32
    proj = ExpertProj(2, 8, width, spec)
    value_code = 0x22222222 if mode == "nvfp4" else 0x38383838
    proj.weight = mx.full(proj.weight.shape, value_code, dtype=mx.uint32)
    scale_codes = (56, 64) if mode == "nvfp4" else (127, 128)
    proj.scales = mx.broadcast_to(
        mx.array(scale_codes, dtype=mx.uint8).reshape(2, 1, 1), proj.scales.shape
    )
    if mode == "nvfp4":
        # Per-expert outer weights 1.0 and 0.5 offset the differing block scales.
        proj.global_scale = mx.array([2688.0, 1344.0], dtype=mx.float32)
    row = [0.0, 0.75, 1.5, 2.25, 3.0, 4.5, 6.0, -6.0] * 2 + [1536.0] * 16
    activations = mx.broadcast_to(
        mx.array(row, dtype=mx.bfloat16).reshape(1, 1, 1, width), (rows, 1, 1, width)
    )
    indices = mx.broadcast_to(mx.array([[0, 1]], dtype=mx.uint32), (rows, 2))
    expected_sum = sum(row)
    decoded = [expected_sum, expected_sum if mode == "nvfp4" else 2 * expected_sum]
    expected = mx.broadcast_to(
        mx.array(decoded, dtype=mx.bfloat16).reshape(1, 2, 1, 1), (rows, 2, 1, 8)
    )
    got = proj.source_forward(activations, indices, False)
    assert got.dtype == mx.bfloat16
    assert mx.array_equal(got, expected).item()


@pytest.mark.parametrize("rows", [1, 2, 4, 8])
def test_bf16_head_kernel_matches_fp32_reference_for_decode_and_verify(rows):
    width, vocab = 2304, 103
    hidden = mx.sin(mx.arange(rows * width, dtype=mx.float32)).reshape(rows, width)
    weight = mx.cos(mx.arange(vocab * width, dtype=mx.float32) / 13).reshape(vocab, width)
    hidden = hidden.astype(mx.bfloat16)
    weight = weight.astype(mx.bfloat16)
    expected = hidden.astype(mx.float32) @ weight.astype(mx.float32).T
    actual = kernels.bf16_vocab_projection(hidden, weight)
    assert actual.dtype == mx.float32
    assert actual.shape == (rows, vocab)
    assert mx.allclose(actual, expected, atol=1e-4, rtol=1e-5).item()
    assert mx.array_equal(actual.argmax(-1), expected.argmax(-1)).item()
    active_vocab = vocab - 7
    fused = kernels.bf16_vocab_projection(hidden, weight, softcap=30.0, active_vocab=active_vocab)
    expected = mx.tanh(expected[:, :active_vocab] / 30.0) * 30.0
    assert fused.dtype == mx.float32
    assert mx.all(fused[:, active_vocab:] == -mx.inf).item()
    assert mx.allclose(fused[:, :active_vocab], expected, atol=1e-4, rtol=1e-5).item()
    assert mx.array_equal(fused.argmax(-1), expected.argmax(-1)).item()


@pytest.mark.parametrize("width,rows", [(1152, 8), (2304, 4), (1152, 64), (2304, 16)])
def test_fused_nvfp4_preparation_preserves_reference_values(width, rows):
    prepare = kernels.nvfp4_gather_input_fused
    mx.random.seed(9703 + width + rows)
    exponent = mx.random.randint(118, 132, (rows, 1, 1)).astype(mx.uint32)
    sample = mx.random.normal((rows, 1, width)) * (exponent << 23).view(mx.float32)
    # Include an untouched zero block and a row that repeatedly selects the
    # 4-based scale or exercises its tie with the 6-based scale.
    sample[0, :, :] = 0
    authored_block = [0, 0.75, 1.5, 2.25, 3, 4.5, 6, -6] * 2
    sample[1, 0, :16] = mx.array(authored_block)
    sample[1, 0, 16] = 1536
    sample = sample.astype(mx.bfloat16)
    expected, expected_amax = kernels.nvfp4_gather_input(sample)
    actual, actual_amax = prepare(sample)
    assert mx.array_equal(actual_amax, expected_amax).item()
    assert mx.array_equal(actual, expected).item()


def test_wide_nvfp4_preparation_requires_opt_in_and_down_width(monkeypatch):
    stock, fused = (object(), object()), (object(), object())
    launches = []

    def launch(**kwargs):
        launches.append(kwargs)
        return fused

    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(kernels, "nvfp4_gather_input", lambda x: stock)
    monkeypatch.setattr(kernels, "_nvfp4_input_kernel", launch)
    down = SimpleNamespace(shape=(16384, 1, 1152), size=16384 * 1152, dtype=mx.bfloat16)
    gate = SimpleNamespace(shape=(2048, 1, 2304), size=2048 * 2304, dtype=mx.bfloat16)

    assert kernels.nvfp4_gather_input_fused(down) == stock
    assert kernels.nvfp4_gather_input_fused(gate, wide_down=True) == stock
    assert kernels.nvfp4_gather_input_fused(down, wide_down=True) == fused
    assert len(launches) == 1
    assert launches[0]["grid"] == (16384 * 128, 1, 1)
    assert launches[0]["output_dtypes"] == [mx.float32, mx.float32]


@pytest.mark.parametrize("rows,route_specific", [(1, False), (4, False), (4, True)])
def test_short_nvfp4_expert_projection_preserves_source_scaling(rows, route_specific):
    project = kernels.nvfp4_short_routed_projection
    from omlx.patches.inkling2.model import ExpertProj, expert_quant_spec

    width = 1152 if route_specific else 2304
    proj = ExpertProj(9, 32, width, expert_quant_spec("nvfp4"))
    mx.random.seed(11011)
    low = mx.random.randint(0, 2**16, proj.weight.shape, dtype=mx.uint32)
    high = mx.random.randint(0, 2**16, proj.weight.shape, dtype=mx.uint32)
    proj.weight = low | (high << 16)
    proj.scales = mx.random.randint(43, 68, proj.scales.shape, dtype=mx.uint8)
    proj.global_scale = mx.arange(90, 99).astype(mx.float32)
    indices = mx.random.randint(0, 9, (rows, 8), dtype=mx.uint32)
    samples = mx.random.normal((rows, 8 if route_specific else 1, 1, width)).astype(mx.bfloat16)
    normal, maxima = kernels.nvfp4_gather_input(samples)
    expected = proj.source_forward(samples, indices, False)
    actual = project(normal, maxima, proj.weight, proj.scales, proj.global_scale, indices)
    assert actual.shape == expected.shape
    assert mx.array_equal(actual, expected).item()


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal expert projection is required")
@pytest.mark.parametrize("gate_up", [False, True])
@pytest.mark.parametrize("full_scale_range", [False, True])
@pytest.mark.parametrize("rows", [3, 4])
def test_shared_nvfp4_projection_preserves_unsorted_routes_and_rounding(gate_up, full_scale_range, rows):
    from omlx.patches.inkling2.model import ExpertProj, _softcapped_swiglu, expert_quant_spec
    from omlx.patches.inkling2.shared_experts import project

    with mx.stream(mx.gpu):
        mx.random.seed(7821)
        width = 2304 if gate_up else 1152
        projection = ExpertProj(17, 16, width, expert_quant_spec("nvfp4"))
        low = mx.random.randint(0, 2**16, projection.weight.shape, dtype=mx.uint32)
        high = mx.random.randint(0, 2**16, projection.weight.shape, dtype=mx.uint32)
        projection.weight = low | (high << 16)
        if full_scale_range:
            codes = mx.arange(projection.scales.size, dtype=mx.uint32) % 254
            codes = codes + (codes >= 127)
            projection.scales = codes.astype(mx.uint8).reshape(projection.scales.shape)
        else:
            projection.scales = mx.random.randint(43, 68, projection.scales.shape, dtype=mx.uint8)
        projection.global_scale = mx.arange(80, 97).astype(mx.float32)
        ids = mx.array([
            [5, 1, 12, 3, 4, 8, 6, 7],
            [15, 7, 6, 9, 11, 3, 1, 2],
            [7, 13, 14, 12, 10, 16, 2, 0],
            [12, 0, 7, 1, 11, 16, 4, 9],
        ], dtype=mx.uint32)[:rows]
        gamma = mx.random.uniform(0.1, 2.0, ids.shape)
        activations = mx.random.normal((rows, 1 if gate_up else 8, 1, width)).astype(mx.bfloat16)
        gcap, ucap = mx.array(7.0, mx.float32), mx.array(7.5, mx.float32)

        expected = projection.source_forward(activations, ids, False)
        if gate_up:
            expected = _softcapped_swiglu(
                expected[..., 0::2], expected[..., 1::2], gcap, ucap, gamma[..., None, None]
            )
        actual = project(projection, activations, ids, gamma, gcap, ucap, gate_up)
        assert actual.shape == expected.shape
        assert mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item()
        if rows == 4:
            keep = project(projection, activations, ids, gamma, gcap, ucap, gate_up,
                           keep_fourth=mx.array([True]))
            drop = project(projection, activations, ids, gamma, gcap, ucap, gate_up,
                           keep_fourth=mx.array([False]))
            assert mx.array_equal(keep.view(mx.uint16), expected.view(mx.uint16)).item()
            assert mx.array_equal(drop[:3].view(mx.uint16), expected[:3].view(mx.uint16)).item()
            assert mx.all(drop[3] == 0).item()


def test_shared_nvfp4_dispatch_is_limited_to_independent_verification(monkeypatch):
    from omlx.patches.inkling2 import model as inkling

    if not kernels.supports_local_loop_projection():
        pytest.skip("MLX 0.32.4 on M5 Max is required")
    monkeypatch.setenv("OMLX_INKLING2_SHARED_NVFP4_VERIFY", "1")
    monkeypatch.setenv("MLX_ENABLE_TF32", "0")
    args = inkling.TextArgs(
        hidden_size=2304, intermediate_size=1152, n_routed_experts=128, num_experts_per_tok=8
    )
    nvfp4 = inkling.expert_quant_spec("nvfp4")
    block = inkling.Inkling2MoE(args, nvfp4, nvfp4)
    block.experts._source_precision = True
    shared_calls = []
    native_calls = []

    def shared(bank, x, ids, gamma):
        shared_calls.append(x.shape)
        return x

    def native(bank, x, ids, gamma):
        native_calls.append(x.shape)
        return x

    monkeypatch.setattr(inkling, "shared_nvfp4_experts", shared, raising=False)
    monkeypatch.setattr(inkling.Inkling2Experts, "__call__", native)
    x = mx.zeros((1, 5, 2304), mx.bfloat16)
    block(x[:, :3], independent=True)
    block(x[:, :4], independent=True)
    block(x[:, :3], independent=False)
    block(x[:, :2], independent=True)
    block(x, independent=True)
    assert shared_calls == [(3, 2304), (4, 2304)]
    assert native_calls == [(3, 2304), (2, 2304), (5, 2304)]


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal expert encoding is required")
def test_fused_mxfp8_preserves_bf16_special_values_and_scales():
    from omlx.patches.inkling2.shared_mxfp8 import encode

    codes = mx.arange(65536, dtype=mx.uint32).astype(mx.uint16)
    mixed = mx.array([0, 0x8000, 0x3F80, 0xBF80, 0x7F80, 0xFF80, 0x7FC0, 0xFFC0] + [0] * 24,
                     dtype=mx.uint16)
    inputs = mx.concatenate([codes, mixed]).view(mx.bfloat16).reshape(-1, 32)
    expected = kernels.mxfp8_gather_input(inputs)
    assert mx.array_equal(encode(inputs).view(mx.uint32), expected.view(mx.uint32)).item()


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal expert projection is required")
@pytest.mark.parametrize("reserved_codes", [False, True])
@pytest.mark.parametrize("rows", [3, 4])
def test_shared_mxfp8_preserves_both_packed_projection_shapes(reserved_codes, rows):
    from omlx.patches.inkling2.model import Inkling2Experts, TextArgs, _softcapped_swiglu, expert_quant_spec
    from omlx.patches.inkling2.shared_mxfp8 import shared_down

    args = TextArgs(hidden_size=2304, intermediate_size=1152, n_routed_experts=9)
    spec = expert_quant_spec("mxfp8")
    bank = Inkling2Experts(args, spec, spec)
    mx.random.seed(1309)
    for projection in (bank.w13, bank.w2):
        codes = mx.random.randint(0, 256, (*projection.weight.shape, 4), dtype=mx.uint32)
        if not reserved_codes:
            codes = mx.where((codes & 127) == 127, codes - 1, codes)
        projection.weight = (codes[..., 0] | (codes[..., 1] << 8)
                             | (codes[..., 2] << 16) | (codes[..., 3] << 24))
        projection.scales = mx.random.randint(115, 123, projection.scales.shape, dtype=mx.uint8)
    ids = mx.array([[8, 1, 2, 3, 4, 5, 6, 7], [7, 5, 4, 3, 2, 6, 8, 1],
                    [6, 3, 1, 2, 4, 7, 8, 0], [0, 2, 3, 5, 4, 7, 1, 8]], dtype=mx.uint32)[:rows]
    gamma = mx.random.uniform(0.02, 2.0, (rows, 8))
    x = mx.random.normal((rows, 2304)).astype(mx.bfloat16)
    gate = bank.w13.source_forward(mx.expand_dims(x, (-2, -3)), ids, False)
    act = _softcapped_swiglu(gate[..., 0::2], gate[..., 1::2], bank._gcap, bank._ucap,
                            gamma[..., None, None])
    expected = bank.w2.source_forward(act, ids, False)
    actual = shared_down(bank, x, ids, gamma)
    assert mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item()
    if rows == 4:
        keep = shared_down(bank, x, ids, gamma, keep_fourth=mx.array([True]))
        drop = shared_down(bank, x, ids, gamma, keep_fourth=mx.array([False]))
        assert mx.array_equal(keep.view(mx.uint16), expected.view(mx.uint16)).item()
        assert mx.array_equal(drop[:3].view(mx.uint16), expected[:3].view(mx.uint16)).item()
        assert mx.all(drop[3] == 0).item()


def test_shared_mxfp8_dispatch_requires_opt_in_and_exact_width(monkeypatch):
    from omlx.patches.inkling2 import model as inkling

    if not kernels.supports_local_loop_projection():
        pytest.skip("MLX 0.32.4 on M5 Max is required")
    monkeypatch.setenv("MLX_ENABLE_TF32", "0")
    monkeypatch.delenv("OMLX_INKLING2_SHARED_MXFP8_VERIFY", raising=False)
    args = inkling.TextArgs(
        hidden_size=2304, intermediate_size=1152, n_routed_experts=128, num_experts_per_tok=8,
    )
    spec = inkling.expert_quant_spec("mxfp8")
    x = mx.zeros((1, 5, 2304), dtype=mx.bfloat16)
    default = inkling.Inkling2MoE(args, spec, spec)
    default.experts._source_precision = True
    assert not default.can_share_mxfp8(x[:, :3], True)
    monkeypatch.setenv("OMLX_INKLING2_SHARED_MXFP8_VERIFY", "1")
    enabled = inkling.Inkling2MoE(args, spec, spec)
    enabled.experts._source_precision = True
    assert enabled.can_share_mxfp8(x[:, :3], True)
    assert enabled.can_share_mxfp8(x[:, :4], True)
    assert not enabled.can_share_mxfp8(x[:, :2], True)
    assert not enabled.can_share_mxfp8(x, True)
    assert not enabled.can_share_mxfp8(x[:, :4], False)


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal KV convolution is required")
@pytest.mark.parametrize("amplitude", [0.03, 3.0, 26.0])
@pytest.mark.parametrize("rows", [3, 4])
def test_fused_local_kv_preserves_convolution_norm_and_rollback(amplitude, rows):
    from omlx.patches.inkling2.model import _l2_clip, _static_conv, _unit_rms
    from omlx.patches.inkling2.verify_kv import convolve

    mx.random.seed(2147)
    projected = (mx.random.normal((1, rows, 2304)) * amplitude).astype(mx.bfloat16)
    key, value = projected[..., :1024], projected[..., 1024:2048]
    state = (mx.random.normal((1, 3, 2304)) * amplitude).astype(mx.bfloat16).astype(mx.float32)
    ks, vs = state[..., :1024], state[..., 1024:2048]
    kw = (mx.random.normal((1024, 4)) / 16).astype(mx.bfloat16)
    vw = (mx.random.normal((1024, 4)) / 16).astype(mx.bfloat16)
    scale = 0.75
    threshold = mx.array(22.627416997969522, mx.float32)
    ref_k, ref_ks = _static_conv(key, kw, ks, scale)
    ref_k = _l2_clip(ref_k.reshape(1, rows, 8, 128), mx.array(1.0, mx.float32), threshold).reshape(key.shape)
    ref_v, ref_vs = _static_conv(value, vw, vs, scale)
    ref_v = _unit_rms(ref_v.reshape(1, rows, 8, 128).astype(mx.float32))
    ref_v = ref_v.astype(mx.bfloat16).reshape(value.shape)
    actual = convolve(key, value, kw, vw, ks, vs, scale, threshold)
    for a, b in zip(actual, (ref_k, ref_v, ref_ks, ref_vs), strict=True):
        bits = mx.uint32 if a.dtype == mx.float32 else mx.uint16
        assert mx.array_equal(a.view(bits), b.view(bits)).item()


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal KV convolution is required")
@pytest.mark.parametrize("rows", [3, 4])
def test_fused_global_kv_preserves_dynamic_taps_norm_and_rollback(rows):
    from omlx.patches.inkling2.model import _dynamic_conv, _l2_clip, _unit_rms
    from omlx.patches.inkling2.verify_kv import convolve

    mx.random.seed(8142)
    key, value = ((mx.random.normal((1, rows + 2, 1056)) * 3).astype(mx.bfloat16)[:, 1:rows + 1]
                  for _ in range(2))
    kw, vw = (mx.random.normal((4, 1024)).astype(mx.bfloat16) for _ in range(2))
    ks, vs = (mx.random.normal((1, 3, 1024)).astype(mx.bfloat16).astype(mx.float32) for _ in range(2))
    scale = 1 / 3
    threshold = mx.array(22.627416997969522, mx.float32)
    ref_k, ref_ks = _dynamic_conv(key[..., :1024], key[..., 1024:], kw, ks, 8, scale)
    ref_v, ref_vs = _dynamic_conv(value[..., :1024], value[..., 1024:], vw, vs, 8, scale)
    ref_k = _l2_clip(ref_k.reshape(1, rows, 8, 128), mx.array(1.0, mx.float32), threshold)
    ref_v = _unit_rms(ref_v.reshape(1, rows, 8, 128).astype(mx.float32)).astype(mx.bfloat16)
    actual = convolve(key, value, kw, vw, ks, vs, scale, threshold, dynamic=True)
    expected = (ref_k.reshape(1, rows, 1024), ref_v.reshape(1, rows, 1024), ref_ks, ref_vs)
    for a, b in zip(actual, expected, strict=True):
        bits = mx.uint32 if a.dtype == mx.float32 else mx.uint16
        assert mx.array_equal(a.view(bits), b.view(bits)).item()


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal clipping is required")
@pytest.mark.parametrize("rows", [3, 4])
def test_paired_query_clip_preserves_both_reduction_orders(rows):
    from omlx.patches.inkling2.model import _l2_clip
    from omlx.patches.inkling2.verify_query import clip_query_and_relative

    mx.random.seed(7429)
    projected = (mx.random.normal((1, rows, 8600)) * 3).astype(mx.bfloat16)
    q, r = projected[..., :3072], projected[..., 5120:5504]
    q_scale, r_scale = (mx.random.uniform(0.125, 4, (24, d)).astype(mx.bfloat16) for d in (128, 16))
    q_limit, r_limit = (mx.array(value, mx.float32) for value in (22.627416997969522, 8.0))
    q_out, r_out = clip_query_and_relative(q, r, q_scale, r_scale, q_limit, r_limit)
    ref_q = _l2_clip(q.reshape(1, rows, 24, 128), q_scale, q_limit)
    ref_r = _l2_clip(r.reshape(1, rows, 24, 16), r_scale, r_limit)
    assert mx.array_equal(q_out.view(mx.uint16), ref_q.view(mx.uint16)).item()
    assert mx.array_equal(r_out.view(mx.uint16), ref_r.view(mx.uint16)).item()


@pytest.mark.parametrize("boundary", [False, True])
@pytest.mark.parametrize("rows", [3, 4])
def test_fused_attention_output_preserves_rounding_and_rollback_window(boundary, rows):
    from omlx.patches.inkling2.model import _decode_row_matmul, _static_conv
    from omlx.patches.inkling2.verify_output import project_residual

    if not kernels.supports_local_loop_projection():
        pytest.skip("MLX 0.32.4 on M5 Max is required")
    with mx.stream(mx.gpu):
        mx.random.seed(1701)
        x = mx.random.normal((1, rows, 3072)).astype(mx.bfloat16)
        h = mx.random.normal((1, rows, 2304)).astype(mx.bfloat16)
        history = mx.random.normal((1, 3, 2304)).astype(mx.bfloat16).astype(mx.float32)
        weight = mx.random.normal((2304, 3072)).astype(mx.bfloat16)
        conv = mx.random.normal((2304, 4)).astype(mx.bfloat16)
        scale = 5**-0.5

        projected = _decode_row_matmul(x, weight.T)
        expected, expected_window = _static_conv(projected, conv, history, scale)
        expected = expected.astype(mx.float32)
        if not boundary:
            expected = h.astype(mx.float32) + expected
        actual, window = project_residual(x, weight, history, conv, h, scale, boundary)
        assert mx.array_equal(actual.view(mx.uint32), expected.view(mx.uint32)).item()
        assert mx.array_equal(window.view(mx.uint32), expected_window.view(mx.uint32)).item()


@pytest.mark.parametrize("rows", [3, 4])
def test_fused_expert_output_preserves_route_sum_and_rollback_window(rows):
    from omlx.patches.inkling2.model import _static_conv
    from omlx.patches.inkling2.verify_output import reduce_expert_output

    if not kernels.supports_local_loop_projection():
        pytest.skip("MLX 0.32.4 on M5 Max is required")
    with mx.stream(mx.gpu):
        mx.random.seed(1109)
        routed = mx.random.normal((rows, 8, 1, 2304))
        routed = (routed * mx.exp(mx.random.uniform(-3, 3, (rows, 8, 1, 1)))).astype(mx.bfloat16)
        history = mx.random.normal((1, 3, 2304)).astype(mx.bfloat16).astype(mx.float32)
        conv = mx.random.normal((2304, 4)).astype(mx.bfloat16)
        residual = mx.random.normal((1, rows, 2304))
        scale = 5**-0.5

        combined = mx.sum(routed.squeeze(-2).astype(mx.float32), axis=-2).astype(mx.bfloat16)
        filtered, expected_window = _static_conv(combined[None], conv, history, scale)
        expected = (residual + filtered.astype(mx.float32)).astype(mx.bfloat16)
        actual, window = reduce_expert_output(routed, history, conv, residual, scale)
        assert mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item()
        assert mx.array_equal(window.view(mx.uint32), expected_window.view(mx.uint32)).item()


def test_wide_source_gate_prepares_each_token_once(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import patch

    import numpy as np

    from omlx.patches.inkling2.model import Inkling2Experts, expert_quant_spec

    monkeypatch.setenv("OMLX_INKLING2_FUSED_NVFP4", "0")
    with mx.stream(mx.cpu):
        args = SimpleNamespace(n_routed_experts=16, hidden_size=32, intermediate_size=32,
                               mlp_gate_softcap=7.0, mlp_up_softcap=7.0)
        spec = expert_quant_spec("nvfp4")
        experts = Inkling2Experts(args, spec, spec)
        experts._source_precision = True
        rng = np.random.default_rng(20261124)
        keys = mx.random.split(mx.random.key(20261124), 2)
        for bank in (experts.w13, experts.w2):
            bank.weight = mx.array(rng.integers(0, 1 << 32, bank.weight.shape, dtype=np.uint32))
            bank.scales = mx.array(rng.integers(40, 65, bank.scales.shape, dtype=np.uint8))
            bank.global_scale = mx.arange(16, dtype=mx.float32) + 80.0
        hidden = mx.random.normal((256, 32), key=keys[0]).astype(mx.bfloat16)
        indices = mx.argsort(mx.random.uniform(shape=(256, 16), key=keys[1]), axis=-1)[:, :8]
        weights = mx.broadcast_to(mx.arange(8, dtype=mx.float32) * 0.014 + 0.1, indices.shape)
        reference = mx.concatenate([
            experts(hidden[start:start + 64], indices[start:start + 64], weights[start:start + 64])
            for start in range(0, hidden.shape[0], 64)
        ])
        prepared_rows = []
        original_prepare = kernels.nvfp4_gather_input

        def report_shape(rows):
            prepared_rows.append(rows.size // rows.shape[-1])
            return original_prepare(rows)

        with patch.object(kernels, "nvfp4_gather_input", report_shape):
            result = experts(hidden, indices, weights)

        assert mx.array_equal(result.view(mx.uint16), reference.view(mx.uint16)).item()
        assert prepared_rows == [256, 2048]
