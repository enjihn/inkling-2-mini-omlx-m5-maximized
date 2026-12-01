"""M5 kernels for full and final 2,048-row prefill chunks."""
from functools import cache

import mlx.core as mx


@cache
def sigmoid_table():
    bits = mx.arange(65536, dtype=mx.uint32).astype(mx.uint16)
    return mx.sigmoid(bits.view(mx.bfloat16).astype(mx.float32))


@cache
def gate_kernel():
    return mx.fast.metal_kernel(
        name="inkling_prompt_strided_gate_table",
        input_names=["attended", "gate", "sigmoids"], output_names=["result"],
        ensure_row_contiguous=False,
        source="""
            uint component = thread_position_in_grid.x;
            uint head = thread_position_in_grid.y;
            uint position = thread_position_in_grid.z;
            uint channel = head * HEAD_WIDTH + component;
            size_t gate_index = position * gate_strides[1] + channel * gate_strides[2];
            size_t value_index = head * attended_strides[1] + position * attended_strides[2]
                               + component * attended_strides[3];
            float weight = sigmoids[as_type<ushort>(gate[gate_index])];
            result[position * CHANNELS + channel] = bfloat(float(attended[value_index]) * weight);
        """,
    )


def output_gate(attended, gate):
    batch, heads, positions, width = attended.shape
    channels = heads * width
    assert batch == 1 and gate.shape == (1, positions, channels)
    assert attended.dtype == gate.dtype == mx.bfloat16
    return gate_kernel()(
        inputs=[attended, gate, sigmoid_table()],
        template=[("HEAD_WIDTH", width), ("CHANNELS", channels)],
        grid=(width, heads, positions), threadgroup=(min(128, width), 1, 1),
        output_shapes=[gate.shape], output_dtypes=[gate.dtype],
    )[0]


def parallel_scales(source):
    """Compute both FP4 scale reciprocals in parallel within each 16-lane block."""
    start = source.index("        const float scale6 = round_positive_e4m3")
    end = source.index("        float error6 =", start)
    original = source[start:end]
    if original.count("round_positive_e4m3") != 2 or original.count("candidate(value,") != 2:
        raise ValueError("The source NVFP4 rounding path has changed")
    return source[:start] + """        const float multiplier = (lane & 1u) ? 0.25f : (1.0f / 6.0f);
        const float scale = round_positive_e4m3(min(block_max * (encoder * multiplier), 448.0f));
        const float reciprocal = min(precise::divide(1.0f, scale * decoder), FLT_MAX);
        const ushort lower = ushort(lane & 16u);
        const float scale6 = simd_shuffle(scale, lower);
        const float scale4 = simd_shuffle(scale, ushort(lower + 1));
        const float value6 = round_e2m1(value * simd_shuffle(reciprocal, lower)) * scale6;
        const float value4 = round_e2m1(value * simd_shuffle(reciprocal, ushort(lower + 1))) * scale4;
""" + source[end:]
