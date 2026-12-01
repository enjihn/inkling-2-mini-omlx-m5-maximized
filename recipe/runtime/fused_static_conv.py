"""Fuse Inkling's four causal taps with the rollback-window output."""

from functools import lru_cache

import mlx.core as mx


SOURCE = r"""
    const uint col = thread_position_in_grid.x;
    if (col >= WIDTH) return;
    float window[ROWS + 3];
    #pragma unroll
    for (uint i = 0; i < 3; ++i) {
        window[i] = state[i * state_strides[1] + col * state_strides[2]];
        xp[i * WIDTH + col] = window[i];
    }
    #pragma unroll
    for (uint i = 0; i < ROWS; ++i) {
        window[3 + i] = float(x[i * x_strides[1] + col * x_strides[2]]);
        xp[(3 + i) * WIDTH + col] = window[3 + i];
    }

    float taps[4];
    #pragma unroll
    for (uint j = 0; j < 4; ++j) taps[j] = float(w[col * w_strides[0] + j * w_strides[1]]);
    #pragma unroll
    for (uint row = 0; row < ROWS; ++row) {
        float sum = taps[0] * window[row];
        #pragma unroll
        for (uint j = 1; j < 4; ++j) {
            sum = CONTRACT ? fma(taps[j], window[row + j], sum) : sum + taps[j] * window[row + j];
        }
        const float rounded = float(W(sum));
        y[row * WIDTH + col] = X((rounded + window[row + 3]) * scale);
    }
"""


@lru_cache(maxsize=1)
def make_kernel():
    return mx.fast.metal_kernel(
        name="inkling_fused_static_conv", input_names=["x", "w", "state", "scale"],
        output_names=["y", "xp"], header="#pragma clang fp contract(off)\n",
        source=SOURCE, ensure_row_contiguous=False,
    )


def fused(x, w, state, scale, contract=False):
    b, rows, width = x.shape
    return make_kernel()(
        inputs=[x, w, state, mx.array(scale, dtype=mx.float32)],
        template=[("ROWS", rows), ("WIDTH", width), ("X", x.dtype), ("W", w.dtype), ("CONTRACT", contract)],
        grid=(((width + 127) // 128) * 128, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[x.shape, (b, rows + 3, width)],
        output_dtypes=[x.dtype, mx.float32],
    )


PREFILL_SOURCE = r"""
    const uint col = thread_position_in_grid.x;
    if (col >= WIDTH) return;
    const uint first = thread_position_in_grid.y * TILE;
    const uint stop = min(first + TILE, uint(ROWS));
    const device bfloat* input = x + col * x_strides[2];
    const device float* history = state + col * state_strides[2];
    const device bfloat* taps = w + col * w_strides[0];
    const float w0 = float(taps[0]);
    const float w1 = float(taps[w_strides[1]]);
    const float w2 = float(taps[2 * w_strides[1]]);
    const float w3 = float(taps[3 * w_strides[1]]);
    float a, b, c;
    if (first == 0) {
        a = history[0];
        b = history[state_strides[1]];
        c = history[2 * state_strides[1]];
    } else {
        a = float(input[(first - 3) * x_strides[1]]);
        b = float(input[(first - 2) * x_strides[1]]);
        c = float(input[(first - 1) * x_strides[1]]);
    }
    for (uint row = first; row < stop; ++row) {
        const float d = float(input[row * x_strides[1]]);
        const float sum = ((w0 * a + w1 * b) + w2 * c) + w3 * d;
        y[row * WIDTH + col] = bfloat((float(bfloat(sum)) + d) * scale);
        if (row >= ROWS - 3) {
            next_state[(row - (ROWS - 3)) * WIDTH + col] = d;
        }
        a = b;
        b = c;
        c = d;
    }
"""


@lru_cache(maxsize=1)
def make_prefill_kernel():
    return mx.fast.metal_kernel(
        name="inkling_prefill_static_conv", input_names=["x", "w", "state", "scale"],
        output_names=["y", "next_state"], header="#pragma clang fp contract(off)\n",
        source=PREFILL_SOURCE, ensure_row_contiguous=False,
    )


def fused_prefill(x, w, state, scale):
    """Apply four causal taps and emit only the three rows needed by prefill."""
    batch, rows, width = x.shape
    if (batch != 1 or rows < 32 or w.shape != (width, 4) or state.shape != (1, 3, width)
            or x.dtype != mx.bfloat16 or w.dtype != mx.bfloat16 or state.dtype != mx.float32):
        raise ValueError("The compact prefill kernel requires singleton BF16 rows and FP32 history")
    tile = 8
    return make_prefill_kernel()(
        inputs=[x, w, state, mx.array(scale, dtype=mx.float32)],
        template=[("ROWS", rows), ("WIDTH", width), ("TILE", tile)],
        grid=(((width + 127) // 128) * 128, (rows + tile - 1) // tile, 1),
        threadgroup=(128, 1, 1), output_shapes=[x.shape, state.shape],
        output_dtypes=[mx.bfloat16, mx.float32],
    )
