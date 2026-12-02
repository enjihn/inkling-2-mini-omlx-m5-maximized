# Inkling 2 Mini · oMLX M5 Maximized

Run Thinking Machines’ Inkling 2 Mini on Apple silicon with its official target weights. This fork of oMLX tunes Metal kernels for the M5 Max. It serves one local chat request at a time and supports 256K-token prompts. [Upstream oMLX](https://github.com/jundot/omlx) · [Release](https://github.com/enjihn/inkling-2-mini-omlx-m5-maximized/releases/tag/m5-maximized-2026.12.01.2)

![The local API sends the prompt through Metal prefill. DFlash2 proposes up to three tokens at a time. The official Inkling target verifies them before the server streams the reply.](docs/m5-maximized/assets/execution.svg)

[Quick start](#quick-start) · [256K performance](#256k-performance) · [Setup and modes](docs/m5-maximized/setup.md) · [Implementation](docs/m5-maximized/implementation.md) · [Credits and licenses](THIRD_PARTY_NOTICES.md)

## Quick start

Use macOS 26.2 or later, arm64 Python 3.13, Git, and full Xcode with the Metal toolchain. The target and default draft take about 21.18 GB on disk. A 256K prompt needs additional unified memory. The server peaked at 56.74 GiB on the 256K coding request with buffer reclaim. [Requirements and limits](docs/m5-maximized/setup.md)

```sh
git clone --branch m5-maximized https://github.com/enjihn/inkling-2-mini-omlx-m5-maximized.git
cd inkling-2-mini-omlx-m5-maximized
./recipe/install
./recipe/serve
```

These commands install the current source. To reproduce the first release, clone the tag `m5-maximized-2026.12.01.2`. The installer builds the native extensions and verifies the checkpoint files. The default server listens on `127.0.0.1:18082`. Send a request from a second terminal. This example selects maximum reasoning effort.

```sh
curl -fsS http://127.0.0.1:18082/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "inkling-mini-native",
    "messages": [{"role": "user", "content": "What is 6 times 7? Give only the number."}],
    "reasoning_effort": 0.99,
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": 0,
    "max_tokens": 2048,
    "stream": false
  }'
```

Look for `42` in `choices[0].message.content` and `stop` in `choices[0].finish_reason`. The output limit counts both reasoning and final-answer tokens.

The optional last-prompt RAM snapshot returned a 256K followup's first token in 4.37 seconds. An independent fresh server took 269.71 seconds on the same followup. All 85 generated tokens matched. Each setting ran once. [Conditions and memory](docs/m5-maximized/benchmarks.md#last-prompt-ram-snapshot)

The default shares long-context attention data across query heads. On the 256K coding fixture, decode rose from 47.23 to 50.14 tok/s. Cold completion took 0.36 seconds longer. With the same prefix cached, mean completion time fell from 9.75 to 9.04 seconds. Every measured request returned the same 418 tokens. [Test conditions and results](docs/m5-maximized/benchmarks.md#two-bank-global-decode-attention-at-256k)

## 256K performance

The first release and MTPLX Quality processed the same two uncached prompts on a 40-core M5 Max with 128 GB of unified memory. Both used the official target weights, maximum reasoning effort, and one request at a time. Each result covers one completed, correct response.

![256K retrieval and coding throughput with the M5 Maximized profile and MTPLX Quality. Exact rates follow in the table.](docs/m5-maximized/assets/throughput.svg)

| Task | Engine | Prefill (prompt tok/s) | Decode (generated tok/s) | Time to correct answer |
| --- | --- | ---: | ---: | ---: |
| Parcel retrieval | M5 Maximized | 1,131.14 | 41.69 | 238.90 s |
| Parcel retrieval | MTPLX Quality 2.13.3 | 1,092.09 | 29.82 | 244.84 s |
| Python function | M5 Maximized | 1,093.80 | 43.04 | 249.61 s |
| Python function | MTPLX Quality 2.13.3 | 1,111.73 | 34.28 | 249.52 s |

M5 Maximized decoded faster on both prompts. MTPLX processed the coding prompt faster and used less memory on both tasks. Peak sampled server memory was 64.71 to 66.63 GiB for this fork and 38.26 to 38.81 GiB for MTPLX. The two synthetic tasks use repeated background text. [Conditions, exact inputs and timing records](docs/m5-maximized/benchmarks.md)

### Later measurements

Each row compares runs on the official target. Rates apply to the stated task and prompt length.

| Change | Measured result |
| --- | --- |
| Use tiled attention on near-full final chunks | The final prefill interval on 261,633-token retrieval fell from **5.71 to 2.86 s**. Peak server memory on 98,303-token retrieval fell from **55.14 to 50.17 GiB**. [Full-request times and limits](docs/m5-maximized/benchmarks.md#near-full-final-prompt-chunks) |
| Extend final-layer prefill to 81,921 through 262,144 tokens | On 98,303-token retrieval, prefill rose from **1,623.69 to 1,671.05 tok/s**. On 131,097-token structured output, it rose from **1,328.74 to 1,381.02 tok/s**. Both answers matched token for token. [Matched runs](docs/m5-maximized/benchmarks.md#final-layer-prefill-from-81921-to-262144-tokens) |
| Recover unused buffers under memory pressure | The 262,144-token coding prompt finished at **1,238.70 prefill tok/s** with two buffer reclaims and zero restarts. [Speed by cache position](docs/m5-maximized/benchmarks.md#how-prefill-speed-changes-as-the-cache-grows) |
| Release unused buffers before the final 256K chunk | Peak process memory fell from **66.63 to 56.84 GiB**. All 418 coding tokens matched. [Peak memory](docs/m5-maximized/benchmarks.md#peak-memory-on-the-256k-coding-fixture) |
| Skip unused final-layer work at 256K | Coding prefill rose from **1,164.53 to 1,282.60 tok/s**. All 418 tokens matched. [Matched 256K runs](docs/m5-maximized/benchmarks.md#final-layer-prefill-at-256k) |
| Fuse controller inputs and reuse prompt buffers | An earlier comparison reached **1,587.15 tok/s** on 98,303-token retrieval and **1,571.80 tok/s** on 131,097-token structured output, gains of 10.1% and 17.0%. [Earlier runs](docs/m5-maximized/benchmarks.md#prefill-between-80k-and-256k) |

## What ships

| Component | Role |
| --- | --- |
| Official Inkling 2 Mini | Supplies the target, tokenizer, chat template, and bundled DSpark draft. The target keeps its published NVFP4 and MXFP8 experts and BF16 output head. |
| Inco AI DFlash2 | Proposes up to three tokens per cycle. The target verifies the proposals using its full valid vocabulary. The launcher also supports DSpark and direct target decoding. |
| oMLX and MLX | Provide the server, model support, and Metal runtime. This fork adds shape-specific prefill, bounded local KV storage, and target verification kernels. |

The source starts at oMLX v0.8.2. The implementation guide identifies later upstream contributions and downstream changes. The installation downloads the target and draft from their publishers. [Implementation and upstream diff](docs/m5-maximized/implementation.md) · [Official target](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/ed40e7da625f594fc9c4990f5f66be24873c22d7) · [DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/tree/4f9088ea66c21f2b99ed657d1941c306b03e84d2) · [Apache 2.0 license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
