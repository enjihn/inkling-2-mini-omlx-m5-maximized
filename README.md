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

On 4,096-, 5,103- and 8,192-token prompts, the default reduced peak server RAM by **1.59 to 2.27 GiB** across six paired tests. All 12 answers passed. Prefill improved in five pairs. [Memory, speed and output checks](docs/m5-maximized/benchmarks.md#peak-server-memory-from-4k-to-8k)

At 16,384 input tokens, releasing idle Metal buffers before the final prefill chunk cut peak server RAM by **5.59 to 7.84 GiB** across three paired tests. [Memory and speed measurements](docs/m5-maximized/benchmarks.md#peak-server-memory-at-16k)

For fresh 262,144-token prompts, `./recipe/serve --low-memory-256k` cut peak server RAM by **5.28 and 5.48 GiB** on two paired retrieval tests. Pooled prefill was **4.3% slower**. Post-request RAM stayed near 37.8 GiB. [Per-run timings and memory](docs/m5-maximized/benchmarks.md#optional-peak-memory-reduction-at-256k)

Cold prefill with `--last-prompt-cache` rose from **1,241 to 1,290 tok/s** on a 262,144-token retrieval prompt across two run orders. First-token time improved by 1.56 and 14.31 seconds. [Cold 256K results](docs/m5-maximized/benchmarks.md#cold-256k-prefill-with-the-snapshot-cache)

In a 256K retrieval test, `--last-prompt-cache` reused 260,096 tokens after an edit to the final instruction. Time to the first token fell from **213.49 to 3.85 seconds**. All 288 output tokens matched a fresh run. Two consecutive exact repeats reached their first token in **1.16 and 1.14 seconds** in a separate run. [Tail-edit results](docs/m5-maximized/benchmarks.md#reuse-after-a-tail-edit) · [Repeat timings](docs/m5-maximized/benchmarks.md#repeated-requests-with-the-snapshot-cache)

The optional last-prompt RAM snapshot returned a 256K followup's first token in 4.37 seconds. An independent fresh server took 269.71 seconds on the same followup. All 85 generated tokens matched. Each setting ran once. [Conditions and memory](docs/m5-maximized/benchmarks.md#last-prompt-ram-snapshot) Under memory pressure, a separate 24K followup reached its first token in 1.95 seconds after buffer reclaim, compared with 14.29 seconds without a cache hit. [Conditions](docs/m5-maximized/benchmarks.md#snapshot-reclaim-under-memory-pressure) With the snapshot enabled, matched 24K cold prefill rose from **2,089 to 2,475 tok/s** across two run orders. [Controller results](docs/m5-maximized/benchmarks.md#cold-prefill-with-the-snapshot-cache)

The default shares long-context attention data across query heads. On the 256K coding fixture, decode rose from 47.23 to 50.14 tok/s. Cold completion took 0.36 seconds longer. With the same prefix cached, mean completion time fell from 9.75 to 9.04 seconds. Every measured request returned the same 418 tokens. [Test conditions and results](docs/m5-maximized/benchmarks.md#two-bank-global-decode-attention-at-256k)

<a id="256k-performance"></a>

## Prefill and decode

On a 163,840-token retrieval task, pooled cold prefill rose from **1,564 to 1,597 tok/s**. On a 196,608-token structured-output task, it rose from **1,459 to 1,474 tok/s**. Each build ran each task twice, in opposite orders. All responses matched token for token. [160K results](docs/m5-maximized/benchmarks.md#cold-prefill-at-160k) · [192K results](docs/m5-maximized/benchmarks.md#cold-prefill-at-192k)

With the current default, cold prefill rose from **1,730 to 1,791 tok/s** on 96K retrieval and from **1,671 to 1,705 tok/s** on 128K structured output. Each build ran each prompt twice, in opposite orders. All eight answers matched their reference tokens. [Per-run timings](docs/m5-maximized/benchmarks.md#cold-prefill-at-96k-and-128k)

Cold prefill on a 65,536-token retrieval prompt rose from **1,826 to 2,000 tok/s**. Both runs returned the same 152 tokens. On 81,920-token retrieval, prefill moved from **1,731 to 1,914 tok/s**. In an earlier 256K test of the 32-chunk change alone, the previous schedule had the higher pooled rate. [Matched requests](docs/m5-maximized/benchmarks.md#cold-prefill-from-64k-to-256k) On one 262,144-token coding prompt, the combined schedule raised pooled prefill from **1,290 to 1,309 tok/s**, with all 418 output token IDs matching. [256K results](docs/m5-maximized/benchmarks.md#cold-prefill-at-exactly-256k) At 229,409 tokens, pooled retrieval prefill rose from **1,338 to 1,355 tok/s**, while complete-response time improved in one pair and regressed in the other. [224K results](docs/m5-maximized/benchmarks.md#cold-prefill-at-224k)

On a 262,337-token retrieval prompt, the final 192-row chunk took **0.99 seconds**, down from **1.36 seconds**. Both runs returned the same 207 tokens. [Short final chunks](docs/m5-maximized/benchmarks.md#short-final-chunks-above-256k) On a separate 260,289-token retrieval prompt, the final chunk fell from **1.14 to 0.66 seconds** and both runs returned the same 200 tokens. [Below 256K](docs/m5-maximized/benchmarks.md#short-final-chunks-below-256k)

On an 81,920-token retrieval request, the December 2 recipe cut the final prefill interval from **2.38 to 1.74 seconds**. On 262,401-token retrieval, the interval went from **1.10 to 0.59 seconds**. These figures cover the last chunk and the preceding buffer cleanup. Complete responses took 0.28 and 4.16 seconds longer in the two middle-range tests. [Complete request times and memory](docs/m5-maximized/benchmarks.md#final-capture-prefill)

On fresh prompts, recipe `.12` raised prefill from **1,580 to 1,825 tok/s** at 73,729 tokens and from **1,736 to 1,891** at 81,920. Both answers matched token for token. [Matched requests](docs/m5-maximized/benchmarks.md#prefill-at-72k-and-80k)

Release `.11` reached **2,620 prompt tok/s at 24,577 tokens** and **2,087 at 65,536**. The previous default reached 2,363 and 1,959 on the same tasks. On a 262,401-token retrieval prompt, prefill rose from 939 to 1,264 tok/s. The generated tokens matched for each task. [Measurements and conditions](docs/m5-maximized/benchmarks.md#prefill-at-24k-64k-and-above-256k)

![256K rates for this recipe and MTPLX Quality, respectively. Retrieval prefill 1,310.23 and 977.42, decode 46.25 and 29.89. Coding prefill 1,096.48 and 906.35, decode 42.93 and 34.61.](docs/m5-maximized/assets/throughput.svg)

Release .10 at public commit `2aa0a63` and MTPLX Quality 2.13.3 each completed one uncached retrieval request and one uncached coding request on a 40-core M5 Max with 128 GB. Each prompt contained 262,144 tokens. Both used Max reasoning, temperature 1.0 and seed 20261205. All four answers passed.

| Task | Engine | Prefill tok/s | Decode tok/s | First token | Complete answer |
| --- | --- | ---: | ---: | ---: | ---: |
| Retrieval | This recipe | 1,310.23 | 46.25 | 200.45 s | 206.53 s |
| Retrieval | MTPLX Quality | 977.42 | 29.89 | 269.64 s | 273.02 s |
| Coding | This recipe | 1,096.48 | 42.93 | 239.48 s | 249.06 s |
| Coding | MTPLX Quality | 906.35 | 34.61 | 290.76 s | 302.86 s |

The recipe used DFlash2. MTPLX used its bundled MTP draft. Persistent prefix caches were off. The target weight files matched by hash. Each row is one response. The inputs contain repeated background text, and sampled answer lengths differed. Other isolated GPU tests ran between the retrieval sessions. Per-request GPU clocks and thermal state were not recorded.

A separate MTPLX run loaded the official checkpoint directory with its SSD session cache enabled and zero cache hits. It reached 1,152.63 prefill tok/s on coding. Conditions differed between runs. [Comparison details](docs/m5-maximized/benchmarks.md#current-256k-comparison)

<details>
<summary>Earlier improvements to prefill and memory</summary>

Each row compares runs on the official target. Rates apply to the stated task and prompt length.

| Change | Measured result |
| --- | --- |
| Use tiled attention on near-full final chunks | The final prefill interval on 261,633-token retrieval fell from **5.71 to 2.86 s**. Peak server memory on 98,303-token retrieval fell from **55.14 to 50.17 GiB**. [Full-request times and limits](docs/m5-maximized/benchmarks.md#near-full-final-prompt-chunks) |
| Extend final-layer prefill to 81,921 through 262,144 tokens | On 98,303-token retrieval, prefill rose from **1,623.69 to 1,671.05 tok/s**. On 131,097-token structured output, it rose from **1,328.74 to 1,381.02 tok/s**. Both answers matched token for token. [Matched runs](docs/m5-maximized/benchmarks.md#final-layer-prefill-from-81921-to-262144-tokens) |
| Recover unused buffers under memory pressure | The 262,144-token coding prompt finished at **1,238.70 prefill tok/s** with two buffer reclaims and zero restarts. [Speed by cache position](docs/m5-maximized/benchmarks.md#how-prefill-speed-changes-as-the-cache-grows) |
| Release unused buffers before the final 256K chunk | Peak process memory fell from **66.63 to 56.84 GiB**. All 418 coding tokens matched. [Peak memory](docs/m5-maximized/benchmarks.md#peak-memory-on-the-256k-coding-fixture) |
| Skip unused final-layer work at 256K | Coding prefill rose from **1,164.53 to 1,282.60 tok/s**. All 418 tokens matched. [Matched 256K runs](docs/m5-maximized/benchmarks.md#final-layer-prefill-at-256k) |
| Fuse controller inputs and reuse prompt buffers | An earlier comparison reached **1,587.15 tok/s** on 98,303-token retrieval and **1,571.80 tok/s** on 131,097-token structured output, gains of 10.1% and 17.0%. [Earlier runs](docs/m5-maximized/benchmarks.md#prefill-between-80k-and-256k) |

</details>

## What ships

| Component | Role |
| --- | --- |
| Official Inkling 2 Mini | Supplies the target, tokenizer, chat template, and bundled DSpark draft. The target keeps its published NVFP4 and MXFP8 experts and BF16 output head. |
| Inco AI DFlash2 | Proposes up to three tokens per cycle. The target verifies the proposals using its full valid vocabulary. The launcher also supports DSpark and direct target decoding. |
| oMLX and MLX | Provide the server, model support, and Metal runtime. This fork adds shape-specific prefill, bounded local KV storage, and target verification kernels. |

The source starts at oMLX v0.8.2. The implementation guide identifies later upstream contributions and downstream changes. The installation downloads the target and draft from their publishers. [Implementation and upstream diff](docs/m5-maximized/implementation.md) · [Official target](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/ed40e7da625f594fc9c4990f5f66be24873c22d7) · [DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/tree/4f9088ea66c21f2b99ed657d1941c306b03e84d2) · [Apache 2.0 license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
