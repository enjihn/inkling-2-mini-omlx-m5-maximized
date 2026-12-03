# Long-context benchmarks

<a id="current-256k-comparison"></a>
## 256K comparison of .10

Release `.10` and MTPLX Quality 2.13.3 each completed one uncached retrieval request and one uncached coding request on a 40-core M5 Max with 128 GB. Each prompt contained 262,144 tokens.

The recipe used the official checkpoint and DFlash2. MTPLX used its pinned Optimized Quality pack and bundled MTP draft. Their target weight files have matching hashes. Both used effort 0.99, temperature 1.0, seed 20261205, and one request at a time. Persistent prefix caches were off. Each server received a short unrelated warmup.

| Task | Engine | Prefill tok/s | Decode tok/s | First token | Complete answer | Output tokens | Peak server |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Retrieval | This recipe | 1,310.23 | 46.25 | 200.45 s | 206.53 s | 288 | 55.43 GiB |
| Retrieval | MTPLX Quality | 977.42 | 29.89 | 269.64 s | 273.02 s | 121 | 38.24 GiB |
| Coding | This recipe | 1,096.48 | 42.93 | 239.48 s | 249.06 s | 418 | 56.76 GiB |
| Coding | MTPLX Quality | 906.35 | 34.61 | 290.76 s | 302.86 s | 445 | 38.38 GiB |

All four answers passed. Each row covers one response. Generated lengths can differ across engines.
The server-memory figures are the peak physical footprint observed in periodic samples during each request. The sampling interval was approximately two seconds.
Other isolated GPU tests ran between the retrieval sessions. Per-request GPU clocks and thermal state were not recorded.

In separate contemporaneous MTPLX 2.13.3 runs, the official checkpoint directory was loaded directly. The SSD session cache was enabled and both prompts recorded zero cache hits. Retrieval reached 1,089.52 prefill and 26.74 decode tok/s. Coding reached 1,152.63 prefill and 35.28 decode tok/s. Both answers passed. Timing and setup varied between these runs and the named-pack comparison. The results cannot isolate an effect of pack metadata or the cache setting.

[Pinned MTPLX Quality pack](https://huggingface.co/Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality/tree/1ee9bded6a180953aae72654fc88110184172d53) · [Measurements](fresh-256k-comparison.json)

To repeat the MTPLX run, use version 2.13.3. Download the pinned Quality pack and start one server for each task.

```sh
hf download Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality \
  --revision 1ee9bded6a180953aae72654fc88110184172d53 --local-dir ./mtplx-quality
mtplx serve --model ./mtplx-quality --model-id inkling-mini-native \
  --profile sustained --generation-mode mtp --reasoning-effort xhigh \
  --context-window 270336 --max-tokens 8192 --ssd-session-cache off \
  --host 127.0.0.1 --port 19593 --yes
```

Send the same warmup and fixture to port 19593. [Request commands and answer checks](#repeat-the-requests)

<a id="two-uncached-256k-requests"></a>

## First release at 256K

On the parcel retrieval task, the fork reached the correct answer in 238.90 seconds and MTPLX in 244.84 seconds. On the coding task, both took about 250 seconds. Most of that time went into reading the 262,144-token prompt. [Per-request records](measurements.json)

| Task | Engine | Prefill (tok/s) | Decode (tok/s) | First token (s) | Correct answer (s) | Output tokens | Peak server (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Retrieval | M5 Maximized | 1,131.14 | 41.69 | 232.145 | 238.897 | 288 | 66.629 |
| Retrieval | MTPLX 2.13.3 | 1,092.09 | 29.82 | 241.439 | 244.840 | 121 | 38.256 |
| Coding | M5 Maximized | 1,093.80 | 43.04 | 240.049 | 249.609 | 418 | 64.710 |
| Coding | MTPLX 2.13.3 | 1,111.73 | 34.28 | 237.204 | 249.520 | 445 | 38.807 |

M5 Maximized used DFlash2. MTPLX loaded the official checkpoint directory directly and used the bundled draft. Both used the original target weights. All four requests passed their checks and stopped normally. [MTPLX](https://github.com/youssofal/MTPLX)

## Test conditions

- 40-core M5 Max with 128 GB of unified memory. AC power and High Power Mode. One active model service during measurement.
- One request at a time. A short warmup preceded each recorded task. The long prompt had zero cached tokens.
- Maximum reasoning effort `0.99`, temperature `1.0`, top-p `1.0`, top-k `0`, min-p `0.0`, repetition penalty `1.0`, seed `20261205`, and an 8,192-token output limit.
- Prefill and decode are the rates reported by the engine in the final streaming usage record. Decode includes reasoning and answer tokens. First token and complete response use client elapsed time. The process and system footprints come from macOS memory samples.

Each task places three relevant facts near the beginning, middle, and end of repeated background text. The retrieval grader expects a JSON array of parcel seals. The coding grader checks a returned Python function on three inputs. Each engine completed one measured response per task. The table measures these two prompts. Sustained decode and performance on other workloads need separate runs.

## Repeat the requests

Start the released server with `./recipe/serve`. From a second terminal in the repository root, run the commands below. The generator uses only Python’s standard library. It recreates the measured request body, including the repeated text, seed, and sampling settings. Each request can take several minutes.

```sh
python3 docs/m5-maximized/fixture.py retrieval | \
  curl -fsSN http://127.0.0.1:18082/v1/chat/completions \
    -H 'Content-Type: application/json' --data-binary @- > retrieval.sse
```

Repeat with `coding` and a new output file. The generator accepts `--model ID` for another OpenAI-compatible server. Set maximum effort in the comparator’s supported request format and confirm it in the rendered prompt. For a matched run, restart the server before each task and keep the prefix cache off. Send the warmup message `Give only the number 42.` with the same sampling settings and a 64-token output limit before the long request.

Read the final streaming usage record. Confirm 262,144 prompt tokens, zero cached tokens, and a `stop` finish reason. Use `prompt_tokens_per_second` and `generation_tokens_per_second` from the engine when available. Record elapsed time at the first generated token and the end of the response. The measured retrieval answer was `[569467, 215769, 730195]`. The coding function must return sorted IDs only for ready orders with a quantity of at least five and a zone other than `restricted`. The checks include an empty list, a boundary quantity of five, and a restricted order.

The JSON record includes hashes of the rendered prompts. Each digest is the SHA-256 of the compact UTF-8 JSON encoding of `[rendered_prompt, []]` with non-ASCII characters preserved. The empty list holds image digests for these text-only prompts. [Measurements](measurements.json) · [Fixture source](fixture.py) · [Kernel replay checks](numerical-checks.json)

## Prefill between 80K and 256K

The current source extends the released 256K prefill rule to fresh text prompts from 81,921 through 262,144 tokens. It fuses controller inputs on full 2,048-token chunks and reuses buffers on eligible chunks when memory permits.

| Actual input | Task | Released prefill | Current prefill | Time to correct answer, released → current |
| ---: | --- | ---: | ---: | ---: |
| 98,303 | Parcel retrieval | 1,441.94 tok/s | 1,587.15 tok/s | 70.62 → 66.72 s |
| 131,097 | Structured output | 1,342.97 tok/s | 1,571.80 tok/s | 105.11 → 91.68 s |

Each profile completed one uncached request per task on a 40-core M5 Max with 128 GB. Both used the official weights, DFlash2, temperature 1.0, seed 20261205 and reasoning effort 0.99. All 155 retrieval tokens and 331 structured-output tokens matched, including reasoning. Peak sampled server memory changed from 51.03 to 52.10 GiB on retrieval and from 52.66 to 48.01 GiB on structured output. Decode speed moved in opposite directions on the two tasks. [Full measurements](long-prefill.json)

To reproduce the request bodies, pass `retrieval-98303` or `structured-131097` to the fixture generator. Use a fresh server for each request. Retrieval ran the released profile first. Structured output used the reverse order. [Fixture generator](fixture.py)

## Final-layer prefill at 256K

On a fresh 262,144-token text request, the standard DFlash2 profile saves the final layer’s keys and values on the first 126 full chunks. It skips final-layer attention and expert work that has no consumer on those chunks. The next full chunk rebuilds the convolution state. The final 2,047 prompt rows produce the draft inputs, and the last prompt token starts generation.

| Coding fixture | Prefill | First token | Correct completion | Peak sampled server memory |
| --- | ---: | ---: | ---: | ---: |
| Control | 1,164.53 tok/s | 225.48 s | 234.02 s | 66.63 GiB |
| Final-layer prefill change | 1,282.60 tok/s | 204.76 s | 213.56 s | 65.80 GiB |

Each profile completed the coding fixture once. Both generated the same 418 tokens. The retrieval fixture matched all 288 output tokens. Its key, value and convolution state matched at all 48 layer visits after repair, after draft capture and at the first decode input. The captured draft inputs and seed logits also matched. A forced eviction discarded the incomplete state and replayed the first chunk from zero.

Both tests used one request, the official weights, maximum reasoning effort, temperature 1.0 and seed 20261205 on a 40-core M5 Max with 128 GB. Use `./recipe/serve --no-terminal-kv-only-256k` to disable this change. [Run records and limits](terminal-256k.json)

## Peak memory on the 256K coding fixture

The default server releases unused Metal buffers after prompt token 260,096. The final 2,047 rows use different buffer sizes. This changes one allocation decision on eligible 262,144-token DFlash2 requests.

| Profile | Peak server memory | Prefill | Decode | Time to correct answer |
| --- | ---: | ---: | ---: | ---: |
| Previous default | 66.63 GiB | 1,227.77 tok/s | 46.22 tok/s | 222.79 s |
| Release unused buffers | 56.84 GiB | 1,240.25 tok/s | 46.51 tok/s | 220.60 s |

Peak server memory fell by **9.79 GiB (14.7%)**. macOS reported the peak physical footprint of each test server. Periodic samples alone recorded 65.44 and 55.24 GiB. Both functions passed the coding fixture. All 418 generated tokens matched, including reasoning.

Each profile ran once on a 40-core M5 Max with 128 GB. Both used the official target weights, DFlash2, maximum effort, temperature 1.0 and seed 20261205. The timing difference is too small to establish a speed gain. [Run record](final-prefill-memory.json)

## Reclaiming memory during 256K prefill

With a fresh 262,144-token coding prompt, the scheduler twice predicted that the next chunk would exceed its memory budget. It released idle Metal buffers at 219,136 and 239,616 cached tokens. Processing continued from each position. The predicted shortfalls were 212.6 MiB and 38.1 MiB.

| Metric | Previous default | With buffer reclaim |
| --- | ---: | ---: |
| Full-request prefill | 897.44 tok/s | 1,238.70 tok/s |
| Decode | 44.58 tok/s | 42.88 tok/s |
| First generated token | 292.61 s | 212.02 s |
| Correct completion | 301.80 s | 221.62 s |
| Peak server memory | 57.42 GiB | 56.74 GiB |
| Prefill pauses / full restarts | 2 / 1 | 0 / 0 |

Both profiles used the official target, DFlash2, reasoning effort 0.99, temperature 1.0 and seed 20261205. Both stopped normally and passed the code check with the same 418 output tokens. Each profile ran once. Available memory varied between the runs. The previous default discarded 14,336 prompt tokens at its first pause.

### Fixed memory budget at 6,144 tokens

A separate test started the same 262,144-token request in each profile. At cache position 6,144, both schedulers received a 72 GiB soft memory budget for the next chunk. The previous default discarded all 6,144 cached tokens and restarted at zero. The new default freed 19.514 GiB of idle buffers. Its revised peak estimate was 54.279 GiB. The hard memory check allowed it to continue through 8,192 tokens without a retry. The test stopped at those decisions. [Memory budget and measured bytes](prefill-reclaim-256k.json)

### How prefill speed changes as the cache grows

| Cache position at start | Cache position at end | Prompt tokens processed | Scheduler throughput |
| ---: | ---: | ---: | ---: |
| 0 | 65,536 | 65,536 | 2,000.98 tok/s |
| 65,536 | 131,072 | 65,536 | 1,470.54 tok/s |
| 131,072 | 196,608 | 65,536 | 1,093.52 tok/s |
| 196,608 | 262,143 | 65,535 | 888.72 tok/s |

Each row divides the tokens processed by the total scheduler time for 32 consecutive chunks. The last prompt token starts decode. The server reported **1,238.70 tok/s** for the complete prefill. Earlier full-request results reached 1,587.15 tok/s on a 98,303-token retrieval prompt and 1,571.80 tok/s on a 131,097-token structured-output prompt. [Full run and segment timings](prefill-reclaim-256k.json)

## Final-layer prefill from 81,921 to 262,144 tokens

On eligible fresh DFlash2 text requests, the server stores the final layer’s keys and values and skips the rest of that layer on interior full chunks. It runs ordinary full chunks before the draft needs the final layer’s output. The previous default used this path at exactly 262,144 tokens. The new default extends it down to 81,921 tokens.

| Task | Actual prompt | Previous prefill | New prefill | Previous completion | New completion |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parcel retrieval | 98,303 tokens | 1,623.69 tok/s | 1,671.05 tok/s | 64.48 s | 63.42 s |
| Structured output | 131,097 tokens | 1,328.74 tok/s | 1,381.02 tok/s | 106.67 s | 103.16 s |

Each profile completed each task once and passed its correctness checks. The previous default ran first on retrieval. The new default ran first on structured output. The same 40-core M5 Max with 128 GB used the official target, DFlash2, effort 0.99, temperature 1.0 and seed 20261205. Each request started with an empty prompt cache.

The new default skipped final-layer work on 45 and 62 chunks, respectively. Both profiles generated the same 155 retrieval tokens and 331 structured-output tokens. Prefill improved 2.9% and 3.9% within these pairs. Rates varied across sessions. Earlier tests recorded 1,587.15 and 1,571.80 tok/s on the same two prompts. Those earlier rates belong to a separate comparison. [Earlier tests](#prefill-between-80k-and-256k)

Peak sampled server memory rose from 52.78 to 54.99 GiB on retrieval and fell from 48.43 to 48.28 GiB on structured output.

A separate replay of the 98,303-token prompt compared the two implementations after cache repair. The key, value and convolution state matched at all 48 layer visits. The four draft inputs over the 2,047-row capture window, the first decode input’s four captured states and its target logits also matched. [Timings and state replay](terminal-prefill-range.json)

## Near-full final prompt chunks

The default DFlash2 profile uses tiled global attention when an eligible long prompt ends with 1,536 to 2,046 prefill rows. It releases unused buffers from the preceding full chunk before it processes that final group of rows. A prompt of exactly 262,144 tokens ends with 2,047 prefill rows and keeps its previous execution path.

| Actual prompt | Final rows | Buffer release and final chunk | Peak server memory | Whole-prompt prefill | Time to correct answer |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 98,303 | 2,046 | 2.56 → 2.42 s | 55.14 → 50.17 GiB | 1,580.16 → 1,289.27 tok/s | 64.60 → 79.17 s |
| 261,633 | 1,536 | 5.71 → 2.86 s | 57.36 → 52.18 GiB | 938.03 → 1,063.66 tok/s | 282.44 → 249.22 s |

Each pair shows the previous default followed by the new one. Both profiles ran the same cold parcel retrieval once at maximum effort. The final-chunk timing includes the preceding chunk’s buffer-management overhead. Peak memory is the server process’s lifetime peak as reported by macOS. The measured final interval fell by 0.15 s at 98,303 tokens and 2.84 s at 261,633 tokens. The complete 98,303-token request took 14.57 s longer. The complete 261,633-token request finished 33.22 s sooner. Most of each wall-time difference occurred in earlier chunks that used the same kernels.

The complete responses matched all 155 and 123 reference tokens, respectively. A separate replay compared all eight global-attention visits on the 98,303-token prompt. All 88,031,232 BF16 values matched across the actual final chunk and a 1,536-row slice. The first target logits and four draft captures also matched. [Measurements and conditions](near-full-final-prefill.json)

Use `retrieval-98303` or `retrieval-261633` with the [fixture generator](fixture.py) to repeat these requests.

## Last-prompt RAM snapshot

The optional `--last-prompt-cache` mode keeps the last prompt endpoint and an earlier aligned boundary in RAM for the current server session. A matching followup can reuse the compatible boundary. The comparison below uses one 262,144-token retrieval prompt and a followup on a 40-core M5 Max with 128 GB, the official target, DFlash2, effort 0.99, and temperature 1.0. Each test used one request at a time.

| Followup | Cached tokens | First token | Complete answer |
| --- | ---: | ---: | ---: |
| Last-prompt snapshot | 260,096 | 4.37 s | 6.01 s |
| Fresh reference | 0 | 269.71 s | 271.83 s |
| Earlier paged RAM cache, 32 GiB limit | 262,143 | 16.39 s | 19.13 s |
| Earlier disk cache | 262,143 | 14.59 s | 17.10 s |

The snapshot run began with an empty cache. The independent reference ran the identical followup on a fresh server. Both returned the expected seals and all 85 generated token IDs matched. The paged RAM and disk results came from separate sessions. The RAM cache held 29.23 GiB, including warmup entries. Its test experienced system swap and memory pressure.

The snapshot server reached a cumulative process high-water mark of 57.41 GiB across the cold prompt and followup. The paged RAM server reached 88.89 GiB across its session. These high-water figures are distinct from sampled process peaks. The corrected 4K suite also checked matching repeats, followups, an earlier boundary, and changed prefixes against fresh output. These tests cover the measured requests and seed. [Measurements](last-prompt-cache.json)

## Repeated requests with the snapshot cache

The server can keep the saved prompt endpoint across exact repeats. It checks the active memory limits before it gives the new request its own cache descriptors. The working request can then update its keys, values and convolution state. When memory is tight, the request can take the cache hit and consume the snapshot.

One server processed these four requests in order. The final request reversed the parcel order in the instruction. The first three answers matched all 223 tokens of their fresh reference. The edited answer matched all 288 tokens of its fresh reference.

| Request | Reused prompt tokens | First token | Complete answer | Peak sampled server memory |
| --- | ---: | ---: | ---: | ---: |
| Cold request | 0 | 208.33 s | 212.52 s | 55.23 GiB |
| First exact repeat | 262,143 | 1.16 s | 5.31 s | 45.94 GiB |
| Second exact repeat | 262,143 | 1.14 s | 5.51 s | 45.97 GiB |
| Edited tail | 260,096 | 4.14 s | 10.82 s | 54.79 GiB |

All prompts contained 262,144 tokens. The test used the official weights, effort 0.99, temperature 1.0 and seed 20261205. The process reached its lifetime peak of 56.92 GiB during the cold request. In a separate 256K coding session, the previous selector reused 262,143 tokens on the first exact repeat and zero on the second. [Run records](snapshot-repeat-retention.json)

To repeat the sequence, use the requests in [Reuse after a tail edit](#reuse-after-a-tail-edit). Send the original request three times, then send the edited request. Keep the server running throughout.

## Reuse after a tail edit

Two 262,144-token prompts differed in four tokens near the end. The change reversed the requested parcel order. The first difference was at token index 262,117, counting from zero. The updated selector restored the matching 260,096-token snapshot and processed the final 2,048 tokens.

| Request | Recipe | Cached tokens | First token | Complete answer | Sampled peak | Output tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original | Previous | 0 | 207.03 s | 210.99 s | 56.87 GiB | 223 |
| Original | Updated | 0 | 205.88 s | 209.91 s | 56.95 GiB | 223 |
| Edited | Previous | 0 | 213.49 s | 219.72 s | 55.78 GiB | 288 |
| Edited | Updated | 260,096 | 3.85 s | 10.03 s | 54.48 GiB | 288 |

Each version received the original request and the edited request once, on its own fresh server after an unrelated warmup. Both versions returned the correct parcel seals in the requested order. All 223 original output tokens matched between versions. All 288 edited output tokens also matched a separate fresh reference.

The test used one 40-core M5 Max with 128 GB, the official target weights, DFlash2 depth three, reasoning effort 0.99, temperature 1.0 and seed 20261205. The table reports elapsed client time and peak sampled server memory. [Settings and measurements](snapshot-tail-edit.json)

### Repeat the tail edit

Start the server with `--last-prompt-cache`. Run these commands from the repository root. Send both requests to the same server in the order shown.

```sh
python3 docs/m5-maximized/fixture.py retrieval > /tmp/inkling-edited.json
python3 - <<'PYTHON'
import json
from pathlib import Path

request = json.loads(Path('/tmp/inkling-edited.json').read_text())
message = request['messages'][0]
order = '0341, 2713 and 8420'
assert message['content'].count(order) == 1
message['content'] = message['content'].replace(order, '8420, 2713 and 0341')
Path('/tmp/inkling-original.json').write_text(json.dumps(request))
PYTHON
curl -fsSN http://127.0.0.1:18082/v1/chat/completions \
  -H 'Content-Type: application/json' --data-binary @/tmp/inkling-original.json
curl -fsSN http://127.0.0.1:18082/v1/chat/completions \
  -H 'Content-Type: application/json' --data-binary @/tmp/inkling-edited.json
```

## Cold 256K prefill with the snapshot cache

On a fresh text prompt of exactly 262,144 tokens, `--last-prompt-cache` now uses the standard profile's global-attention kernels earlier. The change covers seven attention calls in each of 38 full chunks. It leaves enough state to resume from the saved prefix.

| Order | Previous prefill | Updated prefill | First token saved | Complete answer saved | Time saved in 38 changed chunks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous first | 1,278.29 tok/s | 1,288.21 tok/s | 1.56 s | 0.88 s | 2.86 s |
| Updated first | 1,205.96 tok/s | 1,290.83 tok/s | 14.31 s | 14.64 s | 6.18 s |

Pooled cold prefill rose from **1,241.09 to 1,289.54 tok/s** on one retrieval task. Each rate divides the combined prompt tokens by their combined server-reported prefill time. In the second pair, some of the time difference came from other chunks.

All four cold requests returned the same 288 tokens. Each follow-up reused 260,096 tokens and matched the 85-token fresh reference. The saved endpoint at 262,143 and the aligned snapshot at 260,096 matched across all 48 visits, including the keys, values, convolution state and draft inputs. Hashing began after the cold response in the first pair. In the second pair the follow-up used the regular server and reached its first token in 4.53 seconds on the previous build and 4.38 seconds on the updated build.

Each request pair used the official weights, DFlash2 depth three, effort 0.99, temperature 1.0 and seed 20261205 on a 40-core M5 Max with 128 GB. Each server started with an empty cache and received an unrelated warmup. [Individual runs and state checks](snapshot-schedule-256k.json)

## Cold prefill with the snapshot cache

With `--last-prompt-cache`, eligible fresh DFlash2 prompts from 16,386 through 81,920 tokens use fused controller inputs on full 2,048-token chunks. This keeps the published target weights and controller precision.

| Cold prompt and run order | Previous prefill | Candidate prefill |
| --- | ---: | ---: |
| 24,577 structured, previous first | 2,251.18 tok/s | 2,595.11 tok/s |
| 24,577 structured, candidate first | 1,948.44 tok/s | 2,365.26 tok/s |
| 65,536 retrieval, previous first | 1,637.84 tok/s | 2,055.47 tok/s |

The 24,577-token pooled rates were **2,088.99 and 2,475.03 tok/s**, respectively. Each rate divides the combined input tokens by the combined prefill time. Both run orders returned the same 289 cold and 136 followup tokens. All four 24,632-token followups reused 22,528 tokens.

The 65,536-token result is one pair. Both cold answers returned the same 152 tokens. Both followups returned the same 187 tokens. Under the observed memory pressure, the previous run retried prefill and its followup reused no tokens. The candidate followup reused 63,488. This pair does not compare cache-hit speed.

All runs used the official target weights, DFlash2 depth three, effort 0.99, temperature 1.0 and seed 20261205. A separate instrumented 24,577-token run compared retained snapshot allocations, cache metadata, convolution state and draft taps. They matched. Its followup timings included hashing and are not part of the speed comparison. These tests cover the stated tasks and seeds. [Run data](snapshot-cold-controller.json)

## Snapshot reclaim under memory pressure

With `--last-prompt-cache`, eligible fresh DFlash2 prompts can release sufficient idle Metal buffers before prefill eviction. The existing memory limits and fallback remain active.

| 24,632-token followup | Cached tokens | First token | Complete answer |
| --- | ---: | ---: | ---: |
| Candidate, first | 22,528 | 1.88 s | 3.20 s |
| Previous | 0 | 14.29 s | 15.60 s |
| Candidate, second | 22,528 | 1.95 s | 3.26 s |

Each run started a fresh server, used a short unrelated warmup, and sent the same 24,577-token cold structured request and followup. The runs used the official target weights, DFlash2 depth three, effort 0.99, temperature 1.0 and seed 20261205. Both candidate runs retained a usable aligned snapshot under the observed memory pressure. The previous run retried prefill and did not reuse a boundary. All cold answers matched across 289 token IDs. All followup answers matched across 136 token IDs. Every answer passed.

Cold prefill ranged from 1,912.19 to 2,216.31 tok/s across the three runs. This test does not compare two cache hits or establish a general cold-prefill or decode gain.

A separate 256K retrieval run reached 1,278.96 cold prefill tok/s on 262,144 input tokens. The 262,179-token follow-up restored 260,096 tokens, reached its first token in 4.35 seconds and finished in 5.86 seconds. Both answers matched the reference sequences of 288 and 85 tokens. Memory pressure did not trigger reclaim in this run. [Run data](snapshot-cold-reclaim.json)

## Two-bank global decode attention at 256K

One uncached 262,144-token coding request ran on each profile. The M5 Max had 40 GPU cores and 128 GB of unified memory. Both runs used the official target weights, DFlash2, maximum reasoning effort, temperature 1.0, and the same seed. Each used a fresh server and an unrelated short warmup. The candidate ran first.

| Measure | Control | Candidate |
| --- | ---: | ---: |
| Decode | 47.23 tok/s | 50.14 tok/s |
| Generation time | 8.85 s | 8.34 s |
| Prefill | 1,292.66 tok/s | 1,287.09 tok/s |
| First token | 203.17 s | 204.02 s |
| Complete answer | 211.88 s | 212.24 s |
| Process high-water | 57.33 GiB | 57.03 GiB |

Both answers passed and all 418 generated token IDs matched. Both used 126 draft cycles and accepted 266 of 317 proposals. The candidate was 6.16% faster during decode in this pair. The full response took 0.36 seconds longer because the prefill and first-token times varied. The new kernel was selected during decode, after the cold prompt.

A separate test restored the same 262,143-token prefix before each request. One server ran the previous and new paths in the order previous, new, new, previous. Each of the four measured requests produced the same 418 tokens and passed the coding checks. The previous path decoded at **47.42 tok/s** and the new path at **51.26 tok/s**, an **8.1%** gain. Mean time to a correct answer fell from **9.75 to 9.04 seconds**. Each rate divides total output tokens by total generation time. A cold request and one unscored cached request warmed both paths first.

On synthetic native-layout tensors, one global-attention visit at 262,147 keys and four rows fell from 3.970 to 3.235 ms. At one row it fell from 3.424 to 2.286 ms. BF16 outputs and partials, FP32 sums, and FP32 maxima matched at all 16 tested shapes. These kernel timings are separate from full-request speed.

A separate baseline profile sampled 15 ordinary DFlash2 cycles with synchronization. Median target-phase wall, calling-thread CPU, and GPU interval times were 65.96, 10.42, and 61.91 ms. The corresponding next-draft times were 5.47, 1.29, and 4.18 ms. CPU and GPU work can overlap within a phase. The timing probe synchronized each sampled phase and slowed those cycles.

The packaged default also passed a separate uncached 262,144-token retrieval task. It read the prompt at 1,310.23 tok/s and decoded at 46.25 tok/s. All 288 generated tokens matched the reference. This retrieval run had no paired control. The coding comparison covers one prompt and seed. [Measured records](two-bank-decode.json)

## Prefill at 24K, 64K and above 256K

The `.10` controller fast path skipped fresh prompts between 16,386 and 81,920 tokens. Release `.11` enables the same fused controller on full 2,048-token chunks in that interval. It also keeps controller fusion, buffer reuse and final-layer shortcuts active in the server’s existing 512-token allowance above 262,144. The tests used the official target, DFlash2, a 40-core M5 Max with 128 GB, effort 0.99, temperature 1.0, and seed 20261205. The prompts were uncached. Each server ran a short unrelated warmup. Local telemetry reported AC power.

| Input tokens | Task | .10 prefill | .11 prefill | Runs per setting |
| ---: | --- | ---: | ---: | ---: |
| 24,577 | Structured output | 2,363.17 | 2,620.15 | 2 |
| 65,536 | Retrieval | 1,958.93 | 2,087.47 | 2 |
| 262,401 | Retrieval | 938.57 | 1,264.39 | 1 |

Rates are prompt tokens per second. The first two rows pool input tokens over summed raw prompt-processing time. The two settings ran in opposite orders for each middle-length task. All output token IDs matched within each fixture. At 262,401 tokens, all 144 IDs matched.

| Input | Order | Profile | Prefill tok/s | First token | Complete answer |
| ---: | ---: | --- | ---: | ---: | ---: |
| 24,577 | 1 | .10 | 2,382.40 | 10.45 s | 13.20 s |
| 24,577 | 2 | .11 | 2,643.12 | 9.43 s | 12.23 s |
| 24,577 | 3 | .11 | 2,596.87 | 9.60 s | 12.52 s |
| 24,577 | 4 | .10 | 2,345.11 | 10.61 s | 13.43 s |
| 65,536 | 1 | .11 | 2,119.87 | 31.11 s | 32.96 s |
| 65,536 | 2 | .10 | 1,938.26 | 34.00 s | 35.85 s |
| 65,536 | 3 | .10 | 1,979.67 | 33.29 s | 35.14 s |
| 65,536 | 4 | .11 | 2,056.33 | 32.06 s | 33.93 s |
| 262,401 | 1 | .10 | 938.57 | 280.00 s | 282.73 s |
| 262,401 | 2 | .11 | 1,264.39 | 207.91 s | 210.39 s |

The 262,401-token comparison has one run per setting. Other Mac activity was not controlled, and thermal conditions and GPU clocks can vary between runs. The 262,144-token dispatch stays on its .10 path.

A separate replay of the original 16,384-token parcel task reached 2,318.75 prompt tok/s on `.10` and 2,571.83 on the packaged `.11`. Both matched all 87 historical output tokens. The release uses the same prefill path at this length, so this difference illustrates run-to-run variation.

The same packaged `.11` server then completed the 24,577- and 65,536-token tasks at 2,308.52 and 1,997.89 prompt tok/s. Both had zero cache hits. All 289 and 152 generated tokens matched the paired tests. These final checks used one running server and differ from the fresh-server pairs above. [Measurements](prefill-prompt-ranges.json)

The fixture generator provides `structured-24577`, `retrieval-65536`, and `retrieval-262401`. Start a fresh server from the repository root. Send an unrelated short warmup first. Then generate and submit the fixture. Replace `retrieval-262401` with either middle-length task to reproduce that prompt.

```sh
python3 docs/m5-maximized/fixture.py retrieval-262401 > /tmp/inkling-prefill.json
curl -fsSN http://127.0.0.1:18082/v1/chat/completions \
  -H 'Content-Type: application/json' --data-binary @/tmp/inkling-prefill.json
```

[Fixture generator](fixture.py)

## Prefill at 72K and 80K

Recipe `.12` lets eligible fresh prompts from 69,712 through 81,920 tokens reuse buffers between alternate chunks when memory allows. It skips unused work in the final layer until the draft needs its output.

These runs used official target weights, DFlash2, maximum effort 0.99, temperature 1.0 and seed 20261205 on a 40-core M5 Max with 128 GB. The prompts were uncached. Each server received a short unrelated warmup.

| Input | Task | Profile | Prefill tok/s | Decode tok/s | First token | Complete answer | Process high-water |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 73,729 | Structured | .11 | 1,580.48 | 68.61 | 46.84 s | 50.24 s | 44.80 GiB |
| 73,729 | Structured | .12 | 1,824.63 | 70.49 | 40.63 s | 43.91 s | 45.69 GiB |
| 81,920 | Retrieval | .11 | 1,735.67 | 77.84 | 47.43 s | 50.28 s | 45.01 GiB |
| 81,920 | Retrieval | .12 | 1,890.97 | 77.40 | 43.52 s | 46.42 s | 45.93 GiB |

Both settings passed each task. Prompt hashes, generated token hashes, and output counts matched within each pair. Each setting ran once per task. The process high-water is the maximum observed process-lifetime physical footprint. Sampled peaks are recorded separately. Other Mac activity was not controlled. Thermal and clock conditions can vary.

To reproduce the prompts, run the fixture generator from the repository root with `structured-73729` or `retrieval-81920`. Start a fresh server for each measurement and send a short unrelated warmup.

The earlier 81,920-token design reached 52.65 GiB process high-water. Its control reached 45.01 GiB. The shipped recipe releases unused buffers before the final 2,047 rows. The 73,729-token request and the 69,712-token state check ran on the earlier candidate. Both use the same execution path in the shipped recipe.

At the lower boundary of 69,712 tokens, the candidate skipped 32 full final-layer chunks. After the repair chunk, the cached state matched at all 48 layer visits. The draft capture and first seed logits also matched. Both runs returned the same 314 tokens. [Run records](prefill-72k-80k.json)

## Final capture prefill

The December 2 recipe uses tiled Metal attention for the final draft inputs on two prompt shapes. On aligned middle-range prompts, it evaluates each global-attention result before the next visit. On the short tail above 256K, it keeps the usual evaluation schedule.

| Prompt | Run | Recipe | Prefill (tok/s) | Decode (tok/s) | First token (s) | Complete (s) | Affected (ms) | Peak (GiB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 81,920 retrieval | 1 | NAX | 1,783.18 | 66.40 | 46.20 | 49.54 | 1,874.9 | 50.11 |
| 81,920 retrieval | 2 | .12 | 1,646.14 | 70.34 | 49.99 | 53.19 | 2,384.5 | 45.93 |
| 81,920 retrieval | 3 | NAX, 16 GiB idle limit | 1,607.89 | 68.26 | 51.20 | 54.47 | 1,775.4 | 50.10 |
| 81,920 retrieval | 4 | December 2 default | 1,520.15 | 69.71 | 54.09 | 57.35 | 1,742.5 | 45.52 |
| 262,401 retrieval | 1 | .12 | 1,117.60 | 55.80 | 235.21 | 237.65 | 1,102.8 | 52.40 |
| 262,401 retrieval | 2 | December 2 default | 1,293.07 | 55.08 | 203.31 | 205.79 | 585.9 | 52.40 |
| 73,728 structured | 1 | December 2 default | 1,920.20 | 77.87 | 38.58 | 42.92 | 1,383.3 | 45.67 |
| 73,728 structured | 2 | .12 | 1,939.94 | 75.92 | 38.22 | 42.64 | 2,027.1 | 45.68 |

Each row is one cold request after an unrelated warmup in a fresh server. The table shows run order within each prompt. First token and complete response use client elapsed time. The affected interval includes the preceding chunk’s overhead and the complete final chunk. Peak is the macOS process lifetime high-water.

- **81,920 retrieval.** The affected interval was 642 ms lower with the December 2 default. Complete-request time was 4.16 s higher and process peak was 0.42 GiB lower. Both recipes returned the same 234 token IDs and passed grading.
- **262,401 retrieval.** The affected interval was 517 ms lower with the December 2 default. Complete-request time was 31.87 s lower and peak memory was within 0.01 GiB of the previous build. Both recipes returned the same 144 token IDs and passed grading.
- **73,728 structured.** The affected interval was 644 ms lower with the December 2 default. Complete-request time was 0.28 s higher and peak memory was within 0.01 GiB of the previous build. Both recipes returned the same 347 token IDs and passed grading.

At 262,401 tokens, 0.517 seconds of the 31.87-second difference fell within the affected interval.

The first 131,072 tokens of the near-limit prompt took 91.22 seconds on the previous build and 76.57 seconds on the December 2 build in the scheduler trace. Both used the same path through that point. Variation before the final chunk accounts for part of the whole-request timing difference.

The runs used official target weights, one request at a time, effort 0.99, temperature 1.0 and seed 20261205. Each request had zero cached tokens. Decode includes reasoning and answer tokens. Whole-request times include work outside the affected interval. Each pair measures its stated workload.

All 7 isolated shapes matched every BF16 output. NAX ran faster in 56 of 56 warmed pairs. A separate 262,401-token retrieval checked the actual 256-row capture. All 6,291,456 attention outputs across eight global visits matched, including the one-row reference tail. The instrumented run returned the 144 expected token IDs. Its timings apply to the individual attention operators.

Reproduce the structured request with the pinned fixture generator. The expected answer is `{"depot":"Westhaven","equipment":"electric forklifts","target_hours":18}`.

```sh
python3 docs/m5-maximized/fixture.py structured-73728 | \
  curl -fsSN http://127.0.0.1:18082/v1/chat/completions \
    -H 'Content-Type: application/json' --data-binary @- > structured-73728.sse
```

[Measurements, hashes and operator timings](final-capture-prefill.json)

## Cold prefill from 64K to 256K

The December 2.1 recipe used the new schedule from 65,536 through 81,920 prompt tokens. The 256K rows show an experiment on a wider range. The change applies to full 2,048-token chunks once the key count reaches 18,432. Global attention skips future tiles and staggers its query loads.

| Prompt and run order | Schedule | Prefill (tok/s) | First token (s) | Complete (s) | Affected chunks (s) | Peak (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 64K retrieval, run 1 | Earlier dispatch | 1,999.63 | 32.97 | 34.98 | 24.63 | 61.24 |
| 64K retrieval, run 2 | Previous default | 1,826.28 | 36.09 | 37.96 | 27.15 | 61.05 |
| 80K retrieval, run 1 | Earlier dispatch | 1,914.04 | 43.03 | 45.87 | 33.82 | 45.93 |
| 80K retrieval, run 2 | Previous default | 1,730.56 | 47.54 | 50.71 | 38.08 | 45.93 |
| 256K coding, pair 1, run 1 | Earlier dispatch | 1,127.51 | 232.92 | 242.26 | 39.11 | 56.74 |
| 256K coding, pair 1, run 2 | Previous default | 1,165.90 | 225.24 | 234.34 | 41.50 | 56.74 |
| 256K coding, pair 2, run 1 | Previous default | 1,143.46 | 229.63 | 238.80 | 38.10 | 56.75 |
| 256K coding, pair 2, run 2 | Earlier dispatch | 1,172.20 | 224.02 | 232.90 | 37.46 | 56.74 |

Each run used one fresh server and a short unrelated warmup on a 40-core M5 Max with 128 GB. All requests used the official target weights, DFlash2 depth three, effort 0.99, temperature 1.0, seed 20261205 and zero cached prompt tokens. Both recipes returned the same 152 tokens on 64K retrieval and the same 418 tokens on 256K coding. The 80K retrieval runs matched all 234 tokens. Every answer passed. Peak memory is the macOS process high-water mark.

Across both 256K runs per schedule, the previous default processed **1,154.57 tok/s** and the earlier dispatch processed **1,149.43 tok/s**. Each rate divides total input tokens by total prefill time. In the 32 affected chunks, the new schedule saved 2.39 seconds in the first pair and saved 0.63 seconds in the reverse pair. The remaining 95 full chunks and the final partial chunk used the same code in both recipes.

A separate cold coding request alternated the two schedules across the 32 affected chunks. The earlier dispatch was faster in all eight groups of four. Mean chunk time fell from 1.357 to 1.245 seconds. All 418 generated tokens matched. [Per-request measurements and token digests](early-global-prefill.json)

## Cold prefill at 96K and 128K

The December 2.2 recipe extended the earlier Metal attention schedule to fresh prompts of up to 131,584 tokens. It changes the same 32 full chunks as the 64K and 80K tests. The 256K prompt used the previous schedule in that comparison. Each measurement used a fresh server, a short unrelated warmup, the official target weights, DFlash2 depth three, effort 0.99, temperature 1.0, seed 20261205 and zero cached prompt tokens.

| Task and prompt size | First build in pair | Previous prefill (tok/s) | New prefill (tok/s) | First token arrived sooner by |
| --- | --- | ---: | ---: | ---: |
| Retrieval, 98,303 tokens | Previous | 1,635.60 | 1,694.10 | 2.08 s |
| Same retrieval | New | 1,835.66 | 1,900.85 | 1.82 s |
| Structured output, 131,097 tokens | New | 1,637.00 | 1,697.79 | 2.88 s |
| Same structured output | Previous | 1,705.98 | 1,713.11 | 0.30 s |

Across both orders, retrieval prefill rose **3.55%** and structured-output prefill rose **2.07%**. These rates divide the combined prompt tokens by the combined prefill time. All eight requests passed and stopped normally. Every response matched its reference token for token. Retrieval produced 155 tokens. Structured output produced 331. The smaller 128K gain saved only 0.01 s on the complete response in that run. [Timings and output hashes](prefill-96k-128k.json)

## Short final chunks below 256K

The standard DFlash2 path can use tiled global attention on a final chunk of 171 to 511 rows after a 2,048-token-aligned prefix from 196,608 through 260,096 keys. The final prompt token is reserved for decode. The existing path after 262,144 keys remains available. The exact 262,144-token prompt is unaffected.

| Cold retrieval at 260,289 tokens | Previous | Candidate |
| --- | ---: | ---: |
| Prefill (tok/s) | 1,301.21 | 1,312.31 |
| Final 192-row chunk (s) | 1.143 | 0.657 |
| First token (s) | 200.412 | 198.721 |
| Complete response (s) | 204.229 | 202.502 |

Each build ran once, in the order shown, on a fresh server after an unrelated short warmup. Both used the official target weights, DFlash2 depth three, effort 0.99, temperature 1.0 and seed 20261205. Neither reused cached prompt tokens. Both returned the correct answer and the same 200 token IDs. The final chunk was 0.486 seconds faster. The complete response was 1.727 seconds faster. Work and timing variation outside that chunk also contributed. This one task does not establish a gain across all eligible shapes. In a separate synthetic BF16 operator screen, all output values matched across 11 tested shapes at aligned prefixes of 196,608, 229,376 and 260,096 keys. Each shape used four warmed pairs. In a separate real-input replay, all 4,718,592 BF16 values matched across eight global attention visits. Synchronized operator times totaled 783.70 ms for the reference and 190.28 ms for the candidate. The first reference call was colder. These are operator times, not complete-request times. [Run data](short-final-prefill-below-256k.json)

## Short final chunks above 256K

The standard DFlash2 recipe now uses tiled Metal attention when the last prompt chunk contains 171 to 255 rows beyond 262,144. This extends the existing 256- to 511-row path. The scheduler reserves the final prompt token for decode. The new range therefore covers **262,316 through 262,400 rendered tokens**.

| Cold retrieval at 262,337 tokens | Previous | Current |
| --- | ---: | ---: |
| Final 192-row chunk | 1.358 s | 0.994 s |
| Full prefill | 1,242.08 tok/s | 1,285.25 tok/s |
| Complete response | 215.71 s | 208.46 s |
| Peak process memory | 52.39 GiB | 52.43 GiB |

Each build ran once on a fresh server after a short unrelated warmup. Both used the official target weights, DFlash2 depth three, effort 0.99, temperature 1.0 and seed 20261205. Both stopped normally, returned the three correct seal numbers and generated the same 207 tokens. Of the 7.25 seconds saved on the complete response, **0.36 seconds** fell in the changed chunk. Earlier chunks used the same code.

The warmed global-attention call at 192 rows fell from 87.92 to 22.12 ms on synthetic BF16 inputs. Across 171, 178, 179, 192 and 255 rows, every BF16 output matched and the tiled call finished sooner in all 30 paired timings. [Request and operator measurements](short-final-prefill-256k.json)

## Cold prefill at 160K

The previous recipe extended this schedule through 163,840 input tokens. The new boundary was measured at exactly 163,840 tokens on one retrieval task. The intervening prompt lengths were not measured in this comparison. The 256K prompt used the previous schedule in that comparison.

Each build ran the task twice, in opposite orders. Each request used a fresh server, a short unrelated warmup, the official target weights, DFlash2 at fixed depth three, effort 0.99, temperature 1.0, top-p 1.0, top-k 0, seed 20261205, and no cached prompt tokens.

| First build in pair | Previous prefill (tok/s) | New prefill (tok/s) | First token saved (s) | Complete response saved (s) | Affected model and cache time saved (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous | 1,585.82 | 1,619.23 | 2.12 | 2.21 | 0.50 |
| New | 1,543.55 | 1,574.73 | 2.09 | 2.12 | 1.91 |

Across both pairs, prefill rose from **1,564.33 to 1,596.73 tok/s**, a **2.07%** increase. These rates divide the combined input tokens by the combined prefill time. All four requests passed, stopped normally, and produced the same 202 token IDs.

In the first pair, the affected chunks saved 0.50 seconds of model and cache time, while complete prefill saved 2.14 seconds. Other timing differences contributed, so the full gain cannot be attributed to the changed chunks alone. This result covers one task and does not establish the same gain for every prompt. [Individual runs and hashes](prefill-160k.json)

A separate check of the packaged default reached 1,506.42 prefill tok/s and reproduced all 202 tokens. The pooled comparison uses only the four paired runs.

## Cold prefill at 192K

The previous recipe extended this schedule through 196,608 input tokens. This comparison measured the new endpoint at exactly 196,608 tokens on one structured-output task. It did not measure each intervening prompt length. The 256K prompt used the previous schedule in that comparison.

Each build ran the task twice, in opposite orders. Each request used a fresh server, a short unrelated warmup, the official target weights, DFlash2 at fixed depth three, effort 0.99, temperature 1.0, top-p 1.0, top-k 0, seed 20261205, and no cached prompt tokens.

| First build in pair | Previous prefill (tok/s) | New prefill (tok/s) | First token saved (s) | Complete response saved (s) | Affected chunk time saved (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous | 1,458.91 | 1,486.73 | 2.51 | 2.36 | 1.53 |
| New | 1,459.65 | 1,460.99 | 0.10 | 0.09 | 1.80 |

Across both pairs, prefill rose from **1,459.27 to 1,473.77 tok/s**, a **0.99%** increase. These rates divide the combined input tokens by the combined prefill time. All four requests passed, stopped normally, and produced the same 240 token IDs.

The affected 32 chunks improved in both pairs. Complete-response savings varied from 2.36 to 0.09 seconds. This result covers one task and does not establish the same gain for every prompt. [Individual runs and hashes](prefill-192k.json)

## Cold prefill at 224K

The standard DFlash2 profile extends the earlier schedule through 262,144 rendered input tokens. For fresh prompts from 196,609 through 262,144 tokens, it also uses a virtual sink on the first six full chunks. This comparison measured exactly 229,409 tokens on one retrieval task. It does not establish the same result for other intermediate prompt lengths.

Each build ran the task twice, in opposite orders. Each request used a fresh server, a short unrelated warmup, the official target weights, DFlash2 at fixed depth three, effort 0.99, temperature 1.0, top-p 1.0, top-k 0, seed 20261205, and no cached prompt tokens.

| First build in pair | Previous prefill (tok/s) | New prefill (tok/s) | First token saved (s) | Complete response saved (s) | Affected chunk time saved (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous | 1,329.92 | 1,366.20 | 4.57 | 4.18 | -0.37 |
| New | 1,345.57 | 1,343.04 | -0.32 | -0.14 | 2.21 |

Across both pairs, pooled prefill rose from **1,337.70 to 1,354.52 tok/s**, a **1.26%** increase. The rate divides combined input tokens by combined prefill time. All four requests passed, stopped normally, and produced the same 221 token IDs.

The complete response was 4.18 seconds faster in the first pair and 0.14 seconds slower in the reverse pair. The 38 affected chunks also changed in opposite directions. This is one task and one seed; the result does not establish a consistent gain. [Individual runs and hashes](prefill-224k.json)

## Cold prefill at exactly 256K

On one 262,144-token coding prompt, the trial applied two changes. It uses a virtual sink for the first six full chunks. It also starts the existing skip and stagger schedule earlier for the 32 full chunks ending at 18,432 through 81,920 keys. Both keep the official target weights.

Each build ran the prompt twice, in opposite orders. Each request used a fresh server, an unrelated warmup, DFlash2 at fixed depth three, effort 0.99, temperature 1.0, seed 20261205, and no cached prompt tokens.

| First build | Previous prefill (tok/s) | Trial prefill (tok/s) | First token saved (s) | Complete response saved (s) | 32 affected chunks saved (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous | 1286.37 | 1299.65 | 2.08 | 2.08 | 2.59 |
| Trial | 1293.76 | 1317.61 | 3.68 | 3.56 | 2.77 |

Across both pairs, pooled prefill rose from **1,290.05 to 1,308.59 tok/s**, a **1.44%** increase. The rate divides total input tokens by total prefill time. All four requests passed, stopped normally, and matched the same 418 output token IDs.

The first six chunks saved 0.03 seconds in the first pair and took 0.35 seconds longer in the reverse pair. The two changes were measured together, so the full gain cannot be assigned to either change alone. An earlier test of the 32-chunk schedule by itself reached 1,149.43 tok/s versus 1,154.57 tok/s for the previous schedule across two separate pairs. That earlier test did not establish a complete-prefill gain.

A source-based dispatch census counts 42 eligible global-attention calls in the first six chunks. It estimates 1,233,125,376 bytes, or 1.15 GiB, of logical K/V concatenation payload avoided across those calls. This is not measured memory traffic or a reduction in peak RAM. In synthetic BF16 operator tests at the six key lengths, all 37,748,736 output values matched bit for bit. The projected 39.2 ms saving is an operator estimate, not a complete-request measurement.

This comparison covers one coding task and one seed. It does not establish the same gain for every prompt or a decode-speed improvement. [Individual timings and checks](prefill-256k-combined.json)

## Peak server memory at 16K

The default DFlash2 recipe releases unused Metal buffers after the seventh 2,048-token chunk of a fresh 16,384-token text prompt. The final 2,047 rows use different buffer sizes. The allocator releases only free buffers. The model keeps its live KV and convolution state.

Each pair used a fresh server for each build, a short warmup and two uncached requests. Both builds used the official target, effort 0.99, temperature 1.0 and seed 20261202 on a 40-core M5 Max with 128 GB. The table shows the previous build followed by the new build. Rates pool the two requests for each build.

| Tasks | First build | Peak server GiB | Prefill tok/s | Decode tok/s |
| --- | --- | ---: | ---: | ---: |
| Retrieval twice | Previous | 51.81 → 43.98 | 1,272.54 → 1,250.69 | 55.62 → 58.87 |
| Retrieval twice | New | 50.61 → 44.05 | 1,070.15 → 1,203.82 | 53.17 → 52.43 |
| Retrieval and coding | Previous | 49.55 → 43.96 | 1,021.13 → 1,039.59 | 46.03 → 48.37 |

macOS measured the process-lifetime peak physical footprint. All six paired answers passed their checks, stopped normally and matched the release token for token. The footprint after the final request was 0.03 to 0.22 GiB higher with the change. Other Mac activity varied during testing. Sustained throughput remains unmeasured for this change. [Individual timings, memory and token IDs](prefill-16k-peak-memory.json)

## Optional peak memory reduction at 256K

`./recipe/serve --low-memory-256k` evaluates each global attention output before the next layer during the final 2,047 rows of a fresh 262,144-token DFlash2 prefill. The default keeps its previous schedule. Both paths use the same weights, KV precision and context limit.

A 40-core M5 Max with 128 GB ran the same cold retrieval prompt in opposite orders after a short warmup on each server. Both builds used effort 0.99, temperature 1.0 and seed 20261202. Each entry shows the default followed by the low-memory option.

| First build | Peak server GiB | RAM after response, GiB | Full prefill tok/s | Decode tok/s | Final chunk, s | Complete answer, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Default | 57.22 → 51.94 | 37.77 → 37.81 | 875.06 → 741.68 | 35.13 → 37.63 | 4.27 → 3.99 | 303.38 → 357.01 |
| Low-memory | 57.34 → 51.86 | 37.72 → 37.72 | 777.07 → 840.04 | 33.05 → 34.78 | 4.87 → 4.23 | 341.36 → 315.88 |

Peak physical footprint fell by **5.28 and 5.48 GiB**. The process used about 37.8 GiB immediately after each request, with no consistent idle RAM saving. From request start to the final chunk, the default and low-memory runs took 295.24 and 349.39 seconds in the first pair and 332.37 and 307.74 seconds in the second. The code before that chunk is unchanged. Across the equal-length prompts, the pooled rate calculated from the reported full-prompt prefill speeds fell from **823.16 to 787.80 tok/s (4.3%)**. Full prefill and complete-answer time each improved in one pair and regressed in the other. All four answers passed and returned the same 124 token IDs. These short decode runs establish the peak RAM saving. The timing variation leaves sustained speed and end-to-end throughput parity open. [Per-run timings, memory and token IDs](prefill-256k-final-capture-memory.json)

## Peak server memory from 4K to 8K

On fresh DFlash2 text prompts of 4,096 through 8,193 tokens, the default submits the previous core pass and its completed cache writes to Metal before it builds the third pass. This applies once per 2,047- or 2,048-row prefill chunk. The allocator retains its 32 GiB limit.

A 40-core M5 Max with 128 GB ran each task twice per build, reversing the order. Each server received a short unrelated warmup, then one uncached request at effort 0.99 and temperature 1.0. Each cell shows the previous build followed by the new build.

| Input tokens | Task | First build | Peak server GiB | Prefill tok/s | Decode tok/s | Complete answer, s |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 4,096 | Coding | Previous | 49.74 → 47.47 | 1,115.61 → 1,684.48 | 63.70 → 74.96 | 13.11 → 10.46 |
| 4,096 | Coding | New | 49.35 → 47.76 | 1,664.40 → 1,257.80 | 77.85 → 69.11 | 10.19 → 11.96 |
| 5,103 | Retrieval | Previous | 49.46 → 47.49 | 1,607.15 → 1,623.77 | 66.24 → 67.51 | 4.51 → 4.45 |
| 5,103 | Retrieval | New | 49.80 → 47.54 | 1,305.62 → 1,634.69 | 63.65 → 69.57 | 5.29 → 4.39 |
| 8,192 | Retrieval | New | 53.88 → 51.71 | 1,699.32 → 1,876.65 | 68.01 → 67.22 | 8.66 → 8.25 |
| 8,192 | Retrieval | Previous | 54.10 → 51.90 | 1,718.69 → 1,910.18 | 72.01 → 78.68 | 8.40 → 7.61 |

Peak physical footprint fell by **1.59 to 2.27 GiB** in all six pairs. All 12 responses stopped normally, passed their task checks, and matched their paired token IDs. Machine load varied. Prefill improved in five pairs and slowed in the reverse 4,096-token pair. Post-request RAM varied in both directions. These short runs do not establish sustained speed or an idle RAM saving.

On the 5,103-token prompt, a separate state comparison matched BF16 KV contents and layouts across all 48 visits, 192 convolution slots, all four draft captures, the 201,024 final-position logits and the complete output. [Per-run timings, memory, token IDs and state check](prefill-4k-8k-peak-memory.json)

## Fresh retrieval checks from 16K to 256K

The .15 default processed one cold retrieval prompt at each input length. Each test started a fresh server and ran a short unrelated warmup. All five prompts fall outside the short-prefill optimization. The 256K run used the default memory schedule.

| Input tokens | Peak RAM, GiB | After request, GiB | Prefill, tok/s | Decode, tok/s | TTFT, s | Output tokens |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 43.84 | 21.77 | 1,663.59 | 76.72 | 10.01 | 151 |
| 32,768 | 52.90 | 22.23 | 1,523.60 | 69.76 | 21.69 | 223 |
| 65,536 | 49.98 | 25.75 | 1,169.32 | 62.68 | 56.22 | 123 |
| 131,072 | 53.76 | 29.78 | 1,208.45 | 53.06 | 108.72 | 125 |
| 262,144 | 57.00 | 37.76 | 878.53 | 33.25 | 298.76 | 124 |

Peak RAM includes warmup and generation. The post-request reading measures the process immediately after the reply. TTFT covers the request through the first streamed reasoning or answer text. Decode includes reasoning tokens.

All five runs used zero cached prompt tokens, passed the retrieval check and stopped normally. Every output token matched the earlier release on the same prompt and seed. Each row covers one response. [Memory in bytes, settings, prompt and output hashes, and complete output IDs](prefill-4k-8k-peak-memory.json)
