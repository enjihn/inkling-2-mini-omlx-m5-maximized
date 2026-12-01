# Two uncached 256K requests

On the parcel retrieval task, the fork reached the correct answer in 238.90 seconds and MTPLX Quality in 244.84 seconds. On the coding task, both took about 250 seconds. Most of that time went into reading the 262,144-token prompt. [Per-request records](measurements.json)

| Task | Engine | Prefill (tok/s) | Decode (tok/s) | First token (s) | Correct answer (s) | Output tokens | Peak server (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Retrieval | M5 Maximized | 1,131.14 | 41.69 | 232.145 | 238.897 | 288 | 66.629 |
| Retrieval | MTPLX Quality 2.13.3 | 1,092.09 | 29.82 | 241.439 | 244.840 | 121 | 38.256 |
| Coding | M5 Maximized | 1,093.80 | 43.04 | 240.049 | 249.609 | 418 | 64.710 |
| Coding | MTPLX Quality 2.13.3 | 1,111.73 | 34.28 | 237.204 | 249.520 | 445 | 38.807 |

Both engines used the original target weights. M5 Maximized used DFlash2. MTPLX Quality 2.13.3 used its bundled draft. All four requests passed their answer checks and returned a `stop` finish reason. [MTPLX](https://github.com/youssofal/MTPLX) · [Quality pack](https://huggingface.co/Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality)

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
