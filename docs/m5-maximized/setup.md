# Setup and operating limits

Use an Apple silicon Mac with macOS 26.2 or later, Git, native arm64 Python 3.13, and full Xcode. The measured system had a 40-core M5 Max and 128 GB of unified memory. Rates and memory use on other configurations require measurement. [Release commands](../../README.md#quick-start)

## Check the toolchain

```sh
python3.13 -c 'import platform; print(platform.machine())'
xcrun -sdk macosx metal --version
```

Python must report `arm64`. If only the Command Line Tools are selected, use full Xcode in this shell. Adjust the application path to match the installation.

```sh
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
xcrun -sdk macosx metal --version
```

If Xcode reports a missing Metal toolchain, run `xcodebuild -downloadComponent MetalToolchain` and repeat the compiler check.

## Install the weights and select a mode

Run the installer from the checkout you plan to serve. Allow 20.19 GB for the target snapshot and 0.99 GB for DFlash2, plus space for the build and Python environment. The target snapshot includes DSpark. The installer checks the snapshot against the published file manifest. [Target manifest](../../results/hub-manifest.json)

| Mode | Install | Start |
| --- | --- | --- |
| DFlash2 | `./recipe/install` | `./recipe/serve` |
| Bundled DSpark | `./recipe/install --dspark` | `./recipe/serve --dspark` |
| Direct target | `./recipe/install --dspark` | `./recipe/serve --no-mtp` |

A full installation supports all three modes. For an existing copy of the pinned DFlash2 draft, pass `--dflash2-draft DIR` to the launcher. It checks the draft hashes. Stop the current server with Ctrl+C before changing modes on the same port.

## Connect a client

Set the client’s base URL to `http://127.0.0.1:18082/v1` and its model ID to `inkling-mini-native`. To use another loopback port, start the server with `./recipe/serve --port 18083` and update the client URL. This command lists the models on the default port.

```sh
curl -fsS http://127.0.0.1:18082/v1/models
```

The model list confirms the server is reachable. Use the arithmetic request to check a complete response. With the default draft, the server logs `Loaded Inkling Mini DFlash2 with fixed depth three`. [Example request](../../README.md#quick-start)

| Setting | Behavior |
| --- | --- |
| Requests | The profile serves one request at a time. |
| Reasoning | Send numeric `reasoning_effort: 0.99` for Max. The example uses temperature 1.0, top-p 1.0, and top-k 0. |
| Input | The server limit is 262,656 input tokens including the chat template. This allows a 262,144-token prompt with 512 tokens of template allowance. |
| Output | The default limit is 8,192 generated tokens including reasoning. Set `max_tokens` per request. |
| Streaming | Set `stream` to `true` to receive output as it becomes available. |
| Prefix cache | Off by default. Use `--prefix-cache` for disk storage or `--ram-prefix-cache` for a 4 GiB memory cache. Both apply to the current launcher session. |
| Tool calls | The server handles `tool_choice="required"` as `"auto"`. A request can finish without a tool call. |

The default uses the long-context Metal attention schedule earlier on eligible fresh text prompts of 65,536 through 262,144 tokens. It applies to full 2,048-token chunks ending at 18,432 through 81,920 keys. For fresh prompts from 196,609 through 262,144 tokens, the standard DFlash2 profile also uses a virtual sink on the first six full chunks. These paths require the last-prompt cache to be off. [224K measurements](benchmarks.md#cold-prefill-at-224k) · [256K measurements](benchmarks.md#cold-prefill-at-exactly-256k) The server skips future key tiles and staggers query loads. The existing `--no-terminal-kv-only-256k` switch restores the earlier dispatch for this range. [Measured at 96K and 128K](benchmarks.md#cold-prefill-at-96k-and-128k) At 160K, the range extension was measured on one retrieval task. [160K measurements](benchmarks.md#cold-prefill-at-160k) At 192K, one structured-output task was measured. [192K measurements](benchmarks.md#cold-prefill-at-192k)

On fresh DFlash2 requests, the December 2 build also uses tiled global attention for the last 2,047 rows when the input is a multiple of 2,048 from 67,584 through 81,920 tokens. It evaluates each global result before the next block to limit peak memory. It also uses tiled attention for final chunks of 171 to 511 rows after an aligned 2,048-token prefix from 196,608 through 262,144 keys. The last prompt token remains for decode. Exact 262,144-token prompts are unaffected by this extension. [Below 256K](benchmarks.md#short-final-chunks-below-256k) · [Above 256K](benchmarks.md#short-final-chunks-above-256k) The existing `--no-terminal-kv-only-256k` switch disables these paths. [Matched runs](benchmarks.md#final-capture-prefill)

The standard DFlash2 profile skips unused final-layer work on eligible full chunks of fresh text prompts from 69,712 through 262,656 tokens. It releases idle buffers before eligible final chunks of 1,536 to 2,046 rows. In the new 69,712 to 81,920 range it also releases them before the final 2,047 rows. Tiled global attention on those final chunks starts at 81,921 prompt tokens and extends through 262,144. [Measured final chunks](benchmarks.md#near-full-final-prompt-chunks) If the next chunk would exceed the memory budget, the scheduler can release idle Metal buffers before it discards the partial prompt. The server logs the cache position and predicted shortfall for each reclaim. Use `--no-terminal-kv-only-256k` to disable the final-layer shortcut throughout that range. [Memory pressure measurements](benchmarks.md#reclaiming-memory-during-256k-prefill) Prefix reuse, alternative draft modes, and custom kernel profiles keep their existing paths.

The default profile includes fused controller inputs. Use `--no-fused-controller-inputs` for a comparison with that optimization disabled. Use `./recipe/serve --help` for the rest of the options. [Kernel behavior](implementation.md)

## Extended prompt prefill

The default DFlash2 profile extends fused controller inputs on eligible full prompt chunks through 262,656 tokens. It also extends long-prompt buffer reuse and final-layer work selection through that limit. Cached requests and alternate profiles use their existing paths. The 262,144-token dispatch stays on its .10 path.

Use `--no-fused-controller-inputs` to disable the controller optimization. Use `--no-terminal-kv-only-256k` to disable the final-layer shortcut. [Measurements and fixtures](benchmarks.md#prefill-at-24k-64k-and-above-256k)

## Two-bank decode attention

The standard DFlash2 profile uses two-bank global attention for target decode with one or four query rows and 131,072 through 270,848 keys. To select the previous decode path, restart the server with the command below.

```sh
./recipe/serve --no-two-bank-global-decode
```

The measured cold prefill followed the existing path. On one 256K coding request per setting, the two-bank profile decoded faster and finished the full answer slightly later. [Test conditions and results](benchmarks.md#two-bank-global-decode-attention-at-256k)

To repeat the two cold runs, start each server in a fresh session and use the same coding fixture. Run the candidate first and the previous path second. Wait for each request to finish before stopping its server.

```sh
python3 docs/m5-maximized/fixture.py coding > /tmp/inkling-256k-coding.json
curl -fsSN http://127.0.0.1:18082/v1/chat/completions \
  -H 'Content-Type: application/json' --data-binary @/tmp/inkling-256k-coding.json
```

The fixture sets effort 0.99, temperature 1.0, and seed 20261205. Run a short unrelated request after each server starts, then send the fixture once. The recorded comparison counted 262,144 rendered input tokens and all 418 generated tokens.

## Last-prompt RAM snapshot

Start the standard DFlash2 profile with the optional snapshot cache.

```sh
./recipe/serve --last-prompt-cache
```

The cache keeps the latest eligible text prompt's endpoint and an earlier aligned boundary in memory. It applies to one request at a time and lasts for the server session. Exact repeats can reuse the endpoint across requests when the memory budget allows a working copy. If the copy would exceed the budget, one exact repeat can consume the snapshot. A replacement prompt of the same or greater length can reuse the earlier boundary when every token up to that boundary matches. The server replays the rest of the prompt. [Tail-edit example](benchmarks.md#reuse-after-a-tail-edit) Start a new server for an empty cache. The snapshot uses additional unified memory. [Measured 256K followup](benchmarks.md#last-prompt-ram-snapshot) For eligible fresh prompts, the server can release sufficient idle Metal buffers before prefill eviction. Existing memory limits and the eviction fallback remain active. [Reclaim test](benchmarks.md#snapshot-reclaim-under-memory-pressure) On eligible fresh DFlash2 prompts from 16,386 through 81,920 tokens, full 2,048-token chunks use fused controller inputs with this cache. [Measurements](benchmarks.md#cold-prefill-with-the-snapshot-cache) Fresh 262,144-token prompts use the standard global-attention schedule on 38 early chunks. [256K results](benchmarks.md#cold-256k-prefill-with-the-snapshot-cache)

To repeat the measured 256K retrieval, keep the server running and create the two requests in a second terminal. The assistant message below is the actual answer from the first request in the recorded run. The followup uses that exact answer and user message.

```sh
python3 docs/m5-maximized/fixture.py retrieval > /tmp/inkling-retrieval.json
curl -fsSN http://127.0.0.1:18082/v1/chat/completions \
  -H 'Content-Type: application/json' --data-binary @/tmp/inkling-retrieval.json
python3 - <<'PY'
import json
from pathlib import Path

request = json.loads(Path('/tmp/inkling-retrieval.json').read_text())
request['messages'].extend([
    {'role': 'assistant', 'content': '[569467, 215769, 730195]'},
    {'role': 'user', 'content': 'Repeat the three seal numbers in the same order. Return only the JSON array.'},
])
Path('/tmp/inkling-followup.json').write_text(json.dumps(request))
PY
curl -fsSN http://127.0.0.1:18082/v1/chat/completions \
  -H 'Content-Type: application/json' --data-binary @/tmp/inkling-followup.json
```

The recorded cold prompt used 262,144 input tokens. The followup used 262,179, with 260,096 reused from the aligned boundary. A fresh-server reference reused zero. The snapshot and reference each returned the expected array. Their 85 generated tokens matched. [Results](benchmarks.md#last-prompt-ram-snapshot)

## Memory at long context

The first release’s two 256K fixtures used 64.71 and 66.63 GiB of sampled peak server memory. Peak system footprint reached 115.10 and 117.41 GiB on a 128 GB machine. Other processes, input length, draft mode, and prompt cache settings affect available headroom. The figures describe complete requests at one concurrency level. [Per-request measurements](benchmarks.md)

The profile that releases idle buffers before the final prompt chunk reached a process peak of 56.84 GiB. The default peaked at 56.74 GiB in a separate 256K coding run. This figure includes memory that macOS charged to the inference server. System footprint also includes other processes. [Matched memory test](benchmarks.md#peak-memory-on-the-256k-coding-fixture)

## Memory from 4K to 8K

The default DFlash2 profile submits the previous core pass and its completed cache writes to Metal before it builds the third pass. It does this on 2,047- and 2,048-row chunks in fresh text prompts of 4,096 through 8,193 tokens. It keeps the existing KV precision and capacity. [Measured peak RAM and speed](benchmarks.md#peak-server-memory-from-4k-to-8k)

## Memory at 16K

The default uncached DFlash2 profile releases unused Metal buffers before the final 2,047 prefill rows of an exact 16,384-token text prompt. This uses the existing KV precision, capacity and context limit. [Measured peak memory and timings](benchmarks.md#peak-server-memory-at-16k)

## Low-memory mode at 256K

For lower peak RAM on fresh 262,144-token text prompts, run `./recipe/serve --low-memory-256k`. The option evaluates each global attention output in the final prefill chunk before the next layer. It uses the existing target weights and KV cache. It applies only to the standard DFlash2 profile with prompt caching off. The default command keeps the previous 256K schedule. [Peak RAM and speed tradeoff](benchmarks.md#optional-peak-memory-reduction-at-256k)
