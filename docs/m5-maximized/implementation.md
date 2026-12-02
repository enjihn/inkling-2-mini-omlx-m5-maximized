# How the fork runs Inkling

The fork starts at oMLX v0.8.2, commit `5eeec7757f83bfc99eeb87abe49686d00a0bba1f`. That release already supplied the Inkling model, its chat interface, DSpark support, and Metal integration. This release specializes the execution of the official checkpoint. See the complete source diff for every change since the upstream base. [Upstream model addition](https://github.com/jundot/omlx/pull/5468) · [Complete source diff](https://github.com/enjihn/inkling-2-mini-omlx-m5-maximized/compare/5eeec7757f83bfc99eeb87abe49686d00a0bba1f...m5-maximized)

## Prompt processing

Inkling visits 24 stored layers 48 times per token. The same core layers run in three passes. The runtime keeps the state for each attention visit distinct. The scheduler processes long prompts in chunks of up to 2,048 tokens and reserves the last prompt token to start generation.

| Work | Change in the M5 profile | Where it applies |
| --- | --- | --- |
| Attention | Fuse key and value preparation and compute only the input projection slices used on a sliding-attention visit. | Eligible local visits and prompt chunk sizes. Global attention retains the full history. |
| Long global attention | Skip future tiles, bypass zero relative bias on older tiles, and stagger query loads. Above 81,920 keys the runtime applies these optimizations to eligible long chunks. It also uses this schedule on full 2,048-row chunks ending at 18,432 through 81,920 keys during eligible fresh prefill of 65,536 through 262,144 input tokens. From 196,609 through 262,144 input tokens it also uses a virtual sink on the first six full chunks. These paths require the last-prompt cache to be off. | Native BF16 global attention with a separate sink tile. [64K and 80K](benchmarks.md#cold-prefill-from-64k-to-256k) · [96K and 128K](benchmarks.md#cold-prefill-at-96k-and-128k) · [160K](benchmarks.md#cold-prefill-at-160k) · [192K](benchmarks.md#cold-prefill-at-192k) · [224K](benchmarks.md#cold-prefill-at-224k) · [256K](benchmarks.md#cold-prefill-at-exactly-256k) |
| Routed experts | Reuse the transformed gate input across selected NVFP4 experts. Share dense inputs and use native MXFP8 paths at selected widths. Combine the expert reduction and convolution where the prefill path needs only the retained state. | Dispatch depends on the stored format, width, and routing layout. Both expert formats retain their published values and scales. |
| Loop controllers | Fuse input normalization and rounding. Keep the BF16 rounding boundaries and FP32 projection math. Shared inputs avoid repeating work across controllers. | Eligible fresh text prompts. For 16,386 through 262,656 input tokens, the extension applies to eligible full 2,048-token chunks. Use `--no-fused-controller-inputs` to disable this fusion. |
| Final prompt chunk | Read the native global keys and values directly. Compute the sink separately and keep the reference reduction for final query tiles of one to eight rows. | Eligible 2,047-row captures at 67,584 to 81,920 input tokens and 171- to 511-row captures following aligned prefixes from 196,608 to 262,144 keys. [Below 256K](benchmarks.md#short-final-chunks-below-256k) · [Above 256K](benchmarks.md#short-final-chunks-above-256k) · [Conditions and checks](benchmarks.md#final-capture-prefill) |
| Allocations | Reuse temporary Metal buffers between eligible chunks. The scheduler checks memory headroom before keeping them. | Long-prompt buffer reuse applies to eligible fresh text inputs from 69,712 through 262,656 tokens with prefix caching off. The default DFlash2 path releases idle buffers before eligible 1,536- to 2,046-row final chunks and before a 2,047-row final chunk at 69,712 to 81,920 tokens or exactly 256K. If an earlier chunk would exceed the memory budget and idle buffers can cover the shortfall, the scheduler releases them and checks that chunk once more. It can still pause or evict the request when memory remains insufficient. [Memory pressure measurements](benchmarks.md#reclaiming-memory-during-256k-prefill) |
| Final layer | Skip final-layer work whose outputs the next chunk will discard. | The standard DFlash2 path covers fresh text prompts from 69,712 through 262,656 tokens. At 262,144 tokens the first 126 full chunks need only the final visit’s keys and values. Later chunks restore the convolution state and supply draft inputs. [72K and 80K measurements](benchmarks.md#prefill-at-72k-and-80k) [Longer prompts](benchmarks.md#final-layer-prefill-from-81921-to-262144-tokens) [Checks and fallback](benchmarks.md#final-layer-prefill-at-256k) |

## Generation and verification

DFlash2 proposes up to three tokens. Under the documented sampling settings, an 8-bit **draft** index shortlists 64 tokens per position. The draft rescores those candidates with its BF16 head and passes 16 to its selector. Greedy sampling uses the full draft head. The target retains its official output weights, vocabulary mask, and logit softcap. It evaluates its full valid vocabulary during verification. [Target model code](../../omlx/patches/inkling2/model.py)

The verifier shares expert and attention inputs across proposed rows. Specialized Metal kernels fuse attention input preparation, output projection, and convolution where the shapes permit. The target can accept a draft prefix and correct a rejected token. Bounded local KV rings retain the sliding attention window and space for speculative rollback. The global visits keep the full prefix. Cache restoration must also restore convolution state. [Local cache](../../omlx/patches/inkling2/cache.py) · [Verification on the ring](../../omlx/patches/inkling2/ring_verify.py)

DSpark uses the published bundled draft. Its optional extended history and vocabulary choices concern proposal generation. Direct mode generates every token with the target. Use these modes to compare behavior on the same prompt. [Mode selection](setup.md#install-the-weights-and-select-a-mode)

## Where the changes came from

| Source | Contribution used here |
| --- | --- |
| [oMLX PR #5495](https://github.com/jundot/omlx/pull/5495) | BUKOWSKIREAL’s work on computing only the used local projection slices informed the wide-prefill adaptation. |
| [oMLX PR #5557](https://github.com/jundot/omlx/pull/5557) | jundot’s fused layer kernels provided the basis for compact operations. The downstream prefill variant retains the state needed by the following chunk. |
| [oMLX PR #5572](https://github.com/jundot/omlx/pull/5572) | The expert-order verifier adapts Metal dot products from iggerask and jundot. The native NVFP4 path applies the outer scale to the FP32 accumulator before storing BF16 values. |
| [oMLX PR #5623](https://github.com/jundot/omlx/pull/5623) | fneto1977’s fixed-loop unrolling was ported to the flash prefill shader. |
| This fork | The release combines source-precision dispatch, long-context attention scheduling, buffer reuse, controller fusion, draft selection, and verification into the M5 serving profile. The installer builds the fork from source and pins the target and draft revisions. |

The packaged launcher selects ordered patches and sets the serving profile. The complete diff includes runtime source, the conditional patches, and the launcher. The license notices identify upstream authors and third-party code. [Public launcher](../../serve_native_recipe.py) · [Third-party notices](../../THIRD_PARTY_NOTICES.md)

## What the numerical checks cover

During development, the global-attention replay matched all 201,326,592 compared BF16 values over 32 visits at four key lengths, from 83,968 through 262,144. A 256K replay also matched the retained state for all 48 layer visits, final hidden state, draft taps, and logits, including the state after one deterministic next token.

The final controller comparison matched 1,811,939,328 checked values at four offsets. The global-attention comparison matched 251,633,664 values across 40 visits. The updated retrieval run matched all 288 token IDs from the earlier native run. These checks cover the recorded inputs and kernel paths. Broader quality claims require broader tests. [Numerical records](numerical-checks.json) · [Workload and limitations](benchmarks.md)
