# Credits and licenses

Inkling 2 Mini · oMLX M5 Maximized is a downstream fork of **oMLX** maintained by **enjihn**. The base is oMLX 0.8.2, commit `5eeec7757f83bfc99eeb87abe49686d00a0bba1f`. Copyright 2025 oMLX contributors. The original code, documentation and release artwork added by this fork use the Apache License, Version 2.0. Source files with third-party material retain their copyright and license notices. [Project license](LICENSE) · [Upstream source and contributors](https://github.com/jundot/omlx/tree/5eeec7757f83bfc99eeb87abe49686d00a0bba1f)

## Runtime and Metal kernels

| Source | Contribution to this release | License and credit |
| --- | --- | --- |
| oMLX | Model loading, serving, caching and speculative decoding. jundot added native Inkling 2 Mini support. | Apache 2.0, oMLX contributors. [Original model change](https://github.com/jundot/omlx/pull/5468) |
| oMLX kernel contributors | The normalized controller input adapts jundot's fused layer kernel. The eight-row NVFP4 gate adapts the expert-order kernel by Ingemar Rask (iggerask) and jundot. The prefill shader incorporates Francisco André Barbosa Neto's fragment-loop unrolling. | Apache 2.0. [Controller fusion](https://github.com/jundot/omlx/pull/5557) · [Expert-order verification](https://github.com/jundot/omlx/pull/5572) · [Attention loop unrolling](https://github.com/jundot/omlx/pull/5623) |
| MLX 0.32.4 | The Metal attention and matrix-vector paths use Apple's kernel sources and reduction layouts. The prefill path specializes the installed MLX NAX attention header. | MIT, Apple Inc. Retain the Apple notices in the individual source files. [MLX license](omlx/custom_kernels/attention/csrc/MLX_LICENSE.txt) · [Attention header](https://github.com/ml-explore/mlx/blob/v0.32.4/mlx/backend/metal/kernels/steel/attn/kernels/steel_attention_nax.h) · [Matrix-vector kernel](https://github.com/ml-explore/mlx/blob/v0.32.4/mlx/backend/metal/kernels/gemv.h) |
| MLX LM and MLX VLM | MLX LM supplies model and cache APIs. MLX VLM supplies model utilities and the DFlash2 draft model implementation. oMLX also includes adapted MLX VLM model files and a port of Hugging Face Transformers' Inkling processor. | MLX LM uses MIT, Apple Inc. MLX VLM uses MIT, Prince Canuma and contributors. Transformers uses Apache 2.0. [MLX LM revision](https://github.com/ml-explore/mlx-lm/tree/0d4d3d04f8ab7ce4a51e7209e8615755a48ba94d) · [MLX VLM revision](https://github.com/Neywa-Labs/mlx-vlm/tree/138d7617d39653b39a5cbc379b1b5907a4481d67) · [MLX VLM license](LICENSES/MLX-VLM.txt) · [Vendored Inkling source notes](omlx/patches/mlx_vlm_inkling_compat/vendor/mlx_vlm/models/inkling/README.md) |

## Model files

The repository ships source code. The installer downloads the selected model files from their publishers and verifies the pinned revisions.

| Files | Publisher, revision and terms |
| --- | --- |
| Inkling 2 Mini target, tokenizer, template and bundled DSpark draft | Thinking Machines Lab, Inc. Revision `ed40e7da625f594fc9c4990f5f66be24873c22d7`. The model card specifies Apache 2.0 and links the publisher's use policy. [Model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/ed40e7da625f594fc9c4990f5f66be24873c22d7/README.md) · [Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/) |
| Inkling 2 Mini DFlash2 draft | Inco AI. Revision `4f9088ea66c21f2b99ed657d1941c306b03e84d2`, Apache 2.0. The model card credits *DFlash 2: Keep Drafting Parallel* (Inco AI, 2026) and *DFlash: Block Diffusion for Flash Speculative Decoding* (Jian Chen, Yesheng Liang and Zhijian Liu, ICML 2026). [Model card and citations](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/blob/4f9088ea66c21f2b99ed657d1941c306b03e84d2/README.md) |

## Credits from the upstream distribution

oMLX began with Waybarrios' vllm-mlx 0.1.0. Its upstream acknowledgments document contributions across the full source tree, including features outside this Inkling serving profile. [vllm-mlx](https://github.com/waybarrios/vllm-mlx) · [oMLX acknowledgments at the fork base](https://github.com/jundot/omlx/blob/5eeec7757f83bfc99eeb87abe49686d00a0bba1f/README.md#acknowledgments)

- **MTPLX by Youssof Altoukhi** supplied verify-shape Metal kernels and inspired oMLX's depth-k pipeline. The source headers credit MTPLX, bstnxbt's dflash-mlx, and Inco AI's Splash for the respective kernel implementations. These contributions use Apache 2.0. MTPLX Quality 2.13.3 also served as a separate benchmark comparator for this fork. [Kernel credits](omlx/patches/qwen35_verify_qmm.py) · [MTPLX 2.13.3](https://github.com/youssofal/MTPLX/tree/v2.13.3) · [dflash-mlx](https://github.com/bstnxbt/dflash-mlx) · [Splash](https://github.com/incoai/splash)
- **mlx-serve by David Dalcu**, **TensorFold contributors**, **DeepSeek**, and **ming-tts-serve by Stéphane Busso** supplied code retained in oMLX's attention, CUDA helper, model or audio paths. The source tree preserves their component-specific notices. [mlx-serve MIT license](omlx/custom_kernels/attention/csrc/MLX_SERVE_LICENSE.txt) · [CUDA helper provenance](apps/omlx-cuda-helper/omlx_cuda_helper/third_party/) · [TensorFold notice](apps/omlx-cuda-helper/omlx_cuda_helper/third_party/TensorFold/NOTICE) · [DeepSeek MIT license](omlx/patches/deepseek_v41/LICENSE) · [Audio kernel copyright and license](omlx/patches/ming3_dit_kernels.py)
- **venvstacks** supports the upstream macOS app packaging. **mlx-embeddings** provides embedding support. **SiliconScope by Kennt Kim** informed the upstream menu bar statistics. **m5gpu by beamivalice** documented the GPU power target used by the upstream power control. [venvstacks](https://venvstacks.lmstudio.ai) · [mlx-embeddings](https://github.com/Blaizzy/mlx-embeddings) · [SiliconScope](https://github.com/kennss/SiliconScope) · [m5gpu](https://github.com/beamivalice/m5gpu)

The upstream web UI distributes JavaScript, stylesheets and fonts. The notice file includes Alpine.js and Vue reactivity, DOMPurify, GridStack, Highlight.js, KaTeX, Lucide, Marked, marked-highlight, Tailwind CSS, Inter and Noto Sans. It also preserves the reserved names in the KaTeX fonts. [Web asset licenses](LICENSES/web-assets.txt) · [Upstream asset source list](apps/omlx-web/vendor_deps.py)

The remaining install-time Python dependencies carry their own licenses in their distributions. The project metadata and recipe constraints identify the packages used by this release. [Project metadata](pyproject.toml) · [Version constraints](recipe/constraints.txt)
