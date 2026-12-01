"""Use the pinned DFlash2 proposal model with Inkling Mini's native target."""

from hashlib import file_digest
import json
import logging
import os
from pathlib import Path


FILES = {
    "config.json": "d094e435eb939e01fca6297f637c5af35e3da4b552f8e1ab0a181cd278a1cefa",
    "model.safetensors": "217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee",
}


def verify_draft(folder):
    folder = Path(folder).resolve()
    for name, expected in FILES.items():
        with (folder / name).open("rb") as source:
            if file_digest(source, "sha256").hexdigest() != expected:
                raise ValueError(f"DFlash2 SHA-256 mismatch for {folder / name}")
    return folder


def index_sampling(sampler):
    return (
        getattr(sampler, "temp", None) == 1.0
        and getattr(sampler, "top_p", None) in (0.0, 1.0)
        and getattr(sampler, "top_k", None) == 0
        and getattr(sampler, "min_p", None) == 0.0
        and getattr(sampler, "xtc_probability", 0.0) == 0.0
    )


def load_for_inkling(model_path, target, depth, fixed):
    import mlx.core as mx
    from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config
    from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel
    from omlx.patches.inkling2.dspark import load_inkling2_dspark_drafter, wrap_inkling2_dspark
    from omlx.speculative.dflash.selection import fused_select_eligible
    from omlx.utils.sampling import top_k_indices

    head = getattr(getattr(target, "lm_head", None), "weight", None)
    config = getattr(getattr(target, "args", None), "text", None)
    valid = getattr(config, "unpadded_vocab_size", None)
    if not (fixed and depth == 3 and getattr(target, "_source_precision", False)
            and getattr(target.model, "num_visits", None) == 48 and valid == 200058
            and head is not None and head.shape == (201024, 2304) and head.dtype == mx.bfloat16):
        return load_inkling2_dspark_drafter(model_path, target, depth, fixed)

    folder = Path(os.environ["INKLING_DFLASH2_PATH"])
    source = json.loads((folder / "config.json").read_text())
    # Visit 48 is the normalized final output. mlx-vlm counts all 49 addressable features.
    cfg = DFlash2Config.from_dict(dict(source, num_target_layers=49))
    padded, width = head.shape
    packed = mx.quantize(head, group_size=64, bits=8)
    mask = mx.arange(padded) < valid

    class InklingDraft(DFlash2DraftModel):
        def _embed_input_tokens(self, tokens):
            return target.model.embed_norm(target.model.embed(tokens))

        def can_index(self, hidden, sampler):
            return (hidden.shape == (1, 7, width) and hidden.dtype == mx.bfloat16
                    and index_sampling(sampler) and fused_select_eligible(self.candidate_selector, hidden))

        def _logits(self, hidden, index=None):
            if hidden.shape != (1, 3, width):
                return mx.where(mask, target.lm_head(hidden).astype(mx.float32), -mx.inf)

            # Use the 8-bit copy only to search the draft vocabulary.
            ids = index.candidates(hidden) if index is not None else None
            if ids is None:
                approx = mx.quantized_matmul(hidden, *packed, transpose=True, group_size=64, bits=8)
                ids = top_k_indices(mx.where(mask, approx, -mx.inf), 64)
            scores = (hidden[..., None, :] @ head[ids].swapaxes(-1, -2)).squeeze(-2).astype(mx.float32)
            picked = top_k_indices(scores, 16)
            return (mx.take_along_axis(ids, picked, axis=-1).astype(mx.int32),
                    mx.take_along_axis(scores, picked, axis=-1), padded)

    model = InklingDraft(cfg)
    weights = model.sanitize(mx.load(str(folder / "model.safetensors")))
    model.load_weights(list(weights.items()), strict=True)
    model.eval()
    mx.eval(model.parameters(), *packed, mask)
    if os.environ.get("INKLING_DFLASH2_COMPACT_INDEX") == "1":
        from compact_dflash2_index import CompactDraftIndex

        compact_index = CompactDraftIndex(packed, valid)
        object.__setattr__(model, "bind_compact_index", compact_index.bind)
    model.mask_embed = None
    model.candidate_selector.inkling_softcap = True
    drafter = wrap_inkling2_dspark(model, str(folder), depth, fixed)
    drafter.query_windows = True
    logging.getLogger(__name__).info("Loaded Inkling Mini DFlash2 with fixed depth three")
    return drafter
