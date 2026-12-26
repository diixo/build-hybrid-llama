"""Text denoiser trained from scratch with bidirectional self-attention."""
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import torch

from modeling_gptr import GPTConfig, GPTOutput, TransformerBase


def add_mask_token(tokenizer):
    """Return a separate tokenizer with a single new token, plus its vocabulary digest."""
    before = tokenizer.get_vocab()
    if "<|mask|>" in before or getattr(tokenizer, "mask_token_id", None) is not None:
        raise ValueError("The base tokenizer already has a mask")
    if set(before.values()) != set(range(len(tokenizer))):
        raise ValueError("Expected contiguous vocabulary IDs")
    extended = deepcopy(tokenizer)
    added = extended.add_special_tokens({"mask_token": "<|mask|>"})
    vocab = extended.get_vocab()
    if added != 1 or vocab != {**before, "<|mask|>": len(tokenizer)}:
        raise ValueError("Adding MASK must preserve every original token ID")
    data = json.dumps(vocab, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return extended, sha256(data).hexdigest()


@dataclass
class DiffusionConfig(GPTConfig):
    model_type: str = "masked_diffusion"
    schema_version: int = 1
    attention_mode: str = "bidirectional"
    logit_shift: int = 0
    mask_token_id: int | None = None
    vocab_sha256: str | None = None
    excluded_ids: tuple[int, ...] = ()

    def __post_init__(self):
        if self.model_type != "masked_diffusion" or self.schema_version != 1:
            raise ValueError("Unsupported diffusion configuration")
        if self.attention_mode != "bidirectional" or self.logit_shift != 0:
            raise ValueError("The denoiser predicts each masked position without shifting")
        special = (self.mask_token_id, self.pad_token_id, self.eos_token_id)
        self.excluded_ids = tuple(self.excluded_ids)
        ids = special + self.excluded_ids
        if self.bos_token_id is not None:
            ids += (self.bos_token_id,)
        if any(type(i) is not int or not 0 <= i < self.vocab_size for i in ids):
            raise ValueError("Missing or out-of-range token ID")
        if len(set(special)) != 3 or self.mask_token_id != self.vocab_size - 1:
            raise ValueError("Use distinct MASK/PAD/EOS and append MASK last")
        if self.bos_token_id in (self.mask_token_id, self.pad_token_id):
            raise ValueError("BOS cannot also represent MASK or PAD")
        if self.eos_token_id in self.excluded_ids:
            raise ValueError("EOS must be a valid output")


class MaskedDiffusionTransformer(TransformerBase):
    """Map a corrupted sequence to aligned logits. Use diffusion.objective for loss."""

    config_class = DiffusionConfig

    def __init__(self, config: DiffusionConfig | dict | None = None, **kwargs):
        if config is None:
            config = DiffusionConfig(**kwargs)
        elif isinstance(config, dict):
            config = DiffusionConfig(**config)
        if not isinstance(config, DiffusionConfig):
            raise ValueError("Expected a DiffusionConfig")
        super().__init__(config)
        allowed = torch.ones(config.vocab_size, dtype=torch.bool)
        allowed[[config.mask_token_id, config.pad_token_id, *config.excluded_ids]] = False
        self.register_buffer("allowed_tokens", allowed, persistent=False)

    def forward(self, input_ids, attention_mask=None, *, segment_ids=None):
        logits = self._logits(input_ids, attention_mask, causal=False, segment_ids=segment_ids)
        return GPTOutput(logits=logits)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        embedding = state_dict.get("transformer.wte.weight")
        head = state_dict.get("lm_head.weight")
        if embedding is not None and head is not None and not torch.equal(embedding, head):
            raise ValueError("Inconsistent tied embedding and output weights")
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        self.tie_weights()
        return result

    def save_pretrained(self, directory):
        directory = Path(directory)
        self.config.save_pretrained(directory)
        torch.save({
            "architecture": type(self).__name__,
            "config": self.config.to_dict(),
            "model": self.state_dict(),
        }, directory / "model.pt")
