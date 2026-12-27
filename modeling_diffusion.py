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
class _DenoiserConfig(GPTConfig):
    schema_version: int = 1
    attention_mode: str = "bidirectional"
    logit_shift: int = 0
    vocab_sha256: str | None = None
    excluded_ids: tuple[int, ...] = ()

    def __post_init__(self):
        if self.model_type != type(self).model_type or self.schema_version != 1:
            raise ValueError("Unsupported diffusion configuration")
        if self.attention_mode != "bidirectional" or self.logit_shift != 0:
            raise ValueError("The denoiser predicts each target position without shifting")
        special = (self.pad_token_id, self.eos_token_id)
        self.excluded_ids = tuple(self.excluded_ids)
        ids = special + self.excluded_ids
        if self.bos_token_id is not None:
            ids += (self.bos_token_id,)
        if any(type(i) is not int or not 0 <= i < self.vocab_size for i in ids):
            raise ValueError("Missing or out-of-range token ID")
        if self.pad_token_id in (self.bos_token_id, self.eos_token_id):
            raise ValueError("PAD must differ from BOS and EOS")
        if self.eos_token_id in self.excluded_ids:
            raise ValueError("EOS must be a valid output")

    def forbidden_ids(self):
        return (self.pad_token_id, *self.excluded_ids)


@dataclass
class ContinuousDiffusionConfig(_DenoiserConfig):
    model_type: str = "continuous_diffusion"


@dataclass
class UniformDiffusionConfig(_DenoiserConfig):
    model_type: str = "uniform_diffusion"


@dataclass
class DiffusionConfig(_DenoiserConfig):
    """Original masked configuration. Preserve the public name and serialized fields."""

    model_type: str = "masked_diffusion"
    mask_token_id: int | None = None

    def __post_init__(self):
        super().__post_init__()
        if type(self.mask_token_id) is not int or self.mask_token_id != self.vocab_size - 1:
            raise ValueError("Append MASK last")
        if self.mask_token_id in (self.bos_token_id, self.pad_token_id, self.eos_token_id):
            raise ValueError("MASK must differ from BOS, PAD and EOS")

    def forbidden_ids(self):
        return (*super().forbidden_ids(), self.mask_token_id)


class DiffusionTransformer(TransformerBase):
    """Shared bidirectional backbone and checkpoint format for independent denoisers."""

    config_class = None

    def __init__(self, config=None, **kwargs):
        if self.config_class is None:
            raise TypeError("Select a concrete diffusion model")
        if config is None:
            config = self.config_class(**kwargs)
        elif isinstance(config, dict):
            config = self.config_class(**config)
        if type(config) is not self.config_class:
            raise ValueError(f"Expected a {self.config_class.__name__}")
        super().__init__(config)
        allowed = torch.ones(config.vocab_size, dtype=torch.bool)
        allowed[list(config.forbidden_ids())] = False
        if allowed.sum() < 2:
            raise ValueError("Expected at least two clean output classes")
        self.register_buffer("allowed_tokens", allowed, persistent=False)

    def forward(self, input_ids, attention_mask=None, *, segment_ids=None, logits_to_keep=0):
        logits = self._logits(input_ids, attention_mask, causal=False, segment_ids=segment_ids,
                              logits_to_keep=logits_to_keep)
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


class MaskedDiffusionTransformer(DiffusionTransformer):
    """Denoise a sequence containing explicit MASK tokens."""

    config_class = DiffusionConfig


class UniformDiffusionTransformer(DiffusionTransformer):
    """Predict clean tokens from uniform substitutions with the original vocabulary."""

    config_class = UniformDiffusionConfig


class ContinuousDiffusionTransformer(DiffusionTransformer):
    """Experimental denoiser expecting noisy embeddings instead of token IDs."""

    config_class = ContinuousDiffusionConfig

    def forward(self, inputs_embeds, attention_mask=None, *, segment_ids=None, logits_to_keep=0):
        if (inputs_embeds.ndim != 3 or not inputs_embeds.is_floating_point()
                or inputs_embeds.size(-1) != self.config.n_embd):
            raise ValueError("Expected floating point embeddings [batch, length, width]")
        logits = self._embedding_logits(
            inputs_embeds, attention_mask, causal=False, segment_ids=segment_ids, logits_to_keep=logits_to_keep,
        )
        return GPTOutput(logits=logits)
