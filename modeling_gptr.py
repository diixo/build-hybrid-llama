"""
GPT-LLaMA model
1) Rotary Position Embeddings (RoPE) implementation.
2) tie_word_embeddings=True in GPT.from_pretrained to share weights between token embeddings and LM head.
"""

import json
import math
import os
import inspect
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional


def checkpoint_metadata(checkpoint):
    """Read the model identity from export or SFT resume files before applying overrides."""
    if not isinstance(checkpoint, dict):
        return None, None
    setup = checkpoint.get("setup")
    if not isinstance(setup, dict):
        setup = {}
    for key in ("architecture", "config"):
        if key in setup and key in checkpoint and checkpoint[key] != setup[key]:
            raise ValueError(f"Conflicting checkpoint architecture metadata for {key}")
    return (checkpoint.get("architecture", setup.get("architecture")),
            checkpoint.get("config", setup.get("config")))


def check_model_type(model_cls, config):
    if config is None:
        return
    values = config if isinstance(config, dict) else vars(config)
    kind = values.get("model_type")
    if model_cls is GPTRForCausalLM:
        mismatch = kind in ("masked_diffusion", "uniform_diffusion", "continuous_diffusion")
    else:
        mismatch = kind != model_cls.config_class.model_type
    if mismatch:
        raise ValueError("Checkpoint architecture and model_type disagree")


@dataclass
class GPTConfig:
    block_size: int = 1024  # max sequence length
    vocab_size: int = 50257 # number of tokens: 50,000 BPE merges + 256 bytes tokens + 1 <|endoftext|> token
    n_layer: int = 12       # number of layers
    n_head: int = 12        # number of heads
    n_embd: int = 768       # embedding dimension
    flash_attn: bool = True # whether to use flash attention (scaled_dot_product_attention)
    model_type: str = ""    # model type

    eos_token_id: Optional[int] = None  # id of end-of-sequence token
    bos_token_id: Optional[int] = None  # id of beginning-of-sequence token
    pad_token_id: Optional[int] = None  # id of padding token

    # RoPE params:
    rope_base: float = 10000.0  # standard base (θ). For learning on length=2048 may use 10000.0
    use_rope: bool = True       # whether to use RoPE or not

    attention_bias: bool = True
    mlp_bias: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json_string(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    def to_json_file(self, json_file_path: str) -> None:
        with open(json_file_path, "w", encoding="utf-8") as handle:
            handle.write(self.to_json_string())

    def save_pretrained(self, save_directory: str | os.PathLike, **kwargs) -> None:
        save_directory = Path(save_directory)
        save_directory.mkdir(parents=True, exist_ok=True)
        self.to_json_file(str(save_directory / "config.json"))

    @classmethod
    def from_dict(cls, config_dict: dict) -> "GPTConfig":
        if isinstance(config_dict, cls):
            return config_dict
        if config_dict is None:
            return cls()
        return cls(**config_dict)

    @classmethod
    def from_json_file(cls, json_file_path: str) -> "GPTConfig":
        with open(json_file_path, "r", encoding="utf-8") as handle:
            config_dict = json.load(handle)
        return cls.from_dict(config_dict)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str | os.PathLike, **kwargs) -> "GPTConfig":
        path = Path(pretrained_model_name_or_path)
        if path.is_dir():
            config_path = path / "config.json"
            if config_path.is_file():
                return cls.from_json_file(str(config_path))
            raise FileNotFoundError(f"No config.json found in {path}")

        if path.is_file() and path.suffix == ".json":
            return cls.from_json_file(str(path))

        if path.exists():
            raise FileNotFoundError(f"Unsupported config path: {path}")

        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise ImportError("huggingface_hub is required to load config from a remote repository") from exc

        local_dir = Path(snapshot_download(str(pretrained_model_name_or_path), local_files_only=kwargs.get("local_files_only", False), revision=kwargs.get("revision")))
        config_path = local_dir / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"No config.json found in {local_dir}")
        return cls.from_json_file(str(config_path))


class RMSNorm(nn.Module):
    """
    RMSNorm with trainable scale-parameter, that compatible to LLaMA behavior.
    Equation:
        out = x / (sqrt(mean(x**2, dim=-1, keepdim=True)) + eps) * weight
    Where: weight — learnable vector (dim,)
    """
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        # Trainable scale-vector, initialize by ones like in LLaMA.
        self.weight = nn.Parameter(torch.ones(dim))


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., dim)
        # calculate RMS along the last axis
        # use float32 accumulation for stability, but return as original dtype
        orig_dtype = x.dtype
        acc_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype

        x_acc = x.to(acc_dtype)
        rms = torch.sqrt((x_acc * x_acc).mean(dim=-1, keepdim=True) + self.eps)  # (..., 1)
        # normalize (into acc dtype), then scale by the trainable weight
        y = x_acc / rms
        # weight: (dim,) -> (1, 1, dim) or broadcastable
        weight = self.weight.to(acc_dtype)
        # support for arbitrary leading axes: to place the weight so that the last dim coincides
        # y shape: (..., dim); weight shape: (dim,) => broadcasting ok
        y = y * weight
        return y.to(orig_dtype)


class RotaryEmbedding(nn.Module):
    """
    Implements precomputed Rotary Position Embedding (RoPE) cache for efficiency.
    """
    def __init__(self, dim: int, base: float = 10000.0, max_seq_len: int = 2048):

        super().__init__()
        assert dim % 2 == 0, "Head dimension must be even for RoPE"
        self.dim = dim
        self.base = base
        self.max_seq_len = max_seq_len

        # precompute frequencies
        half_dim = dim // 2
        channel_range = 2 * torch.arange(0, half_dim, dtype=torch.float32)
        inv_freq = 1.0 / (base ** (channel_range / dim))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)                # (T, half_dim)
        freqs_cos = torch.cos(freqs)[None, None, :, :]  # (1, 1, T, half_dim)
        freqs_sin = torch.sin(freqs)[None, None, :, :]  # (1, 1, T, half_dim)

        # store as buffers (moved automatically with model.to(device))
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)


    def apply_rotary(self, x: torch.Tensor, seq_len: int):
        assert x.ndim == 4, f"Expected 4D tensor (B, nH, T, d), got: {x.shape}"
        cos = self.freqs_cos[:, :, :seq_len, :].to(x.device)
        sin = self.freqs_sin[:, :, :seq_len, :].to(x.device)

        d = x.shape[3] // 2             # = x.shape[-1] // 2
        x1, x2 = x[..., :d], x[..., d:] # split up last time into two halves
        y1 = x1 * cos + x2 * sin        # rotate pairs of dims
        y2 = x1 * (-sin) + x2 * cos
        out = torch.cat([y1, y2], dim=3)  # re-assemble, = torch.cat([y1, y2], dim=-1)
        out = out.to(x.dtype)           # ensure input/output dtypes match
        return out


class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0

        self.flash_attn = config.flash_attn
        self.n_head = config.n_head
        self.n_embd = config.n_embd

        self.use_rope = config.use_rope
        self.rope_base = config.rope_base

        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.attention_bias)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.attention_bias)
        self.c_proj.NANOGPT_SCALE_INIT = 1

        if self.use_rope:
            head_dim = config.n_embd // config.n_head
            self.rope = RotaryEmbedding(dim=head_dim, base=config.rope_base, max_seq_len=config.block_size)

        # causal mask via register_buffer
        if not self.flash_attn:
            # causal mask to ensure that attention is only applied to the left in the input sequence
            self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                        .view(1, 1, config.block_size, config.block_size))


    def _visibility(self, x, attention_mask, segment_ids, causal):
        """True means a visible key. The manual backend inverts this once."""
        batch, length, _ = x.shape
        if attention_mask is None and segment_ids is None:
            if causal and not self.flash_attn:
                return self.bias[:, :, :length, :length].bool(), None
            return None, None  # SDPA can use its native causal fast path.

        if attention_mask is None:
            valid = torch.ones((batch, length), dtype=torch.bool, device=x.device)
        else:
            if attention_mask.shape != (batch, length):
                raise ValueError("attention_mask must match the input batch and length")
            valid = attention_mask.to(device=x.device, dtype=torch.bool)
            if not valid.any(dim=1).all():
                raise ValueError("Each example must contain at least one valid token")

        allowed = valid[:, :, None] & valid[:, None, :]
        if segment_ids is not None:
            if segment_ids.shape != (batch, length):
                raise ValueError("segment_ids must match the input batch and length")
            groups = segment_ids.to(x.device)
            allowed &= groups[:, :, None] == groups[:, None, :]
        if causal:
            allowed.tril_()
        # A padded query needs one harmless key to keep softmax and gradients finite.
        allowed[:, :, 0] |= ~valid
        return allowed[:, None, :, :], valid

    def forward(self, x, attention_mask=None, *, causal=True, segment_ids=None):
        B, T, C = x.size()
        allowed, valid = self._visibility(x, attention_mask, segment_ids, causal)
        q, k, v = (
            part.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
            for part in self.c_attn(x).chunk(3, dim=-1)
        )
        if self.use_rope:
            q = self.rope.apply_rotary(q, T)
            k = self.rope.apply_rotary(k, T)

        if self.flash_attn:
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=allowed, is_causal=causal and allowed is None,
            )
        else:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))
            if allowed is not None:
                scores = scores.masked_fill(~allowed, float("-inf"))
            y = F.softmax(scores, dim=-1) @ v

        y = self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))
        if valid is not None:
            y = y.masked_fill(~valid[:, :, None], 0)
        return y


class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        hidden_dim = 4 * config.n_embd

        # SWiGLU: first is activation layer, second is gate layer
        self.c_fc1 = nn.Linear(config.n_embd, hidden_dim, bias=config.mlp_bias)
        self.c_fc2 = nn.Linear(config.n_embd, hidden_dim, bias=config.mlp_bias)

        self.silu = nn.SiLU()
        self.c_proj = nn.Linear(hidden_dim, config.n_embd, bias=config.mlp_bias)
        self.c_proj.NANOGPT_SCALE_INIT = 1


    def forward(self, x):
        x1 = self.c_fc1(x)
        x2 = self.c_fc2(x)

        # Element-wise product
        hidden = self.silu(x1) * x2
        return self.c_proj(hidden)


class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.ln_1 = RMSNorm(config.n_embd) 
        self.attn = CausalSelfAttention(config)
        self.ln_2 = RMSNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x, attention_mask=None, *, causal=True, segment_ids=None):
        x = x + self.attn(
            self.ln_1(x), attention_mask=attention_mask, causal=causal, segment_ids=segment_ids,
        )
        x = x + self.mlp(self.ln_2(x))
        return x


@dataclass
class GPTOutput:
    logits: torch.Tensor
    loss: Optional[torch.Tensor] = None

    def __getitem__(self, item):
        if isinstance(item, str):
            if item == "loss":
                return self.loss
            if item == "logits":
                return self.logits
            raise KeyError(item)
        if isinstance(item, int):
            if item == 0:
                return self.loss
            if item == 1:
                return self.logits
            raise IndexError(item)
        if isinstance(item, slice):
            return tuple(self)[item]
        raise TypeError(f"Unsupported key type: {type(item)!r}")

    def __iter__(self):
        yield self.loss
        yield self.logits

    def __len__(self):
        return 2

    def keys(self):
        return ("loss", "logits")

    def values(self):
        return (self.loss, self.logits)

    def items(self):
        return tuple((key, getattr(self, key)) for key in self.keys())

    def get(self, key, default=None):
        try:
            return self[key]
        except (KeyError, IndexError, TypeError):
            return default

    def to_dict(self) -> dict:
        return {"loss": self.loss, "logits": self.logits}

    def to_tuple(self):
        return (self.loss, self.logits)


class TransformerBase(nn.Module):
    config_class = GPTConfig

    def __init__(self, config: GPTConfig | dict | None = None, **kwargs):
        super().__init__()
        if config is None:
            config = GPTConfig(**kwargs)
        elif isinstance(config, dict):
            config = GPTConfig.from_dict(config)

        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            wpe = None if config.use_rope else nn.Embedding(config.block_size, config.n_embd),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = RMSNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # weight sharing scheme (tie_word_embeddings=True always)
        self.tie_weights()

        # init params
        self.apply(self._init_weights)

    def get_input_embeddings(self):
        return self.transformer.wte

    def set_input_embeddings(self, value):
        self.transformer.wte = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, value):
        self.lm_head = value

    def tie_weights(self):
        self.transformer.wte.weight = self.lm_head.weight

    def state_dict(self, destination=None, prefix='', keep_vars=False):
        state = super().state_dict(destination=destination, prefix=prefix, keep_vars=keep_vars)
        wte_key = prefix + 'transformer.wte.weight'
        head_key = prefix + 'lm_head.weight'
        if wte_key in state and head_key in state:
            if state[wte_key].data_ptr() == state[head_key].data_ptr():
                state[head_key] = state[head_key].clone()
        return state

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, 'NANOGPT_SCALE_INIT'):
                std *= (2 * self.config.n_layer) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)


    def _logits(self, input_ids, attention_mask, *, causal, segment_ids=None, logits_to_keep=0):
        return self._embedding_logits(
            self.transformer.wte(input_ids), attention_mask, causal=causal, segment_ids=segment_ids,
            logits_to_keep=logits_to_keep,
        )

    def _embedding_logits(self, x, attention_mask, *, causal, segment_ids=None, logits_to_keep=0):
        length = x.size(1)
        if not 0 < length <= self.config.block_size:
            raise ValueError(f"Invalid sequence length {length} for context {self.config.block_size}")
        if type(logits_to_keep) is not int or not 0 <= logits_to_keep <= length:
            raise ValueError("Invalid logit suffix length")
        if not self.config.use_rope:
            positions = torch.arange(length, device=x.device)
            x = x + self.transformer.wpe(positions)
        for block in self.transformer.h:
            x = block(x, attention_mask=attention_mask, causal=causal, segment_ids=segment_ids)
        if logits_to_keep:
            x = x[:, -logits_to_keep:]
        return self.lm_head(self.transformer.ln_f(x))


class GPTRForCausalLM(TransformerBase):
    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, attention_mask=None, **kwargs):
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

    def forward(self, input_ids, attention_mask=None, labels=None, return_dict: bool = True,
                *, logits_to_keep=0):
        if logits_to_keep and labels is not None:
            raise ValueError("Labels require full logits")
        logits = self._logits(input_ids, attention_mask, causal=True, logits_to_keep=logits_to_keep)
        loss = None
        if labels is not None:
            if attention_mask is not None:
                # do not calculate paddings in loss
                labels = labels.clone()
                labels[attention_mask == 0] = -100

            # shift logits and labels for causal language modeling:
            # the token predicted at position t is the next token at position t+1.
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        output = GPTOutput(logits=logits, loss=loss)
        if return_dict:
            return output
        return output.to_tuple()


    def configure_optimizers(self, weight_decay, learning_rate, device_type, master_process):
        # start with all of the candidate parameters (that require grad)
        param_dict = {pn: p for pn, p in self.named_parameters()}
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        if master_process:
            print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
            print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        # Create AdamW optimizer and use the fused version if it is available
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == "cuda"
        if master_process:
            print(f"using fused AdamW: {use_fused}")
        adamw_kwargs = dict(lr=learning_rate, betas=(0.9, 0.95), eps=1e-8)
        if fused_available:
            adamw_kwargs['fused'] = use_fused
        optimizer = torch.optim.AdamW(optim_groups, **adamw_kwargs)
        return optimizer


    def get_num_params(self, non_embedding=True):
        """
        Return the number of parameters in the model.
        For non-embedding count (default), the position embeddings get subtracted.
        The token embeddings would too, except due to the parameter sharing these
        params are actually used as weights in the final layer, so we include them.
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding and not self.config.use_rope:
            n_params -= self.transformer.wpe.weight.numel()
        return n_params


    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,    # (B, T)
        attention_mask: Optional[torch.Tensor] = None,  # (B, T)
        max_new_tokens: int = 5,
        temperature: float = 1.0,
        do_sample: bool = False,
        top_k: int | None = None,
        eos_token_id: int | None = None,
        pad_token_id: int | None = None,
    ) -> torch.Tensor:

        self.eval()
        block_size = self.config.block_size
        model_device = next(self.parameters()).device

        input_ids = input_ids.to(device=model_device, dtype=torch.long)

        if eos_token_id is None:
            eos_token_id = self.config.eos_token_id

        if pad_token_id is None:
            pad_token_id = self.config.pad_token_id
        if pad_token_id is None:
            pad_token_id = eos_token_id if eos_token_id is not None else 0

        if attention_mask is not None:
            B, T0 = input_ids.shape

            attention_mask = attention_mask.to(device=model_device, dtype=torch.long)
            assert attention_mask.dim() == 2 and attention_mask.size(0) == B, f"bad attention_mask {attention_mask.shape}"
            assert attention_mask.size(1) == input_ids.size(1), f"mask/input mismatch: {attention_mask.size()} vs {input_ids.size()}"


        pad = torch.tensor(pad_token_id, device=model_device, dtype=input_ids.dtype)
        finished = torch.zeros(input_ids.size(0), device=model_device, dtype=torch.bool)

        for _ in range(max_new_tokens):
            if eos_token_id is not None and torch.all(finished):
                break

            idx_cond = input_ids if input_ids.size(1) <= block_size else input_ids[:, -block_size:]

            if attention_mask is None:
                logits = self(idx_cond).logits # (B, t, V)
            else:

                if input_ids.size(1) <= block_size:
                    am_cond = attention_mask
                else:
                    am_cond = attention_mask[:, -block_size:] if attention_mask is not None else None

                # strong correspondence in length to idx_cond
                assert am_cond.size(1) == idx_cond.size(1)
                # A finished row can slide entirely past the last valid prompt token.
                # Its logits are discarded. Leave live rows and the caller's mask intact.
                if finished.any():
                    am_cond = am_cond.clone()
                    am_cond[finished, -1] = 1
                logits = self(idx_cond, attention_mask=am_cond).logits  # (B, t, V)

            logits = logits[:, -1, :]       # (B, V)

            if do_sample:
                logits = logits / temperature
                if top_k is not None:
                    # clamp top_k to valid range [1, V]
                    V = logits.size(-1)
                    k = max(1, min(int(top_k), V))
                    v, _ = torch.topk(logits, k, dim=-1)
                    logits[logits < v[:, [-1]]] = -float("Inf")

                probs = F.softmax(logits, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)      # (B,1)
            else:
                idx_next = torch.argmax(logits, dim=-1, keepdim=True)   # (B,1)

            # if sequence already finished -> keep padding
            if eos_token_id is not None:
                idx_next = torch.where(finished[:, None], pad, idx_next)
                finished = finished | (idx_next.squeeze(1) == eos_token_id)

            input_ids = torch.cat((input_ids, idx_next), dim=1)
            if attention_mask is not None:
                next_mask = (~finished).to(dtype=attention_mask.dtype).unsqueeze(1)  # (B,1) 1=active, 0=finished
                attention_mask = torch.cat((attention_mask, next_mask), dim=1)

        return input_ids


    def save_model_config(self, save_directory: str | os.PathLike) -> None:
        self.config.save_pretrained(save_directory)

    def save_pretrained(self, save_directory: str | os.PathLike, file_name: str = "pytorch_model.bin", train_config: dict | None = None, **extra):
        save_directory = Path(save_directory)
        save_directory.mkdir(parents=True, exist_ok=True)

        self.save_model_config(save_directory)
        state_dict = self.state_dict()

        # Always save the user-requested file_name (could be custom)
        torch.save(state_dict, save_directory / file_name)

        # Also save a canonical checkpoint file under the standard name "model.pt"
        # so downstream loaders that expect model.pt (AutoConfigModel, external tools)
        # will always find a checkpoint with metadata. If the user provided file_name
        # == "model.pt", the second save will overwrite the first one (but the ckpt
        # contains the state dict inside), which is acceptable because ckpt includes
        # the model weights plus metadata.
        ckpt = {
            "model": state_dict,
            "config": (self.config.to_dict() if hasattr(self.config, "to_dict") else getattr(self.config, "__dict__", None)),
            "train_config": (train_config if isinstance(train_config, dict) else getattr(train_config, "__dict__", None)),
            "architecture": type(self).__name__,
            "extra": extra,
        }
        torch.save(ckpt, save_directory / "model.pt")


    def save_latest_checkpoint_config(self, save_directory: str | os.PathLike) -> None:
        from transformers.trainer_utils import get_last_checkpoint

        output_dir = Path(save_directory)
        last_checkpoint = get_last_checkpoint(str(output_dir))
        if last_checkpoint is None:
            return

        self.save_model_config(last_checkpoint)


    def save_model(self, save_directory: str, file_name: str = "model.pt", train_config: dict | None = None, **extra):
        if train_config is None:
            train_config = {}
        self.save_pretrained(save_directory, file_name=file_name, train_config=train_config, **extra)


    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str | os.PathLike, config: GPTConfig | dict | None = None, map_location: str | torch.device = "cpu", strict: bool = True, **kwargs):
        path = Path(pretrained_model_name_or_path)
        local_dir = None
        checkpoint_path = None

        if path.is_dir():
            local_dir = path
        elif path.is_file():
            checkpoint_path = path
            local_dir = path.parent
        else:
            try:
                from huggingface_hub import snapshot_download
            except ImportError as exc:
                raise ImportError("huggingface_hub is required to load a model from a remote repository") from exc
            local_dir = Path(snapshot_download(str(pretrained_model_name_or_path), local_files_only=kwargs.get("local_files_only", False), revision=kwargs.get("revision")))

        if local_dir is None:
            raise FileNotFoundError(f"Model path not found: {pretrained_model_name_or_path}")

        check_model_type(cls, config)
        if isinstance(config, dict):
            config = GPTConfig.from_dict(config)
        elif config is not None and not isinstance(config, GPTConfig):
            config = GPTConfig.from_dict(vars(config))

        # search checkpoint files if the user did not provide a direct file path
        if checkpoint_path is None:
            for candidate in (local_dir / "pytorch_model.bin", local_dir / "model.pt", local_dir / "model_checkpoint.pt"):
                if candidate.is_file():
                    checkpoint_path = candidate
                    break

        if checkpoint_path is None:
            raise FileNotFoundError(f"No checkpoint file found in {local_dir}")

        if checkpoint_path.suffix == ".safetensors":
            try:
                from safetensors.torch import load_file
            except ImportError as exc:
                raise ImportError("safetensors is required to load .safetensors checkpoints") from exc
            checkpoint = load_file(str(checkpoint_path), device=str(map_location))
        else:
            try:
                checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
            except TypeError:
                checkpoint = torch.load(checkpoint_path, map_location=map_location)

        architecture, checkpoint_config = checkpoint_metadata(checkpoint)
        config_path = local_dir / "config.json"
        if checkpoint_config is None and config_path.is_file():
            with config_path.open(encoding="utf-8") as stream:
                checkpoint_config = json.load(stream)
        if architecture and architecture != cls.__name__:
            raise ValueError(f"Checkpoint architecture {architecture} cannot load as {cls.__name__}")
        check_model_type(cls, checkpoint_config)

        if config is None and checkpoint_config is not None:
            if isinstance(checkpoint_config, GPTConfig):
                config = checkpoint_config
            elif isinstance(checkpoint_config, dict):
                config = GPTConfig.from_dict(checkpoint_config)
            else:
                config = GPTConfig.from_dict(vars(checkpoint_config))

        if config is None:
            config = GPTConfig()

        model = cls(config=config)

        if isinstance(checkpoint, dict) and "model" in checkpoint:
            state_dict = checkpoint["model"]
        elif isinstance(checkpoint, dict):
            state_dict = checkpoint
        else:
            state_dict = checkpoint

        cleaned_state_dict = {}
        for key, value in state_dict.items():
            clean_key = key
            for prefix in ("module.", "_orig_mod."):
                if clean_key.startswith(prefix):
                    clean_key = clean_key[len(prefix):]
            cleaned_state_dict[clean_key] = value

        model.load_state_dict(cleaned_state_dict, strict=strict)
        model.eval()
        return model
