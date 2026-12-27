"""Matched initial weights and CPU training controls for the binding comparison."""
from hashlib import sha256
import json
from math import exp

import torch
from torch.nn import functional as F

from modeling_diffusion import ContinuousDiffusionTransformer, MaskedDiffusionTransformer
from modeling_gptr import GPTRForCausalLM
from . import binding_routing as route
from .continuous import corrupt_embeddings
from .memory_order import MICROBATCH_SIZE
from .noise import corrupt
from .objective import masked_loss
from .real import _build
from .sft import support
from .training import weight_digest
from .uniform import _uniform_ids


def build(name, tok, seed):
    """Share every original parameter, including rows before the appended input mask."""
    allowed = support(tok)
    if name == "gptr":
        model = _build("gptr", tok, allowed, seed)
        return model, weight_digest(model)
    base = _build("uniform_diffusion", tok, allowed, seed)
    common = weight_digest(base)
    cfg = base.config.to_dict()
    state = base.state_dict()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        if name == "continuous":
            cfg.update(model_type="continuous_diffusion")
            model = ContinuousDiffusionTransformer(**cfg)
        elif name == "masked":
            vocab = {**tok.get_vocab(), "<|mask|>": len(allowed)}
            data = json.dumps(vocab, sort_keys=True, ensure_ascii=False).encode()
            cfg.update(model_type="masked_diffusion", mask_token_id=len(allowed),
                       vocab_size=len(vocab), vocab_sha256=sha256(data).hexdigest())
            model = MaskedDiffusionTransformer(**cfg)
            rng = torch.Generator().manual_seed(100_000+seed)
            extra = torch.randn(1, cfg["n_embd"], generator=rng)*.02
            full = torch.cat((state["transformer.wte.weight"], extra))
            state["transformer.wte.weight"] = state["lm_head.weight"] = full
        else:
            raise ValueError("Unknown training family")
    model.load_state_dict(state)
    if (model.lm_head.weight is not model.transformer.wte.weight
            or not torch.equal(model.allowed_tokens[:len(allowed)], allowed)
            or model.allowed_tokens[len(allowed):].any()
            or any(not torch.equal(model.state_dict()[k][:len(v)], v) for k, v in base.state_dict().items())):
        raise ValueError("Common weights or output support differ")
    return model, common


def paired_draw(batch, allowed, rng):
    """Reconstruct Uniform inputs for the archive check, keeping identity redraws hidden."""
    low = 1 / (1 + exp(9))
    times = low + (1-2*low)*torch.rand((len(batch.tokens), 1), generator=rng)
    draw = corrupt(*batch, mask_id=len(allowed), times=times, generator=rng)
    candidates = _uniform_ids(batch.tokens.shape, allowed, rng)
    return draw, torch.where(draw.hidden, candidates, batch.tokens)


def update_loss(model, batch, allowed, draw, normal_rng):
    """Accumulate one block. The field objective applies to every two-fact row."""
    x, valid, eligible = batch
    if x.shape[1] != 20 or not eligible[:, -2:].all() or eligible[:, :-2].any():
        raise ValueError("Expected a complete two-token answer window")
    which = route.labels(x[:, :-2], valid[:, :-2])
    ar = isinstance(model, GPTRForCausalLM)
    masked = isinstance(model, MaskedDiffusionTransformer)
    if ar != (draw is None) or (masked and not draw.hidden.any()):
        raise ValueError("Missing or empty corruption block")
    total = 0.
    for start in range(0, len(x), MICROBATCH_SIZE):
        part = slice(start, start+MICROBATCH_SIZE)
        valid_part = valid[part]
        if ar:
            inputs, valid_part = x[part, :-1], valid_part[:, :-1]
        elif masked:
            inputs = draw.tokens[part]
        else:
            embeddings = model.get_input_embeddings()(x[part])
            inputs = corrupt_embeddings(embeddings, valid_part, eligible[part], draw.times[part],
                                        generator=normal_rng)
        logits, scores = route.forward_scores(model, inputs, valid_part)
        targets = x[part, -2:]
        if masked:
            ce = masked_loss(logits, targets, eligible[part, -2:], draw.hidden[part, -2:],
                             draw.times[part], model.allowed_tokens)
        else:
            ce = F.cross_entropy(logits.masked_fill(~allowed, -torch.inf).transpose(1, 2), targets)
        aux = route.penalty(scores[:, route.VALUES], which[part])
        loss = (ce+aux)*(len(targets)/len(x))
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite token or routing loss")
        loss.backward()
        total += loss.item()
    return total
