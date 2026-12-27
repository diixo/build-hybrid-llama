"""Verify the exact S06 objective against the frozen sampled training path, CPU only."""
import argparse
from hashlib import sha256
import itertools
import json
import math
from pathlib import Path

import torch

from diffusion.binding_control import comparison_data
from diffusion.binding_exact import backward_exact
from diffusion.binding_families import build, update_loss
from diffusion.data import AnswerBatch
from diffusion.noise import Corruption
from diffusion.sft import noomo_tokenizer, support
from diffusion.training import _setup, weight_digest
from diffusion.memory_order import MICROBATCH_SIZE
from tools.compare_families import OUTPUT as BASE
from tools.train_families import AR, FAMILIES, ROOT, filename, restore


SOURCE_SHA = "4b50ca4c2c158704af35933a4b81f7377a6b83e1aacb96b56dbea75673da1ed3"
ATOL, RTOL = 1e-6, 2e-5


def quadrature(model, batch):
    """Two Gauss nodes, using the original loss and its actual microbatch backward calls.

    Pair (m,t) with (~m,1-t) of equal probability. The old block mean supplies the
    factor 1/2, and every block has a hidden token even when one half is clean.
    """
    paired = AnswerBatch(*(torch.cat((v, v)) for v in batch))
    x = paired.tokens
    t = .5 - math.tanh(4.5) / (2*math.sqrt(3))
    times = torch.tensor([t, 1-t]).repeat_interleave(len(batch.tokens)).reshape(-1, 1)
    gradients = {n: torch.zeros_like(p, dtype=torch.float64) for n, p in model.named_parameters()}
    total = 0.
    for bits in itertools.product([False, True], repeat=2):
        hidden = torch.zeros_like(paired.eligible)
        hidden[:len(x)//2, -2:] = torch.tensor(bits)
        hidden[len(x)//2:, -2:] = ~torch.tensor(bits)
        draw = Corruption(x.masked_fill(hidden, model.config.mask_token_id), hidden, times)
        probability = math.prod(t if b else 1-t for b in bits)
        model.zero_grad(set_to_none=True)
        total += probability * update_loss(model, paired, model.allowed_tokens[:-1], draw, None)
        for name, p in model.named_parameters():
            gradients[name].add_(p.grad.double(), alpha=probability)
    return total, gradients


@torch.no_grad()
def reduction_probe(logits, targets, allowed):
    """Compare 3-D FP32 cross entropy with FP64 logsumexp on the same logits."""
    z = logits.masked_fill(~allowed, -torch.inf)
    alternate = torch.nn.functional.cross_entropy(z.transpose(1, 2), targets, reduction="sum")
    high = z.double()
    precise = high.logsumexp(-1) - high.gather(-1, targets[..., None]).squeeze(-1)
    return alternate.item(), precise.sum().item()


def measured_backward(model, batch):
    """Observe exactly the logits used by the closed form without a second network pass."""
    calls = 0
    alternate = precise = 0.
    x = batch.tokens
    seen = set()

    @torch.no_grad()
    def observe(module, args, output):
        nonlocal calls, alternate, precise
        start = calls//4 * MICROBATCH_SIZE
        clean = x[start:start+MICROBATCH_SIZE]
        noisy = args[0]
        masked = noisy[:, -2:] == module.config.mask_token_id
        hidden = masked[0]
        key = (start, *hidden.tolist())
        want = clean.clone()
        want[:, -2:].masked_fill_(hidden, module.config.mask_token_id)
        if key in seen or not torch.equal(want, noisy):
            raise AssertionError("Repeated or incorrect mask input")
        seen.add(key)
        calls += 1
        if hidden.any():
            old, high = reduction_probe(output.logits[:, hidden], clean[:, -2:][:, hidden],
                                        module.allowed_tokens)
            alternate += old / (4*len(x))
            precise += high / (4*len(x))

    with model.register_forward_hook(observe):
        token, field = backward_exact(model, batch)
    if calls != 4*math.ceil(len(x)/MICROBATCH_SIZE):
        raise AssertionError("Missing exact model calls")
    return token, field, calls, alternate, precise


def compare_block(model, batch):
    """Compare all elements, including the tied embedding and MASK input row."""
    try:
        expected, gradients = quadrature(model, batch)
        model.zero_grad(set_to_none=True)
        token, field, calls, alternate, precise = measured_backward(model, batch)
        loss = token + field
        if not math.isclose(loss, expected, abs_tol=1e-6, rel_tol=2e-6):
            raise AssertionError(f"Exact loss {loss} differs from quadrature {expected}")
        max_abs = max_ratio = 0.
        worst = None
        for name, p in model.named_parameters():
            want = gradients[name]
            if p.grad is None or not (torch.isfinite(want).all() and torch.isfinite(p.grad).all()):
                raise AssertionError(f"Missing or non-finite gradient in {name}")
            error = (p.grad.double()-want).abs()
            ratio = (error / (ATOL + RTOL*want.abs())).max().item()
            if ratio > 1:
                raise AssertionError(f"Gradient mismatch in {name}: {ratio:.6g} times tolerance")
            if ratio > max_ratio:
                max_ratio, worst = ratio, name
            max_abs = max(max_abs, error.max().item())
        return dict(token=token, field=field, loss=loss, reference=expected,
                    calls=calls, token_strided=alternate, token_fp64=precise,
                    tensors=len(gradients), parameters=sum(g.numel() for g in gradients.values()),
                    max_abs=max_abs, max_ratio=max_ratio, worst=worst)
    finally:
        model.zero_grad(set_to_none=True)


def states(root, tok, blocks):
    raw = (BASE/"report.json").read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError("Changed ADR-0030 report")
    rows = [r for r in json.loads(raw)["runs"] if r["family"] == "masked"]
    if [(r["seed"], r["noise_seed"]) for r in rows] != list(FAMILIES["masked"]):
        raise ValueError("Wrong Masked cells")
    for seed, _ in AR:
        model, _ = build("masked", tok, seed)
        data = _setup(model, blocks, support(tok), seed, MICROBATCH_SIZE)["data"]
        initial = weight_digest(model)
        if any((r["initial_sha256"], r["schedule_sha256"]) != (initial, data)
               for r in rows if r["seed"] == seed):
            raise ValueError("Unmatched initial weights or clean blocks")
        yield seed, None, initial, model
    for r in rows:
        cell = r["seed"], r["noise_seed"]
        model, info = restore("masked", cell, filename(root, "masked", cell))
        if info["weights_sha256"] != r["weights_sha256"]:
            raise ValueError("Unmatched Masked checkpoint")
        yield cell[0], cell[1], info["weights_sha256"], model.requires_grad_(True).train()


def run(root):
    torch.set_num_threads(1)
    tok = noomo_tokenizer()
    blocks = comparison_data(tok)[0]["varied"]
    if len(blocks) != 6 or any(len(b.ids) != 36 for b in blocks):
        raise ValueError("Expected the complete varied schedule")
    results = []
    for seed, noise, digest, model in states(root, tok, blocks):
        rng = torch.get_rng_state()
        checks = [compare_block(model, b.batch) for b in blocks]
        if weight_digest(model) != digest or not torch.equal(rng, torch.get_rng_state()):
            raise AssertionError("Comparison changed weights or RNG")
        results.append(dict(seed=seed, noise_seed=noise, weights_sha256=digest, blocks=checks))
        print("checked", seed, noise, "max ratio", max(r["max_ratio"] for r in checks), flush=True)
    return dict(source_sha256=SOURCE_SHA, torch=torch.__version__, gradient_atol=ATOL,
                gradient_rtol=RTOL, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report path")
    result = run(args.root)
    with args.output.open("x", encoding="utf8", newline="\n") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False)+"\n")
