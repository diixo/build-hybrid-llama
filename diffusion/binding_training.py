"""Train only on the binding train split. Keep the exact inputs for an offline audit."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .memory_order import MICROBATCH_SIZE
from .real import _build
from .sft import support
from .training import _setup, train, weight_digest
from .uniform import corrupt_uniform


CHECKPOINTS = Path(__file__).resolve().parents[1] / "train_products/binding-v1"


def _fit(path, model, group, allowed, seed, steps, loss):
    batch = group.batch
    recorded = torch.empty((steps, *batch.tokens.shape), dtype=torch.long)
    seen = 0

    def capture(module, args):
        nonlocal seen
        tokens, valid = args
        start = seen % len(group.ids)
        part = slice(start, start + len(tokens))
        if not torch.equal(valid, batch.valid[part]):
            raise RuntimeError("Training attention mask changed")
        recorded[seen // len(group.ids), part].copy_(tokens)
        seen += len(tokens)

    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        temporary = Path(folder) / "run.pt"
        with model.register_forward_pre_hook(capture):
            train(model, [group], allowed, steps=steps, seed=seed, save=temporary,
                  microbatch_size=MICROBATCH_SIZE, uniform_loss=loss)
        if seen != steps * len(group.ids):
            raise RuntimeError("Wrong number of training inputs")
        state = torch.load(temporary, map_location="cpu", weights_only=True)
        state["train_inputs"] = recorded
        state["weights_sha256"] = weight_digest(model)
        with path.open("xb") as stream:
            torch.save(state, stream)


def _audit_inputs(state, batch, allowed, seed, novel):
    trace = state["train_inputs"]
    if trace.shape != (state["step"], *batch.tokens.shape) or trace.dtype != torch.long:
        raise ValueError("Wrong shape or type of saved training inputs")
    rng = torch.Generator().manual_seed(seed)
    for inputs in trace:
        if not torch.equal(inputs, corrupt_uniform(*batch, allowed, generator=rng).tokens):
            raise ValueError("Saved training inputs differ from the seed replay")
    if (int((trace != batch.tokens).sum()) != state["changed"]
            or not torch.equal(rng.get_state(), state["rng"])):
        raise ValueError("Training counts or final RNG state differ")
    # These IDs are absent in clean training, including EOS. Every hit is a redraw.
    if torch.isin(batch.tokens, novel).any():
        raise ValueError("Reserved value in clean training inputs")
    with BytesIO() as stream:
        torch.save((trace, batch.valid), stream)
        digest = sha256(stream.getbuffer()).hexdigest()
    return {"inputs_sha256": digest, "rng_sha256": sha256(bytes(state["rng"].tolist())).hexdigest(),
            "changed_tokens": state["changed"],
            "novel_draws": int(torch.isin(trace[:, :, -2:], novel).sum())}


def load_model(tokenizer, data, loss, *, seed, steps=500, directory=CHECKPOINTS, train_missing=False):
    if loss not in ("ce", "gidd") or not 1 <= steps <= 500:
        raise ValueError("Expected ce or gidd and 1–500 updates")
    path = Path(directory) / f"{loss}-{seed}.pt"
    allowed = support(tokenizer)
    group = data["train"][1]
    model = _build("uniform_diffusion", tokenizer, allowed, seed)
    initial = weight_digest(model)
    if train_missing and not path.exists():
        _fit(path, model, group, allowed, seed, steps, loss)
    state = torch.load(path, map_location="cpu", weights_only=True)
    setup = _setup(model, [group], allowed, seed, MICROBATCH_SIZE, uniform_loss=loss)
    if state["setup"] != setup or state["step"] != steps:
        raise ValueError("Checkpoint settings or training split differ")
    if state.get("initial_sha256") != initial:
        raise ValueError("Checkpoint initial weights differ")
    model.load_state_dict(state["model"])
    model.eval().requires_grad_(False)
    frozen = weight_digest(model)
    if frozen != state["weights_sha256"]:
        raise ValueError("Unexpected final weights")
    novel = data["novel"][1].batch.tokens[:, -2].unique()
    audit = _audit_inputs(state, group.batch, allowed, seed, novel)
    return model, {"checkpoint": path.name, "initial_sha256": initial,
                   "weights_sha256": frozen, **audit}
