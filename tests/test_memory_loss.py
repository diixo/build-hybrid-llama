"""A single-factor comparison of GIDD and token cross-entropy on Uniform inputs."""
import pytest
import torch

from diffusion.data import answer_batch
from diffusion.sft import Group
from diffusion.training import backward_window, train
from modeling_diffusion import UniformDiffusionTransformer


ALLOWED = torch.tensor([False] + [True] * 7 + [False])


def _groups():
    def group(ids, prompts, targets, width):
        batch = answer_batch(prompts, targets, capacity=width, block_size=10, pad=0, eos=1)
        return Group(ids, batch, width)
    return [
        group(("a", "b", "c"), [[1, 2], [1, 3], [1, 4]], [[2], [3], [4]], 2),
        group(("d",), [[1, 5, 2]], [[5, 6]], 4),
    ]


def _model():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(23)
        return UniformDiffusionTransformer(
            n_layer=1, n_head=1, n_embd=8, block_size=10, vocab_size=len(ALLOWED),
            pad_token_id=0, eos_token_id=1, excluded_ids=(8,),
        )


def _update(size, **options):
    rng = torch.Generator().manual_seed(42)
    model = _model()
    inputs = []
    model.register_forward_pre_hook(lambda _, args: inputs.append(args[0].clone()))
    loss, changed = backward_window(model, _groups(), ALLOWED, rng, size, **options)
    return loss, changed, rng.get_state(), inputs, [p.grad for p in model.parameters()]


def test_ce_matches_clean_tokens_and_gradients_at_every_answer_position():
    actual, count, _, inputs, grads = _update(8, uniform_loss="ce")
    reference = _model()
    losses = []
    assert 0 < count < 10
    for group, noisy in zip(_groups(), inputs, strict=True):
        batch = group.batch
        assert torch.equal(noisy[~batch.eligible], batch.tokens[~batch.eligible])
        logits = reference(noisy, batch.valid).logits
        # Use the full forward pass and average separately over each row,
        # including unchanged positions and both EOS tokens of the longer window.
        for i in range(len(group.ids)):
            terms = []
            for j in batch.eligible[i].nonzero(as_tuple=True)[0]:
                scores = logits[i, j]
                terms.append(scores[ALLOWED].logsumexp(0) - scores[batch.tokens[i, j]])
            losses.append(torch.stack(terms).mean())
    expected = torch.stack(losses).mean()
    assert actual == pytest.approx(expected.item(), abs=1e-6)
    expected.backward()
    torch.testing.assert_close(grads, [p.grad for p in reference.parameters()], atol=2e-6, rtol=2e-5)


def test_only_loss_changes_and_ce_preserves_microbatch_weighting():
    baseline = _update(2)
    torch.testing.assert_close(baseline, _update(2, uniform_loss="gidd"), atol=0, rtol=0)
    ce = _update(2, uniform_loss="ce")
    torch.testing.assert_close(baseline[1:4], ce[1:4], atol=0, rtol=0)
    assert baseline[0] != ce[0]
    assert any(not torch.equal(x, y) for x, y in zip(baseline[-1], ce[-1], strict=True))
    full = _update(8, uniform_loss="ce")
    torch.testing.assert_close(ce[:3] + ce[4:], full[:3] + full[4:], atol=2e-6, rtol=2e-5)
    with pytest.raises(ValueError, match="loss"):
        _update(2, uniform_loss="unknown")


def test_loss_is_bound_to_the_checkpoint_and_ce_resumes_exactly(tmp_path):
    def fit(name, steps, loss, resume=None):
        path = tmp_path / name
        train(_model(), _groups(), ALLOWED, steps=steps, seed=17, microbatch_size=2,
              save=path, resume=resume, uniform_loss=loss)
        return torch.load(path, weights_only=True)

    assert "uniform_loss" not in fit("gidd.pt", 2, "gidd")["setup"]
    assert fit("ce.pt", 2, "ce")["setup"]["uniform_loss"] == "ce"
    for previous, other in [("ce.pt", "gidd"), ("gidd.pt", "ce")]:
        with pytest.raises(ValueError, match="differ"):
            fit("invalid.pt", 4, other, tmp_path / previous)
    assert not (tmp_path / "invalid.pt").exists()
    continued = fit("continued.pt", 4, "ce", tmp_path / "ce.pt")
    full = fit("full.pt", 4, "ce")
    assert len(full["initial_sha256"]) == 64
    assert continued.pop("initial_sha256") == full.pop("initial_sha256")
    assert full.pop("setup") == continued.pop("setup")
    torch.testing.assert_close(continued, full, rtol=0, atol=0)


def test_comparison_preserves_the_gidd_reference_and_guards_objectives(tmp_path, monkeypatch):
    from diffusion import memory_order
    from diffusion.memory_loss import compare_losses

    def run(**options):
        return compare_losses(tmp_path, steps=2, seeds=[17], decode_seeds=[101], **options)

    with pytest.raises(FileNotFoundError):
        run()
    trials = []
    fit = memory_order.train
    def record(*args, **kwargs):
        assert not kwargs.get("noise_pairs")
        trials.append(kwargs.get("uniform_loss", "gidd"))
        return fit(*args, **kwargs)
    monkeypatch.setattr(memory_order, "train", record)
    result = run(train_missing=True)
    assert trials == ["gidd", "ce"]
    a, b = result["runs"]
    assert result["noise"] == "independent" and result["memory_order"] == "memory_first"
    assert (a["checkpoint"], b["checkpoint"]) == ("memory_first-17.pt", "denoise_ce-17.pt")
    for field in ("seed", "initial_sha256", "changed_tokens", "rng_sha256"):
        assert a[field] == b[field]
    assert a["weights_sha256"] != b["weights_sha256"]
    for row, name in [(a, "gidd"), (b, "ce")]:
        assert row["uniform_loss"] == name
        summary = row["summary"]
        assert summary == result["summary"][name] and summary["pair_trials"] == 4
        assert set(summary["switches"]) == set(summary["final_switches"]) == {"m1", "m2"}
        assert set(row["trials"][0]["sample"]["text"]) == {f"t{i}" for i in range(1, 9)}
    assert run() == result
    path = tmp_path / b["checkpoint"]
    state = torch.load(path, weights_only=True)
    state["changed"] += 1
    torch.save(state, path)
    with pytest.raises(RuntimeError, match="replacement"):
        run()
    path.write_bytes((tmp_path / a["checkpoint"]).read_bytes())
    with pytest.raises(ValueError, match="settings"):
        run(train_missing=True)
    assert trials == ["gidd", "ce"]
