"""CPU SFT training invariants on uneven answer windows."""
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch.nn import functional as F

from diffusion.data import answer_batch
from diffusion.sft import Group
from modeling_diffusion import UniformDiffusionTransformer
from modeling_gptr import GPTRForCausalLM


def groups():
    def make(ids, width, answers):
        prompts = [[1, 2, 3], [1, 4], [1, 5]][:len(ids)]
        return Group(ids, answer_batch(prompts, answers, capacity=width, block_size=12,
                                       pad=0, eos=1), width)
    return [make(("a", "b", "c"), 2, [[4], [5], [6]]), make(("d", "e"), 4, [[7, 8], [9]])]


def build(cls):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        return cls(n_layer=1, n_head=2, n_embd=16, block_size=12,
                   vocab_size=12, pad_token_id=0, eos_token_id=1)


@pytest.mark.parametrize("cls", [GPTRForCausalLM, UniformDiffusionTransformer])
def test_uneven_microbatches_match_gradients_and_random_draws(cls):
    from diffusion.training import backward_window

    model = build(cls)
    allowed = torch.arange(12) > 0
    def run(size):
        generator = torch.Generator().manual_seed(19)
        model.zero_grad(set_to_none=True)
        calls = []
        handle = model.register_forward_pre_hook(lambda _, args: calls.append(args[0].size(0)))
        loss, changed = backward_window(model, groups(), allowed, generator, size)
        handle.remove()
        grads = [p.grad.clone() for p in model.parameters()]
        assert torch.isfinite(grads[0]).all() and grads[0].abs().sum() > 0
        return loss, changed, generator.get_state(), grads, calls
    full = run(8)
    parts = run(2)
    assert full[-1] == [3, 2] and parts[-1] == [2, 1, 2]
    torch.testing.assert_close(full[:-1], parts[:-1], atol=2e-6, rtol=2e-5)
    if cls is UniformDiffusionTransformer:
        assert parts[1] > 0
    else:
        assert parts[1] == 0


def test_ar_objective_uses_one_eos_per_example_and_one_shift():
    from diffusion.training import backward_window

    model = build(GPTRForCausalLM)
    allowed = torch.arange(12) > 0
    actual, _ = backward_window(model, groups(), allowed, None, 2)
    expected = []
    for _, batch, width in groups():
        logits = model(batch.tokens, batch.valid).logits
        for i, target in enumerate(batch.tokens[:, -width:]):
            n = target.tolist().index(1) + 1
            first = batch.tokens.size(1) - width - 1
            expected.append(F.cross_entropy(logits[i, first:first+n, 1:], target[:n] - 1))
    assert actual == pytest.approx(torch.stack(expected).mean().item(), abs=1e-6)


def test_resume_matches_training_with_uniform_noise(tmp_path):
    from diffusion.training import train

    allowed = torch.arange(12) > 0
    def run(steps, filename, resume=None, seed=17):
        model = build(UniformDiffusionTransformer)
        path = tmp_path / filename
        report = train(model, groups(), allowed, steps=steps, seed=seed, microbatch_size=2,
                       save=path, resume=resume)
        return torch.load(path, weights_only=True), report
    run(2, "first.pt")
    saved, report = run(5, "rest.pt", tmp_path / "first.pt")
    direct, baseline = run(5, "direct.pt")
    assert saved.pop("setup") == direct.pop("setup")
    assert saved.pop("initial_sha256") == direct.pop("initial_sha256")
    torch.testing.assert_close(saved, direct, rtol=0, atol=0)
    assert report == baseline and report["updates"] == 5
    assert report["examples_seen"] == 25 and report["targets_seen"] == 70
    assert 0 < report["changed_tokens"] < 70
    with pytest.raises(FileExistsError):
        run(1, "first.pt")
    with pytest.raises(ValueError, match="differ"):
        run(3, "other.pt", tmp_path / "first.pt", seed=42)
    with pytest.raises(ValueError):
        run(1, "other.pt", tmp_path / "first.pt")


def test_toy8_cli_uses_the_full_vocabulary_and_all_examples():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-B", "compare_diffusion.py", "--dataset", "toy8", "--steps", "1",
         "--microbatch-size", "4", "--seeds", "17", "23", "--decode-steps", "2"],
        cwd=root, text=True, capture_output=True, timeout=105,
    )
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["dataset"] == "toy8" and data["vocab_size"] == 32266
    assert len(data["tokenizer_sha256"]) == len(data["data_sha256"]) == 64
    assert [r["seed"] for r in data["runs"]] == [17, 17, 23, 23]
    for r in data["runs"]:
        ar = r["model"] == "gptr"
        assert r["model"] in ("gptr", "uniform_diffusion")
        assert r["examples_seen"] == 8 and r["updates"] == 1
        assert r["targets_seen"] == (48 if ar else 60)
        assert r["eos_targets"] == (8 if ar else 20)
        assert r["content_tokens"] == 40
        assert set(r["answers"]) == {f"t{i}" for i in range(1, 9)}
        assert r["exact"] == sum(x["exact"] for x in r["answers"].values())
        assert r["truncated"] == sum(x["truncated"] for x in r["answers"].values())
        assert r["empty"] == sum(x["empty"] for x in r["answers"].values())
        assert r["content_ce"] > 0
        if ar:
            assert 2 <= r["nfe"] <= 26
        else:
            assert r["nfe"] == 4


def test_evaluation_cannot_see_the_correct_answer_or_its_length():
    from diffusion.real import content_ce, evaluate
    from diffusion.sft import noomo_tokenizer, support, toy_groups

    tokenizer = noomo_tokenizer()
    allowed = support(tokenizer)
    group = toy_groups(tokenizer)[-1]
    batch = group.batch
    changed = batch.tokens.clone()
    changed[:, -group.capacity:] = 32256
    changed[:, -group.capacity] = 844
    other = group._replace(batch=batch._replace(tokens=changed))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        model = UniformDiffusionTransformer(
            n_layer=1, n_head=2, n_embd=16, block_size=128, vocab_size=len(allowed),
            pad_token_id=32257, eos_token_id=32256, excluded_ids=tuple(range(32258, 32266)),
        )
    inputs = []
    model.register_forward_pre_hook(lambda _, args: inputs.append(args[0].clone()))
    first = content_ce(model, [group], allowed)
    second = content_ce(model, [other], allowed)
    assert first != second and torch.equal(inputs[0], inputs[1])
    evaluate(model, tokenizer, [group], allowed, 2)
    evaluate(model, tokenizer, [other], allowed, 2)
    assert len(inputs) == 6
    assert torch.equal(inputs[2], inputs[4]) and torch.equal(inputs[3], inputs[5])


def test_cli_rejects_ambiguous_checkpoint_and_mixed_experiments(tmp_path):
    from diffusion.real import compare_toy8

    destination = tmp_path / "multiple.pt"
    with pytest.raises(ValueError, match="one seed and model"):
        compare_toy8(save=destination)
    with pytest.raises(ValueError, match="one seed and model"):
        compare_toy8(["gptr"], seeds=[17, 23], save=destination)
    with pytest.raises(ValueError):
        compare_toy8(["masked_diffusion"])
    with pytest.raises(ValueError):
        compare_toy8(seeds=[17, 17])
    assert not destination.exists()
