"""Controls for the paired decoding experiment on toy8."""
from types import SimpleNamespace

import pytest
import torch

from diffusion.sft import Group, chat_batch, noomo_tokenizer, support


def test_json_syntax_is_not_exact_content():
    from diffusion.diagnose import json_scores

    expected = '{"agent":"Ира","object":"дверь"}'
    assert json_scores(' { "object": "дверь", "agent": "Ира" } ', expected) == (True, True)
    assert json_scores('{"agent":"Ира"}', expected) == (True, False)
    assert json_scores('[]', expected) == (True, False)
    assert json_scores('{"agent":"X","agent":"Ира","object":"дверь"}', expected) == (True, False)
    for invalid in ("", "NaN", "{", '{"value":Infinity}', expected + " text"):
        assert json_scores(invalid, expected) == (False, False)


def test_budgets_share_the_initial_noise_and_replay_the_original_eight_steps():
    from diffusion.diagnose import probe
    from diffusion.real import evaluate
    from diffusion.sft import toy_groups
    from modeling_diffusion import UniformDiffusionTransformer

    tokenizer = noomo_tokenizer()
    groups, allowed = toy_groups(tokenizer), support(tokenizer)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = UniformDiffusionTransformer(
            n_layer=1, n_head=1, n_embd=8, block_size=128, vocab_size=len(allowed),
            pad_token_id=32257, eos_token_id=32256, excluded_ids=tuple(range(32258, 32266)),
        ).eval()
    baseline = evaluate(model, tokenizer, groups, allowed, 8)
    seen = []
    handle = model.register_forward_pre_hook(lambda _, args: seen.append(args[0].clone()))
    report = probe(model, tokenizer, groups, decode_seed=101)
    handle.remove()
    assert set(report["sample"]) == {"1", "4", "8", "16"}
    assert report["sample"]["8"]["text"] == {k: a["text"] for k, a in baseline["answers"].items()}
    for key in ("exact", "truncated", "empty"):
        assert report["sample"]["8"][key] == baseline[key]
    assert report["last_argmax"]["1"] == report["first"]
    for g in groups:
        calls = [x for x in seen if x.shape == g.batch.tokens.shape]
        assert len(calls) == 29
        for start in (1, 5, 13):
            assert torch.equal(calls[0], calls[start])
        for x in calls:
            assert torch.equal(x[:, :-g.capacity], g.batch.tokens[:, :-g.capacity])


def test_memory_intervention_only_changes_memory_and_keeps_the_same_noise():
    from diffusion.diagnose import memory_probe

    tok = noomo_tokenizer()
    rows = [
        {"id": "l", "user": "Key?", "task": "memory", "group": "pair", "memory": "A", "answer": "A"},
        {"id": "r", "user": "Key?", "task": "memory", "group": "pair", "memory": "B", "answer": "B"},
    ]
    group = Group(("l", "r"), chat_batch(rows, tok, capacity=2), 2)
    observed = group.batch.tokens.clone()
    observed[:, -2:] = torch.tensor([[40, 41], [50, 51]])
    seen = []

    class Spy:
        allowed_tokens = support(tok)

        def __call__(self, x, attention_mask, logits_to_keep):
            seen.append(x.clone())
            assert logits_to_keep == 2
            assert attention_mask.all()
            z = torch.zeros(len(x), 2, len(self.allowed_tokens))
            z[:, 0, 32257] = 20
            z[:, 0].scatter_(1, x[:, 2:3], 3.)
            return SimpleNamespace(logits=z)

    answers = memory_probe(Spy(), tok, group, observed, {r["id"]: r for r in rows})
    assert answers["pair"]["predictions"] == [["A", "B"], ["A", "B"]]
    assert answers["pair"]["margins"] == [[3., -3.], [3., -3.]]
    assert answers["pair"]["switches"] == 2
    assert seen[0][:, -2:].tolist() == [[40, 41], [40, 41], [50, 51], [50, 51]]
    bad = [rows[0], {**rows[1], "user": "Different?"}]
    with pytest.raises(ValueError):
        memory_probe(Spy(), tok, group, observed, {r["id"]: r for r in bad})


def test_frozen_weights_are_checked_and_duplicate_seeds_are_rejected():
    from diffusion.diagnose import diagnose, weight_digest

    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1)
        before = weight_digest(model)
        assert weight_digest(model) == before
        model.weight.zero_()
        assert weight_digest(model) != before
    with pytest.raises(ValueError):
        diagnose(seeds=[17, 17], steps=1)
    with pytest.raises(ValueError):
        diagnose(decode_seeds=[], steps=1)


def test_summary_counts_paired_rescues_and_losses_without_excluding_failures():
    from diffusion.diagnose import summarize

    def scores(correct):
        return {"correct_ids": correct, "exact": len(correct), "memory": len(correct),
                "json_valid": 1, "json_match": 0, "truncated": 2, "empty": 1}
    trial = {
        "first": scores(["a", "b"]),
        "sample": {"1": scores(["b", "c"])},
        "last_argmax": {"1": scores(["a", "b"])},
        "last_clean": {"1": scores(["a", "b"])},
        "memory_probe": {"m": {"switches": 1, "margins": [[3., -2.], [1., 2.]]}},
    }
    result = summarize({"budgets": [1], "runs": [{"trials": [trial, trial]}, {"trials": [trial]}]})
    assert result["trials"] == 3
    assert result["sample"]["1"]["exact"] == 6
    assert result["sample"]["1"]["json_valid"] == 3
    assert result["last_argmax"]["1"]["truncated"] == 6
    assert result["paired"]["1"] == {"argmax_only": 3, "sample_only": 3}
    assert result["memory_probe"]["m"] == {
        "trials": 6, "switches": 3, "mean_margin_change": 2.,
    }


def test_trace_separates_first_prediction_last_prediction_and_random_draw(monkeypatch):
    from diffusion import diagnose

    tok = noomo_tokenizer()
    row = {"user": "Which?", "memory": "A", "answer": "A"}
    group = Group(("a",), chat_batch([row], tok, capacity=2), 2)

    class Spy(torch.nn.Module):
        allowed_tokens = torch.tensor([False, True, True])

        def forward(self, x):
            z = torch.zeros(1, x.size(1), 3)
            z[..., 0] = 100
            z[..., int(x[0, -1])] = 1
            return SimpleNamespace(logits=z)

    def run(model, prefix, valid, *, capacity, steps, generator):
        assert prefix.size(1) == group.batch.tokens.size(1) - 2
        for i in (1, 2):
            model(torch.cat((prefix, torch.full((1, capacity), i)), dim=1))
        return torch.tensor([[2, 1]])

    monkeypatch.setattr(diagnose, "sample_uniform", run)
    _, first, sampled, last, _ = diagnose._trace(Spy(), group, 2, None)
    assert first.tolist() == [[1, 1]] and last.tolist() == [[2, 2]]
    assert sampled.tolist() == [[2, 1]]


def test_diagnostic_rejects_changes_to_model_during_the_sweep(monkeypatch):
    from diffusion import diagnose

    model = torch.nn.Linear(1, 1, bias=False)
    monkeypatch.setattr(diagnose, "_build", lambda *args: model)
    monkeypatch.setattr(diagnose, "train", lambda *args, **kwargs: {})

    def change_weights(net, *args, **kwargs):
        assert not net.training and not net.weight.requires_grad
        net.weight.add_(1)
        return {}

    monkeypatch.setattr(diagnose, "probe", change_weights)
    with pytest.raises(RuntimeError, match="weights changed"):
        diagnose.diagnose(seeds=[17], decode_seeds=[101], steps=1)


def test_last_mode_includes_bayes_likelihood_of_observed_tokens(monkeypatch):
    from diffusion import diagnose

    tok = noomo_tokenizer()
    row = {"user": "Which?", "memory": "A", "answer": "A"}
    group = Group(("a",), chat_batch([row], tok, capacity=2), 2)

    class Spy(torch.nn.Module):
        allowed_tokens = torch.tensor([False, True, True])

        def forward(self, x):
            logits = torch.tensor([10., .4, .6]).log().expand(1, x.size(1), 3)
            return SimpleNamespace(logits=logits)

    def run(model, prefix, valid, *, capacity, steps, generator):
        # At t=.5 the last observation has likelihood .75 for itself, .25 otherwise.
        for _ in range(steps):
            model(torch.cat((prefix, torch.tensor([[1, 2]])), dim=1))
        return torch.tensor([[2, 2]])

    monkeypatch.setattr(diagnose, "sample_uniform", run)
    trace = diagnose._trace(Spy(), group, 2, None)
    assert trace[3].tolist() == [[1, 2]]
    assert trace[4].tolist() == [[2, 2]]
