"""The second fact is a training-only negative for the clean letter (ADR-0015)."""
import math

import pytest
import torch

from diffusion.binding_schedule import datasets, design, fit
from diffusion.real import _build
from diffusion.sft import noomo_tokenizer, support
from diffusion.training import backward_window, weight_digest
from diffusion.uniform import corrupt_uniform


def test_choice_penalty_has_the_exact_value_and_gradient():
    from diffusion.training import choice_penalty

    scores = torch.tensor([[[0., 3., -1., 7.], [0., -1., 3., 1.]],
                           [[1., 5., 2., 0.], [3., 0., 9., 1.]],
                           [[2., -4., 2., 6.], [1., 3., 6., 0.]]],
                          dtype=torch.float64, requires_grad=True)
    targets = torch.tensor([[1, 3], [2, 3], [0, 3]])
    other = torch.tensor([-1, 1, 2])
    # One single, one mistake of three nats and one tie. Six supervised tokens.
    loss = choice_penalty(scores, targets, other)
    assert loss.item() == pytest.approx((math.log1p(math.exp(3)) + math.log(2))/6, abs=1e-13)
    expected = torch.zeros_like(scores)
    expected[1, 0, 1] = 1 / (1 + math.exp(-3)) / 6
    expected[1, 0, 2] = -expected[1, 0, 1]
    expected[2, 0, 2], expected[2, 0, 0] = 1/12, -1/12
    loss.backward()
    torch.testing.assert_close(scores.grad, expected, rtol=1e-12, atol=1e-14)
    assert torch.autograd.gradcheck(lambda x: choice_penalty(x, targets, other), scores)
    extremes = (scores.detach()*1000).requires_grad_()
    value = choice_penalty(extremes, targets, other)
    assert value.item() == pytest.approx((3000+math.log(2))/6)
    assert torch.isfinite(torch.autograd.grad(value, extremes)[0]).all()
    assert choice_penalty(scores, targets, torch.full_like(other, -1)).item() == 0.
    for bad in ([-2, 1, 2], [-1, 2, 2], [-1, 3, 2], [-1, 4, 2], [-1, 1]):
        with pytest.raises(ValueError):
            choice_penalty(scores, targets, torch.tensor(bad))


def test_choice_ids_come_from_the_other_fact_for_all_six_blocks():
    from diffusion.binding_schedule import choice_ids

    tok = noomo_tokenizer()
    blocks = datasets(tok)[0]["varied"]
    ids = choice_ids(tok, blocks)
    assert len(ids) == 6
    for rows, other in zip(design()[1], ids, strict=True):
        expected = []
        for r in rows:
            if len(r.order) == 1:
                expected.append(-1)
            else:
                v = r.values[r.order.index(r.query) ^ 1]
                token, = tok.encode(" "+v, add_special_tokens=False).ids
                expected.append(token)
        assert other.tolist() == expected and expected.count(-1) == 12
    with pytest.raises(ValueError):
        choice_ids(tok, blocks[::-1])
    blocks[2].batch.tokens[17, 5] += 1
    with pytest.raises(ValueError):
        choice_ids(tok, blocks)


def test_choice_update_matches_manual_ce_on_mixed_microbatches():
    from diffusion.binding_schedule import choice_ids

    tok = noomo_tokenizer()
    allowed = support(tok)
    blocks = datasets(tok)[0]["varied"]
    block = blocks[4]
    batch = block.batch
    ids = choice_ids(tok, blocks)[4]
    trained = _build("uniform_diffusion", tok, allowed, 17)
    rng = torch.Generator().manual_seed(23)
    actual, changed = backward_window(trained, [block], allowed, rng, 5, uniform_loss="ce", choice_ids=ids)
    manual = _build("uniform_diffusion", tok, allowed, 17)
    reference = torch.Generator().manual_seed(23)
    noisy = corrupt_uniform(*batch, allowed, generator=reference).tokens
    assert torch.equal(rng.get_state(), reference.get_state())
    assert changed == (noisy != batch.tokens).sum() and changed > 0
    logits = manual(noisy, batch.valid, logits_to_keep=2).logits
    targets = batch.tokens[:, -2:]
    terms = logits[:, :, allowed].logsumexp(-1) - logits.gather(2, targets[..., None]).squeeze(-1)
    losses = []
    for i, r in enumerate(design()[1][4]):
        if len(r.order) == 2:
            correct = targets[i, 0]
            opposite = r.values[r.order.index(r.query) ^ 1]
            competitor, = tok.encode(" "+opposite, add_special_tokens=False).ids
            losses.append(logits[i, 0, [correct.item(), competitor]].logsumexp(0) - logits[i, 0, correct])
    expected = (terms.sum() + torch.stack(losses).sum()) / 72
    assert actual == pytest.approx(expected.item(), abs=2e-6)
    expected.backward()
    torch.testing.assert_close([p.grad for p in trained.parameters()], [p.grad for p in manual.parameters()],
                               atol=3e-6, rtol=3e-5)
    with pytest.raises(ValueError):
        backward_window(trained, [block], allowed, rng, 5, uniform_loss="gidd", choice_ids=ids)
    with pytest.raises(ValueError):
        backward_window(trained, [block, block], allowed, rng, 5, uniform_loss="ce", choice_ids=ids)


def test_choice_zero_is_bitwise_ce_and_the_checkpoint_binds_the_loss(tmp_path, monkeypatch):
    from diffusion import binding_schedule

    seen = []

    def record(*args, **kwargs):
        seen.append(kwargs.get("choice_ids"))
        return backward_window(*args, **kwargs)

    monkeypatch.setattr(binding_schedule, "backward_window", record)
    tok = noomo_tokenizer()
    blocks = datasets(tok)[0]["varied"]
    opts = dict(seed=17, loss="ce", steps=2, train_missing=True)
    base, ref = fit(tok, blocks, "varied", **opts, directory=tmp_path / "base")
    zero, same = fit(tok, blocks, "varied", **opts, directory=tmp_path, choice_weight=0)
    assert same == ref and weight_digest(base) == weight_digest(zero)
    new, info = fit(tok, blocks, "varied", **opts, directory=tmp_path, choice_weight=1)
    assert seen[:4] == [None] * 4
    torch.testing.assert_close(seen[4:], binding_schedule.choice_ids(tok, blocks)[:2])
    assert info["checkpoint"] != ref["checkpoint"] and weight_digest(new) != weight_digest(zero)
    for key in ("schedule_sha256", "initial_sha256", "inputs_sha256", "rng_sha256"):
        assert info[key] == ref[key]
    assert fit(tok, blocks, "varied", **opts, directory=tmp_path, choice_weight=1)[1] == info
    for arm, loss, weight in [("matched", "ce", 1), ("varied", "gptr", 1), ("varied", "gidd", 1),
                              ("varied", "ce", -1), ("varied", "ce", .25)]:
        with pytest.raises(ValueError):
            fit(tok, blocks, arm, seed=17, loss=loss, steps=2, directory=tmp_path, choice_weight=weight)
    path = tmp_path / info["checkpoint"]
    state = torch.load(path, weights_only=True)
    assert state["setup"]["choice"]["weight"] == 1
    state["setup"]["choice"]["ids"][0][12] += 1
    torch.save(state, path)
    with pytest.raises(ValueError, match="schedule"):
        fit(tok, blocks, "varied", **opts, directory=tmp_path, choice_weight=1)
