"""Independent checks for the training intervention in ADR-0022."""
import math

import pytest
import torch

from diffusion.binding_control import comparison_data
from diffusion.binding_schedule import design, fit
from diffusion.real import _build
from diffusion.sft import noomo_tokenizer, support
from diffusion.training import backward_window, weight_digest
from diffusion.uniform import corrupt_uniform


def test_route_labels_use_visible_keys_not_letters_or_clean_answers():
    from diffusion.binding_routing import labels

    tok = noomo_tokenizer()
    train, evaluation = comparison_data(tok)
    for cases, block in [*zip(design()[1], train["varied"]), *evaluation.values()]:
        prefix, valid = [x[:, :-2] for x in (block.batch.tokens, block.batch.valid)]
        expected = [-1 if len(r.order) == 1 else r.order.index(r.query) for r in cases]
        assert labels(prefix, valid).tolist() == expected
        changed = prefix.clone()
        changed[:, [4, 8]] = 0
        assert labels(changed, valid).tolist() == expected
        swapped = prefix.clone()
        swapped[valid[:, 0], 15] = torch.where(prefix[:, 2] == prefix[:, 15],
                                              prefix[:, 6], prefix[:, 2])[valid[:, 0]]
        assert labels(swapped, valid).tolist() == [1-i if i >= 0 else -1 for i in expected]
        bad = prefix.clone()
        bad[:, 15] = bad[:, 3]
        duplicate = prefix.clone()
        duplicate[:, 2] = prefix[:, 6]
        mask = valid.clone()
        mask[:, 15] = False
        for x, v in [(bad, valid), (duplicate, valid), (prefix, mask),
                     (block.batch.tokens, block.batch.valid)]:
            with pytest.raises(ValueError):
                labels(x, v)


def test_route_penalty_derivative_and_mixed_denominator():
    from diffusion.binding_routing import penalty

    logits = torch.tensor([[2., 1.], [0., 3.], [0., 0.]], dtype=torch.float64, requires_grad=True)
    which = torch.tensor([-1, 0, 1])
    loss = penalty(logits, which)
    assert loss.item() == pytest.approx((math.log1p(math.exp(3))+math.log(2))/6, abs=1e-13)
    grad, = torch.autograd.grad(loss, logits)
    a = 1/(1+math.exp(-3))/6
    torch.testing.assert_close(grad, logits.new_tensor([[0, 0], [-a, a], [1/12, -1/12]]))
    assert torch.autograd.gradcheck(lambda x: penalty(x, which), logits)
    single = penalty(logits, torch.full_like(which, -1))
    assert single.item() == 0 and not torch.autograd.grad(single, logits)[0].count_nonzero()
    big = (logits.detach()*1000).requires_grad_()
    assert penalty(big, which).item() == pytest.approx((3000+math.log(2))/6)
    assert torch.isfinite(torch.autograd.grad(penalty(big, which), big)[0]).all()
    for bad in [torch.tensor([-2, 0, 1]), torch.tensor([-1, 2, 1]), which.float(), which[:2]]:
        with pytest.raises(ValueError):
            penalty(logits, bad)


def test_route_backward_matches_whole_block_independent_rope():
    tok = noomo_tokenizer()
    allowed = support(tok)
    block = comparison_data(tok)[0]["varied"][4]
    batch = block.batch
    trained = _build("uniform_diffusion", tok, allowed, 17)
    rng = torch.Generator().manual_seed(23)
    # First two microbatches have no pairs, third is mixed, last has one row.
    actual, changed = backward_window(trained, [block], allowed, rng, 5, uniform_loss="ce", route=True)
    manual = _build("uniform_diffusion", tok, allowed, 17)
    replay = torch.Generator().manual_seed(23)
    noisy = corrupt_uniform(*batch, allowed, generator=replay).tokens
    assert torch.equal(rng.get_state(), replay.get_state())
    assert changed == (noisy != batch.tokens).sum() and changed > 0
    second = manual.transformer.h[1].attn
    taps = []
    with second.c_attn.register_forward_hook(lambda m, a, out: taps.append(out)):
        logits = manual(noisy, batch.valid, logits_to_keep=2).logits
    clean = batch.tokens[:, -2:]
    ce = logits[:, :, allowed].logsumexp(-1) - logits.gather(2, clean[..., None]).squeeze(-1)
    # Rotate independently at absolute positions before taking a two-way logsumexp.
    q, k, _ = taps[0].split(64, dim=-1)
    def rotate(z, j):
        a, b = z[:, j, :32].chunk(2, -1)
        c = second.rope.freqs_cos[0, 0, j]
        s = second.rope.freqs_sin[0, 0, j]
        return torch.cat((a*c+b*s, b*c-a*s), -1)
    scores = torch.stack([(rotate(q, 18)*rotate(k, j)).sum(-1)/math.sqrt(32)
                          for j in (4, 8)], 1)
    chosen = [(i, r.order.index(r.query)) for i, r in enumerate(design()[1][4]) if len(r.order) == 2]
    auxiliary = sum(scores[i].logsumexp(0)-scores[i, j] for i, j in chosen)
    expected = (ce.sum()+auxiliary)/72
    assert actual == pytest.approx(expected.item(), abs=3e-6)
    expected.backward()
    torch.testing.assert_close([p.grad for p in trained.parameters()], [p.grad for p in manual.parameters()],
                               atol=3e-6, rtol=3e-5)
    assert not trained.transformer.h[1].attn.c_attn._forward_hooks
    for options in [dict(uniform_loss="gidd"), dict(uniform_loss="ce", choice_ids=clean[:, 0])]:
        with pytest.raises(ValueError):
            backward_window(trained, [block], allowed, rng, 4, route=True, **options)


def test_route_checkpoint_and_exact_zero_control(tmp_path):
    tok = noomo_tokenizer()
    blocks = comparison_data(tok)[0]["varied"]
    opts = dict(seed=23, steps=2, train_missing=True, loss="ce")
    ref, info = fit(tok, blocks, "varied", directory=tmp_path/"ref", **opts)
    zero, same = fit(tok, blocks, "varied", directory=tmp_path, route_weight=0, **opts)
    assert same == info and weight_digest(zero) == weight_digest(ref)
    new, altered = fit(tok, blocks, "varied", directory=tmp_path, route_weight=1, **opts)
    assert weight_digest(new) != weight_digest(zero) and info["checkpoint"] != altered["checkpoint"]
    for field in ("initial_sha256", "schedule_sha256", "inputs_sha256", "rng_sha256"):
        assert info[field] == altered[field]
    assert fit(tok, blocks, "varied", directory=tmp_path, route_weight=1, **opts)[1] == altered
    for arm, loss, weight, other in [("matched", "ce", 1, 0), ("varied", "gidd", 1, 0),
                                     ("varied", "ce", .5, 0), ("varied", "ce", 1, 1)]:
        with pytest.raises(ValueError):
            fit(tok, blocks, arm, directory=tmp_path, seed=23, steps=2,
                loss=loss, route_weight=weight, choice_weight=other)
    with pytest.raises(ValueError):
        fit(tok, blocks[::-1], "varied", directory=tmp_path, route_weight=1, **opts)
    path = tmp_path/altered["checkpoint"]
    state = torch.load(path, weights_only=True)
    assert state["setup"]["route"]["head"] == 0
    state["setup"]["route"]["head"] = 1
    torch.save(state, path)
    with pytest.raises(ValueError, match="schedule"):
        fit(tok, blocks, "varied", directory=tmp_path, route_weight=1, **opts)
