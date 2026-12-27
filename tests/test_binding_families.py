"""Matched initialization, corruption and gradients in ADR-0030."""
import pytest
import torch
from torch.nn import functional as F


def setup_case(name):
    from diffusion.binding_control import comparison_data
    from diffusion.binding_families import build
    from diffusion.sft import noomo_tokenizer
    torch.set_num_threads(1)
    tok = noomo_tokenizer()
    model, common = build(name, tok, 17)
    return model, common, comparison_data(tok)[0]["varied"]


@pytest.mark.parametrize("name", ["masked", "continuous", "gptr"])
def test_shared_initialization_and_extended_tied_embedding(name):
    from diffusion.real import _build
    from diffusion.sft import noomo_tokenizer, support
    from diffusion.training import weight_digest
    tok = noomo_tokenizer()
    base = _build("uniform_diffusion", tok, support(tok), 17)
    rng = torch.get_rng_state()
    model, common, _ = setup_case(name)
    assert torch.equal(torch.get_rng_state(), rng)
    assert common == weight_digest(base)
    assert model.transformer.wte.weight is model.lm_head.weight
    for key, want in base.state_dict().items():
        actual = model.state_dict()[key]
        assert torch.equal(actual[:len(want)], want)
    if name == "masked":
        assert model.config.mask_token_id == tok.get_vocab_size()
        assert model.config.vocab_sha256 != base.config.vocab_sha256
        assert torch.equal(model.allowed_tokens[:-1], support(tok))
        assert not model.allowed_tokens[-1]
        assert model.transformer.wte.weight[-1].std() > .01
        assert weight_digest(setup_case(name)[0]) == weight_digest(model)
    else:
        assert weight_digest(model) == common


def test_matched_decisions_replay_uniform_including_identity():
    from diffusion.binding_families import paired_draw
    from diffusion.uniform import corrupt_uniform
    from diffusion.data import AnswerBatch as Batch
    x = torch.arange(12).reshape(4, 3) % 2
    eligible = torch.ones_like(x, dtype=torch.bool)
    eligible[:, 0] = False
    batch = Batch(x, torch.ones_like(eligible), eligible)
    allowed = torch.tensor([True, True])
    a, b = (torch.Generator().manual_seed(23) for _ in range(2))
    same = 0
    for _ in range(12):
        draw, restored = paired_draw(batch, allowed, a)
        want = corrupt_uniform(*batch, allowed, generator=b)
        assert torch.equal(want.times, draw.times) and torch.equal(restored, want.tokens)
        assert torch.equal(a.get_state(), b.get_state())
        assert torch.equal(draw.tokens == 2, draw.hidden)
        assert torch.equal(draw.tokens[~draw.hidden], x[~draw.hidden])
        assert not draw.hidden[:, 0].any()
        same += int((draw.hidden & (x == restored)).sum())
    assert same > 0


@pytest.mark.parametrize("name", ["masked", "gptr", "continuous"])
def test_route_position_and_native_logits(name):
    from diffusion.binding_routing import forward_scores
    model, _, blocks = setup_case(name)
    tokens, valid, _ = blocks[0].batch
    x, mask = tokens[-3:], valid[-3:]
    if name == "continuous":
        x = model.get_input_embeddings()(x)
    if name == "gptr":
        x, mask = x[:, :-1], mask[:, :-1]
    attn = model.transformer.h[1].attn
    capture = []
    with attn.c_attn.register_forward_hook(lambda m, a, out: capture.append(out)):
        expected = model(x, mask).logits[:, -2:]
    q, k, _ = capture[0].chunk(3, -1)
    n = mask.size(1)
    def rotate(c):
        return attn.rope.apply_rotary(c.reshape(3, n, 2, 32).transpose(1, 2), n)[:, 0]
    actual, score = forward_scores(model, x, mask)
    torch.testing.assert_close(actual, expected)
    ref = (rotate(q)[:, -2:-1] * rotate(k)).sum(-1) / 32**.5
    torch.testing.assert_close(score, ref)


@pytest.mark.parametrize("name", ["masked", "gptr", "continuous"])
def test_objective_matches_manual_ce_and_unconditional_routing(name):
    from diffusion.binding_families import update_loss, paired_draw
    from diffusion.binding_routing import forward_scores, labels
    from diffusion.continuous import corrupt_embeddings
    from diffusion.sft import noomo_tokenizer, support
    model, _, blocks = setup_case(name)
    allowed = support(noomo_tokenizer())
    batch = blocks[0].batch
    x, valid, _ = batch
    seed = 42
    make_rng = lambda: torch.Generator().manual_seed(seed)
    draw, _ = paired_draw(batch, allowed, make_rng())
    if name == "gptr":
        inputs, valid = x[:, :-1], valid[:, :-1]
    elif name == "continuous":
        inputs = corrupt_embeddings(model.get_input_embeddings()(x), valid, batch.eligible,
                                    draw.times, generator=make_rng())
    else:
        inputs = draw.tokens
    logits, score = forward_scores(model, inputs, valid)
    which = labels(x[:, :-2], valid[:, :18])
    active = which >= 0
    aux = F.cross_entropy(score[active][:, (4, 8)], which[active], reduction="sum")
    logits = logits[:, :, :len(allowed)].masked_fill(~allowed, -torch.inf)
    ce = F.cross_entropy(logits.transpose(1, 2), x[:, -2:], reduction="none")
    if name == "masked":
        assert (active & ~draw.hidden.any(1)).any()
        ce = ce * draw.hidden[:, -2:] / draw.times
    expected = (ce.sum()+aux) / (2*len(x))
    gradients = torch.autograd.grad(expected, tuple(model.parameters()))
    loss = update_loss(model, batch, allowed, None if name == "gptr" else draw, make_rng())
    assert loss == pytest.approx(expected.item(), rel=2e-6)
    for param, want in zip(model.parameters(), gradients, strict=True):
        torch.testing.assert_close(param.grad, want, atol=1e-6, rtol=2e-5)
    assert model.transformer.h[1].attn.c_attn.weight.grad.norm() > 0
    if name == "masked":
        assert model.transformer.wte.weight.grad[-1].norm() > 0


def test_three_family_updates_replay_state_and_reject_changed_schedule(tmp_path, monkeypatch):
    from tools.train_families import train, restore
    from diffusion.training import weight_digest
    name, cell = "masked", (17, 23)
    # CPU build and vector kernels can affect random initialization bits.
    # Use the local digest for this three-step test. Full runs must match ADR-0027.
    from tools import train_families
    refs, _ = train_families.archive()
    _, common, _ = setup_case(name)
    for key in (cell, (17, 42)):
        refs[key]["final"]["initial_sha256"] = common
    monkeypatch.setattr(train_families, "archive", lambda: (refs, {}))
    path = tmp_path / "weights.pt"
    train(name, cell, path, steps=3)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model, info = restore(name, cell, path, steps=3)
    assert weight_digest(model) == info["weights_sha256"]
    assert info["updates"] == 3 and info["empty_rows"] > 0
    assert info["masked_eos"] + info["masked_letters"] > 0
    assert not model.training
    with pytest.raises(FileExistsError):
        train(name, cell, path, steps=3)
    with pytest.raises(ValueError):
        restore(name, (17, 42), path, steps=3)
    state["info"]["masked_eos"] += 1
    torch.save(state, path)
    with pytest.raises(ValueError):
        restore(name, cell, path, steps=3)
