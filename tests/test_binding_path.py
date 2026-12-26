import math

import pytest


def test_question_path_is_checked_at_the_answer_slot():
    from diffusion.binding_experiment import decode
    from diffusion.binding_schedule import datasets
    from diffusion.real import _build
    from diffusion.sft import noomo_tokenizer, support
    from tools.audit_binding_path import probe

    tok = noomo_tokenizer()
    model = _build("uniform_diffusion", tok, support(tok), 17).eval()
    rows, group = datasets(tok)[1]["common"]
    batch = group.batch
    trial = decode(model, batch.tokens[:, :-2], batch.valid[:, :-2], seed=101)
    activations = []

    def capture(module, args, output):
        activations.append(output.detach()[:, -2].double().tolist())

    first, second = model.transformer.h
    with first.register_forward_hook(capture), second.register_forward_hook(capture):
        result = probe(model, rows, batch, trial)
    # Rows 12 and 15 are the two questions on the first two-fact memory.
    # The two hooks alternate. Compare the Euclidean distance divided by sqrt(width).
    for layer in (0, 1):
        a, b = activations[8+layer][0], activations[10+layer][0]
        assert len(a) == len(b) == 64
        assert result[0][f"block{layer+1}"] == pytest.approx(math.dist(a, b) / 8, rel=1e-10)
    assert len(result) == 12
    assert all(r["blocked_max"] == 0 for r in result)

    # A network that still reads the question through an invalid position must fail.
    def leak(module, args, kwargs):
        kwargs["attention_mask"] = kwargs["attention_mask"].clone()
        kwargs["attention_mask"][:, -5] = True
        return args, kwargs

    with model.register_forward_pre_hook(leak, with_kwargs=True):
        with pytest.raises(ValueError, match="hidden question"):
            probe(model, rows, batch, trial)
    assert all(r["input"] == 0 and r["block1"] > 0 and r["block2"] > 0 for r in result)
    assert all(0 <= r["both"] <= r["different"] <= 1 for r in result)
    # References may be read for scoring, never passed to the network.
    changed = batch.tokens.clone()
    changed[:, -1] = 0
    other = probe(model, rows, batch._replace(tokens=changed), trial)
    assert all(a["block2"] == b["block2"] for a, b in zip(result, other))
    assert not any(r["both"] or r["correct"] for r in other)
    with pytest.raises(ValueError, match="archive"):
        probe(model, rows, batch, {**trial, "first": []})
    damaged = batch.tokens.clone()
    damaged[12, 4] += 1
    with pytest.raises(ValueError, match="question"):
        probe(model, rows, batch._replace(tokens=damaged), trial)
    assert all(not b._forward_hooks for b in model.transformer.h)
