"""Matched single facts, exposure and AR shift for the CPU reference comparison."""
from collections import Counter
from hashlib import sha256

import pytest
import torch

from diffusion.binding import encode_rows
from diffusion.binding_schedule import design, fit
from diffusion.sft import noomo_tokenizer, support
from diffusion.training import targets, train, weight_digest


def test_binding_control_matches_singles_and_target_frequencies():
    from diffusion.binding_control import comparison_data, schedules

    _, baseline, held = design()
    conditions, shared = schedules()
    assert conditions["varied"] == baseline
    assert all(len(b) == 36 for b in conditions["matched"])
    assert len(shared) == 108 and len({r.chat()["memory"] for r in shared}) == 72
    assert sha256(encode_rows({"common": shared})).hexdigest() == (
        "cc3733b7e7acac50a2911af97608a6b3a7d6ed9b6dd64cd6fec06cb479b0beeb")
    for arm, digest in [("matched", "4cb6499bb0e3744767a37a7574f68ec5d8caf880bbe0366fc1dbf48451feaf68"),
                        ("varied", "810dcd19d3529561cde9f941d6f9853129f2b10f4a40684a73ce1c11fcc3e591")]:
        blocks = conditions[arm]
        assert sha256(encode_rows({str(i): b for i, b in enumerate(blocks)})).hexdigest() == digest
        assert [b[:12] for b in blocks] == [b[:12] for b in baseline]
        doubles = [r for b in blocks for r in b[12:]]
        assert len(set(doubles)) == (72 if arm == "matched" else 144)
        expected = {(k, v): 4 for k in "ABCDEF" for v in "GHIJKL"}
        assert Counter((r.query, r.chat()["answer"]) for r in doubles) == expected
        assert {tuple(sorted(r.values)) for r in doubles}.isdisjoint(
            tuple(sorted(r.values)) for r in held if len(r.order) == 2)
    tok = noomo_tokenizer()
    schedules_, test = comparison_data(tok)
    assert test["common"][0] == shared and test["held"][0] == held
    for m, v in zip(schedules_["matched"], schedules_["varied"], strict=True):
        assert torch.equal(m.batch.tokens[:12], v.batch.tokens[:12])
        assert torch.equal(m.batch.valid, v.batch.valid)
        assert int(v.batch.valid.sum()) == 672
        assert int(v.batch.eligible.sum()) == 72


def test_shifted_gptr_trace_is_exact_and_setup_is_bound(tmp_path):
    from diffusion.binding_control import comparison_data
    from diffusion.real import _build

    tok = noomo_tokenizer()
    allowed = support(tok)
    blocks = comparison_data(tok)[0]["matched"]
    options = dict(seed=17, steps=2, loss="gptr", directory=tmp_path)
    with pytest.raises(FileNotFoundError):
        fit(tok, blocks, "matched", **options)
    ar, record = fit(tok, blocks, "matched", train_missing=True, **options)
    baseline = _build("gptr", tok, allowed, 17)
    assert weight_digest(baseline) == record["initial_sha256"]
    assert record["initial_sha256"] == weight_digest(_build("uniform_diffusion", tok, allowed, 17))
    assert record["weights_sha256"] != record["initial_sha256"]
    assert not ar.training and not any(p.requires_grad for p in ar.parameters())
    path = tmp_path / record["checkpoint"]
    data = torch.load(path, weights_only=True)
    for i in range(2):
        batch = blocks[i].batch
        assert torch.equal(data["train_inputs"][i], batch.tokens[:, :-1])
        assert torch.equal(targets(ar, batch), batch.eligible)
    control, info = fit(tok, blocks, "matched", seed=17, steps=1, loss="gptr",
                        directory=tmp_path / "one", train_missing=True)
    train(baseline, [blocks[0]], allowed, steps=1, seed=17, microbatch_size=4)
    assert weight_digest(baseline) == weight_digest(control) == info["weights_sha256"]
    assert fit(tok, blocks, "matched", **options)[1] == record
    with pytest.raises(ValueError, match="schedule"):
        fit(tok, blocks[::-1], "matched", **options)
    data["train_inputs"][1, 0, -1] += 1
    torch.save(data, path)
    with pytest.raises(ValueError, match="inputs"):
        fit(tok, blocks, "matched", **options)
