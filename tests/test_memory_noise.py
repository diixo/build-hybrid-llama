"""Compare common random draws in memory pairs with independent Uniform corruption."""
import pytest
import torch

from diffusion.data import answer_batch
from diffusion.sft import Group
from diffusion.uniform import corrupt_uniform
from modeling_diffusion import UniformDiffusionTransformer


def test_shared_draw_keeps_each_clean_token_and_preserves_control_stream():
    # A replacement can equal the first row's target. That position still gets
    # the same replacement on the second row, even if its own target differs.
    tokens = torch.tensor([[0, 2] + [1] * 48, [1, 1] + [2] * 48, [2, 2] + [1] * 48])
    eligible = torch.zeros_like(tokens, dtype=torch.bool)
    eligible[:, 2:] = True
    allowed = torch.tensor([False, True, True])
    times = torch.tensor([[.5], [.7], [.2]])
    rng = torch.Generator().manual_seed(17)
    redraw = torch.rand(tokens.shape, generator=rng) < times
    ids = 1 + torch.randint(2, tokens.shape, generator=rng)
    assert (redraw[0, 2:] & ids[0, 2:].eq(1)).any() and (~redraw[0, 2:]).any()
    expected = torch.where(eligible & redraw[[0, 0, 2]], ids[[0, 0, 2]], tokens)
    generator = torch.Generator().manual_seed(17)
    draw = corrupt_uniform(tokens, tokens.ne(0), eligible, allowed, times=times,
                           generator=generator, pairs=((0, 1),))
    assert torch.equal(draw.tokens, expected)
    assert torch.equal(draw.times, times[[0, 0, 2]])
    assert times[1].item() == pytest.approx(.7)
    assert torch.equal(rng.get_state(), generator.get_state())


def test_shared_draw_rejects_overlap_missing_rows_and_unaligned_targets():
    x = torch.ones(3, 4, dtype=torch.long)
    allowed = torch.tensor([False, True, True])
    target = x.bool()
    target[2, 0] = False
    for bad in [((0, 0),), ((0, 1), (1, 0)), ((0, 3),), ((-1, 0),), ((0, 2),)]:
        with pytest.raises(ValueError):
            corrupt_uniform(x, x.bool(), target, allowed, pairs=bad)


def _data():
    batch = answer_batch([[1, 3], [1, 4], [1, 5]], [[3], [4], [5]],
                         capacity=2, block_size=8, pad=0, eos=1)
    return [Group(("left", "control", "right"), batch, 2)]


def _model():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        return UniformDiffusionTransformer(n_layer=1, n_head=1, n_embd=8, block_size=8,
                                           vocab_size=9, pad_token_id=0, eos_token_id=1)


def test_shared_training_matches_across_microbatches_and_leaves_controls_unchanged():
    from diffusion.training import backward_window

    allowed = torch.arange(9) > 0
    def run(size, pairs):
        rng = torch.Generator().manual_seed(42)
        model = _model()
        inputs = []
        model.register_forward_pre_hook(lambda _, args: inputs.append(args[0].clone()))
        loss, changed = backward_window(model, _data(), allowed, rng, size, noise_pairs=pairs)
        return (torch.cat(inputs), loss, changed, rng.get_state(), [p.grad for p in model.parameters()])

    pair = (("left", "right"),)
    full = run(3, pair)
    torch.testing.assert_close(run(1, pair), full, rtol=2e-5, atol=2e-6)
    base = run(3, ())
    assert torch.equal(full[0][:2], base[0][:2]) and torch.equal(full[3], base[3])
    assert not torch.equal(full[0][2], base[0][2])
    assert torch.equal(full[0][0, -2:], full[0][2, -2:])
    assert torch.equal(full[0][:, :-2], _data()[0].batch.tokens[:, :-2])
    assert full[2] == (full[0] != _data()[0].batch.tokens).sum().item()
    with pytest.raises(ValueError):
        run(2, (("left", "missing"),))


def test_shared_training_resumes_exactly_and_rejects_another_pairing(tmp_path):
    from diffusion.training import train

    pair = (("left", "right"),)
    def run(steps, path, resume=None, pairs=pair):
        train(_model(), _data(), torch.arange(9) > 0, steps=steps, seed=23, microbatch_size=1,
              noise_pairs=pairs, save=tmp_path / path, resume=resume)
        return torch.load(tmp_path / path, weights_only=True)

    first = run(2, "first.pt")
    assert first["setup"]["noise_pairs"] == pair
    checkpoint = tmp_path / "first.pt"
    resumed = run(4, "resumed.pt", checkpoint)
    direct = run(4, "direct.pt")
    assert resumed.pop("setup") == direct.pop("setup")
    assert resumed.pop("initial_sha256") == direct.pop("initial_sha256")
    torch.testing.assert_close(resumed, direct, rtol=0, atol=0)
    for other in [(), (("right", "left"),), (("control", "right"),)]:
        with pytest.raises(ValueError, match="differ"):
            run(4, "other.pt", checkpoint, other)
    assert "noise_pairs" not in run(2, "original.pt", pairs=())["setup"]


def test_pairs_follow_metadata_and_require_the_same_question():
    from diffusion.memory_noise import memory_pairs
    from diffusion.memory_order import _rows

    rows = _rows()
    rows = {key: rows[key] for key in ("t1", "t3", "t5", "t2", "t4", "t6", "t7", "t8")}
    assert memory_pairs(rows) == (("t1", "t2"), ("t3", "t4"))
    with pytest.raises(ValueError):
        memory_pairs({k: v for k, v in rows.items() if k != "t2"})
    rows["t2"]["user"] = "another question"
    with pytest.raises(ValueError):
        memory_pairs(rows)


def test_experiment_reuses_independent_weights_and_checks_rng_and_pairs(tmp_path, monkeypatch):
    from diffusion import memory_noise, memory_order

    def compare(**opts):
        return memory_noise.compare_noise(tmp_path, steps=2, seeds=[17], decode_seeds=[101], **opts)

    with pytest.raises(FileNotFoundError):
        compare()
    assert not list(tmp_path.iterdir())
    calls = []
    train = memory_order.train
    def count(*args, **kwargs):
        calls.append(kwargs.get("noise_pairs", ()))
        return train(*args, **kwargs)
    monkeypatch.setattr(memory_order, "train", count)
    report = compare(train_missing=True)
    pair = (("t1", "t2"), ("t3", "t4"))
    assert calls == [(), pair]
    a, b = report["runs"]
    assert (a["checkpoint"], b["checkpoint"]) == ("memory_first-17.pt", "paired_noise-17.pt")
    assert a["initial_sha256"] == b["initial_sha256"]
    assert a["rng_sha256"] == b["rng_sha256"]
    assert a["weights_sha256"] != b["weights_sha256"]
    for row in (a, b):
        mode = row["noise"]
        summary = memory_noise.summarize_noise(row["trials"])
        assert set(summary["final_switches"]) == {"m1", "m2"}
        assert row["trials"][0]["final_probe"]["m1"]["predictions"][0][0] == (
            row["trials"][0]["sample"]["text"]["t1"]
        )
        assert report["summary"][mode] == summary == row["summary"]
        assert summary["pair_trials"] == 4
        assert set(row["trials"][0]["sample"]["text"]) == {f"t{i}" for i in range(1, 9)}
    assert report == compare(train_missing=True)
    assert calls == [(), pair]

    path = tmp_path / b["checkpoint"]
    state = torch.load(path, weights_only=True)
    state["rng"][0] ^= 1
    torch.save(state, path)
    with pytest.raises(RuntimeError, match="random"):
        compare()
    path.write_bytes((tmp_path / a["checkpoint"]).read_bytes())
    with pytest.raises(ValueError, match="settings"):
        compare(train_missing=True)
    with pytest.raises(ValueError):
        memory_noise.compare_noise(tmp_path, seeds=[17, 17])


def test_swapped_windows_keep_batch_shape_and_bind_references_to_facts():
    from diffusion.memory_noise import exchanged_groups

    original = _data()
    swapped, = exchanged_groups(original, (("left", "right"),))
    assert swapped.ids == ("right", "control", "left")
    for new, old in zip(swapped.batch, original[0].batch, strict=True):
        assert torch.equal(new, old[[2, 1, 0]])
    assert original[0].ids == ("left", "control", "right")


def test_final_probe_pairs_by_noise_and_requires_eos_on_both_facts():
    from diffusion.memory_noise import final_probe
    from diffusion.memory_order import _rows

    # Original row t1 carries draw 1. After swapping, t2 carries draw 1.
    # Both draws show the right texts. One t1 has no EOS, so only draw 1 counts.
    a = {"text": {"t1": "4", "t2": "7"}, "correct_ids": ["t1", "t2"]}
    b = {"text": {"t1": "4", "t2": "7"}, "correct_ids": ["t2"]}
    record = final_probe(a, b, _rows(), (("t1", "t2"),))["m1"]
    assert record == {"predictions": [["4", "7"], ["4", "7"]],
                      "exact": [[True, True], [False, True]], "switches": 1}
    same = {"text": {"t1": "7", "t2": "4"}, "correct_ids": []}
    stuck = final_probe(a, same, _rows(), (("t1", "t2"),))["m1"]
    assert stuck["predictions"] == [["4", "4"], ["7", "7"]] and stuck["switches"] == 0
