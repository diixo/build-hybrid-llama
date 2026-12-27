"""Two-block S06 distillation controls, CPU only."""
import pytest
import torch

from diffusion.binding_control import comparison_data
from diffusion.binding_families import build
from diffusion.sft import noomo_tokenizer
from diffusion.training import weight_digest


def case():
    torch.set_num_threads(1)
    tok = noomo_tokenizer()
    teacher, _ = build("masked", tok, 17)
    return teacher.eval().requires_grad_(False), comparison_data(tok)[0]["varied"][0].batch


def test_forcing_future_is_invisible_at_every_layer_and_teacher_is_unchanged():
    from diffusion.binding_forcing import Student
    teacher, batch = case()
    old = weight_digest(teacher)
    start = torch.get_rng_state()
    model = Student(teacher, 17).eval()
    assert torch.equal(torch.get_rng_state(), start)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 32_768
    x, v = batch.tokens[::9].clone(), batch.valid[::9].clone()
    x[:, -2:] = teacher.config.mask_token_id
    changed = x.clone()
    changed[:, -1] = teacher.config.eos_token_id
    with torch.no_grad():
        a = model(x, v)
        b = model(changed, v)
        assert a.shape == (4, 2, teacher.config.vocab_size)
        assert torch.equal(a[:, 0], b[:, 0])
        assert not torch.equal(a[:, 1], b[:, 1])
        assert not torch.equal(teacher(x, v, logits_to_keep=2).logits[:, 0],
                               teacher(changed, v, logits_to_keep=2).logits[:, 0])
        # Hiding the query must block every path from this token to the answer.
        v[:, 15] = False
        changed = x.clone()
        changed[:, 15] += 1
        assert torch.equal(model(x, v), model(changed, v))
    assert old == weight_digest(teacher) and all(not p.requires_grad for p in teacher.parameters())


def test_two_block_schedule_pairs_first_token_and_marginals():
    from diffusion.binding_forcing import corruption
    x = torch.arange(400_000).reshape(20_000, 20)
    mask = 500_000
    draws = [corruption(x, mask, mode, torch.Generator().manual_seed(73))
             for mode in ("rising", "independent")]
    rng = torch.Generator().manual_seed(73)
    u, v, w, a, b = torch.rand(5, len(x), generator=rng)
    for (noisy, hidden, p), base in zip(draws, (u, w)):
        first = .2+.5*u
        second = .2+.5*base
        want = torch.stack((first, second+(.7-second)*v), 1)
        torch.testing.assert_close(p, want)
        assert torch.equal(hidden, torch.stack((a, b), 1) < p)
        assert torch.equal(noisy[:, :-2], x[:, :-2])
        assert torch.equal(noisy[:, -2:], x[:, -2:].masked_fill(hidden, mask))
        assert torch.allclose(p.mean(0), torch.tensor([.45,.575]), atol=.004)
    assert (draws[0][2][:, 1] >= draws[0][2][:, 0]).all()
    assert (draws[1][2][:, 1] < draws[1][2][:, 0]).any()
    assert torch.equal(draws[0][1][:,0], draws[1][1][:,0])


def test_weighted_soft_targets_follow_code_direction_and_ignore_forbidden_ids():
    from diffusion.binding_forcing import distill
    student = torch.tensor([[3., -2., 1., 100.], [-2., 0., 1., 100.]], requires_grad=True)
    teacher = torch.tensor([[1., 1., -1., 100.], [-1., 0., -2., 100.]], requires_grad=True)
    allowed = torch.tensor([True, True, True, False])
    rate = torch.tensor([.3, .7])
    s, t = [x[:, :3].detach().double().softmax(1) for x in (student, teacher)]
    loss = distill(student, teacher, rate, allowed)
    loss.backward()
    assert loss.item() == pytest.approx(float(-(t*s.log()).sum(1).div(rate).mean()), rel=1e-6)
    torch.testing.assert_close(student.grad[:, :3].double(), (s-t)/(2*rate[:, None]),
                               atol=1e-7, rtol=1e-5)
    assert not student.grad[:, -1].any() and teacher.grad is None
    with pytest.raises(ValueError):
        distill(student[:0], teacher[:0], rate[:0], allowed)


def test_adapters_learn_without_altering_teacher_or_frozen_student_weights():
    from diffusion.binding_forcing import Student, update
    teacher, batch = case()
    model = Student(teacher, 17)
    before = weight_digest(teacher)
    initial = {n:p.detach().clone() for n,p in model.named_parameters()}
    optimizer = torch.optim.AdamW(model.tunable(), lr=1e-5, weight_decay=0.)
    data = torch.Generator().manual_seed(21)
    loss, n, _ = update(model, teacher, batch, optimizer, "rising", data)
    assert 0 < loss < 100 and 0 < n <= 72
    assert weight_digest(teacher)==before and all(p.grad is None for p in teacher.parameters())
    changed = [n for n,p in model.named_parameters() if not torch.equal(initial[n], p)]
    assert changed and all(dict(model.named_parameters())[n].requires_grad for n in changed)
    assert all(optimizer.state[p]["step"]==1 for p in model.tunable())
    model.eval()
    t = batch.tokens.clone()
    t[:, -2:] = teacher.config.mask_token_id
    h = torch.arange(len(t)*2).reshape(-1,2) % 3 == 1
    with torch.no_grad():
        torch.testing.assert_close(model(t,batch.valid,hidden=h), model(t,batch.valid)[h])


def test_matched_training_replays_adapters_and_rejects_other_teacher():
    from tools.train_forcing import fit, recover
    from diffusion.binding_forcing import MODES
    teacher, _ = case()
    blocks = comparison_data(noomo_tokenizer())[0]["varied"]
    before = torch.get_rng_state()
    trained = [fit(teacher, blocks, (17, 17), mode, steps=2) for mode in MODES]
    assert torch.equal(before, torch.get_rng_state())
    a, b = [s["info"] for s in trained]
    for key in ("start", "teacher", "letter_masks", "dropout_rng", "draw_rng"):
        assert a[key] == b[key]
    assert a["end"] != b["end"]
    for mode, state in zip(MODES, trained):
        restored = recover(teacher, (17, 17), mode, state, steps=2)
        assert weight_digest(restored)==state["info"]["end"] and not restored.training
    with pytest.raises(ValueError):
        recover(teacher, (17, 23), MODES[0], trained[0], steps=2)
    with torch.no_grad():
        next(teacher.parameters())[0, 1] += .01
    with pytest.raises(ValueError):
        recover(teacher, (17, 17), MODES[0], trained[0], steps=2)


def test_forcing_two_calls_use_own_first_id_and_allow_only_valid_predictions():
    from types import SimpleNamespace
    from tools.compare_forcing import greedy

    class Probe:
        training = False
        config = SimpleNamespace(mask_token_id=4)
        allowed_tokens = torch.tensor([True, True, True, True, False])

        def __init__(self):
            self.calls = []

        def __call__(self, x, attention_mask, logits_to_keep):
            self.calls.append(x.clone())
            assert logits_to_keep == 2 and attention_mask[:, -2:].all()
            z = torch.zeros(len(x), 2, 5)
            z[:, :, 4] = 100
            z[:, 0, 1 if len(self.calls)==1 else 0] = 10
            z[:, 1, 2 if len(self.calls)==1 else 3] = 10
            return SimpleNamespace(logits=z)

    p = torch.zeros((3,18), dtype=torch.long)
    v = torch.ones_like(p, dtype=torch.bool)
    probe = Probe()
    assert greedy(probe, p, v) == ([[1,2]]*3, [[1,3]]*3)
    assert len(probe.calls) == 2
    assert probe.calls[0][:, -2:].tolist() == [[4,4]]*3
    assert probe.calls[1][:, -2:].tolist() == [[1,4]]*3
    with pytest.raises(ValueError):
        greedy(probe, probe.calls[0], torch.ones((3,20), dtype=torch.bool))


def test_forcing_panel_rejects_different_dropout_or_teacher_and_incomplete_pairs():
    from tools.compare_forcing import check_pair
    from tools.train_forcing import fit
    from diffusion.binding_forcing import MODES
    teacher, _ = case()
    digest = weight_digest(teacher)
    blocks = comparison_data(noomo_tokenizer())[0]["varied"]
    pair = {m:fit(teacher, blocks, (17, 17), m, steps=2)["info"] for m in MODES}
    check_pair((17,17), digest, pair, steps=2)
    for key in ("dropout_rng", "teacher", "letter_masks", "start"):
        corrupted = dict(pair, rising=dict(pair["rising"], **{key:"0"*64}))
        with pytest.raises(ValueError):
            check_pair((17,17), digest, corrupted, steps=2)
    with pytest.raises(ValueError):
        check_pair((17,17), digest, {"rising":pair["rising"]}, steps=2)


def test_teacher_reachability_counts_choices_per_row_and_requires_stable_second_id():
    from tools.compare_forcing import reachable
    a = [[2,7], [4,7], [2,7], [4,7]]
    b = [[4,7], [2,7], [4,7], [2,7]]
    teacher = dict(first=a, final=a)
    assert reachable(teacher, dict(second_first=b, refill=b), [[2,7]]*4, [[0,1,2,3]]) == 1
    assert reachable(teacher, dict(second_first=b, refill=b), [[3,7]]*4, [[0,1,2,3]]) == 0
    bad = [[4,6]]+b[1:]
    with pytest.raises(ValueError):
        reachable(teacher, dict(second_first=b, refill=bad), [[2,7]]*4, [[0,1,2,3]])


def test_paired_schedule_checks_both_paths_against_registered_random_stream():
    from tools.compare_forcing import check_pair
    from tools.train_forcing import fit
    from diffusion.binding_forcing import MODES
    teacher, _ = case()
    blocks = comparison_data(noomo_tokenizer())[0]["varied"]
    pair = {m:fit(teacher, blocks, (17, 17), m, steps=2)["info"] for m in MODES}
    pair["rising"]["masks"][0] += 1
    pair["rising"]["masks"][1] -= 1
    with pytest.raises(ValueError, match="schedule"):
        check_pair((17,17), weight_digest(teacher), pair, steps=2)


def test_greedy_scores_reject_a_changed_letter_or_question_leak():
    from diffusion.binding import contrasts
    from diffusion.sft import support
    from tools.compare_forcing import greedy_scores
    tok = noomo_tokenizer()
    rows, group = comparison_data(tok)[1]["held"]
    target = group.batch.tokens[:, -2:].tolist()
    hidden = [target[0]]*len(rows)
    valid = dict(first=target, final=target, hidden_first=hidden, hidden_final=hidden)
    assert greedy_scores(valid, rows, target, support(tok))["final"]["four"] == 54
    i, j = contrasts(rows)["key"][0]
    leaked = hidden.copy()
    leaked[i], leaked[j] = target[i], target[j]
    with pytest.raises(ValueError, match="Hidden question"):
        greedy_scores(dict(valid, hidden_first=leaked), rows, target, support(tok))
    changed = target.copy()
    changed[i] = target[j]
    with pytest.raises(ValueError, match="First answer changed"):
        greedy_scores(dict(valid, final=changed), rows, target, support(tok))


def test_forcing_archive_recounts_all_teachers_without_weights():
    import gzip
    import json
    from tools.compare_forcing import CELLS, OUTPUT, summary, verify
    from hashlib import sha256
    # Pin only the published result. Its digest includes the hash of the raw journal.
    raw = (OUTPUT/"report.json").read_bytes().replace(b"\r\n", b"\n")
    assert sha256(raw).hexdigest() == "2a4690502154c38b78b770cb4fae2354a5868c13e032e9043b9e2dd2a95a8901"
    report = verify(OUTPUT)
    assert [(r["seed"], r["noise_seed"]) for r in report["runs"]] == list(CELLS)
    assert len(CELLS) == 12
    assert [r["teacher_ceiling"] for r in report["runs"]] == [47,0,0,0,0,0,36,22,30,0,0,0]
    for run in report["runs"]:
        assert run["greedy"]["teacher"]["final"]["four"] <= run["teacher_ceiling"]
        assert all(a["final"]["four_n"] == 54 for a in run["greedy"].values())
        assert all(a["four_n"] == 270 for a in run["sampled"].values())
    trials = list(map(json.loads, gzip.decompress((OUTPUT/"trials.jsonl.gz").read_bytes()).splitlines()))
    with pytest.raises(ValueError):
        summary(trials[1:])
    trials[0]["calls"]["teacher"]["first"] = trials[1]["calls"]["teacher"]["first"]
    trials[0]["calls"]["teacher"]["final"] = trials[1]["calls"]["teacher"]["final"]
    with pytest.raises(ValueError):
        summary(trials)


def test_forcing_publishes_only_complete_files_and_never_overwrites(tmp_path):
    from tools.train_forcing import publish
    target = tmp_path/"adapter.pt"
    with pytest.raises(RuntimeError):
        with publish(target) as stream:
            stream.write(b"incomplete")
            assert not target.exists()
            raise RuntimeError("Interrupted")
    assert not list(tmp_path.iterdir())
    with publish(target) as stream:
        stream.write(b"complete")
        assert not target.exists()
    with pytest.raises(FileExistsError):
        with publish(target) as stream:
            stream.write(b"replacement")
    assert list(tmp_path.iterdir()) == [target]
    assert target.read_bytes() == b"complete"


def test_forcing_collection_checks_cache_metadata_and_adapter_tensors(tmp_path):
    import json
    from tools.compare_forcing import cached_trial, result
    from tools.train_forcing import fit, path
    from diffusion.binding_forcing import MODES
    teacher, _ = case()
    blocks = comparison_data(noomo_tokenizer())[0]["varied"]
    cell = (17, 17)
    pair = {m:fit(teacher, blocks, cell, m, steps=2) for m in MODES}
    for mode, state in pair.items():
        torch.save(state, path(tmp_path, cell, mode))
    doc = dict(info={m:s["info"] for m,s in pair.items()})
    journal = result(tmp_path, cell)
    journal.write_text(json.dumps(doc), encoding="utf8")
    assert cached_trial(tmp_path, cell, teacher, steps=2) == doc
    mismatch = json.loads(journal.read_bytes())
    mismatch["info"]["rising"]["end"] = "a"*64
    journal.write_text(json.dumps(mismatch), encoding="utf8")
    with pytest.raises(ValueError, match="cache"):
        cached_trial(tmp_path, cell, teacher, steps=2)
    journal.write_text(json.dumps(doc), encoding="utf8")
    next(iter(pair["independent"]["adapters"].values())).add_(1)
    torch.save(pair["independent"], path(tmp_path, cell, "independent"))
    with pytest.raises(ValueError, match="adapted model"):
        cached_trial(tmp_path, cell, teacher, steps=2)
