"""Archive alignment, window deduplication and sign checks for ADR-0018."""
from copy import deepcopy
from itertools import product
from types import SimpleNamespace

import pytest
import torch


def inputs():
    from diffusion.binding import Case
    from diffusion.observation import Pair

    # q runs fastest in the source, unlike in the measurement table.
    rows, pairs = [], []
    for order, values in product(("AB", "BA"), ("GI", "IG")):
        i = len(rows)
        for query in "AB":
            rows.extend([Case("AB", 3, order, values, query), None, None])
        x, y = (20, 10) if dict(zip(order, values))["A"] == "G" else (10, 20)
        pairs.append(Pair(i, i+3, x, y, 20))
    return rows, pairs


def test_design_uses_letter_position_and_not_key_order():
    from tools.audit_factors import design

    rows, pairs = inputs()
    cube = design(rows, pairs)["AB", 20, 10]
    assert cube == [0, 18, 12, 6, 3, 21, 15, 9]
    for bad in (pairs[:-1], pairs+pairs[:1], [*pairs[:3], pairs[3]._replace(low=10)]):
        with pytest.raises(ValueError):
            design(rows, bad)
    rows[18] = rows[18]._replace(block=4)
    with pytest.raises(ValueError):
        design(rows, pairs)
    rows[21] = rows[21]._replace(block=4)
    with pytest.raises(ValueError):
        design(rows, pairs)


def sample(draw):
    rows, pairs = inputs()
    path = [[[2, 3] for _ in rows] for _ in range(9)]
    path[1][0][1] = 9  # Different second token only.
    path[2][0][1] = path[2][3][1] = 20
    path[3:] = [[[20, 1] for _ in rows] for _ in range(6)]
    cases = []
    for p in pairs:
        steps = [[w[p.i] == w[p.j], 2, 2, [4., 20], [-3., 10]] for w in path[:3]]
        cases.append(dict(pair=list(p[:4]), step=3, steps=steps))
    return dict(decode_seed=draw, cases=cases), path


def test_origins_deduplicate_both_ids_and_recover_the_archived_orientation():
    from tools.audit_factors import origins

    rows, pairs = inputs()
    jobs, skipped = origins(rows, pairs, [sample(101), sample(102)])
    assert skipped == 2 and len(jobs) == 2
    main = jobs["AB", 20, 10, 2, 3]
    assert len(main) == 20 and len(jobs["AB", 20, 10, 2, 20]) == 2
    assert main[0] == (101, 1, 0, 3, 4., -3., 20, 10)
    assert (102, 3, 6, 9, -4., 3., 20, 10) in main
    trial, path = sample(101)
    trial["cases"][0]["steps"][1][0] = True
    with pytest.raises(ValueError):
        origins(rows, pairs, [(trial, path)])
    trial, path = sample(101)
    path[0][0][0] = path[0][3][0] = 10
    with pytest.raises(ValueError):
        origins(rows, pairs, [(trial, path)])


def test_first_call_uses_opposite_signs_for_the_two_legacy_margins():
    from tools.audit_factors import check_first, verify_sources

    indices = [0, 18, 12, 6, 3, 21, 15, 9]
    # g = 3 + q + 2qb + 4qp
    g = [3+q+2*q*b+4*q*p for q, b, p in product((1, -1), repeat=3)]
    top = [20 if val > 0 else 10 for val in g]
    initial = [(101, 1, i, j, g[l], g[l+4], top[l], top[l+4])
               for l, (i, j) in enumerate(zip(indices[:4], indices[4:]))]
    margins = {(0, 3): (10., 4.), (18, 21): (2., -4.),
               (12, 15): (-6., 0.), (6, 9): (2., 8.)}
    ref = {101: (margins, dict(zip(indices, top)))}
    verify_sources(indices, g, top, initial)
    check_first(indices, g, top, initial, ref)
    bad = deepcopy(ref)
    bad[101][0][6, 9] = (2., -8.)
    with pytest.raises(ValueError):
        check_first(indices, g, top, initial, bad)
    with pytest.raises(ValueError):
        verify_sources(indices, g, [77]+top[1:], initial)
    with pytest.raises(ValueError):
        verify_sources(indices, g[:-1]+[1.], top, initial)
    with pytest.raises(ValueError):
        check_first(indices, g, top, initial[:-1], ref)


def test_matched_readout_keeps_the_family_slot_and_hides_the_question():
    from tools.audit_factors import measure

    class Fake(torch.nn.Module):
        allowed_tokens = torch.tensor([False]+[True]*20)

        def forward(self, tokens, attention_mask, logits_to_keep):
            assert logits_to_keep == 2 and len(tokens) == 3
            assert tokens[:, -2:].tolist() == [[2, 3]]*3
            assert tokens[1, 4] == 20
            logits = torch.zeros(3, 2, 21)
            logits[:, :, 0] = 1000.
            logits[:, 1, 10] = 80.
            logits[:, 0, 20] = torch.arange(3)+tokens[:, 15]*attention_mask[:, 15]
            return SimpleNamespace(logits=logits)

    model = Fake().eval()
    prefix = torch.zeros(24, 18, dtype=torch.long)
    prefix[1::3, 4] = 20
    prefix[1::3, 15] = torch.tensor([2]*4+[4]*4)
    valid = torch.ones_like(prefix, dtype=torch.bool)
    cube = list(range(1, 24, 3))
    g, top = measure(model, prefix, valid, cube, (2, 3), 20, 10)
    assert g == [3.]*4+[5.]*4 and top == [20]*8
    assert valid.all()
    # A model that still reads the hidden query must fail the negative control.
    class Leak(Fake):
        def forward(self, tokens, attention_mask, logits_to_keep):
            return super().forward(tokens, torch.ones_like(attention_mask), logits_to_keep)

    with pytest.raises(ValueError, match="hidden"):
        measure(Leak().eval(), prefix, valid, cube, (2, 3), 20, 10)
    model.train()
    with pytest.raises(ValueError):
        measure(model, prefix, valid, cube, (2, 3), 20, 10)


def test_factors_pin_the_onset_report_and_trials(monkeypatch):
    from pathlib import Path
    from tools import audit_factors as audit

    models, records, old = audit.reference()
    assert (len(models), len(records), len(old)) == (6, 60, 30)
    with monkeypatch.context() as env:
        env.setattr(audit, "SOURCE_SHA256", "0"*64)
        with pytest.raises(ValueError, match="report"):
            audit.reference()
    with monkeypatch.context() as env:
        read = Path.read_bytes
        env.setattr(Path, "read_bytes", lambda p: b"[]" if p == audit.SOURCE/"trials.jsonl" else read(p))
        with pytest.raises(ValueError, match="trials"):
            audit.reference()


def test_one_model_split_counts_repeated_first_windows_only_once(monkeypatch):
    from tools import audit_factors as audit

    rows, pairs = inputs()
    trial, path = sample(101)
    token_batch = SimpleNamespace(tokens=torch.zeros(24, 20, dtype=torch.long),
                                  valid=torch.ones(24, 20, dtype=torch.bool))
    monkeypatch.setattr(audit, "windows", lambda *args: (pairs, None))
    calls = []

    def evaluate(model, prefix, valid, cube, window, low, high):
        assert prefix.shape == valid.shape == (24, 18)
        calls.append(window)
        return [4., 4., -4., -4., -3., -3., 3., 3.], [20]*4+[10]*4

    monkeypatch.setattr(audit, "measure", evaluate)
    summaries, records = audit.audit_split(None, None, rows, token_batch, [(trial, path)], None)
    assert calls == [(2, 3), (2, 20)]
    assert [len(r["refs"]) for r in records] == [10, 1]
    assert summaries["skipped"] == 1
    assert summaries["all"]["n"] == 2 and summaries["all"]["observations"] == 11
    assert summaries["first"]["n"] == 1 and summaries["first"]["observations"] == 10
    assert summaries["later"]["n"] == 1 and summaries["later"]["observations"] == 1
    trial["cases"][0]["steps"][0][3][0] = -4.
    with pytest.raises(ValueError, match="0017"):
        audit.audit_split(None, None, rows, token_batch, [(trial, path)], None)
