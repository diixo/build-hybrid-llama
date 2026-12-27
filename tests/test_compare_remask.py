"""Remasking on frozen two-slot answers, including limits of order-only changes."""
from types import SimpleNamespace

import pytest
import torch


def test_reveal_rate_marginal_and_expected_number_of_reopenings():
    from tools.compare_remask import rates
    events = 0
    for k in range(8, 0, -1):
        reveal, hide = rates(k)
        t, s = k / 8, (k-1) / 8
        assert t * (1-reveal) + (1-t) * hide == pytest.approx(s)
        assert 0 <= hide <= .5 and 0 <= reveal <= 1
        events += (1-t) * hide
    assert events == pytest.approx(.75)
    assert rates(8) == (1/8, 0) and rates(1) == (1, 0)


def test_only_previously_visible_positions_can_be_reopened():
    from tools.compare_remask import update
    from tools.family_readout import reveal
    previous = torch.tensor([[6, 6], [4, 5]])
    proposals = torch.tensor([[2, 3], [8, 9]])
    u = torch.tensor([[.624, .625], [.374, .375]])
    assert update(previous, proposals, u, 4, 6).tolist() == [[2, 6], [6, 5]]
    for k in range(8, 0, -1):
        before = reveal(previous, proposals, u, k, 6)
        assert torch.equal(update(previous, proposals, u, k, 6, scale=0), before)


def test_only_eos_changed_and_whole_group_lost_or_restored():
    from tools.compare_remask import changes, assignments
    rows = [SimpleNamespace(order='A', values='G')]
    for values in ('GH', 'HG'):
        for order in ('AB', 'BA'):
            rows += [SimpleNamespace(order=order, values=values if order == 'AB' else values[::-1])] * 2
    blocks = assignments(rows)
    assert blocks == [[1, 2, 3, 4], [5, 6, 7, 8]]
    correct = [[3, 4]] * len(rows)
    base = [dict(final=correct[:5] + [[3, 0]] * 2 + correct[7:])]
    result = [dict(final=[[3, 0], [3, 0]] + correct[2:])]
    assert changes(base, result, correct, blocks) == dict(
        gained_four=1, lost_four=1, gained_double=2, lost_double=1)


def test_order_bound_is_minimum_of_row_maxima_and_respects_simultaneous_path():
    from tools.compare_remask import upper
    p = [[1., .3, 1., 0.], [.5, .7, .5, .8], [1., .2, 0., 0.], [0., .9, .9, 0.]]
    assert upper(p, [[0, 1, 2, 3]]) == pytest.approx(.2)
    assert upper(p, [[1, 3], [0, 2]]) == pytest.approx(.3)


def test_reopened_slots_count_uses_draws_and_actual_triplet_multiplicity():
    from tools.compare_remask import events
    coins = torch.zeros(5, 8, 3, 2)
    # All positions open on 8, hide on 7, open on 6, hide on 5,
    # open on 4, hide on 3, open on 2. No hiding on 1.
    assert events(coins.tolist(), 252) == 5 * 252 * 2 * 3
    with pytest.raises(ValueError):
        events(coins[:, :-1].tolist(), 252)
    with pytest.raises(ValueError):
        events((coins + 1).tolist(), 252)


def test_worker_checks_real_reopenings_even_if_coins_are_present(tmp_path, monkeypatch):
    import json
    from tools import compare_remask as rem

    monkeypatch.setattr(rem, "restore", lambda *args: (None, {"weights_sha256": "hash"}))
    monkeypatch.setattr(rem, "weight_digest", lambda model: "hash")
    monkeypatch.setattr(rem, "comparison_data",
                        lambda tok: (None, {"held": (range(3), SimpleNamespace(batch=None))}))
    monkeypatch.setattr(rem, "score", lambda *args: None)

    def exercise(*args, transition):
        for _ in range(5 * 2):
            proposal = torch.ones(3, 2, dtype=torch.long)
            x = torch.zeros_like(proposal)
            for k in range(8, 0, -1):
                x = transition(x, proposal, torch.zeros(3, 2), k, 0)
        return []

    monkeypatch.setattr(rem, "generate_records", exercise)
    job = (tmp_path, tmp_path, (17, 17))
    rem.worker(job)
    assert json.loads((tmp_path / "17-17.json").read_bytes())["actual"] == 90
    from tools.family_readout import reveal
    monkeypatch.setattr(rem, "update", reveal)
    with pytest.raises(ValueError, match="reopening"):
        rem.worker((tmp_path, tmp_path, (17, 23)))
