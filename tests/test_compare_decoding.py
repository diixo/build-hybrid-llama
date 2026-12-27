"""Acceptance and paired group accounting for the decoding experiment."""
from copy import deepcopy

import pytest


def test_path_distinguishes_repeated_losses_from_recovered_initial_groups():
    from tools.compare_decoding import changes
    seq = [{0, 1, 2}, {1, 3}, {0, 1, 2, 3}, {1}, {1, 3}, {1, 3}, {1, 3}, {0, 1}]
    out = changes(seq)
    assert out["correct"] == [3, 2, 4, 1, 2, 2, 2, 2]
    assert out["lost"] == [2, 0, 3, 0, 0, 0, 1]
    assert out["gained"] == [1, 2, 0, 1, 0, 0, 1]
    assert out["initial_lost"] == 2 and out["initial_recovered"] == 2
    assert out["recovered_final"] == 1 and out["stable"] == 1
    with pytest.raises(ValueError):
        changes(seq[1:])


def test_paired_contrasts_and_interaction_do_not_count_unpaired_hits():
    from tools.compare_decoding import contrasts_2x2
    hits = dict(s1={1, 2}, m1={1, 3, 4}, s8={2, 3, 5}, m8={1, 5})
    out = contrasts_2x2(hits)
    assert out["last8"] == dict(gain=1, loss=2, both=1, net=-1)
    assert out["last1"]["net"] == 1 and out["length_sample"]["net"] == 1
    assert out["length_mode"]["net"] == -1 and out["interaction"] == -2


def test_fresh_primary_keeps_grid_separate_and_cutoff_is_strict():
    from tools.compare_decoding import verdict, ALL, MODES
    def scores(k):
        return dict(counts={m: dict(four=(244 if k else 243) if m == "m8" else 243,
                                    four_n=270) for m in MODES})

    runs = [dict(seed=s, noise_seed=n, replay={"held": scores(True)}, fresh={"held": scores(i < 6 or i >= 9)})
            for i, (s, n) in enumerate(ALL)]
    out = verdict(runs)
    assert out["fresh"]["grid"]["m8"] == dict(passed=6, total=2193, goal=False)
    assert out["fresh"]["extra"]["m8"]["passed"] == 3
    assert out["replay"]["grid"]["m8"]["goal"]
    assert out["primary"] == 6
    more = deepcopy(runs)
    more[6]["fresh"]["held"] = scores(True)
    assert verdict(more)["fresh"]["grid"]["m8"]["goal"]
    for bad in (runs[:-1], runs[:-1]+runs[:1]):
        with pytest.raises(ValueError):
            verdict(bad)
    more[6]["fresh"]["held"]["counts"]["s8"]["four_n"] = 90
    with pytest.raises(ValueError):
        verdict(more)


def test_trace_validation_rejects_relabeling_and_missing_or_invalid_observations():
    from tools.compare_decoding import validate
    from tools.trace_decoding import archive
    import torch

    runs, _ = archive()
    c = (17, 23)
    n = 6
    allowed = torch.tensor([False, True, True])
    def point():
        return dict(clean=[[1, 2]]*n, sample=[[2, 1]]*n, mode=[[1, 2]]*n,
                    raw_p=[[.65, .8]]*n, post_p=[[.65, .8]]*n)
    def stream():
        return {"noise": [[1, 2]]*3, "1": [point()], "8": [point() for _ in range(8)]}
    row = dict(seed=17, noise_seed=23, weights_sha256=runs[c]["final"]["weights_sha256"],
               split="held", decode_seed=701, hidden=stream(), visible=stream())

    def check(r):
        validate(r, c, "held", 701, runs[c], n, allowed, [(1, 4)], None)

    check(row)
    for field, value in (("seed", 42), ("noise_seed", 42), ("split", "common"),
                         ("decode_seed", 101), ("weights_sha256", "wrong")):
        with pytest.raises(ValueError):
            check({**row, field: value})
    for field, value in (("clean", [[1, 2]]), ("sample", [[0, 2]]*n), ("mode", [[1, 3]]*n),
                         ("raw_p", [[-1, 1]]*n), ("post_p", [[.7, float("nan")]]*n)):
        bad = deepcopy(row)
        bad["visible"]["8"][5][field] = value
        with pytest.raises(ValueError):
            check(bad)
    bad = deepcopy(row)
    bad["hidden"]["8"].pop()
    with pytest.raises(ValueError):
        check(bad)


def test_metrics_compare_identical_groups_and_draws_with_exact_end_token():
    from tools.compare_decoding import metrics
    from diffusion.binding_control import comparison_data
    from diffusion.sft import noomo_tokenizer

    rows, group = comparison_data(noomo_tokenizer())[1]["common"]
    expected = group.batch.tokens[:, -2:].tolist()
    i = next(i for i, r in enumerate(rows) if len(r.order) == 2)
    broken = deepcopy(expected)
    broken[i][1] = broken[i][0]
    assert broken[i] != expected[i]
    probs = [[.75, .8]]*len(rows)
    step = dict(raw_p=probs, post_p=probs, clean=expected, mode=expected, sample=expected)
    trials = []
    for d in range(701, 706):
        final = dict(step, sample=broken, mode=broken if d == 701 else expected)
        trials.append(dict(decode_seed=d, visible={"1": [step], "8": [step]*7+[final]}))
    r = metrics(trials, rows, expected)
    assert [r["counts"][k]["four"] for k in ("s1", "m1", "s8", "m8")] == [90, 90, 85, 89]
    assert r["counts"]["s8"]["eight"] == 40
    assert r["contrasts"]["last8"] == dict(gain=4, loss=0, both=85, net=4)
    assert r["steps"]["clean_to_mode"] == dict(gain=0, loss=1, both=89, net=-1)
    assert r["steps"]["sample"]["lost"] == [0]*6+[5]
