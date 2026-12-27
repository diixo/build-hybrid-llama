"""Check the actual terminal law, shared random path and archive controls in ADR-0028."""
import copy
from math import log
from types import SimpleNamespace

import pytest
import torch


def test_argmax_is_of_terminal_distribution_not_clean_prediction():
    from diffusion.uniform import sample_uniform

    class Toy:
        config = SimpleNamespace(block_size=3)
        allowed_tokens = torch.tensor([False, True, True])

        def __call__(self, x, attention_mask):
            logits = torch.tensor([99., log(.6), log(.4)]).expand(*x.shape, 3).clone()
            return SimpleNamespace(logits=logits)

    def run(final):
        rng = torch.Generator().manual_seed(91)
        x = torch.ones(24, 1, dtype=torch.long)
        logbook = []

        def observe(k, z, logits, posterior, chosen):
            logbook.append((k, z.tolist(), posterior.tolist(), chosen.tolist()))

        ans = sample_uniform(Toy(), x, x.bool(), capacity=2, steps=8, generator=rng,
                             final=final, observe=observe)
        return ans, logbook

    _, stochastic = run("sample")
    mode, greedy = run("argmax")
    assert [p[0] for p in greedy] == list(range(8, 0, -1))
    assert stochastic[:-1] == greedy[:-1] and stochastic[-1][:3] == greedy[-1][:3]
    assert mode.tolist() == greedy[-1][1] == greedy[-1][3]
    assert mode.eq(2).any() and not mode.eq(0).any()
    with pytest.raises(ValueError):
        run("greddy")


def test_terminal_check_matches_scalar_formula_and_rejects_clean_substitution():
    from tools.trace_decoding import check_terminal
    p = torch.tensor([[[0., .6, .4]]])
    z = torch.tensor([[2]])
    law = torch.tensor([[[0., .6/6.6, 6/6.6]]])
    check_terminal(p, law, z, 8, 2)
    check_terminal(p, p, z, 1, 2)
    with pytest.raises(ValueError):
        check_terminal(p, p, z, 8, 2)
    with pytest.raises(ValueError):
        check_terminal(p, law, z, 1, 2)


def test_trace_keeps_native_schedule_and_scores_targets_only_after_forward():
    from diffusion.binding_experiment import decode
    from tools.trace_decoding import trace

    class Toy:
        config = SimpleNamespace(block_size=5)
        allowed_tokens = torch.tensor([False, True, True, True])
        training = False

        def __call__(self, x, attention_mask, logits_to_keep):
            assert x.shape == (3, 5) and logits_to_keep == 2
            assert attention_mask[:, -2:].all()
            return SimpleNamespace(logits=torch.tensor([83., .1, 1., -1.]).expand(3, 2, 4))

    x = torch.ones(6, 3, dtype=torch.long)
    target = torch.tensor([[2, 3]]*6)
    tok = Toy()
    actual = trace(tok, x, x.bool(), target, 701)
    for n in (1, 8):
        record = actual[str(n)]
        assert len(record) == n
        assert record[0]["clean"] == [[2, 2]]*6
        assert record[0]["raw_p"][0][0] > record[0]["raw_p"][0][1]
        assert all(len(p[k]) == 6 for p in record for k in ("mode", "sample", "post_p"))
    assert actual["1"][0]["clean"] == actual["1"][0]["mode"]
    assert actual["1"][0]["raw_p"] == actual["8"][0]["raw_p"]
    last = actual["8"][-1]
    observed = torch.tensor(actual["8"][-2]["sample"])
    p = torch.tensor([0., .1, 1., -1.])
    p[0] = -torch.inf
    posterior = p.softmax(0).expand(6, 2, 4).clone()
    posterior *= 1+21*torch.nn.functional.one_hot(observed, num_classes=4)
    posterior /= posterior.sum(-1, keepdim=True)
    assert last["mode"] == posterior.argmax(-1).tolist() and last["mode"] != last["clean"]
    expected = posterior.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(torch.tensor(last["post_p"]), expected)
    assert last["post_p"] != last["raw_p"]
    native = decode(tok, x, x.bool(), seed=701)
    assert actual["noise"] == native["noise"]
    assert actual["8"][-1]["sample"] == native["sample"]
    changed = trace(tok, x, x.bool(), target.flip(1), 701)
    for n in ("1", "8"):
        for r, q in zip(actual[n], changed[n], strict=True):
            for k in ("clean", "mode", "sample"):
                assert r[k] == q[k]
            assert r["raw_p"] != q["raw_p"]


def test_archive_and_hidden_checks_detect_mismatched_stream_and_hidden_mode():
    from tools.trace_decoding import archive, check_pair, FRESH
    from diffusion.binding_control import comparison_data
    from diffusion.sft import noomo_tokenizer
    from diffusion.binding import contrasts
    assert FRESH == (701, 702, 703, 704, 705)
    runs, records = archive()
    assert len(runs) == 12 and len(records) == 120
    rows = comparison_data(noomo_tokenizer())[1]["held"][0]
    old = records[17, 23, "held", 101]

    def path(prefix):
        sample = old[prefix+"sample"]
        first = old["hidden_first"] if prefix else [[i, 1] for i in old["first"]]
        point = dict(clean=first, mode=first, sample=sample)
        return {"noise": old["noise"], "1": [point], "8": [point]*8}

    vis, hid = path(""), path("hidden_")
    pairs = contrasts(rows)["key"]
    check_pair(vis, hid, pairs, old)
    for field in ("noise", "first", "hidden_first", "sample", "hidden_sample"):
        with pytest.raises(ValueError):
            check_pair(vis, hid, pairs, {**old, field: []})
    for length in ("1", "8"):
        for field in ("clean", "mode", "sample"):
            bad = copy.deepcopy(hid)
            bad[length] = list(bad[length])
            bad[length][0] = copy.deepcopy(bad[length][0])
            bad[length][0][field][pairs[0][0]][0] += 1
            with pytest.raises(ValueError):
                check_pair(vis, bad, pairs, None)


def test_terminal_check_normalizes_the_represented_softmax_mass():
    from tools.trace_decoding import check_terminal
    clean = torch.tensor([[[0., .6, .4]]])
    observed = torch.tensor([[2]])
    for n in (1, 8):
        law = clean.clone()
        law[0, 0, 2] *= 1+2*(n-1)
        law /= law.sum()
        check_terminal(clean*1.00012, law, observed, n, 2)
