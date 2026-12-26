import json

import pytest
import torch

from diffusion.data import answer_batch
from diffusion.noise import corrupt
from diffusion.tiny import run_tiny


def test_fully_masked_answers_cannot_leak_length_or_content():
    batch = answer_batch([[1, 7, 8], [1, 7, 8], [1, 3]], [[4], [5, 6], [9]],
                         capacity=3, block_size=6, pad=0, eos=1)
    assert batch.tokens.tolist() == [[1, 7, 8, 4, 1, 1], [1, 7, 8, 5, 6, 1], [0, 1, 3, 9, 1, 1]]
    assert torch.equal(batch.valid, batch.tokens != 0)
    assert batch.eligible.tolist() == [[False, False, False, True, True, True]] * 3
    noisy = corrupt(*batch, mask_id=12, times=torch.ones(3, 1))
    assert noisy.tokens[0].tolist() == [1, 7, 8, 12, 12, 12]
    assert torch.equal(noisy.tokens[0], noisy.tokens[1])


@pytest.mark.parametrize("prefix,answer", [([], [2]), ([1, 3], [4, 5]), ([1, 2, 3], [2]),
                                            ([1, 0], [2]), ([1, 2], [0])])
def test_invalid_or_overlong_examples_are_not_silently_clipped(prefix, answer):
    with pytest.raises(ValueError):
        answer_batch([prefix], [answer], capacity=2, block_size=4, pad=0, eos=1)


def test_e0_memorizes_four_pairs_and_can_resume(tmp_path):
    path = tmp_path / "tiny.pt"
    first = run_tiny(steps=10, save=path)
    resumed_path, direct_path = tmp_path / "resumed.pt", tmp_path / "direct.pt"
    resumed = run_tiny(steps=100, resume=path, save=resumed_path)
    direct = run_tiny(steps=100, save=direct_path)
    a = torch.load(resumed_path, weights_only=True)
    b = torch.load(direct_path, weights_only=True)
    torch.testing.assert_close(a["model"], b["model"], rtol=0, atol=0)
    torch.testing.assert_close(a["optimizer"], b["optimizer"], rtol=0, atol=0)
    assert torch.equal(a["rng"], b["rng"])
    assert first["steps"] == 10
    assert resumed == direct
    assert direct["answers"] == ["4", "7", "A", "B"]
    assert direct["exact"] == 4
    assert direct["content_ce"] <= .2 * direct["initial_ce"]


def test_manual_backend_prints_one_json_report(capsys, monkeypatch):
    from diffusion.tiny import main

    monkeypatch.setattr("sys.argv", ["tiny", "--manual", "--steps", "0"])
    threads = torch.get_num_threads()
    try:
        assert main() == 1
    finally:
        torch.set_num_threads(threads)
    report = json.loads(capsys.readouterr().out)
    assert report["exact"] == 0 and not report["passed"]
