"""Offline contracts for the autoregressive control and its two target layouts."""
import ast
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from modeling_gptr import GPTConfig, GPTRForCausalLM


@pytest.fixture
def tiny():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        yield GPTRForCausalLM(GPTConfig(
            vocab_size=80, n_layer=1, n_head=2, n_embd=16, block_size=12,
        )).eval()


def test_all_six_stream_targets_including_the_end_of_each_row(tiny):
    x = torch.tensor([[10, 20, 30], [40, 50, 60]])
    y = torch.tensor([[20, 30, 40], [50, 60, 70]])
    # The second positional argument is attention_mask, never the targets.
    assert tiny(x, y).loss is None
    from causal_training import stream_loss

    logits = tiny(x).logits
    expected = -logits.log_softmax(-1).gather(-1, y.unsqueeze(-1)).mean()
    actual = stream_loss(tiny, x, y)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert tiny.lm_head.weight.grad.isfinite().all()
    y[:, -1] = 1
    assert not torch.isclose(stream_loss(tiny, x, y), actual)


def test_named_sft_labels_shift_once_and_exclude_padding(tiny):
    x = torch.tensor([[1, 2, 3, 4, 0]])
    valid = torch.tensor([[1, 1, 1, 1, 0]])
    labels = torch.tensor([[-100, -100, 3, 4, 0]])
    result = tiny(input_ids=x, labels=labels, attention_mask=valid)
    expected = F.cross_entropy(result.logits[0, 1:3], torch.tensor([3, 4]))
    torch.testing.assert_close(result.loss, expected)
    assert labels[0, -1] == 0


@pytest.mark.parametrize("script", ["main.py", "main_ddp.py", "train_open_orca.py"])
def test_training_scripts_do_not_pass_targets_as_attention_masks(script):
    # Parsing avoids launching a dataset download, a training loop or a DDP job.
    tree = ast.parse((Path(__file__).parents[1] / script).read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    model_calls = [n for n in calls if ast.unparse(n.func) in ("model", "self.model")]
    assert all(len(call.args) <= 1 for call in model_calls)
    if script == "train_open_orca.py":
        assert any({"labels", "attention_mask"} <= {k.arg for k in call.keywords}
                   for call in model_calls)
    else:
        assert sum(ast.unparse(n.func) == "stream_loss" for n in calls) == 2


def test_original_logits_greedy_and_checkpoint(tmp_path, tiny):
    x = torch.tensor([[10, 20, 30], [40, 50, 60]])
    logits = tiny(x).logits
    # Recorded on the CPU at b01cb95, before the attention refactor.
    torch.testing.assert_close(logits[0, -1, :5], torch.tensor([
        -0.15551673, -0.02707444, 0.07707808, 0.04565348, 0.07427140,
    ]), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(tiny(x[:, :-1]).logits, logits[:, :-1])
    expected = torch.tensor([[10, 20, 30, 30, 30, 30], [40, 50, 60, 60, 60, 60]])
    assert torch.equal(tiny.generate(x, max_new_tokens=3), expected)
    tiny.save_pretrained(tmp_path)
    loaded = GPTRForCausalLM.from_pretrained(tmp_path).eval()
    torch.testing.assert_close(loaded(x).logits, logits)
    assert torch.equal(loaded.generate(x, max_new_tokens=3), expected)
