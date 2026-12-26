"""End-to-end controls for the four independent E0 training paths."""
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch


@pytest.fixture(autouse=True)
def fixed_cpu_seed():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        yield


def test_continuous_noise_extremes_preserve_context_and_exclude_clean_answers():
    from diffusion.continuous import corrupt_embeddings

    emb = torch.randn(2, 4, 8, requires_grad=True)
    valid = torch.tensor([[False, True, True, True]] * 2)
    eligible = torch.tensor([[False, False, True, True]] * 2)
    times = torch.tensor([[0.], [1.]])
    def draw(x):
        return corrupt_embeddings(x, valid, eligible, times, generator=torch.Generator().manual_seed(99))
    z = draw(emb)
    torch.testing.assert_close(z[0], emb[0])
    torch.testing.assert_close(z[:, :2], emb[:, :2])
    assert torch.equal(z[1, 2:], draw(emb + 1)[1, 2:])
    assert not torch.equal(z[1, 2:], emb[1, 2:])
    with pytest.raises(ValueError):
        corrupt_embeddings(emb, valid, ~eligible, times)


def test_continuous_prior_replays_and_roundtrips(tmp_path):
    from auto_config import AutoConfigModel
    from modeling_diffusion import ContinuousDiffusionTransformer
    from diffusion.continuous import sample_continuous

    model = ContinuousDiffusionTransformer(n_layer=1, n_head=2, n_embd=16, block_size=12,
                                           vocab_size=18, pad_token_id=0, eos_token_id=1)
    prefix = torch.tensor([[1, 2, 3]])
    def run(m):
        return sample_continuous(m, prefix, prefix > 0, capacity=3, steps=3,
                                 generator=torch.Generator().manual_seed(7))
    model.save_pretrained(tmp_path)
    other = AutoConfigModel.from_pretrained(tmp_path, local_files_only=True)
    assert type(other) is ContinuousDiffusionTransformer
    assert torch.equal(run(model), run(other))
    assert model.allowed_tokens[run(other)].all()


def test_e0_comparison_cli_outputs_four_independent_runs():
    root = Path(__file__).resolve().parents[1]
    cmd = [sys.executable, "-B", "compare_diffusion.py", "--steps", "2",
           "--decode-steps", "3", "--replicas", "2"]
    result = subprocess.run(cmd, cwd=root, text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["experiment"] == "E0"
    runs = report["runs"]
    assert set(runs) == {"gptr", "masked_diffusion", "uniform_diffusion", "continuous_diffusion"}
    for name, r in runs.items():
        assert r["vocab_size"] == (65 if name == "masked_diffusion" else 64)
        assert r["updates"] == 2 and r["examples_seen"] == 16
        assert 0 <= r["exact"] <= 4 and len(r["answers"]) == 4
        assert r["nfe"] == (2 if name == "gptr" else 3)


def test_uniform_training_and_decoding_are_independent_of_run_order():
    from compare_diffusion import compare

    a = compare(["uniform_diffusion"], steps=4, seed=17, replicas=2, decode_steps=2)
    b = compare(["gptr", "uniform_diffusion"], steps=4, seed=17, replicas=2, decode_steps=2)
    for key in ("answers", "exact", "last_training_loss", "content_ce"):
        assert a["runs"]["uniform_diffusion"][key] == b["runs"]["uniform_diffusion"][key]
    with pytest.raises(ValueError):
        compare(["uniform_diffusion", "uniform_diffusion"], steps=4)


def test_gptr_loss_uses_only_answer_and_eos_with_one_shift():
    from compare_diffusion import _training_loss
    from diffusion.tiny import toy_examples
    from modeling_gptr import GPTRForCausalLM

    batch, _ = toy_examples()
    model = GPTRForCausalLM(vocab_size=64, n_layer=1, n_head=1, n_embd=16, block_size=128)
    logits = model(batch.tokens, batch.valid).logits
    start = batch.tokens.size(1) - 2
    expected = torch.stack([
        -logits[i, j - 1, 1:].log_softmax(0)[batch.tokens[i, j] - 1]
        for i in range(len(batch.tokens)) for j in (start, start + 1)
    ]).mean()
    torch.testing.assert_close(_training_loss("gptr", model, batch, None), expected)


@pytest.mark.parametrize("name", ["gptr", "masked_diffusion", "uniform_diffusion", "continuous_diffusion"])
def test_decode_uses_only_prefix_and_reports_actual_network_calls(name):
    from compare_diffusion import _decode, _new_model
    from diffusion.tiny import toy_examples

    batch, _ = toy_examples()
    prefix, valid = batch.tokens[:, :-2], batch.valid[:, :-2]
    model = _new_model(name).eval()
    inputs = []
    model.register_forward_pre_hook(lambda m, args: inputs.append(args[0].clone()))
    answers = _decode(name, model, prefix, valid, 3)
    assert len(inputs) == (2 if name == "gptr" else 3)
    assert answers.shape == (4, 2)
    assert ((answers > 0) & (answers < 64)).all()
    context = model.get_input_embeddings()(prefix) if name == "continuous_diffusion" else prefix
    for x in inputs:
        torch.testing.assert_close(x[:, :prefix.size(1)], context)
    if name == "gptr":
        assert inputs[0].size(1) == prefix.size(1)
        assert torch.equal(inputs[1][:, -1], answers[:, 0])
    elif name == "masked_diffusion":
        assert (inputs[0][:, -2:] == 64).all()


def test_continuous_two_steps_retain_residual_in_embedding_space():
    from types import SimpleNamespace
    from diffusion.continuous import sample_continuous

    embedding = torch.nn.Embedding.from_pretrained(torch.tensor([[0., 0.], [1., 0.], [0., 1.]]))
    seen = []

    class FakeModel:
        config = SimpleNamespace(block_size=5, n_embd=2)
        allowed_tokens = torch.tensor([False, True, True])

        def get_input_embeddings(self):
            return embedding

        def __call__(self, x, attention_mask):
            seen.append(x.clone())
            assert attention_mask.tolist() == [[False, True, True]]
            # Exclude PAD even though it has the largest score. Other tokens have equal probability.
            return SimpleNamespace(logits=x.new_tensor([10., 0., 0.]).expand(1, 3, 3))

    prefix = torch.tensor([[0, 2]])
    sample_continuous(FakeModel(), prefix, prefix != 0, capacity=1, steps=2,
                      generator=torch.Generator().manual_seed(17))
    assert len(seen) == 2
    # At t=1 the residual is the initial noise. At s=.5 both coefficients are sqrt(.5).
    prior = torch.randn(1, 1, 2, generator=torch.Generator().manual_seed(17)) * .02
    torch.testing.assert_close(seen[0][:, -1:], prior)
    torch.testing.assert_close(seen[1][:, -1:], (.5 + prior) * (.5 ** .5))


def test_masked_comparison_trains_on_partial_answers_and_uses_per_example_loss():
    from compare_diffusion import _training_loss, _new_model
    from diffusion.noise import corrupt
    from diffusion.objective import masked_loss
    from diffusion.tiny import MASK, toy_examples

    batch, _ = toy_examples()
    batch = type(batch)(*(x.repeat_interleave(8, dim=0) for x in batch))
    model = _new_model("masked_diffusion")
    seed = 31
    draw = corrupt(*batch, mask_id=MASK, generator=torch.Generator().manual_seed(seed))
    assert (draw.hidden.sum(-1) == 1).any()
    expected = masked_loss(model(draw.tokens, batch.valid).logits, batch.tokens, batch.eligible,
                           draw.hidden, draw.times, model.allowed_tokens)
    actual = _training_loss("masked_diffusion", model, batch, torch.Generator().manual_seed(seed))
    torch.testing.assert_close(actual, expected)


def test_globally_empty_mask_does_not_advance_adamw(monkeypatch):
    import compare_diffusion as comparison
    from diffusion.noise import Corruption

    draws = iter((True, True, False, False))

    def draw(tokens, valid, eligible, *, mask_id, generator):
        hidden = eligible & next(draws)
        return Corruption(tokens.masked_fill(hidden, mask_id), hidden, torch.ones(len(tokens), 1))

    monkeypatch.setattr(comparison, "corrupt", draw)

    def run(steps):
        return comparison.compare(["masked_diffusion"], steps=steps, decode_steps=1)["runs"]["masked_diffusion"]

    one, two, empty = run(1), run(2), run(1)
    assert two["content_ce"] == one["content_ce"]  # Adam's momentum must not move the weights.
    assert two["last_training_loss"] == one["last_training_loss"]
    assert two["updates"] == 1 and two["skipped_empty"] == 1 and two["examples_seen"] == 8
    assert empty["updates"] == 0 and empty["skipped_empty"] == 1
    assert empty["last_training_loss"] is None and empty["content_ce"] == empty["initial_content_ce"]


def test_report_preserves_repetitions_and_stops_at_first_eos(monkeypatch):
    import compare_diffusion as comparison
    from diffusion.tiny import EOS, toy_examples

    batch, decode = toy_examples()
    window = batch.tokens[:, -2:].clone()
    window[0, 0] = EOS
    window[1, 1] = window[1, 0]
    window[2, 1] = 63

    def generate(name, model, prefix, valid, steps):
        model(prefix, valid)
        return window

    monkeypatch.setattr(comparison, "_decode", generate)
    result = comparison._evaluate("gptr", comparison._new_model("gptr"), batch, decode, 2)
    assert result["answers"] == ["", "7 7", "A <unknown>", "B"]
    assert result["exact"] == 1 and result["nfe"] == 1
    assert result["generated_ids"] == window.tolist()
