from dataclasses import replace
import json

import pytest
import torch

from auto_config import AutoConfigModel
from diffusion.objective import masked_loss
from modeling_diffusion import DiffusionConfig, MaskedDiffusionTransformer, add_mask_token
from modeling_gptr import GPTConfig, GPTRForCausalLM


def tiny(**kwargs):
    return replace(DiffusionConfig(
        vocab_size=17, n_layer=1, n_head=2, n_embd=16, block_size=8,
        pad_token_id=0, eos_token_id=1, bos_token_id=1, mask_token_id=16,
    ), **kwargs)


class Tokenizer:
    def __init__(self):
        self.vocab = {"pad": 0, "end": 1, "x": 2}

    def __len__(self):
        return len(self.vocab)

    def get_vocab(self):
        return self.vocab.copy()

    def add_special_tokens(self, mapping):
        self.mask_token_id = len(self)
        self.vocab[mapping["mask_token"]] = self.mask_token_id
        return 1


def test_mask_token_only_added_to_copy():
    tokenizer = Tokenizer()
    extended, digest = add_mask_token(tokenizer)
    assert len(tokenizer) == 3
    assert extended.get_vocab() == {**tokenizer.get_vocab(), "<|mask|>": 3}
    assert digest == add_mask_token(tokenizer)[1]
    with pytest.raises(ValueError):
        add_mask_token(extended)


def test_start_from_scratch_tied_weights_and_mask_gradient():
    def make(seed):
        torch.manual_seed(seed)
        return MaskedDiffusionTransformer(tiny())
    model = make(17)
    w = model.get_input_embeddings().weight
    assert w is model.get_output_embeddings().weight
    assert torch.equal(w, make(17).lm_head.weight)
    assert not torch.equal(w, make(18).lm_head.weight)
    ar = GPTRForCausalLM(GPTConfig(vocab_size=16, n_layer=1, n_head=2, n_embd=16, block_size=8))
    assert sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in ar.parameters()) == 16
    x = torch.tensor([[1, 16, 1]])
    z = model(x).logits
    assert not torch.equal(z[:, 1], model(torch.tensor([[1, 16, 4]])).logits[:, 1])
    assert not model.allowed_tokens[[0, 16]].any()
    assert model.allowed_tokens[1]
    eligible = x == 16
    loss = masked_loss(z, torch.tensor([[1, 4, 1]]), eligible, eligible,
                       torch.ones(1, 1), model.allowed_tokens)
    loss.backward()
    assert torch.isfinite(w.grad).all() and w.grad[16].abs().sum() > 0


def test_diffusion_round_trip_and_legacy_control(tmp_path):
    x = torch.tensor([[1, 5, 4, 1]])
    model = MaskedDiffusionTransformer(tiny(vocab_sha256="a" * 64)).eval()
    model.save_pretrained(tmp_path)
    stored = json.loads((tmp_path / "config.json").read_text())
    assert stored["vocab_sha256"] == "a" * 64
    assert stored["logit_shift"] == 0 and stored["attention_mode"] == "bidirectional"
    for loaded in (AutoConfigModel.from_pretrained(tmp_path),
                   AutoConfigModel.from_pretrained_model(tmp_path / "model.pt")):
        assert isinstance(loaded, MaskedDiffusionTransformer)
        assert loaded.lm_head.weight is loaded.transformer.wte.weight
        torch.testing.assert_close(loaded(x).logits, model(x).logits)
    with pytest.raises(ValueError):
        AutoConfigModel.from_pretrained(tmp_path, config=tiny(vocab_sha256="b" * 64))
    ar = GPTRForCausalLM(GPTConfig(vocab_size=16, n_layer=1, n_head=2, n_embd=16))
    ar.save_pretrained(tmp_path / "ar")
    for file in ("model.pt", "pytorch_model.bin"):
        restored = AutoConfigModel.from_pretrained(tmp_path / "ar" / file)
        assert type(restored) is GPTRForCausalLM
        torch.testing.assert_close(restored(x).logits, ar(x).logits)


@pytest.mark.parametrize("bad", [
    {"mask_token_id": 1}, {"pad_token_id": 1}, {"logit_shift": 1},
    {"attention_mode": "causal"}, {"model_type": "gptr"}, {"schema_version": 2},
])
def test_incompatible_config_rejected(bad):
    with pytest.raises(ValueError):
        MaskedDiffusionTransformer(tiny(**bad))


def test_refuse_inconsistent_diffusion_checkpoint(tmp_path):
    model = MaskedDiffusionTransformer(tiny())
    model.save_pretrained(tmp_path)
    path = tmp_path / "model.pt"
    checkpoint = torch.load(path, weights_only=True)
    checkpoint["model"]["lm_head.weight"][0, 0] += 1
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="tied"):
        AutoConfigModel.from_pretrained(path)

    checkpoint["architecture"] = "GPTRForCausalLM"
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="architecture"):
        AutoConfigModel.from_pretrained(path, config=GPTConfig(
            vocab_size=17, n_layer=1, n_head=2, n_embd=16, block_size=8,
        ))
