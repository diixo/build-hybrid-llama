
import os
import torch
from torch.nn import functional as F
from transformers import PreTrainedTokenizerBase

from pathlib import Path
import json

from typing import List, Tuple


def read_jsonl(file_path: str | Path) -> Tuple[int, List[Tuple[int, str]]]:
    """Returns the count of non-empty records in a JSONL file."""

    count = 0
    errors: List[Tuple[int, str]] = []

    first_five = []

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path.resolve()}")

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)
                count += 1

                if count % 1000 == 0 and count > 0:
                    print(f"...{count} items...")

                if len(first_five) < 5:
                    first_five.append(record)
            except json.JSONDecodeError as error:
                errors.append((line_number, str(error)))

    if first_five:
        print("First five records:")
        for record in first_five:
            print(json.dumps(record, ensure_ascii=False, indent=2))
    return count, errors


def generate_text(prompt: str, model, tokenizer: PreTrainedTokenizerBase, device, device_type, ddp_rank):
    model.eval()
    num_return_sequences = 1
    max_length = 64
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    xgen = encoded["input_ids"].to(device)
    xgen = xgen.repeat(num_return_sequences, 1)
    sample_rng = torch.Generator(device=device)
    sample_rng.manual_seed(42 + ddp_rank)

    with torch.no_grad():
        while xgen.size(1) < max_length:
            # forward the model to get the logits
            with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                logits = model(xgen).logits # (B, T, vocab_size)
            # take the logits at the last position
            logits = logits[:, -1, :] # (B, vocab_size)
            # get the probabilities
            probs = F.softmax(logits, dim=-1)
            # do top-k sampling of 50 (huggingface pipeline default)
            # topk_probs here becomes (5, 50), topk_indices is (5, 50)
            topk_probs, topk_indices = torch.topk(probs, 50, dim=-1)
            # select a token from the top-k probabilities
            # note: multinomial does not demand the input to sum to 1
            ix = torch.multinomial(topk_probs, 1, generator=sample_rng) # (B, 1)
            # gather the corresponding indices
            xcol = torch.gather(topk_indices, -1, ix) # (B, 1)
            # append to the sequence
            xgen = torch.cat((xgen, xcol), dim=1)

    # print the generated text
    for i in range(num_return_sequences):
        tokens = xgen[i, :max_length].tolist()
        decoded = tokenizer.decode(tokens, skip_special_tokens=False)
        print(f"rank {ddp_rank} sample {i}: {decoded}")


def plot_loss(losses: dict[str, list] | list, x_label: str = "Steps", *, model_type: str | None = None):
    """Plot one loss curve per model, indexed from 1."""
    import matplotlib.pyplot as plt

    if not isinstance(losses, dict):
        # The original plot_loss(values, model_type) used the second argument as the model name.
        if model_type is None and x_label != "Steps":
            model_type, x_label = x_label, "Steps"
        losses = {"Training Loss": losses}

    plt.figure()
    for label, values in losses.items():
        marker = "o" if len(losses) == 1 or len(values) == 1 else None
        plt.plot(range(1, len(values) + 1), values, label=label, marker=marker)

    plt.xlabel(x_label)
    plt.ylabel("Loss")
    plt.title(f"Trained on: {model_type}" if model_type else "Training")
    plt.legend()
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()


def create_hf_llama(tokenizer):
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=len(tokenizer),
        hidden_size=768,
        intermediate_size=3072,
        num_hidden_layers=12,
        num_attention_heads=12,
        num_key_value_heads=12,
        max_position_embeddings=1024,
        rope_theta=10000.0,
        attention_bias=True,
        mlp_bias=False,
        hidden_act="silu",
        rms_norm_eps=1e-6,
        attention_dropout=0.0,
        tie_word_embeddings=True,
        use_cache=False,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )

    model = LlamaForCausalLM(config)
    params = sum(p.numel() for p in model.parameters())
    print("hf_llama.params:", params)
    return model


def create_hf_gptr(tokenizer):
    from modeling_gptr import GPTConfig, GPTRForCausalLM

    config = GPTConfig(
        model_type="gptr",
        vocab_size=len(tokenizer),
        n_embd=768,
        n_layer=12,
        n_head=12,
        block_size=1024,
        use_rope=True,
        rope_base=10000.0,
        attention_bias=True,
        mlp_bias=False,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    return GPTRForCausalLM(config)
