"""Autoregressive training on the pre-shifted pairs from DataLoaderLite."""

from torch.nn import functional as F


def stream_loss(model, inputs, next_tokens):
    """Every position has a target, including the last one in each row."""
    if inputs.shape != next_tokens.shape:
        raise ValueError("Expected one next token for every input token")
    logits = model(input_ids=inputs).logits
    return F.cross_entropy(logits.flatten(0, 1), next_tokens.flatten())
