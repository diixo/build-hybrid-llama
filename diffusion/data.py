"""Build fixed-capacity answer windows from already tokenized examples."""
from typing import NamedTuple

import torch


class AnswerBatch(NamedTuple):
    tokens: torch.Tensor
    valid: torch.Tensor
    eligible: torch.Tensor


def answer_batch(prefixes, answers, *, capacity, block_size, pad, eos):
    """Left-pad prefixes and fill the fixed target window with answer plus EOS."""
    if not prefixes or len(prefixes) != len(answers) or pad == eos or capacity < 1:
        raise ValueError("Expected matching examples and distinct PAD and EOS")
    width = max(map(len, prefixes))
    if width + capacity > block_size:
        raise ValueError("Prefix and answer window exceed the context")
    tokens = torch.full((len(prefixes), width + capacity), pad, dtype=torch.long)
    tokens[:, width:] = eos
    for row, (prefix, answer) in enumerate(zip(prefixes, answers)):
        if not len(prefix) or pad in prefix or pad in answer or eos in answer:
            raise ValueError("Supply a prefix and content without structural padding or answer EOS")
        if len(answer) >= capacity:
            raise ValueError("Answer must fit with at least one EOS")
        tokens[row, width - len(prefix):width] = torch.as_tensor(prefix, dtype=torch.long)
        tokens[row, width:width + len(answer)] = torch.as_tensor(answer, dtype=torch.long)
    eligible = torch.zeros_like(tokens, dtype=torch.bool)
    eligible[:, width:] = True
    return AnswerBatch(tokens, tokens != pad, eligible)
