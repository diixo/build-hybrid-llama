"""Offline SFT examples for the gpt-noomo-32k tokenizer, template v1."""
import json
from pathlib import Path
from typing import NamedTuple

import torch

from .data import AnswerBatch, answer_batch
from .tiny import TOY


TOKENIZER = Path(__file__).resolve().parents[1] / "data/gpt-noomo-32k/tokenizer.json"
EOS = "<|endoftext|>"
PAD = "<|pad|>"
MEMORY_ORDERS = ("memory_first", "user_first")
# The requested task determines capacity before tokenizing the reference answer.
WINDOWS = {"memory": 2, "qa": 2, "ner": 24, "srl": 24}


class Group(NamedTuple):
    ids: tuple[str, ...]
    batch: AnswerBatch
    capacity: int


def noomo_tokenizer():
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    vocab = tokenizer.get_vocab()
    if (len(vocab) != 32266 or vocab.get(EOS) != 32256 or vocab.get(PAD) != 32257
            or "<|mask|>" in vocab):
        raise ValueError("Expected the original gpt-noomo-32k vocabulary")
    return tokenizer


def support(tokenizer):
    """Exclude padding and control tokens from both prediction and substitution."""
    allowed = torch.ones(tokenizer.get_vocab_size(), dtype=torch.bool)
    for index, token in tokenizer.get_added_tokens_decoder().items():
        if token.special and token.content != EOS:
            allowed[index] = False
    return allowed


def chat_batch(rows, tokenizer, *, capacity, block_size=128, memory_order="memory_first"):
    """Validate whole-string tokenization against the exact prefix/answer boundary."""
    if memory_order not in MEMORY_ORDERS:
        raise ValueError("Unknown memory order")
    allowed = support(tokenizer)
    prefixes, answers = [], []

    def field(value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Expected a nonempty text field")
        # ByteLevel uses add_prefix_space. Make one separator explicit in the template.
        text = " " + value
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if not allowed[ids].all() or tokenizer.token_to_id(EOS) in ids:
            raise ValueError("Control token inside a chat field")
        return text

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    for row in rows:
        memory = "<|memory|>" + field(row["memory"]) if row["memory"] else ""
        user = "<|user|>" + field(row["user"])
        fields = memory + user if memory_order == "memory_first" else user + memory
        prompt = EOS + fields + "<|assistant|>"
        reply = field(row["answer"])
        prefix, answer = encode(prompt), encode(reply)
        if (encode(prompt + reply) != prefix + answer
                or tokenizer.decode(prefix, skip_special_tokens=False) != prompt
                or tokenizer.decode(answer, skip_special_tokens=False) != reply):
            raise ValueError("Chat template or answer boundary did not round-trip")
        prefixes.append(prefix)
        answers.append(answer)
    return answer_batch(prefixes, answers, capacity=capacity, block_size=block_size,
                        pad=tokenizer.token_to_id(PAD), eos=tokenizer.token_to_id(EOS))


def toy_groups(tokenizer, *, memory_order="memory_first"):
    buckets = {}
    for line in TOY.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        buckets.setdefault(WINDOWS[row["task"]], []).append(row)
    groups = []
    for width, rows in buckets.items():
        batch = chat_batch(rows, tokenizer, capacity=width, memory_order=memory_order)
        groups.append(Group(tuple(r["id"] for r in rows), batch, width))
    ids = [key for group in groups for key in group.ids]
    if len(ids) != 8 or len(set(ids)) != 8:
        raise ValueError("Expected eight unique toy examples")
    return groups


def autoregressive_targets(batch, eos):
    """Include only the first EOS in the answer. BOS and EOS share an ID."""
    ends = (batch.eligible & batch.tokens.eq(eos)).long()
    return batch.eligible & ((ends.cumsum(1) - ends) == 0)


def grade(tokenizer, generated, expected):
    """Require a generated terminator. Ignore everything after that terminator."""
    eos = tokenizer.token_to_id(EOS)
    truncated = eos not in generated
    content = generated if truncated else generated[:generated.index(eos)]
    return {
        "text": tokenizer.decode(content, skip_special_tokens=False).removeprefix(" "),
        "exact": not truncated and content == expected[:expected.index(eos)],
        "empty": not content, "truncated": truncated,
    }
