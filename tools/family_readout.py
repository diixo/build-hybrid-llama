"""Common reading and exact held group accounting for ADR-0030 and ADR-0031."""
from collections import Counter
import gzip
from hashlib import sha256
import json

import torch

from diffusion.binding import FAMILIES, contrasts
from diffusion.binding_experiment import _Window, decode
from diffusion.binding_readout import grade
from diffusion.binding_routing import QUESTION
from diffusion.continuous import sample_continuous
from diffusion.diagnose import REFERENCE_STEPS
from diffusion.real import _greedy
from tools.compare_decoding import OUTPUT as UNIFORM
from tools.trace_decoding import FRESH as DRAWS


def reveal(window, proposal, draws, k, mask):
    """A revealed ID remains fixed, including EOS. At k=1 there are no masks left."""
    return torch.where((window == mask) & (draws < 1/k), proposal, window)


class VectorWindow(_Window):
    def get_input_embeddings(self):
        return self.model.get_input_embeddings()


@torch.inference_mode()
def generate(model, name, prefix, valid, allowed, draw, *, transition=reveal):
    """No target arguments. Reuse the native triplet layout, not an RNG per prompt."""
    n = len(FAMILIES)
    if (model.training or name not in ("gptr", "uniform", "continuous", "masked")
            or (name == "gptr") != (draw is None) or valid.shape != prefix.shape
            or not len(prefix) or len(prefix) % n or prefix.size(1) != 18):
        raise ValueError("Expected complete triples of prefixes and a matching draw")
    if name == "gptr":
        return None, _greedy(model, prefix, valid, allowed, 2, fixed_width=True).tolist()
    if name == "uniform":
        result = decode(model, prefix, valid, seed=draw)
        return result["first"], result["sample"]
    first, final = [], []
    for j in range(0, len(prefix), n):
        p, v = prefix[j:j+n], valid[j:j+n]
        rng = torch.Generator().manual_seed(draw)
        wrap = VectorWindow(model)
        if name == "continuous":
            answer = sample_continuous(wrap, p, v, capacity=2, steps=REFERENCE_STEPS, generator=rng)
        else:
            mask = model.config.mask_token_id
            answer = p.new_full((n, 2), mask)
            attention = torch.cat((v, v.new_ones(answer.shape)), 1)
            for k in range(REFERENCE_STEPS, 0, -1):
                logits = wrap(torch.cat((p, answer), 1), attention).logits
                probs = logits.float().masked_fill(~model.allowed_tokens, -torch.inf).softmax(-1)
                proposed = torch.multinomial(probs.flatten(0, 1), 1, generator=rng).view_as(answer)
                answer = transition(answer, proposed, torch.rand(answer.shape, generator=rng), k, mask)
        first.extend(wrap.first.tolist())
        final.extend(answer.tolist())
    return first, final


def generate_records(model, name, batch, allowed, *, transition=reveal):
    p, v = batch.tokens[:, :-2], batch.valid[:, :-2]
    hidden = v.clone()
    hidden[:, QUESTION] = False
    records = []
    for draw in ([None] if name == "gptr" else DRAWS):
        first, final = generate(model, name, p, v, allowed, draw, transition=transition)
        a, b = generate(model, name, p, hidden, allowed, draw, transition=transition)
        records.append(dict(draw=draw, first=first, final=final, hidden_first=a, hidden_final=b))
    return records


def passed(count, total):
    if total <= 0 or not 0 <= count <= total:
        raise ValueError("Invalid group count")
    return count*10 > total*9


def score(name, records, rows, group, allowed):
    expected = group.batch.tokens[:, -2:].tolist()
    pairs = contrasts(rows)["key"]
    ar = name == "gptr"
    if [r["draw"] for r in records] != ([None] if ar else list(DRAWS)):
        raise ValueError("Incomplete draw panel")
    out = {}
    for field in ("first", "final"):
        totals = Counter()
        for idx, record in enumerate(records):
            prediction, hidden = record[field], record["hidden_"+field]
            if ar and field == "first":
                if prediction is not None or hidden is not None:
                    raise ValueError("No joint autoregressive first call")
                continue
            for seq in (prediction, hidden):
                t = torch.tensor(seq)
                if (t.shape != (len(rows), 2) or t.dtype != torch.long or (t < 0).any()
                        or (t >= len(allowed)).any() or not allowed[t].all()):
                    raise ValueError("Invalid output or incomplete prediction")
            if any(hidden[i] != hidden[j] for i, j in pairs):
                raise ValueError("Hidden question changed prediction")
            if name == "masked" and field == "first" and idx:
                if prediction != records[0]["first"] or hidden != records[0]["hidden_first"]:
                    raise ValueError("Fully masked first call must be deterministic")
                continue
            counts = grade(rows, expected, [p[0] for p in prediction], prediction)
            totals.update({k: counts[k] for k in ("single", "double", "two", "four", "eight",
                                                   "single_n", "double_n", "two_n", "four_n", "eight_n")})
        out[field] = dict(totals) if totals else None
    return out


def reference_records():
    """Read the actual trajectory tokens from the frozen predecessor, without fitting."""
    meta = json.loads((UNIFORM/"report.json").read_bytes())
    source = UNIFORM/"trials.jsonl.gz"
    if sha256(source.read_bytes()).hexdigest() != meta["trials_sha256"]:
        raise ValueError("Uniform reference digest differs")
    result = {r["weights_sha256"]: {"common": [], "held": []} for r in meta["runs"]}
    with gzip.open(source, "rb") as stream:
        for row in map(json.loads, stream):
            if row["decode_seed"] in DRAWS:
                v, h = row["visible"], row["hidden"]
                result[row["weights_sha256"]][row["split"]].append(dict(
                    draw=row["decode_seed"], first=v["1"][0]["clean"], final=v["8"][-1]["sample"],
                    hidden_first=h["1"][0]["clean"], hidden_final=h["8"][-1]["sample"]))
    return result
