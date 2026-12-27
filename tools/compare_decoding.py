"""Build or verify the complete paired report from compressed CPU trajectories (ADR-0028)."""
import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from statistics import fmean

import torch

from diffusion.binding import contrasts, FAMILIES
from diffusion.binding_control import comparison_data
from diffusion.binding_readout import grade
from diffusion.diagnose import DECODE_SEEDS
from diffusion.sft import noomo_tokenizer, support
from diffusion.uniform import _uniform_ids
from tools.trace_decoding import (ALL, DRAWS, FRESH, LOGS, SOURCE, SOURCE_SHA, SPLITS,
                                  archive, check_pair, part_path)
from tools.train_duration import CELLS, NEW


OUTPUT = SOURCE.parent / "binding-decoding-v1"
MODES = ("s1", "m1", "s8", "m8")
SETS = {"replay": DECODE_SEEDS, "fresh": FRESH}
FIRST_HELD = (270, 262, 0, 0, 0, 270, 0, 253, 0, 0, 13, 0)


def changes(seq):
    """Group IDs include the decoding draw. Count distinct losses and recoveries."""
    if len(seq) != 8:
        raise ValueError("Expected eight stages")
    lost, gained = [], []
    dropped, restored = set(), set()
    for earlier, later in zip(seq, seq[1:]):
        lost.append(len(earlier-later))
        gained.append(len(later-earlier))
        dropped.update(seq[0]-later)
        restored.update(dropped & later)
    return dict(correct=list(map(len, seq)), lost=lost, gained=gained, initial_lost=len(dropped),
                initial_recovered=len(restored), recovered_final=len(dropped & seq[-1]),
                stable=len(seq[0]-dropped))


def paired(a, b):
    return dict(gain=len(b-a), loss=len(a-b), both=len(a & b), net=len(b)-len(a))


def contrasts_2x2(hits):
    s1, m1, s8, m8 = (hits[m] for m in MODES)
    return dict(last8=paired(s8, m8), last1=paired(s1, m1), length_sample=paired(s1, s8),
                length_mode=paired(m1, m8), interaction=(len(m8)-len(s8))-(len(m1)-len(s1)))


def verdict(runs):
    if tuple((r["seed"], r["noise_seed"]) for r in runs) != ALL:
        raise ValueError("Expected ordered grid and three additional runs")
    result = {}
    for name in SETS:
        result[name] = {}
        for cohort, group in (("grid", runs[:len(CELLS)]), ("extra", runs[len(CELLS):])):
            totals = {}
            for m in MODES:
                rows = [r[name]["held"]["counts"][m] for r in group]
                if any(r["four_n"] != 270 or not 0 <= r["four"] <= 270 for r in rows):
                    raise ValueError("Wrong held denominator or count")
                passed = sum(r["four"] >= 244 for r in rows)
                totals[m] = dict(passed=passed, total=sum(r["four"] for r in rows),
                                 goal=passed >= 7 if cohort == "grid" else None)
            result[name][cohort] = totals
    primary = result["fresh"]["grid"]
    result["primary"] = primary["m8"]["total"] - primary["s8"]["total"]
    return result


def validate(row, cell, split, draw, run, n, allowed, pairs, old):
    if ((row["seed"], row["noise_seed"], row["split"], row["decode_seed"]) != (*cell, split, draw)
            or row["weights_sha256"] != run["final"]["weights_sha256"]):
        raise ValueError("Trace labels or weights differ")
    visible, hidden = row["visible"], row["hidden"]
    for path in (visible, hidden):
        if (len(path["1"]) != 1 or len(path["8"]) != 8
                or path["1"][0]["clean"] != path["1"][0]["mode"]
                or any(path["1"][0][k] != path["8"][0][k] for k in ("clean", "raw_p"))):
            raise ValueError("Invalid trajectory or unmatched first prediction")
        if not torch.allclose(torch.tensor(path["1"][0]["raw_p"], dtype=torch.float64),
                              torch.tensor(path["1"][0]["post_p"], dtype=torch.float64),
                              atol=2e-7, rtol=1e-5):
            raise ValueError("Different one-step target probabilities")
        for point in path["1"]+path["8"]:
            for k in ("clean", "sample", "mode"):
                ids = torch.tensor(point[k])
                if (ids.shape != (n, 2) or ids.dtype != torch.long or (ids < 0).any()
                        or (ids >= len(allowed)).any() or not allowed[ids].all()):
                    raise ValueError("Invalid token or incomplete trajectory")
            for k in ("raw_p", "post_p"):
                scores = torch.tensor(point[k], dtype=torch.float64)
                if scores.shape != (n, 2) or not ((scores >= 0) & (scores <= 1+1e-5)).all():
                    raise ValueError("Invalid probabilities")
    check_pair(visible, hidden, pairs, old)


def groups_for(rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if len(row.order) == 2:
            groups[tuple(sorted(zip(row.order, row.values)))].append(i)
    if not groups or any(len(g) != 4 for g in groups.values()):
        raise ValueError("Incomplete group")
    return list(groups.values())


def metrics(records, rows, expected):
    groups = groups_for(rows)
    two = [i for g in groups for i in g]

    def hits(path, field):
        return {(r["decode_seed"], j)
                for r in records for j, g in enumerate(groups)
                if all(r["visible"][path[0]][path[1]][field][i] == expected[i] for i in g)}

    outputs, counts = {}, {}
    for mode in MODES:
        length = mode[1]
        field = "sample" if mode[0] == "s" else "mode"
        pieces = []
        for record in records:
            path = record["visible"][length]
            first = [v[0] for v in path[0]["clean"]]
            pieces.append(grade(rows, expected, first, path[-1][field]))
        counts[mode] = {k: sum(p[k] for p in pieces) for k in pieces[0]}
        outputs[mode] = hits((length, -1), field)
        if len(outputs[mode]) != counts[mode]["four"]:
            raise ValueError("Independent group count differs")
    paths = {k: [hits(("8", i), k) for i in range(8)] for k in ("clean", "mode", "sample")}
    if paths["clean"][0] != outputs["m1"]:
        raise ValueError("Initial clean mode mismatch")
    path_metrics = {k: changes(v) for k, v in paths.items()}
    for name in ("raw_p", "post_p"):
        path_metrics[name] = [[fmean(r["visible"]["8"][i][name][j][pos]
                                      for r in records for j in two) for pos in (0, 1)] for i in range(8)]
    path_metrics["clean_to_mode"] = paired(paths["clean"][-1], outputs["m8"])
    path_metrics["first_to_final"] = paired(outputs["m1"], outputs["s8"])
    return dict(counts=counts, contrasts=contrasts_2x2(outputs), steps=path_metrics)


def summarize(lines):
    torch.set_num_threads(1)
    source, refs = archive()
    tok = noomo_tokenizer()
    allowed = support(tok)
    evaluation = comparison_data(tok)[1]
    noise = {d: _uniform_ids((len(FAMILIES), 2), allowed, torch.Generator().manual_seed(d)).tolist()
             for d in DRAWS}
    runs = []
    for cell, first in zip(ALL, FIRST_HELD, strict=True):
        run = source[cell]
        result = dict(seed=cell[0], noise_seed=cell[1], weights_sha256=run["final"]["weights_sha256"],
                      replay={}, fresh={})
        for split in SPLITS:
            rows, group = evaluation[split]
            expected = group.batch.tokens[:, -2:].tolist()
            pairs = contrasts(rows)["key"]
            for bucket, draws in SETS.items():
                batch = []
                for draw in draws:
                    row = json.loads(next(lines))
                    old = refs[(*cell, split, draw)] if bucket == "replay" else None
                    validate(row, cell, split, draw, run, len(rows), allowed, pairs, old)
                    if row["visible"]["noise"] != noise[draw]:
                        raise ValueError("Wrong initial noise")
                    batch.append(row)
                scores = metrics(batch, rows, expected)
                if bucket == "replay":
                    if scores["counts"]["s8"] != run["summary"][split]["counts"]:
                        raise ValueError("Original scores differ")
                    if split == "held" and scores["counts"]["m1"]["four"] != first:
                        raise ValueError("Original first argmax differs")
                result[bucket][split] = scores
        runs.append(result)
    if next(lines, None) is not None:
        raise ValueError("Unexpected additional trajectory")
    return dict(experiment="S06 Uniform terminal choices", source_sha256=SOURCE_SHA, draws=SETS,
                cell_grid=CELLS, additional=NEW, nfe={m: int(m[1]) for m in MODES},
                support=int(allowed.sum()), analysis=verdict(runs), runs=runs)


def publish(logs, output):
    # Concatenated gzip members retain one record stream per model. Score the exact bytes we publish.
    blob = b"".join(part_path(logs, cell).read_bytes() for cell in ALL)
    with gzip.GzipFile(fileobj=BytesIO(blob)) as f:
        report = summarize(f)
    output.mkdir()
    (output/"trials.jsonl.gz").write_bytes(blob)
    report["trials_sha256"] = sha256(blob).hexdigest()
    text = json.dumps(report, allow_nan=False, indent=2)+"\n"
    (output/"report.json").write_bytes(text.encode())
    return report["analysis"]


def verify(output):
    report = json.loads((output/"report.json").read_bytes())
    path = output/"trials.jsonl.gz"
    if sha256(path.read_bytes()).hexdigest() != report.pop("trials_sha256"):
        raise ValueError("Corrupt trials")
    with gzip.open(path, "rb") as f:
        actual = json.loads(json.dumps(summarize(f), allow_nan=False))
    if report != actual:
        raise ValueError("Metrics or design differ")
    return actual["analysis"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, default=LOGS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--verify", action="store_true", help="Recount from the published trials without weights")
    args = parser.parse_args()
    if args.verify:
        print(verify(args.output))
    else:
        if args.output.exists() or not args.output.parent.is_dir():
            parser.error("Expected a new output directory with existing parent")
        print(publish(args.logs, args.output))


if __name__ == "__main__":
    main()
