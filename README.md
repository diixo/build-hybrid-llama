# Diffusion Transformer

[Working plan](todo/SDLC_GPTR_DIFFUSION.md) · [Experiment log](docs/gptr-diffusion/STATUS.md)

Train three text denoisers and an autoregressive GPT-R control from scratch on the same prompts.
**Uniform Diffusion Transformer** is our reference for measuring stability across training runs.
It corrects random token substitutions. We also test masked and continuous diffusion on the same tasks.

| CLI name | Training target | Generation |
|---|---|---|
| `gptr` | Predict the next token from earlier tokens | Greedy, left to right |
| `masked_diffusion` | Restore hidden tokens at random mask rates | Reveal masked slots in stages |
| `uniform_diffusion` | Predict clean tokens from random replacements using GIDD or CE | Start with random IDs and revise the whole answer |
| `continuous_diffusion` | Predict clean tokens from noisy embeddings | Refine Gaussian noise in embedding space, then select tokens |

Only Masked adds a vocabulary entry. All three denoisers see the full prompt and the noisy
answer. GPT-R uses causal attention and shifts its training targets once. See the
[models](modeling_diffusion.py), [design and sources](docs/adr/0004-diffusion-variants.md)
and [development log](docs/gptr-diffusion/STATUS.md).

## What works so far

With **one fact** and new combinations of familiar questions and values,
Uniform with cross-entropy (CE) gave both exact answers in **176/180**
paired checks. GIDD scored 0/180 on the same [small grid](docs/adr/0011-memory-grid.md).
Both scored 0/180 with values absent from clean training data.

With **two facts** after 498 updates, supervising one head worked on
two of nine combinations of initial weights and training noise. They solved **263/270** and
**258/270** held groups, each requiring both questions in both fact orders.
In the seven other combinations the supervised model solved no groups
and answered fewer individual two-fact questions correctly than its CE
control. [The crossed experiment](#does-the-result-survive-new-training-noise)
shows that the effect is unstable on this synthetic template. Generalization
and any advantage over GPT-R remain open.

After 996 updates, [four of nine models](#what-changes-during-generation)
solved at least 244 of 270 groups at the first prediction. Two still
passed after eight sampled transitions. Our target is at least seven of nine.

[Survey notes and verified code](docs/gptr-diffusion/SURVEY-REVIEW-2026-12-27.md)
link the two literature lists to a [local PDF index](docs/gptr-diffusion/SURVEY-INDEX-2026-12-27.tsv).
The [repository review guide](docs/gptr-diffusion/REPOSITORY-REVIEW.md)
explains the local queue, rate limits, offline cache and stop command.

## Which earlier models still pass?

The [checkpoint index](docs/gptr-diffusion/S06-CHECKPOINTS.tsv) lists 120 distinct
saved states. We replayed seven reports on 18 earlier memory models and checked the
original criteria for 72 historical two-fact models. On the common two-fact test,
four historical states pass. They come from just **two** weight/noise pairs,
17/17 and 23/42, each measured at 498 and 996 updates. The same 12 Uniform states
at 996 updates also serve as controls for 30 newly trained models.

| Model at 996 updates | Exact four-question groups | Runs over 90% | Extra runs over 90% |
|---|---:|---:|---:|
| Uniform with field supervision | 966/2,430 | 2/9 | 0/3 |
| Masked | 631/2,430 | 0/9 | 0/3 |
| Masked with probabilistic remasking, same weights | 633/2,430 | 0/9 | 0/3 |
| Continuous | 2/2,430 | 0/9 | 0/3 |
| Autoregressive GPT-R | 0/162 | 0/3 | 0/3 |

Each group requires the right letter and EOS for both questions in both fact orders.
The denoisers use five shared decoding seeds and eight calls per answer. GPT-R uses
two greedy calls and has no training noise. The nine-run goal applies only to the
denoisers. Remasking repaired 34 groups and broke 32. No configuration reached
the target. These are repeated synthetic checks on a familiar split.

In a follow-up we trained two adapters per Masked checkpoint for 996 more
updates. Both [two-block students](docs/adr/0035-binding-forcing.md) matched
the teacher's **134/486** groups with two greedy calls. With eight sampling
calls each scored **622/2,430**, down from **631/2,430**. Increasing the
noise across blocks gave no group advantage over independent noise levels.

[Matched protocol](docs/adr/0030-binding-families.md) ·
[Original criteria](docs/adr/0031-binding-revisit.md) ·
[Remasking and order bound](docs/adr/0032-remasking.md) ·
[Exact gradient check](docs/adr/0034-exact-masking.md) ·
[Two-block distillation](docs/adr/0035-binding-forcing.md) ·
[Projects awaiting code review](docs/gptr-diffusion/COLLECTION-S06.md#какие-проекты-ещё-ждут-проверки-кода)

To recount from the committed journals without model weights, run these commands
from the repository root in the CPU environment.

```bash
python -B -m tools.verify_origins
python -B -m tools.compare_decoding --verify
python -B -m tools.revisit_binding --verify
python -B -m tools.compare_families --verify
python -B -m tools.compare_remask --verify
python -B -m tools.compare_forcing --verify
```

## Compare on CPU

With the CPU environment below, run from the repository root. The commands use local files
and a synthetic vocabulary. They do not download weights or write checkpoints.

```bash
python compare_diffusion.py --models gptr uniform_diffusion
python compare_diffusion.py --steps 500 --replicas 8 --decode-steps 8
```

The first command compares the two models for 100 updates. The second trains all four.
Each replica repeats the same four examples, drawing fresh noise for the denoisers.
For Masked, an attempt with no hidden tokens skips AdamW. The report separates
`updates` from `skipped_empty` and counts all attempted examples in `examples_seen`.
The JSON report counts an answer in `exact` only when both the word and EOS match.
The `answers` field stops at the first EOS. Use `generated_ids` to inspect the full window. EOS has ID 1. For denoisers,
`one_pass_exact` checks the greedy prediction before any refinement.
`content_ce` measures the first word at that first call. `nfe` counts forward calls
for the final generation batch. Training losses have different definitions.

This E0 comparison checks memorization on training examples. Sampled outputs can change
with the seed. Single timings include instrumentation and cannot establish a speed advantage.
The [experiment protocol](docs/gptr-diffusion/EXPERIMENTS.md) covers larger evaluations.

## Eight local examples with gpt-noomo-32k

The [working plan](todo/SDLC_GPTR_DIFFUSION.md) and [development log](docs/gptr-diffusion/STATUS.md)
live in this repository. The SDLC repository supplies the generic project template.
The [offline research instructions](todo/SDLC_GPTR_DIFFUSION.md#поиск-из-проекта-модели)
explain how to search a local PDF library and trace references to code.

The `toy8` mode compares GPT-R and Uniform on all eight prompts with the
[original vocabulary](data/gpt-noomo-32k/tokenizer.json). It loads local files only.
Run from the repository root with the CPU dependencies below.

```bash
python compare_diffusion.py --dataset toy8 --steps 2
python compare_diffusion.py --dataset toy8 --steps 500 --seeds 17 23 42 --microbatch-size 4 --decode-steps 8
```

Each update covers all eight examples. Memory and arithmetic get two positions,
JSON gets 24. The output lists exact answers by ID, empty answers, missing EOS and
network calls across both groups. Training counts include all updates. Content and
EOS counts describe one update. GPT-R uses teacher forcing for content CE. Uniform
starts from full noise for that measurement. Generation uses only the prompt.
See the [recorded results](docs/experiments/toy8-2026-12-26.json) and
[training protocol](docs/adr/0005-toy8.md). This is a memorization experiment.

To resume a single run, use a new file in an existing directory. Keep the same model,
seed and microbatch size. The step count includes previously completed updates.

```bash
python compare_diffusion.py --dataset toy8 --models uniform_diffusion --seed 17 --steps 10 --save toy8-local.pt
python compare_diffusion.py --dataset toy8 --models uniform_diffusion --seed 17 --steps 20 --resume toy8-local.pt
```

## Diagnose Uniform decoding on toy8

Run the [paired experiment](diffusion/diagnose.py) to compare 1, 4, 8 and 16 steps.
It reuses the same initial noise for every budget and freezes the model after training.
It also swaps the memory field while holding the question and noisy answer fixed.

```bash
python -m diffusion.diagnose --steps 2 --seeds 17 --decode-seeds 101 --summary
python -m diffusion.diagnose --summary
```

The first command checks the pipeline. The second trains three CPU models sequentially
for 500 updates each and evaluates five decoding seeds per model. Omit `--summary` for
individual answers. No checkpoints are written. See the
[protocol](docs/adr/0006-decoding.md), [results](docs/experiments/toy8-decoding-2026-12-26.json)
and [interpretation](docs/gptr-diffusion/STATUS.md).

## Does moving the fact closer to the answer help?

The [memory-order experiment](diffusion/memory_order.py) trains Uniform on the same
eight examples with the fact either before the question (`memory_first`, the default)
or after it (`user_first`). It evaluates both prompt orders on each frozen model.
From the repository root, run the first command to create any missing checkpoints
and the second to repeat the evaluation without training.

```bash
python -m diffusion.memory_order --train-missing
python -m diffusion.memory_order
```

The six local checkpoints use about 198 MiB in `train_products/toy8-layout/`.
Each contains 500 updates for one order and training seed. Use a separate
`--checkpoint-dir` for a different training budget. Both commands print a summary.
Add `--output train_products/replay.json` to keep individual answers in a new file.
An existing output file or incompatible checkpoint stops the run.

In the [recorded run](docs/experiments/toy8-memory-order-2026-12-26.json), the first
predicted token stayed the same when the fact changed in all 60 paired checks per
configuration. After eight steps, the default gave 54 exact answers out of 120.
Training and evaluating with the question first gave 46. These counts come from
repeated prompts seen during training. See the [protocol](docs/adr/0007-memory-order.md)
and [results by task](docs/gptr-diffusion/STATUS.md).

## Does shared noise during training help the model use a fact?

The [paired noise test](diffusion/memory_noise.py) keeps the fact before the question.
For each pair of different facts it compares independent corruption with a shared
noise level, replacement positions and random IDs. Each row keeps its own target.
Arithmetic and JSON examples receive the same draws in both experiments.

```bash
python -m diffusion.memory_noise --train-missing
python -m diffusion.memory_noise
```

The first command reuses `memory_first-*.pt` and trains any missing models, including
three `paired_noise-*.pt` files (about 99 MiB total), in `train_products/toy8-layout/`.
The second only evaluates saved weights. Add `--output train_products/noise.json`
to write a new report with predictions for each seed.

For the question about a box code, success requires answering 4 when the code is 4
and 7 when the code is 7, starting from the same random answer. Both training modes
scored 0/60 across the two memory pairs at the first prediction and after eight steps.
Independent noise remains the default. See the [protocol](docs/adr/0008-paired-noise.md)
and [per-seed results](docs/experiments/toy8-memory-noise-2026-12-26.json).

## What changes when Uniform uses cross-entropy?

The [loss comparison](diffusion/memory_loss.py) changes the objective while keeping
the same inputs, noise draws, initialization and eight-step sampler. The CE variant
predicts the clean token at each position of the noisy answer, including EOS. There
is no next-token shift. Each example has equal weight.

```bash
python -m diffusion.memory_loss --train-missing
python -m diffusion.memory_loss
```

The first command trains any missing checkpoints. It reuses `memory_first-*.pt` for
GIDD and stores three `denoise_ce-*.pt` files (about 99 MiB) for CE in
`train_products/toy8-layout/`. The second command evaluates saved weights only.
Use `--output train_products/loss.json` with a new filename for a full report.

| Objective | Exact answers after eight steps | Both facts correct at the same noise | Matching JSON fields |
|---|---:|---:|---:|
| GIDD | 54/120 | 0/60 | 0/30 |
| Cross-entropy | 99/120 | 44/60 | 19/30 |

These are repeated evaluations on eight training examples. With CE, training seed
17 still failed all ten paired box-code checks. Seeds 23 and 42 each passed nine.
GIDD remains the baseline for broader comparisons. See the
[protocol](docs/adr/0009-uniform-ce.md) and [predictions by seed](docs/experiments/toy8-memory-loss-2026-12-26.json).

## Does the model read new facts or recall familiar answers?

Run the [frozen transfer checks](diffusion/memory_transfer.py) after creating the six
checkpoints above. They read the exact weights recorded in the loss comparison.
A missing checkpoint or a different reference prediction stops the comparison.
No training runs during either command.

```bash
python -m diffusion.memory_transfer
python -m diffusion.memory_transfer --known-digits
```

In two separate prompts, the model sees the same question with a different fact
and the same initial noise.
A pair counts only when both generated answers match their targets and end with EOS.

| Memory condition | GIDD, correct pairs | CE, correct pairs |
|---|---:|---:|
| Original facts and questions | 0/60 | 44/60 |
| New values, original questions, two sets combined | 0/120 | 0/120 |
| Original values, reworded questions of equal length | 0/60 | 28/60 |
| Original values, shorter reworded questions | 0/60 | 0/60 |

The [additional control](docs/experiments/toy8-known-digits-2026-12-26.json) used
5 and 6 as box codes. Both had appeared in arithmetic answers. Both models scored
0/30 pairs in this new role. CE learned some associations on toy8, with limited
transfer across wordings and no successful pairs for new values. These are repeated
measurements on a few prompts. See the [protocol](docs/adr/0010-memory-transfer.md)
and [per-seed results](docs/experiments/toy8-transfer-2026-12-26.json).

## Can Uniform combine familiar questions and values?

The [balanced dialogue experiment](docs/adr/0011-memory-grid.md) holds out entire
pairs before training. It uses 24 training dialogues and three probes of 12 dialogues
each. The first two commands inspect the split. The third trains missing checkpoints
in `train_products/memory-grid-v1/`. The last one replays them without training.

```bash
python -m diffusion.memory_grid
python -m diffusion.memory_grid --split combinations
python -m diffusion.grid_experiment --train-missing
python -m diffusion.grid_experiment
```

A pair succeeds only if **both answers match exactly and include EOS** when the
fact changes and the random draws stay fixed. Each held-out score covers six groups,
two sampling slots, three training seeds and five decoding seeds.

| Paired checks after eight steps | GIDD | Cross-entropy |
|---|---:|---:|
| Training dialogues | 0/360 | 338/360 |
| New combinations of familiar questions and values | 0/180 | 176/180 |
| Familiar values with reordered questions | 0/180 | 157/180 |
| Values absent from clean training data | 0/180 | 0/180 |

CE combined familiar elements in this small experiment. On the unseen values,
each of the six models predicted a familiar training value followed by EOS in
all 60 initial attempts, for 180 attempts per objective. Each prompt in this grid
contains a single fact. The next experiment adds a second fact.

See the [per-seed results](docs/experiments/memory-grid-2026-12-26.json) and
[review of earlier experiments](docs/gptr-diffusion/RECHECK-2026-12-26.md).
After the toy8 loss comparison, `python -m tools.audit_ce_bridge` runs a separate
[CE sampling check](docs/experiments/toy8-ce-bridge-2026-12-26.json) on frozen weights.

## Can the model select a fact by key?

With one fact, the model can copy the only value in the prompt. With two facts
such as `A = I. B = K.`, it must answer `I` for `Код A?` and `K` for `Код B?`.
The [protocol](docs/adr/0012-binding.md) fixes the [prompts and answers](docs/experiments/binding-v1.jsonl)
before training. Each model saw 12 one-fact and 24 two-fact prompts. Each
held-out set has 120 prompts. We trained three models per objective for 500
updates each and used five decoding seeds on each model.

```powershell
python -m diffusion.binding
python -m diffusion.binding_experiment --train-missing
python -m diffusion.binding_experiment
```

The first command checks the dataset. The second trains missing models on CPU
and evaluates all six. The checkpoints take about 215 MiB under
`train_products/binding-v1/`. The third command repeats evaluation from those
checkpoints. Append `--output train_products/binding-replay` to the third
command to save a report and raw predictions in a new directory.

Each score counts **pairs with both answers correct**, including EOS, after
eight steps. For copying we change the only value. For selection we keep
both facts fixed and change the key in the question.

| Prompts | Copy · GIDD | Copy · CE | Select · GIDD | Select · CE |
|---|---:|---:|---:|---:|
| Training | 0/90 | 88/90 | 0/180 | 0/180 |
| New combinations of familiar values | 0/180 | 92/180 | 0/720 | 0/720 |
| Training keys used as values | 0/180 | 0/180 | 0/720 | 0/720 |
| Values absent from clean training | 0/180 | 0/180 | 0/720 | 0/720 |

On new combinations, CE got 217 of 360 individual one-fact answers right.
In 322 of the 720 selection pairs, CE could copy both constituent facts
separately with the same noise. When shown together, both questions received
the same wrong answer in all 322 pairs. GIDD had no qualifying pairs.
For each objective, none of the 1,440 two-fact answers on new combinations
matched either value in the prompt. This leaves open whether the second
fact disrupts copying, selection, or both. On training prompts, the models
for each objective gave the same answer to both questions in every pair,
so exactly 180 of 360 answers were correct.

These counts include repeated prompts. Each key family always saw the same
two possible values in training. The next experiment varies those pairs. See the [results by seed](docs/experiments/binding-2026-12-26/report.json)
and [raw token IDs](docs/experiments/binding-2026-12-26/trials.jsonl).

## Does varying the training pairs help?

[ADR-0013](docs/adr/0013-binding-probabilities.md) defines the mathematical
checks, the data intervention and the subsequent layer analysis.

We replayed the six reference models on all 11,880 windows. On new combinations,
CE assigned the correct letter a mean probability of 60.765% in isolation
and 0.118% alongside a second fact. These are first-position predictions
before sampling. The [probability audit](docs/experiments/binding-probabilities-v1.json)
separates the cost of losing mass on both values from the cost of selecting
between them.

We then trained 12 new models for 498 updates each. In one arm the same
two values always accompanied each key family. In the other, each family
saw six different pairs. We held nine value pairs out of both schedules.

| Objective and schedule | Exact two-fact answers | Both questions correct |
|---|---:|---:|
| CE, fixed | 543/3,240 | 0/1,620 |
| CE, varied | 1,482/3,240 | 4/1,620 |
| GIDD, fixed | 540/3,240 | 0/1,620 |
| GIDD, varied | 542/3,240 | 0/1,620 |

With varied pairs, CE returned one of the supplied values with EOS on
2,967/3,240 questions. It still returned identical answers in 1,603/1,620
pairs. The varied arm also saw more distinct prompts and all the individual
facts. This comparison cannot isolate which change helped copying.
The [layer check](docs/experiments/binding-schedule-v1/path.json) shows that
the question affects the answer state in both blocks. That sensitivity alone
does not establish correct selection.

Run the first command with the six matched checkpoints from the previous
section. It checks the original archive and stops on any difference. The
remaining commands run the separate schedule comparison from scratch or
reuse its matching checkpoints. All outputs stay local.

```powershell
python -m tools.audit_binding --output train_products/binding-check.json
python -m diffusion.binding_schedule
python -m diffusion.binding_schedule --fit-seed 17
python -m diffusion.binding_schedule --fit-seed 23
python -m diffusion.binding_schedule --fit-seed 42
python -m diffusion.binding_schedule --output train_products/schedule-check
python -m tools.audit_binding_path --output train_products/question-check.json
```

Use unused output paths. The last command checks the **committed**
[schedule archive](docs/experiments/binding-schedule-v1/report.json)
and [token IDs](docs/experiments/binding-schedule-v1/trials.jsonl) against
the 12 local checkpoints. For a fresh checkout that only runs the schedule
comparison, skip the first command. The [working plan](todo/SDLC_GPTR_DIFFUSION.md#условия-перехода-к-gpu)
keeps diffusion experiments on CPU while the selection problem remains open.

## Does the question select the right fact?

Give the model `A = G, B = I`. Ask for A, then B. Present the same
facts in reverse order and repeat the questions. A pass requires
`G, I, G, I`, each followed by EOS. Swapping the assignments gives
a second group of four. This catches a model that always answers G for A.

In the [matched CPU experiment](docs/adr/0014-gptr-binding.md), both schedules
show all 36 single facts equally often. The matched schedule repeats 72
two-fact prompts. The varied schedule visits 144 different prompts per cycle.
GPT-R and the two Uniform objectives share the same examples within each
schedule, initial weights per seed and 498 updates. GPT-R decodes greedily
once. Uniform uses five noise streams with eight transitions each.

None of the 18 models passed a group of four, even on the shared training
prompts. In the varied condition GPT-R copied 108/108 single facts, then
gave identical answers in 324/324 question pairs on unseen combinations.
CE answered both questions correctly in 4/1,620 pairs and GIDD in 0/1,620.
Across both schedules and splits, changing the question left the ranking of
the two supplied letters unchanged in 9,476/9,504 question pairs at the first call. These counts
include repeated measurements on the same weights. They describe this CPU pilot.

Run from the repository root. Each fit command trains missing checkpoints
and checks the others. The comparison verifies the overlapping predictions
against the previous archive before writing to a new directory. Exact replay
requires a matching tokenizer, training environment and checkpoint hashes.

```powershell
python -m diffusion.binding_control
python -m diffusion.binding_control --fit-seed 17
python -m diffusion.binding_control --fit-seed 23
python -m diffusion.binding_control --fit-seed 42
python -m tools.compare_binding --workers 3 --output train_products/gptr-check
```

To inspect the result without training, use the [per-seed report](docs/experiments/binding-gptr-v1/report.json)
and [token IDs and margins](docs/experiments/binding-gptr-v1/trials.jsonl).
The [short calculation](docs/adr/0014-gptr-binding.md#граница-для-усиления-ответа-на-вопрос)
checks what removing the preference for one letter could achieve at the first call.

## Does a penalty for choosing the other value help?

With `A = G, B = I` and a question about A, [the experiment](docs/adr/0015-binding-choice.md)
adds a training penalty when I scores above G. It also penalizes near ties.
The term is zero for single facts and EOS. Both models generate from the
same full vocabulary without receiving a list of candidates.

We trained six models from scratch on CPU. The three zero-weight controls
reproduced the previous CE weights and all 30 prediction records.
On the nine held-out value combinations, adding the penalty increased
correct first-call pairs from 6 to 9 out of 1,620. Only one of those nine
pairs still had both letters on top at the second call. Full answers with
EOS fell from 4 to 2 pairs. The two runs passed different pairs.
Neither passed a four-question group, even on shared training prompts.

We keep ordinary CE as the reference. The [per-seed results](docs/experiments/binding-choice-v1/report.json)
and [raw predictions](docs/experiments/binding-choice-v1/trials.jsonl)
show how copy accuracy and letter preferences changed.
To reproduce, run the commands below in the original CPU environment.
Each fit command trains missing models and verifies existing checkpoints
in `train_products/binding-choice-v1`. Use an unused output directory.

```powershell
python -m tools.compare_choice --fit-seed 17
python -m tools.compare_choice --fit-seed 23
python -m tools.compare_choice --fit-seed 42
python -m tools.compare_choice --workers 3 --output train_products/choice-check
```

The [eight-call replay](docs/adr/0015-binding-choice.md#что-случилось-после-первого-вызова)
uses the saved checkpoints and the committed traces.

## Does Uniform follow the question once a letter appears?

Suppose the facts are A = G and B = I. We ask about A and B separately.
If both answer windows already show G, the right first letters are still
G and I. In [a controlled test](docs/adr/0016-binding-observation.md)
we put each fact letter in turn into both windows. All six frozen models
copied that letter for both questions, even before the reverse transition.
This also happened with EOS in the second position.

In ordinary eight-step generation we looked for the first time both
questions shared the same two-token window starting with a fact letter.
We then replaced only that letter with the original noise token and
read the network once more for both questions.

| Held-out combinations | Shared window | Wrong answer fixed | Both answers now correct |
|---|---:|---:|---:|
| CE | 1,179 / 1,620 | 191 / 1,179 | 1 / 1,179 |
| CE + choice penalty | 1,098 / 1,620 | 199 / 1,098 | 4 / 1,098 |

With CE, 190 of the 191 apparent repairs simply moved the mistake to the
other question. The original samples kept the wrong letter through the
last step. We did not continue sampling from the edited windows.

With the six checkpoints from the previous section, reproduce the
[recorded trajectories](docs/experiments/binding-observation-v1/trials.jsonl)
into a fresh directory and compare the [per-seed results](docs/experiments/binding-observation-v1/report.json).
The audit reads existing weights and fails if any are missing.

```powershell
python -m tools.audit_observation --workers 3 --output train_products/observation-check
```

## What happens before either answer contains a fact letter?

In the same two-question test, we now stop at the first transition
where either answer starts with G or I. We inspect the network just
before the draw. When both input windows match, only the question key
differs between prompts.

| Held-out combinations | Pairs with a first entry | Matching inputs at entry | Network favored the same letter on matching inputs |
|---|---:|---:|---:|
| CE | 1,488 / 1,620 | 1,483 / 1,488 | 1,466 / 1,483 |
| CE + choice penalty | 1,382 / 1,620 | 1,380 / 1,382 | 1,364 / 1,380 |

The common preference was already present before a fact letter appeared.
The [reverse transition](diffusion/onset.py) preserved the relative order
of the two candidates. Sampling sometimes picked the less likely one.
Across both objectives, all six pairs that ended with two correct answers
started with the same network favorite for both questions at first entry.

[ADR-0017](docs/adr/0017-binding-onset.md) includes a short check of those
six cases using only the [archived predictions](docs/experiments/binding-onset-v1/trials.jsonl).
To reproduce the [measurements](docs/experiments/binding-onset-v1/report.json)
from the six frozen checkpoints, run the command below with a fresh output
directory. It checks every draw against the original eight-step paths.

```powershell
python -m tools.audit_onset --workers 3 --output train_products/onset-check
```

## Does the model follow the letter, the position or the question?

Start with A = I and B = G. Ask about A and B. Then reverse the order of
the facts, swap which key holds each letter and try both changes together.
The [eight-prefix test](docs/adr/0018-binding-factors.md) holds the same
partially generated window fixed throughout. We measure the logit of G
minus that of I, even when I is the correct answer.

| Held-out combinations | Always the same letter | Always the first fact | Always the second fact | Other | All eight correct |
|---|---:|---:|---:|---:|---:|
| CE | 947 | 39 | 501 | 41 | 0 / 1,528 |
| CE + choice penalty | 696 | 625 | 217 | 46 | 0 / 1,584 |

The first four columns classify the relative ranking of the two letters
across all eight prompts. Each case uses a distinct model, key family,
letter pair and input window. The same letter dominated in some models,
the position of the letter in others. Subtracting both effects from the
measured logit gaps yielded no correct eight-prompt group. This diagnostic
leaves generation unchanged.

The [per-seed results](docs/experiments/binding-factors-v1/report.json)
separate initial windows from those seen only later. The [recorded logit gaps
and source rows](docs/experiments/binding-factors-v1/trials.jsonl) allow
the table to be checked without weights. For a full replay, use the same
six checkpoints and an unused output directory.

```powershell
python -m tools.audit_factors --workers 3 --output train_products/factors-check
```

## Does the output projection lose the binding signal?

We replayed the eight prompts above and recorded the vector at the first
answer position. The **binding contrast** measures how the effect of
changing the question changes when the two keys exchange their letters.
The **position contrast** measures the effect of putting the alphabetically
earlier letter first. Each comparison averages over the other conditions.

| Frozen models | Binding length relative to position after block 2 | After RMSNorm | Relative alignment after RMSNorm |
|---|---:|---:|---:|
| CE | 0.0247%–0.0658% | 0.0243%–0.0895% | 0.945–1.238 |
| CE + choice penalty | 0.0088%–0.1253% | 0.0083%–0.1173% | 0.982–1.167 |

Ranges cover three seeds per objective, with 135 matched initial held
cases per seed. Length is the root mean square of the vector norms.
Alignment compares the weighted RMS cosines with the difference of the
two letter weight vectors. A ratio near one means comparable alignment
in magnitude. The sign still matters. Of the 810 binding coefficients,
409 favored the correct relation beyond the numerical tolerance, 281
opposed it and 120 were within tolerance.

The binding contrast was already small at the second block. Even giving
it the best possible direction separately in each case, with its length
and the seven other logit coefficients fixed, would solve zero of the
4,023 eight-prompt cases. A different output layer could change several
coefficients at once. This bound applies only to the isolated change.

[ADR-0019](docs/adr/0019-binding-signal.md) includes the derivation and
a Python check of the [summary](docs/experiments/binding-signal-v1/report.json)
and [per-case measurements](docs/experiments/binding-signal-v1/trials.jsonl)
without weights. To repeat the forward passes on CPU, use the six
checkpoints above and a fresh output directory.

```powershell
python -m tools.audit_signal --workers 3 --output train_products/signal-check
```

## Can the second block select the right position?

Consider two facts, A = red and B = blue, with single letters used in the
actual test. Changing the question from A to B should change the answer.
We checked whether an attention head at the first answer position also
changes its preference between the two value positions.

On the initial held inputs, one head placed **99.94%** of its attention
on the two letters on average. It preferred the correct letter for both
questions in **0/540** pairs. Across all six models and both heads, only
4/6,480 head and question-pair checks passed the margin of 0.00002.
Five passed with a strict sign check alone. These are attention checks.
They do not measure generated answers or prove a causal mechanism.

The question and assignment interaction was already small in the individual
projected contributions. Summing over positions and heads did not cause a
further tenfold drop relative to the position effect on any seed.
[ADR-0020](docs/adr/0020-binding-attention.md) derives the decomposition
and checks the [measurements](docs/experiments/binding-attention-v1/report.json).

## Does changing the reverse transition help?

We tested a mixture of separately normalized posteriors on the same
six frozen models and random draws. Each paired answer must include EOS.

| Held inputs, three training seeds | CE | CE with mixture | CE + choice | CE + choice with mixture |
|---|---:|---:|---:|---:|
| One fact, exact answers / 540 | 530 | 519 | 518 | 508 |
| Two facts, both questions / 1,620 | 4 | 3 | 2 | 1 |
| Both questions in both orders / 810 | 0 | 0 | 0 | 0 |

The change gained no new successful pairs. We retain the original sampler.
A difference of one pair per objective does not establish a general
ranking. [ADR-0021](docs/adr/0021-binding-bridge.md) checks the
[paired results](docs/experiments/binding-bridge-v1/report.json) against
the original trajectories. Both ADRs include checks without checkpoints.
To repeat the model runs on CPU, use the same six local checkpoints and
fresh output directories.

```powershell
python -B -m tools.audit_attention --workers 3 --output train_products/attention-check
python -B -m tools.audit_binding_bridge --workers 3 --output train_products/bridge-check
```

## Can supervising one attention head teach fact selection?

Try the example from the [trial log](docs/experiments/binding-routing-v1/trials.jsonl)
with training seed 17, sampling stream 101 and the held split. Ask
`Код A?` and `Код B?` separately after each prompt. Only the key changes.
Each cell gives the two generated letters in question order. All the
answers in this example also ended with EOS.

| Memory | Expected | CE | CE + attention supervision |
|---|---|---|---|
| A = G. B = I. | G, I | I, I | G, I |
| B = I. A = G. | G, I | I, I | G, I |
| A = I. B = G. | I, G | I, I | I, G |
| B = G. A = I. | I, G | I, I | I, G |

During training we use the visible question key to identify the requested
field. For prompts with two facts we [add a loss](diffusion/binding_routing.py)
on the attention scores of one fixed head in the second block. It favors
the requested value over the other value. Generation still starts from
noise, uses the full allowed vocabulary and receives no field labels.

| Training seed | One fact, CE to supervised / 180 | Common groups / 90 | Held groups / 270 | Held groups with both assignments / 135 |
|---|---:|---:|---:|---:|
| 17 | 178 → 178 | 0 → 88 | 0 → 263 | 0 → 131 |
| 23 | 174 → 176 | 0 → 0 | 0 → 0 | 0 → 0 |
| 42 | 178 → 176 | 0 → 0 | 0 → 0 | 0 → 0 |

Each arrow compares CE with the supervised objective. One group needs
four exact answers including EOS. Exchanging the values doubles this to
eight. Held combines familiar letters in nine pairs absent from training.
These prompts have already informed several experiments.

The [prespecified test](docs/adr/0022-binding-routing.md) required gains
on both splits and no loss on single facts for **every** seed. Two seeds
showed no gain and seed 42 lost two single answers. We keep the CE control.
The [report](docs/experiments/binding-routing-v1/report.json) includes
the per-family and per-stream results. Use the check in the ADR to verify
the counts offline without weights. To reproduce the six models on CPU
in the original environment, use a clean checkout and a fresh output path.

```powershell
$env:CUDA_VISIBLE_DEVICES = ""
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
foreach ($seed in 17, 23, 42) {
    python -B -m tools.compare_routing --fit-seed $seed
    if ($LASTEXITCODE) { throw "Training or control check failed for $seed" }
}
python -B -m tools.compare_routing --workers 3 --output train_products/routing-check
```

## Does the result survive new training noise?

We reused the three diagonal pairs above and trained six new pairs on CPU.
Rows fix the initial weights. Columns fix all token corruptions during training.
Each entry counts complete held groups out of 270 for the supervised model.
Plain CE scored zero in every cell.

| Weights / noise | 17 | 23 | 42 |
|---|---:|---:|---:|
| 17 | **263** | 0 | 0 |
| 23 | 0 | 0 | **258** |
| 42 | 0 | 0 | 0 |

Keeping only the initial weights or only the corruption stream of the
original 17/17 run failed to preserve the result. One new pair, 23/42,
passed both criteria. It solved 126/135 held groups when we also swapped
the two values. The same head preferred the correct field in both
questions in 540/540 pairs, even though the two fields received only
28.53% of its attention on average.

We also checked whether a smaller **AdamW** learning rate would help.
For the three pairs chosen before evaluation, the held scores changed
from 0, 258, 0 to 0, 0, 0. Single-fact answers fell from 523/540 to
245/540 when the constant rate changed from 0.001 to 0.0003. The result
applies to 498 updates. It leaves longer schedules and other optimizers
untested. We retain the original learning rate and the plain CE control.

[ADR-0023](docs/adr/0023-binding-cross.md) includes the full table,
the decomposition and an [offline check](docs/adr/0023-binding-cross.md#проверка-журналов)
of both experiments without checkpoints. [ADR-0024](docs/adr/0024-binding-step.md)
specifies the step-size test. See the [paper and code review](docs/gptr-diffusion/OPTIMIZER-REVIEW-2026-12-27.md)
for source revisions and limits. To reproduce both in the original CPU
environment, use a clean checkout and fresh output paths.

```powershell
$env:CUDA_VISIBLE_DEVICES = ""
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python -B -m tools.cross_routing --workers 3 --fit-missing
python -B -m tools.cross_routing --workers 3 --output train_products/cross-check
python -B -m tools.compare_step --workers 3 --fit-missing
python -B -m tools.compare_step --workers 3 --output train_products/step-check
```

## When did the model start selecting the right field?

We replayed all nine supervised AdamW runs. Every final weight digest
matched. Across 14 probes on familiar examples, 17/17 first reached
9 of 90 complete groups at update 300 and 23/42 at update 360.
Both kept that level through update 498. Each of the other seven
runs completed at most one group at any probe. The two successful
runs showed larger key-matrix updates between steps 240 and 360.
We identified this interval after seeing the curves. Causality remains open.

In a paired CPU pilot, we used Muon for hidden matrices and kept the
shared token matrix and vectors on AdamW. The hybrid improved individual
two-fact answers in all seven previously unsuccessful settings. It
completed zero held groups in all nine settings, including the two
previously successful ones. We keep AdamW at 0.001 as the control.
The pilot tested one fixed configuration per method.

Doubling the supervised AdamW run to 996 updates brought two more
models above the familiar-task threshold. On held combinations, those
models went from zero to 225 and 214 complete groups out of 270.
The two previous leaders reached 270/270 each. **Only 2 of 9 runs
passed the held threshold of 244/270**, short of the target of seven.
None of three fresh seed pairs passed.

### What changes during generation?

We kept all 12 models frozen and replayed the original draws. The table
uses five new random streams on the same prompts. A group requires both
questions in both fact orders, including the end token. The last action
uses the reverse distribution. The two eight-call settings share their
first seven samples.

| Network calls per answer | Final action | Held groups out of 2,430 | Runs passing out of 9 |
|---:|---|---:|---:|
| 1 | Sample | 991 | 2 |
| 1 | Most likely | 1,056 | 4 |
| 8 | Sample | 966 | 2 |
| 8 | Most likely | 976 | 2 |

Changing only the eighth action gained 11 groups and lost one.
**None of the four settings cleared the target of seven runs.**
The three additional seed pairs all missed the threshold in every setting.

For the two models with weights/noise seeds
17/23 and 42/23, the network's own top predictions fell from 263 and 253
correct groups to 229 and 217 before the final action. For 42/23 the
reverse mode then lost another 11 groups by keeping an incorrect input
letter. Five other models already scored zero groups on the first call.
We keep the default sampler. These are repeated measurements on a
synthetic template.

Verify both reports from the saved token IDs and diagnostic summaries
without training or loading model weights.

```bash
python -B -m tools.compare_decoding --verify
python -B -m tools.diagnose_decoding --verify
```

- [Decoding protocol, step-by-step counts and reproduction](docs/adr/0028-binding-decoding.md)
- [First-call gradients and contributions by position](docs/adr/0029-binding-paths.md)
- [Training trajectories, gradient norms and reproduction](docs/adr/0025-binding-trajectory.md)
- [Split Muon protocol, all nine results and offline verification](docs/adr/0026-binding-muon.md)
- [Duration results, key updates and offline checks](docs/adr/0027-binding-duration.md)
- [Local repository map and source review](docs/gptr-diffusion/COLLECTION-S06.md).
  From the model checkout, run `python -B -m tools.repo_evidence --library C:/git/sdlc/.arxiv`
  with the local index and README queue. Open `.arxiv/repo-review/evidence.html`
  to filter by topic, paper, review status or verified code.
- [Download and unpack the local repository list](docs/adr/0036-source-archives.md).
  Run `python -B -m tools.repo_archives resume --archives-only` to collect
  ZIPs with up to four concurrent downloads. Check `.arxiv/repos/index.tsv`
  for the URL, ZIP, source folder, revision and status. Extraction waits for
  the entire list of ZIPs. Archives and snapshots stay outside Git.

## Original masked smoke test

Run the original fixed-mask check separately from the repository root.
The demo uses a synthetic vocabulary, two Transformer layers,
two attention heads and 136,064 parameters. It needs no network access, model weights
or GPU.

```bash
python -m diffusion.tiny
python -m diffusion.tiny --manual
```

Both commands train from scratch for 100 CPU updates. The [four memory prompts](docs/gptr-diffusion/templates/toy.jsonl)
have a two-token window. The model sees two masks and predicts the answer and EOS in a
single pass. The JSON report passes if all four pairs match and cross entropy on the
answer tokens drops by at least 80%. This check measures memorization. Use the comparison above for iterative generation and GPT-R.

Use `--save PATH` to write a new local training checkpoint and `--resume PATH --steps 150`
to continue to 150 total updates. Select the same attention backend both times.
The demo refuses to overwrite checkpoints. Keep local artifacts under `train_products/`.

## Acknowledgements

We thank the authors whose work shaped these models and experiments. Each arXiv
ID links to our notes and the relevant pages in the [local PDF library](todo/SDLC_GPTR_DIFFUSION.md#поиск-из-проекта-модели).

| Paper and version | How it helped | Related implementation or project |
|---|---|---|
| von Rütte et al., *Generalized Interpolating Discrete Diffusion* [2503.04482v2](docs/adr/0004-diffusion-variants.md#обоснование-и-источники) | We used the forward process and Eq. 12 to implement [uniform token replacement and the reverse transition](diffusion/uniform.py). We also checked [training state and RNG restoration](https://github.com/dvruette/gidd/blob/f67acc961cc858cc69e8e6d91e7eb67a0a79151c/gidd/checkpoints.py#L74-L114). | [dvruette/gidd](https://github.com/dvruette/gidd) |
| von Rütte et al., *Scaling Behavior of Discrete Diffusion Language Models* [2512.10858v3](docs/adr/0004-diffusion-variants.md#обоснование-и-источники) | We adapted Eq. 5 with `p(λ) = 1` for [GIDD training](diffusion/uniform.py) and [tested the weighting](tests/test_uniform.py) when a replacement matches the original token. | [gidd-easydel · `compute_loss`](https://github.com/dvruette/gidd-easydel/blob/6525e88f9be3b1af5bc1ead83cecfcf7d282de1e/gidd_easydel/diffusion_trainer/_fn.py#L52) |
| Sahoo et al., *Simple and Effective Masked Diffusion Language Models* [2406.07524v2](docs/gptr-diffusion/MATH.md#m2-что-предсказывает-сеть) | Our Masked baseline keeps visible tokens fixed and uses [weighted cross-entropy on hidden positions](diffusion/objective.py). | [mdlm · `_loss`](https://github.com/kuleshov-group/mdlm/blob/22cd7e54c2f27c21971297ca6186c26896de8bb8/diffusion.py#L896) |
| Gourevitch, Janati, et al., *Uniform Diffusion Models Revisited: Leave-One-Out Denoiser and Absorbing State Reformulation* [2605.22765v1](docs/gptr-diffusion/RECHECK-2026-12-26.md#локальные-основания-и-границы-проверки) | Eq. 11 helped us [test whether the sampler counts the observed token twice](tools/audit_ce_bridge.py) on frozen CE models. | [samsongourevitch/rev_udm](https://github.com/samsongourevitch/rev_udm) |
| Xu and Li, *A Shared Causal Interface for Variable Binding Across Language Model Architectures* [2612.32943v2](docs/adr/0011-memory-grid.md#основания-r03) | The authors’ grouping and vocabulary choices helped us [test new combinations separately from new values](diffusion/memory_grid.py). Eq. 1 motivated [matched hidden-state comparisons](docs/adr/0019-binding-signal.md). | [XrazyMee/shared-causal-binding-interface](https://github.com/XrazyMee/shared-causal-binding-interface) |
| Ackermann et al., *HOLA: Hadamard Higher-Order Attention* [2602.12128v2](docs/adr/0012-binding.md#основания-r03) | The separate copy and retrieval tasks in Appendix B.2–B.4 (p. 16) inspired our [one-fact and two-fact controls](diffusion/binding.py). | No repository link found in the local PDF. |
| Guo and Yuan, *Label Collapse in Diffusion Language Model In-Context Learning* [2610.16839v1](docs/adr/0013-binding-probabilities.md#источники) | Eq. 1 motivated our [paired log-odds diagnostic](tools/audit_binding.py) for models that repeat an answer. | No repository link found in the local PDF. |
| Kumar, *Discrete Diffusion Language Models Are Training-Free Multi-Label Classifiers* [2608.14649v1](docs/adr/0013-binding-probabilities.md#источники) | Eq. 2 and Algorithm 1 informed the comparison of two label scores at the same position. | [misterpawan/multilabel-classification-dllm-paper](https://github.com/misterpawan/multilabel-classification-dllm-paper) |
| Karanjai et al., *One Schedule Does Not Fit All: Adaptive Inference Schedules for Diffusion Language Models* [2611.25895v1](docs/adr/0013-binding-probabilities.md#источники) | Appendix J informed the [matched-noise comparisons](diffusion/binding_experiment.py). | No repository link found in the local PDF. |
| Vicentino, *Autoregressive vs. Masked Diffusion Language Models: A Controlled Comparison* [2603.22075v1](docs/adr/0014-gptr-binding.md#источники) | Table 1 informed our [control for data exposure and updates](diffusion/binding_control.py) when comparing GPT-R and Uniform. | [caiovicentino/arche](https://github.com/caiovicentino/arche) |
| Kong, Lee and Jo, *Mechanism Shift During Post-training from Autoregressive to Masked Diffusion Language Models* [2601.14758v5](docs/adr/0014-gptr-binding.md#источники) | The component projections and Appendix A.1 helped us [separate first predictions from generation](tools/compare_binding.py) and interpret [intermediate projections](diffusion/binding_signal.py) as diagnostics. | No repository link found in the local PDF. |
| Oh et al., *Learning When Diffusion Language Models Should Regenerate* [2611.17320v2](docs/adr/0015-binding-choice.md#основания-r03) | Equations 4 and 5 motivated [adding a logistic ranking term](diffusion/training.py). We compare two letter logits from one prompt. The paper ranks trajectories. | [minhaeoh/DiVR](https://github.com/minhaeoh/DiVR) |
| Du and Ma, *What Simple Readouts Miss in Continuous Language Diffusion* [2606.08810v3](docs/adr/0015-binding-choice.md#основания-r03) | The margin-loss ablation on p. 95 helped us [test the ranking loss separately from exact generation](tools/compare_choice.py). | [dodoxxb/continuous-language-readouts](https://github.com/dodoxxb/continuous-language-readouts) |
| Yu et al., *Breaking Diffusion: Parallel Reasoning with Draft Refinement* [2610.26542v1](docs/adr/0016-binding-observation.md#основания-r03) | Appendix C helped us [separate the network prediction from the reverse transition](diffusion/observation.py). | No repository link found in the local PDF. |
| Utpala et al., *Looped Uniform Diffusion Language Models* [2610.30066v1](docs/adr/0016-binding-observation.md#основания-r03) | Section 3.1 and Figure 6b helped us [measure when a visible token survives and when a mistake is repaired](tools/audit_observation.py). | [SaitejaUtpala/looped_udlm](https://github.com/SaitejaUtpala/looped_udlm) |
| Yao et al., *Accelerating Discrete Diffusion Models with Parallel-In-Time Sampling* [2607.00773v1](docs/adr/0017-binding-onset.md#основания-r03) | Section 2.2 explains how Uniform can revisit a token. We [track the first candidate and the final answer separately](diffusion/onset.py). | No repository link found in the local PDF. |
| Amin, Yin and Khanna, *Simple Diffusion Language Models Are More Effective Few-Step Generators Than Reported* [2609.33947v1](docs/adr/0017-binding-onset.md#основания-r03) | The grouping caveat on p. 25 motivated [checking the actual draws for each batch slot](tools/audit_onset.py). | [shasanamin/more-effective-dlms](https://github.com/shasanamin/more-effective-dlms) |
| Huang et al., *SHORE: Parallel Decoding of Masked Diffusion LLMs under Spatial Uncertainty* [2612.20394v1](docs/adr/0018-binding-factors.md#основания-r03) | Appendix E helped us [compare two-factor and three-factor interactions](diffusion/binding_factors.py) across matched prompts. | [sugarblock233/SHORE](https://github.com/sugarblock233/SHORE) |
| Wu et al., *When Does Blocking a Copy Repair Code in Masked Diffusion Language Models?* [2612.37294v1](docs/adr/0018-binding-factors.md#основания-r03) | Theorem 3 and its discussion motivated [checking logit contrasts and full-vocabulary winners separately](tools/audit_factors.py). | No repository link found in the local PDF. |
| Ghafoorian et al., *MobileWan* [2607.06173v3](docs/adr/0020-binding-attention.md#источники-и-воспроизведение) | Section 3.1 helped us isolate each head's columns of the output projection. | No implementation of this decomposition verified. |
| Jeon et al., *A Theoretical Analysis of Why Masked Diffusion Models Mitigate the Reversal Curse* [2602.02133v3](docs/adr/0020-binding-attention.md#источники-и-воспроизведение) | Figure 2 motivated checking the [sum of projected values by position](diffusion/binding_attention.py). | No repository link found in the local PDF. |
| Khanna et al., *Mercury* [2506.17298v1](docs/adr/0021-binding-bridge.md#основание) | The example in Section 2.1 prompted a [paired test of posterior mixing](tools/audit_binding_bridge.py) in our own Uniform channel. | No Mercury implementation found in the report. |
| Ye et al., *Sumi* [2606.19005v1](docs/gptr-diffusion/SURVEY-REVIEW-2026-12-27.md#sumi--равномерный-шум-с-нуля) | We cross-checked the order of normalization in our control sampler. | [tohoku-nlp/sumi, ancestral step](https://github.com/tohoku-nlp/sumi/blob/e6a306146613a36b49b64097b0052c4301dfc3a5/src/sumi_eval/sampling.py#L162-L203) |
| Bourouis et al., *Unlocking 3D in Video DiTs* [2612.16999v1](docs/adr/0022-binding-routing.md#основания-r03) | Equations 5 and 6 motivated a [two-field loss on rotated queries and keys](diffusion/binding_routing.py) alongside token prediction. | No implementation link found in the local PDF. |
| Catruna and Radoi, *Induction in Both Directions* [2607.15893v2](docs/adr/0022-binding-routing.md#основания-r03) | Figure 5 helped us [measure which key a head prefers](tools/compare_routing.py) separately from the final decoded answer. | TransformerLens is a library cited in the paper. |
| Kumar and Deb, *Sample Complexity Bounds for Categorical Markov Random Fields via Discrete Diffusions* [2610.02128v1](docs/gptr-diffusion/OPTIMIZER-REVIEW-2026-12-27.md#начальные-веса-и-зашумление) | Separate generators on p. 33 helped us [match noisy inputs across initializations](diffusion/binding_schedule.py). | No implementation link found in the local PDF. |
| Fang et al., *Dataset-Level Metrics Mask Non-Determinism* [2604.13413v2](docs/gptr-diffusion/OPTIMIZER-REVIEW-2026-12-27.md#начальные-веса-и-зашумление) | Table 16 motivated our [check of deviations from additive effects](tools/cross_routing.py) on the training grid. | [FVA, single-factor calculation](https://github.com/fangzy96/FVA/blob/4913a3e41e56440b8d4982c0e8fcdf6dac616f43/plot_fva_level.py#L300-L366) |
| Bolatov et al., *Optimizers for Diffusion Models* [2609.23055v1](docs/gptr-diffusion/OPTIMIZER-REVIEW-2026-12-27.md#оптимизатор-и-размер-шага) | Table 5 guided the [paired learning-rate check](tools/compare_step.py) at fixed training cost. | [diffusion-baselines, trainer](https://github.com/armanbolatov/diffusion-baselines/blob/de0b9f747e59399696e08a62ecaee1e075493314/src/trainer.py#L49-L100) |
| Pham et al., *Language Diffusion Models are Associative Memories Capable of Retrieving Unseen Data* [2604.26841v2](docs/gptr-diffusion/OPTIMIZER-REVIEW-2026-12-27.md#оптимизатор-и-размер-шага) | The optimizer settings helped us isolate the step size from warmup and gradient clipping. | [Lemon-cmd, defaults](https://github.com/Lemon-cmd/Associative-Memory-and-Language-Diffusion/blob/0ff8cf067bd3346df1986a8d5045e5f9cd06fd17/configs/config.yaml#L59-L75) |
| *MD4* [2406.04329v4](docs/gptr-diffusion/COLLECTION-S06.md#как-выбирали-механизм-маскирования) | The training and reveal equations helped us check the linear schedule and the loss weight on masked slots. | [MD4 sampler](https://github.com/google-deepmind/md4/blob/b9fbf29216f818cccff46cb5727199f86f35593e/md4/models/diffusion/md4.py#L275-L304) |
| Wang et al., *Discrete Diffusion Forcing* [2508.09192v1](docs/adr/0035-binding-forcing.md#источники-и-границы-переноса) | Algorithm 1 informed our two-block attention test. Table 4 motivated a control with independent noise levels. We followed the training code for the loss direction. | [D2F loss and attention](https://github.com/SJTU-DENG-Lab/Discrete-Diffusion-Forcing/blob/880dfd1fc3b9d6acef80e098a0ae4bb619bc33c6/D2F-train/utils/loss.py#L110-L185) and [mask rates](https://github.com/SJTU-DENG-Lab/Discrete-Diffusion-Forcing/blob/880dfd1fc3b9d6acef80e098a0ae4bb619bc33c6/D2F-train/utils/util.py#L17-L86) |
| Zheng et al. [2409.02908v6](docs/adr/0034-exact-masking.md#откуда-взят-метод) | Proposition 3.1 helped us derive the four token loss terms for a letter and EOS. We integrated the field penalty separately. | [Our two-slot implementation](diffusion/binding_exact.py) and [independent check](tools/verify_exact.py) |
| Jia et al. [2511.18159v2](docs/gptr-diffusion/COLLECTION-S06.md#что-меняет-оценку-стабильности) | Separating noise sources motivated the counts of empty rows and active weights. | The linked StableDLLM implementation was unavailable during review. |
| Wang et al., *ReMDM* [2503.00307v4](docs/adr/0032-remasking.md) | Equations 6 and 7 gave us a way to reopen tokens while preserving each step's marginal mask rate. | [Independent implementation we checked](https://github.com/samsongourevitch/rev_udm/blob/45ff086105568534065b645e3ddb4955efdd2412/src/ddm.py#L551-L599) |
| Miele et al., *Basil 1B* [2612.37545v1](docs/gptr-diffusion/COLLECTION-S06.md#семь-работ-описывают-смешанные-схемы) | Table 17 informed our [split-QKV Muon pilot](docs/adr/0026-binding-muon.md). The [training state](https://github.com/Rhine-AI-Lab/basil/blob/823abb28f4d30b6ea71697af0dfc868ebd112259/src/basil_train/titan/train.py#L292-L303) informed our checkpoint checks. | [Basil, optimizer groups](https://github.com/Rhine-AI-Lab/basil/blob/823abb28f4d30b6ea71697af0dfc868ebd112259/src/basil_train/titan/components/optimizer.py#L162-L188) |
| *MV-Split* [2605.06169v1](docs/gptr-diffusion/COLLECTION-S06.md#отбор-по-динамике-и-градиентам) | Lemma 1 motivated a [gradient check](docs/adr/0027-binding-duration.md#два-пути-градиента) for attention with equal values and direct supervision. | [Residual normalization](https://github.com/erwold/mv-split/blob/2ab9ddfc3781e0c8054d694810f7a9772ee16991/dit.py#L66-L123) |
| Hsieh et al., *EDIT* [2512.00670v1](docs/gptr-diffusion/COLLECTION-S06.md#как-код-повлиял-на-эксперимент) | The projection-level analysis motivated [separate measurements of gradients and parameter changes](tools/trace_routing.py). | [EDIT, moment logger](https://github.com/louisYen/EDIT/blob/64fa15ec68c01e112f289bd52a0e4aad425afdc2/SFT/analysis/adamw_lora_logger_callback.py#L40-L81) |
| Sahoo et al., *The Diffusion Duality* [2506.10892v3](docs/gptr-diffusion/COLLECTION-S06.md#как-задавать-последний-переход) | Greedy-Tail motivated scoring the network prediction separately from the last reverse transition. | [DUO, final greedy step](https://github.com/s-sahoo/duo/blob/07d60ad7a9c0839de5c379a50c0240d9d86be208/trainer_base.py#L760-L797) |
| Hayakawa, *From Truncation to Commitment* [2609.01043v2](docs/gptr-diffusion/COLLECTION-S06.md#как-задавать-последний-переход) | Table 5 informed our [paired comparison](docs/adr/0028-binding-decoding.md) of final choices along a shared path. | No dedicated implementation link found in the local PDF. |

We checked repository links in the local PDFs. Pinned sources are documented in
the [code index](docs/gptr-diffusion/research/pdf_code_refs.jsonl) and
the [survey notes](docs/gptr-diffusion/SURVEY-REVIEW-2026-12-27.md).
The [experiment log](docs/gptr-diffusion/STATUS.md) records additional code checks.
We implemented the methods locally and did not run the authors’ code.

## CPU checks

In a dedicated Python 3.12 environment, use the CPU requirements. The training
environment has its own CUDA dependencies. Run these commands from the repository root.

```bash
python -m pip install -r requirements-cpu.txt
python -m pytest --collect-only -q tests --require-core-tests
python -m pytest -q tests --require-core-tests --junitxml=results.xml
```

The suite uses synthetic inputs and local files. Collection checks for the original
config test, both E0 experiments, the GIDD objective and guard tests even when other tests pass. For one file, run
`python -m pytest -q tests/test_save_model_config.py`.

## Original GPT-R training

* [modeling_gptr.py](modeling_gptr.py) - implementation of GPT-R model
* run `wikipedia.py` to download and prepare the wikipedia dataset
* run `main_ddp.py` for a distributed data parallel (DDP) pre-training loop across multiple GPUs


Tune params in `main_ddp.py`:
```python
#total_batch_size = 524288 # 2**19, ~0.5M, in number of tokens
#B = 64 # micro batch size
total_batch_size = 540672 # 2**19, ~0.5M, in number of tokens
B = 16 # micro batch size
```

The trained model will be located in `train_products` directory.


## GPT-R (GPT-RoPE)
[GPT-R](modeling_gptr.py) is LLaMA-based architectural hybrid of nano-GPT model with RoPE technique.


### Runpod.io set-up:

* Optionally:
```bash
pip install torch==2.8.0 --extra-index-url https://download.pytorch.org/whl/cu126
```

* Regular installation:
```bash
pip install datasets==3.6.0
pip install transformers==4.56.1
pip install huggingface-hub==0.34.3
pip install accelerate==1.10.1
```
