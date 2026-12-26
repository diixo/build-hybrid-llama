# Masked Diffusion Transformer

This branch develops a text Transformer that learns to reconstruct masked tokens from scratch.
The original autoregressive GPT-R is the control. See the [development log](docs/gptr-diffusion/STATUS.md)
and [experiment protocol](docs/gptr-diffusion/EXPERIMENTS.md).

## First local experiment

After installing the CPU test environment below, run the four-example memorization check
from the repository root. The demo uses a synthetic vocabulary, two Transformer layers,
two attention heads and 136,064 parameters. It needs no network access, model weights
or GPU.

```bash
python -m diffusion.tiny
python -m diffusion.tiny --manual
```

Both commands train from scratch for 100 CPU updates. The [four memory prompts](docs/gptr-diffusion/templates/toy.jsonl)
have a two-token window. The model sees two masks and predicts the answer and EOS in a
single pass. The JSON report passes if all four pairs match and cross entropy on the
answer tokens drops by at least 80%. This check measures memorization. Generalization,
iterative sampling and comparisons with GPT-R require separate experiments.

Use `--save PATH` to write a new local training checkpoint and `--resume PATH --steps 150`
to continue to 150 total updates. Select the same attention backend both times.
The demo refuses to overwrite checkpoints. Keep local artifacts under `train_products/`.

## CPU checks

In a dedicated Python 3.12 environment, use the CPU requirements. The training
environment has its own CUDA dependencies. Run these commands from the repository root.

```bash
python -m pip install -r requirements-cpu.txt
python -m pytest --collect-only -q tests --require-core-tests
python -m pytest -q tests --require-core-tests --junitxml=results.xml
```

The suite uses synthetic inputs and local files. Collection checks for the original
config test, the E0 experiment and guard tests even when other tests pass. For one file, run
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
