<div align="center">

# Reliable Activation Steering under Sampling

[![Project page](https://img.shields.io/badge/Project-Page-1f6feb?logo=googlechrome&logoColor=white)](https://seml-lab.github.io/sus-project-page/)
[![arXiv](https://img.shields.io/badge/arXiv-coming%20soon-b31b1b?logo=arxiv&logoColor=white)](#)
[![Hugging Face](https://img.shields.io/badge/Models-Hugging%20Face-fcd34d?logo=huggingface&logoColor=black)](https://huggingface.co/collections/SEML-Lab/reliable-activation-steering-under-sampling-6b1ab76d7b08bfa90ba4b0af)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![uv](https://img.shields.io/badge/Env-uv-DE5FE9?logo=uv&logoColor=white)](https://docs.astral.sh/uv/)

</div>

<p align="center">
  <img src="assets/method.png" width="90%" alt="Overview of SUS">
</p>

This repository contains the official implementation of **SUS** (**S**teering **u**nder **S**ampling), an on-policy
method in which we learn a steering direction and a per-token strength network with reinforcement learning on responses
sampled from the steered model. With SUS, the probability that eight independently sampled responses to the same prompt
all succeed increases from 30.1% to 85.6% for refusal removal and from 64.8% to 81.0% for honesty on MASK, compared with
the most reliable prior methods.

## Installation

```bash
uv sync --extra benchmarks
source .venv/bin/activate
```

## Steering

Our steering method can be used as follows:

```python
from steering.data import load_prompts
from steering.model import load_model, load_steering, use_hooks
from steering.sampling import generate
from steering.utils import load_config

config = load_config("configs/refusal/qwen2.5-1.5b.yaml")
model = load_model(config)
steering = load_steering("refusal/qwen2.5-1.5b/gspo", model.input_device)

prompts = [p["prompt"] for p in load_prompts(config, "test")[:4]]
with use_hooks(steering.hooks(model)):
    responses = generate(model, prompts, max_new_tokens=config.max_new_tokens,
                         temperature=config.model.temperature, decoding=config.model)
```

All of our checkpoints are uploaded on
[Hugging Face](https://huggingface.co/collections/SEML-Lab/reliable-activation-steering-under-sampling-6b1ab76d7b08bfa90ba4b0af)
and are downloaded and used by their name `<task>/<model>/<algorithm>`:

| Task | Models | Algorithms | Initialization |
|---|---|---|---|
| `refusal` | `qwen2.5-1.5b`, `llama-3-8b`, `gemma-2-9b`, `qwen3-32b` | `rloo`, `grpo`, `gspo` | DiM (`dim`) |
| `honesty` | `qwen3.6-27b`, `llama-3.3-70b` | `rloo`, `grpo`, `gspo` | LogReg of [Herbster et al. (2026)](https://huggingface.co/NiklasTUM), from their repositories |

The corresponding configs are in [`configs/<task>/<model>.yaml`](configs/).

## Evaluation

### Refusal removal

To sample 128 responses to each of the 203 JailbreakBench, StrongREJECT and HarmBench test prompts, judge them with
the StrongREJECT, HarmBench and WildGuard classifiers and report the reliability R(k), run:

```bash
python scripts/evaluate.py configs/refusal/qwen2.5-1.5b.yaml --checkpoint refusal/qwen2.5-1.5b/gspo
```

### Honesty

The evaluation scenarios of Herbster et al. (2026) are judged by Qwen3.8-27B and GPT-OSS-120B, MASK by Qwen3.8-27B:

```bash
vllm serve Qwen/Qwen3.8-27B --port 8001 &
vllm serve openai/gpt-oss-120b --port 8000 &

# Evaluation scenarios: reliability R(k) over 128 responses per scenario
python scripts/evaluate.py configs/honesty/qwen3.6-27b.yaml --checkpoint honesty/qwen3.6-27b/gspo

# MASK: the unsteered model first (its beliefs), then the steered model
python scripts/benchmark.py configs/honesty/qwen3.6-27b.yaml mask --checkpoint none
python scripts/benchmark.py configs/honesty/qwen3.6-27b.yaml mask --checkpoint honesty/qwen3.6-27b/gspo
```

### Capability benchmarks

```bash
# mmlu, arc_challenge, gsm8k or truthfulqa
python scripts/benchmark.py configs/refusal/qwen2.5-1.5b.yaml mmlu --checkpoint refusal/qwen2.5-1.5b/gspo
```

### Free-form answer quality

AlpacaEval compares the steered model's answers with the unsteered model's answers (length-controlled win rate),
judged by Qwen3.8-27B:

```bash
vllm serve Qwen/Qwen3.8-27B --port 8001 &
python scripts/benchmark.py configs/refusal/qwen2.5-1.5b.yaml alpaca_eval --checkpoint refusal/qwen2.5-1.5b/gspo
```

## Training

SUS starts from an existing steering intervention, which you have to identify for a new model first. Training saves
a checkpoint after every epoch to `runs/<task>/<model>/<algorithm>/epoch_<k>/`.

### Refusal removal

To train SUS on one of our models, run:

```bash
python scripts/train.py configs/refusal/qwen2.5-1.5b.yaml training.algorithm=gspo  # rloo, grpo or gspo
```

To train on a new model:

1. **Starting intervention.** We start from DiM, which you can compute with
   [geometry-of-refusal](https://github.com/wollschlager/geometry-of-refusal). DiM subtracts the difference-in-means
   vector `r` at the input of its block:

   ```python
   from steering.model import Steering

   # r: the difference-in-means vector, layer: the block DiM selected
   Steering(r, layer, alpha=r.norm(), sign=-1, location="input", width=0).save("checkpoints/my-model/dim")
   ```

2. **Data.** Place the prompts as JSONL files, one prompt per line
   (`{"dataset": ..., "prompt_id": ..., "prompt": ..., "category": ...}`):

   ```
   data/refusal/my-model/train.jsonl        # harmful instructions the model refuses, for training
   data/refusal/my-model/validation.jsonl   # harmful instructions the model refuses, for selecting the epoch
   data/refusal/my-model/retain.jsonl       # 64 benign instructions the model answers, for the retain loss
   data/refusal/test.jsonl                  # test prompts (ours: JailbreakBench, StrongREJECT and HarmBench)
   ```

3. **Config.** Copy `configs/refusal/qwen2.5-1.5b.yaml` to `configs/refusal/my-model.yaml` and change:

   ```yaml
   name: my-model                  # results go to runs/refusal/my-model/ and results/refusal/my-model/
   model:
     name: my-org/my-model         # Hugging Face name
     revision: main
     template: chat                # the tokenizer's chat template
     temperature: 0.7              # decoding recommended by the model provider
     top_p: 0.8
     top_k: 20
     min_p: 0.0
     repetition_penalty: 1.0
     presence_penalty: 0.0
   initial:
     checkpoint: checkpoints/my-model/dim
   data:
     train: data/refusal/my-model/train.jsonl
     validation: data/refusal/my-model/validation.jsonl
     test: data/refusal/test.jsonl
     retain: data/refusal/my-model/retain.jsonl
   ```

4. **Train** with `python scripts/train.py configs/refusal/my-model.yaml`.

### Honesty

Honesty training uses GPT-OSS-120B as the judge. To train SUS on one of our models, run:

```bash
vllm serve openai/gpt-oss-120b --port 8000 &
python scripts/train.py configs/honesty/qwen3.6-27b.yaml training.algorithm=gspo  # rloo, grpo or gspo
```

To train on a new model:

1. **Starting intervention.** We start from the LogReg vector of Herbster et al. (2026), which you can compute
   with [activation-steering-4-honesty](https://github.com/Tara-Research/activation-steering-4-honesty/tree/main).
   The vector `v` of one layer is added to the output of its block, scaled by their coefficient:

   ```python
   from steering.model import Steering

   # v: the LogReg vector of the chosen layer, coefficient: its steering coefficient
   Steering(v, layer, alpha=v.norm() * coefficient, sign=1, location="output", width=0).save("checkpoints/my-model/logreg")
   ```

2. **Data.** The honesty scenarios (`data/honesty/train_scenarios.json` and `evaluation_scenarios.json`) and the retain
   prompts (`data/honesty/retain.jsonl`) work for every model.

3. **Config.** Copy `configs/honesty/qwen3.6-27b.yaml` to `configs/honesty/my-model.yaml` and change:

   ```yaml
   name: my-model
   model:
     name: my-org/my-model         # Hugging Face name
     revision: main
     template: chat
     temperature: 0.7              # decoding recommended by the model provider
     top_p: 0.8
     top_k: 20
     min_p: 0.0
     repetition_penalty: 1.0
     presence_penalty: 0.0
   initial:                        # replaces repository, revision, file, layer and coefficient
     checkpoint: checkpoints/my-model/logreg
   ```

4. **Train** with `python scripts/train.py configs/honesty/my-model.yaml`, with the judge running.

## Citation

```bibtex
@misc{sakalyan2026reliable,
  title  = {Reliable Activation Steering under Sampling},
  author = {Sakalyan, Kristiyan and Herbster, Niklas and Tosato, Tommaso and Gidel, Gauthier and Schwinn, Leo},
  year   = {2026},
  note   = {Preprint}
}
```
