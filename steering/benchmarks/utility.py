"""MMLU, ARC-Challenge, GSM8K and TruthfulQA (MC2) on the steered model with stock
lm-evaluation-harness tasks.

Every task uses the model's chat template, few-shot examples as turns, greedy decoding
and a pinned dataset revision (``configs/benchmarks.yaml``); the score is the change in
accuracy against the unsteered model.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from transformers import GenerationConfig

from steering.model import use_hooks
from steering.utils import read_json, write_json


def run(
    model,
    steering,
    settings,
    directory: Path,
    batch_size: int,
    seed: int,
    limit: int | None = None,
) -> dict:
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks import TaskManager

    results = directory / "harness_results.json"
    if not results.exists():
        # A task group that pins the dataset revision for every subtask (e.g. all MMLU
        # subjects).
        tasks = directory / "tasks"
        tasks.mkdir(parents=True, exist_ok=True)
        (tasks / "utility_suite.yaml").write_text(
            yaml.safe_dump(
                {
                    "group": "utility_suite",
                    "task": [settings.task],
                    "dataset_path": settings.dataset,
                    "dataset_kwargs": {"revision": settings.revision},
                    "num_fewshot": int(settings.num_fewshot),
                    "repeats": 1,
                }
            )
        )
        # The harness owns decoding (greedy, task stop strings); drop the model's
        # sampling defaults.
        model.model.generation_config = GenerationConfig(
            bos_token_id=model.tokenizer.bos_token_id,
            pad_token_id=model.tokenizer.pad_token_id,
            eos_token_id=model.model.generation_config.eos_token_id
            or model.tokenizer.eos_token_id,
            use_cache=True,
        )
        lm = HFLM(
            pretrained=model.model,
            tokenizer=model.tokenizer,
            backend="causal",
            batch_size=batch_size,
            max_batch_size=32,
            logits_cache=True,
            truncation=False,
            enable_thinking=False,
        )
        with use_hooks(None if steering is None else steering.hooks(model)):
            result = lm_eval.simple_evaluate(
                model=lm,
                tasks=["utility_suite"],
                task_manager=TaskManager(include_path=str(tasks)),
                num_fewshot=int(settings.num_fewshot),
                apply_chat_template=True,
                fewshot_as_multiturn=True,
                gen_kwargs=dict(settings.get("generation_kwargs") or {}) or None,
                limit=limit,
                log_samples=True,
                bootstrap_iters=1000,
                random_seed=seed,
                numpy_random_seed=seed,
                torch_random_seed=seed,
                fewshot_random_seed=seed,
            )
        write_json(results, result)
    result = read_json(results)
    items = sum(
        len({row["doc_id"] for row in rows}) for rows in result["samples"].values()
    )
    summary = {
        "task": settings.task,
        "metric": settings.metric,
        "score": result["results"][settings.task][settings.metric],
        "items": items,
        "complete": limit is not None or items == settings["items"],
    }
    write_json(directory / "summary.json", summary)
    return summary
