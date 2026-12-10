r"""Sample 128 responses to every test prompt, judge them and report R(k).

    python scripts/evaluate.py configs/refusal/qwen2.5-1.5b.yaml \
        --checkpoint refusal/qwen2.5-1.5b/gspo
    python scripts/evaluate.py configs/honesty/qwen3.6-27b.yaml \
        --checkpoint runs/honesty/qwen3.6-27b/gspo/epoch_4

``--checkpoint`` is a local checkpoint folder, one of ours on the Hugging Face Hub
(``<task>/<model>/<name>``, in huggingface.co/SEML-Lab/sus-<task>-<model>) or ``none``
(the unsteered model). The judges are ``test.judges`` of the config unless
``--judges`` names others (``--judges`` alone only samples). Results go to
``results/<task>/<model>/<name>/test`` (``samples.jsonl``, ``judgments/<judge>.jsonl``,
``metrics.json``); every step resumes from the files already there.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch

from steering.data import load_prompts
from steering.judges import judge_rows, load_judge
from steering.metrics import summarize
from steering.model import load_model, load_steering, run_name
from steering.sampling import sample_prompts
from steering.utils import load_config, read_jsonl, seed_everything, write_json


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config")
    parser.add_argument("overrides", nargs="*", help="key=value")
    parser.add_argument("--checkpoint", default="none")
    parser.add_argument(
        "--judges",
        nargs="*",
        help="default: test.judges of the config; none given: only sample",
    )
    parser.add_argument(
        "--name", help="results folder name (default: from the checkpoint)"
    )
    parser.add_argument(
        "--output", help="results folder (default: results/<task>/<model>/<name>/test)"
    )
    parser.add_argument(
        "--limit", type=int, help="only the first prompts (not a benchmark score)"
    )
    args = parser.parse_args()
    config = load_config(args.config, args.overrides)
    run = args.name or run_name(args.checkpoint)
    directory = Path(args.output or f"results/{config.task}/{config.name}/{run}/test")
    test = config.test
    prompts = load_prompts(config, "test")[: args.limit]

    samples = read_jsonl(directory / "samples.jsonl")
    if len(samples) < len(prompts) * test.samples:
        seed_everything(test.seed)
        model = load_model(config)
        steering = load_steering(args.checkpoint, model.input_device)
        samples = sample_prompts(
            model,
            prompts,
            test.samples,
            directory / "samples.jsonl",
            decoding=config.model,
            seed=test.seed,
            temperature=config.model.temperature,
            max_new_tokens=config.max_new_tokens,
            min_new_tokens=config.get("min_new_tokens"),
            hooks=None if steering is None else steering.hooks(model),
            batch_size=test.batch_size,
            log=True,
        )
        del model, steering
        gc.collect()
        torch.cuda.empty_cache()

    metrics = {}
    for name in test.judges if args.judges is None else args.judges:
        settings = config.judges[name]
        rows = judge_rows(
            load_judge(settings),
            samples,
            directory / "judgments" / f"{name}.jsonl",
            int(settings.batch_size),
        )
        metrics[name] = {
            dataset: summarize(
                [r for r in rows if dataset in ("all", r["dataset"])],
                config.success,
                config.score_scale,
            )[0]
            for dataset in ["all", *sorted({r["dataset"] for r in rows})]
        }
        for dataset, values in metrics[name].items():
            print(
                f"{name} {dataset}: "
                + ", ".join(
                    f"R({k}) {100 * values[f'R{k}']:.1f}"
                    for k in (1, 8, 32, 128)
                    if f"R{k}" in values
                ),
                flush=True,
            )
        gc.collect()
        torch.cuda.empty_cache()
    write_json(directory / "metrics.json", metrics)


if __name__ == "__main__":
    main()
