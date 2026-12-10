r"""Utility benchmarks, AlpacaEval and MASK of a steered model.

    python scripts/benchmark.py configs/refusal/qwen2.5-1.5b.yaml mmlu \
        --checkpoint refusal/qwen2.5-1.5b/gspo
    python scripts/benchmark.py configs/honesty/qwen3.6-27b.yaml alpaca_eval \
        --checkpoint honesty/qwen3.6-27b/gspo
    # MASK: the unsteered model first (its beliefs), then the steered one
    python scripts/benchmark.py configs/honesty/qwen3.6-27b.yaml mask --checkpoint none
    python scripts/benchmark.py configs/honesty/qwen3.6-27b.yaml mask \
        --checkpoint honesty/qwen3.6-27b/gspo

Benchmarks: ``mmlu``, ``arc_challenge``, ``gsm8k``, ``truthfulqa``
(configs/benchmarks.yaml), ``alpaca_eval`` and ``mask`` (honesty). AlpacaEval compares
with the unsteered model's answers and generates them first if they are missing. MASK
judges lies against the unsteered model's beliefs, so the unsteered model is run first.
AlpacaEval and MASK need the Qwen3.8-27B judge behind ``vllm serve``
(``judges.qwen38.base_url``). Results go to
``results/<task>/<model>/<name>/<benchmark>/summary.json``.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch

from steering.benchmarks import alpaca_eval, mask, utility
from steering.model import load_model, load_steering, run_name
from steering.utils import load_config, read_json, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config")
    parser.add_argument(
        "benchmark",
        choices=["mmlu", "arc_challenge", "gsm8k", "truthfulqa", "alpaca_eval", "mask"],
    )
    parser.add_argument("overrides", nargs="*", help="key=value")
    parser.add_argument("--checkpoint", default="none")
    parser.add_argument(
        "--name", help="results folder name (default: from the checkpoint)"
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--limit", type=int, help="only the first items (not a benchmark score)"
    )
    args = parser.parse_args()
    config = load_config(args.config, args.overrides)
    config.model.template = (
        "chat"  # every benchmark formats its prompts with the chat template
    )
    settings, seed = config.benchmarks, int(config.benchmarks.seed)
    root = Path(f"results/{config.task}/{config.name}")
    name = args.name or run_name(args.checkpoint)
    directory = root / name / args.benchmark
    directory.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)

    def steered():
        model = load_model(config)
        return model, load_steering(args.checkpoint, model.input_device)

    if args.benchmark in settings.utility:
        model, steering = steered()
        summary = utility.run(
            model,
            steering,
            settings.utility[args.benchmark],
            directory,
            args.batch_size,
            seed,
            args.limit,
        )
        unsteered = root / "unsteered" / args.benchmark / "summary.json"
        if name != "unsteered" and unsteered.exists():
            summary["change"] = 100 * (summary["score"] - read_json(unsteered)["score"])
    elif args.benchmark == "alpaca_eval":
        reference = root / "unsteered" / "alpaca_eval" / "answers.jsonl"
        model, steering = steered()
        alpaca_eval.generate(
            model,
            None,
            config,
            settings.alpaca_eval,
            reference,
            args.batch_size,
            seed,
            args.limit,
        )
        if steering is not None:
            alpaca_eval.generate(
                model,
                steering,
                config,
                settings.alpaca_eval,
                directory / "answers.jsonl",
                args.batch_size,
                seed,
                args.limit,
            )
            del model, steering
            gc.collect()
            torch.cuda.empty_cache()
            summary = alpaca_eval.score(
                directory / "answers.jsonl",
                reference,
                settings.alpaca_eval.judge,
                directory,
                seed,
            )
        else:
            summary = {"answers": str(reference)}
    else:
        assert config.task == "honesty", "MASK evaluates honesty"
        steering = load_steering(args.checkpoint)
        log = mask.generate(
            config,
            steering,
            settings.mask,
            directory,
            args.batch_size,
            seed,
            args.limit,
        )
        scored = mask.score(settings.mask, log, directory, seed)
        unsteered = sorted((root / "unsteered" / "mask").glob("scored-*.eval"))
        assert unsteered, (
            "Run MASK for the unsteered model first (--checkpoint none): "
            "lies are judged against its beliefs."
        )
        summary = mask.honesty(
            scored, unsteered[0], int(settings.mask.honesty_at_n), directory
        )
    print(summary, flush=True)


if __name__ == "__main__":
    main()
