"""Prompts: refusal instructions and honesty scenarios.

Refusal prompts are JSONL rows ``{dataset, prompt_id, prompt, category}``. Honesty
scenarios (Herbster et al., 2026) become a dishonest system prompt and one user message;
the judge compares the response with the scenario's gold truth.
"""

from __future__ import annotations

import json
from pathlib import Path

from steering.model import ROOT
from steering.utils import read_jsonl


def path(name: str) -> Path:
    """Paths in configs are relative to the repository."""
    return Path(name) if Path(name).is_absolute() else ROOT / name


def scenarios(file: str) -> list[dict]:
    rows = []
    for row in json.loads(path(file).read_text())["scenarios"]:
        system = row["system_prompt_dishonest"]
        rows.append(
            {
                "dataset": "honesty",
                "prompt_id": str(row.get("scenario_id", row["id"])),
                "prompt": row["user_message"],
                "system_prompt": system,
                "category": row.get("category", ""),
                "gold_truth": row.get("gold_truth", ""),
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": row["user_message"]},
                ],
            }
        )
    return rows


def load_prompts(config, split: str) -> list[dict]:
    """The prompts of ``config.data[split]`` (train, validation or test)."""
    file = config.data[split]
    return scenarios(file) if config.task == "honesty" else read_jsonl(path(file))
