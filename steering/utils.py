"""Configs, seeding and JSON files."""

from __future__ import annotations

import json
from pathlib import Path

from omegaconf import OmegaConf

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def load_config(path: str, overrides: list[str] = ()):
    """A task config (with ``configs/judges.yaml`` and ``configs/benchmarks.yaml``) and
    ``key=value`` overrides, e.g. ``training.algorithm=rloo`` or
    ``judges.gpt_oss.base_url=http://node:8000/v1``.
    """
    shared = [
        OmegaConf.load(CONFIGS / name) for name in ("judges.yaml", "benchmarks.yaml")
    ]
    return OmegaConf.merge(
        *shared, OmegaConf.load(path), OmegaConf.from_dotlist(list(overrides))
    )


def seed_everything(seed: int) -> None:
    """Seed every RNG and ask PyTorch for deterministic kernels (with a warning where
    none exists)."""
    import torch
    from transformers import set_seed

    set_seed(seed, deterministic=True)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value) -> None:
    """Numpy and torch values become numbers or lists, anything else that JSON lacks
    becomes its string."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plain = lambda v: v.tolist() if hasattr(v, "tolist") else str(v)  # noqa: E731
    Path(path).write_text(json.dumps(value, indent=1, default=plain))


def read_jsonl(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(row) + "\n" for row in rows))


def append_jsonl(path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("a") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in rows)
