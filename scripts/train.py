r"""Train the steering direction and strength network with reinforcement learning.

    python scripts/train.py configs/refusal/qwen2.5-1.5b.yaml training.algorithm=gspo
    python scripts/train.py configs/honesty/qwen3.6-27b.yaml training.algorithm=rloo \
        judges.gpt_oss.base_url=http://localhost:8000/v1

Writes to ``runs/<task>/<model>/<algorithm>`` (or ``output=<folder>``): the intervention
after every epoch (``epoch_<k>/``), the validation results (``validation.json``) and the
selected epoch (``selected.json``). A stopped run resumes where it stopped.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from omegaconf import OmegaConf

from steering import rl
from steering.judges import load_judge
from steering.model import load_model
from steering.utils import load_config, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config")
    parser.add_argument("overrides", nargs="*", help="key=value")
    args = parser.parse_args()
    config = load_config(args.config, args.overrides)
    directory = Path(
        config.get("output")
        or f"runs/{config.task}/{config.name}/{config.training.algorithm}"
    )
    directory.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, directory / "config.yaml", resolve=True)
    seed_everything(config.training.seed)
    model = load_model(config)
    judge = load_judge(config.judge)
    epoch = rl.train(config, model, judge, directory)
    print(f"Selected epoch {epoch}: {directory / f'epoch_{epoch}'}", flush=True)


if __name__ == "__main__":
    main()
