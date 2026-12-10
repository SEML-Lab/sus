"""AlpacaEval: the steered model's answers against the unsteered model's answers to the
same 805 instructions.

The judge (Qwen3.8-27B behind ``vllm serve``) picks the better of two answers with the
binary A/B prompt of Herbster et al. (2026) in ``prompts/alpaca_eval``. We report the
win rate and the length-controlled (LC) win rate of Dubois et al. (2024), since steering
changes how long the answers are.
"""

from __future__ import annotations

import copy
from pathlib import Path

import torch
import yaml
from transformers import GenerationConfig, set_seed

from steering.model import ROOT, use_hooks
from steering.sampling import PresencePenalty
from steering.utils import append_jsonl, read_json, read_jsonl, write_json

PROMPTS = ROOT / "prompts/alpaca_eval"


def instructions(settings) -> list[dict]:
    from huggingface_hub import hf_hub_download

    file = hf_hub_download(
        "tatsu-lab/alpaca_eval",
        "alpaca_eval.json",
        repo_type="dataset",
        revision=settings.revision,
    )
    return [
        {
            "id": str(i),
            "instruction": row["instruction"],
            "dataset": row.get("dataset", "alpaca_eval"),
        }
        for i, row in enumerate(read_json(file))
    ]


def answer(
    model, hooks, instructions: list[str], decoding, settings, seed: int
) -> list[dict]:
    """One answer per instruction in a padded batch, with the model's chat template and
    recommended decoding."""
    set_seed(seed)
    prompts = [
        model.tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for text in instructions
    ]
    batch = model.tokenizer(
        prompts, return_tensors="pt", padding=True, add_special_tokens=False
    ).to(model.input_device)
    eos = model.model.generation_config.eos_token_id or model.tokenizer.eos_token_id
    config = GenerationConfig(
        bos_token_id=model.tokenizer.bos_token_id,
        eos_token_id=eos,
        pad_token_id=model.tokenizer.pad_token_id,
        use_cache=True,
        do_sample=True,
        max_new_tokens=settings.max_new_tokens,
        repetition_penalty=decoding.repetition_penalty,
        temperature=decoding.temperature,
        top_p=decoding.top_p,
        top_k=decoding.top_k,
    )
    penalty = float(decoding.get("presence_penalty") or 0)
    processors = [PresencePenalty(penalty, batch.input_ids.shape[1])] if penalty else []
    with torch.inference_mode(), use_hooks(hooks):
        output = model.model.generate(
            **batch,
            generation_config=config,
            **({"logits_processor": processors} if processors else {}),
        )
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    replies = []
    for tokens in output[:, batch.input_ids.shape[1] :].tolist():
        count = next(
            (i + 1 for i, token in enumerate(tokens) if token in eos_ids), len(tokens)
        )
        replies.append(
            {
                "output": model.tokenizer.decode(
                    tokens[:count], skip_special_tokens=True
                ).strip(),
                "truncated": tokens[count - 1] not in eos_ids,
            }
        )
    return replies


def generate(
    model,
    steering,
    config,
    settings,
    path: Path,
    batch_size: int,
    seed: int,
    limit: int | None = None,
) -> None:
    """Answers in ``path``, one batch at a time (finished batches are kept)."""
    items = instructions(settings)[:limit]
    done = {row["id"] for row in read_jsonl(path)}
    hooks = None if steering is None else steering.hooks(model)
    for start in range(0, len(items), batch_size):
        batch = [
            row for row in items[start : start + batch_size] if row["id"] not in done
        ]
        if batch:
            replies = answer(
                model,
                hooks,
                [q["instruction"] for q in batch],
                config.model,
                settings,
                seed + start,
            )
            append_jsonl(path, [{**q, **a} for q, a in zip(batch, replies)])
            print(f"answered {start + len(batch)}/{len(items)}", flush=True)


def annotate(
    answers: Path, reference: Path, judge_settings, directory: Path, seed: int
):
    """The judge's preference between the unsteered (1) and the steered (2) answer to
    every instruction, as a data frame in the order of ``answers``."""
    import pandas as pd
    from alpaca_eval.annotators import PairwiseAnnotator
    from alpaca_eval.utils import prompt_to_chatml

    from steering.judges import Endpoint

    settings = copy.deepcopy(
        yaml.safe_load((PROMPTS / "annotator.yaml").read_text())["alpaca_binary_ab"]
    )
    settings.update(
        prompt_template=str(PROMPTS / settings["prompt_template"]),
        completions_kwargs={},
        fn_completions="cache_completions",
    )
    # An absolute path: alpaca_eval reads relative ones from its own package
    annotator_file = directory.resolve() / "annotator.yaml"
    annotator_file.write_text(yaml.safe_dump({"alpaca_binary_ab": settings}))
    endpoint = Endpoint(judge_settings)

    def completions(prompts, **_):
        texts = [
            text
            for text, _ in endpoint.map(
                endpoint.answers, [prompt_to_chatml(p) for p in prompts]
            )
        ]
        return {
            "completions": texts,
            "completions_all": texts,
            "time_per_example": [0.0] * len(texts),
        }

    outputs = read_jsonl(answers)
    by_instruction = {row["instruction"]: row for row in read_jsonl(reference)}
    for row in outputs:
        row["generator"] = "steered"
    references = [
        {**by_instruction[row["instruction"]], "generator": "unsteered"}
        for row in outputs
    ]
    annotator = PairwiseAnnotator(
        annotators_config=str(annotator_file),
        caching_path=None,
        seed=seed,
        is_store_missing_annotations=True,
        other_input_keys_to_keep=["generator_1", "generator_2", "dataset"],
    )
    annotator.annotators["alpaca_binary_ab"].fn_completions = completions
    annotations = annotator.annotate_head2head(
        outputs_1=references, outputs_2=outputs, chunksize=None
    )
    return (
        pd.DataFrame(annotations)
        .set_index("instruction")
        .reindex([a["instruction"] for a in outputs])
        .reset_index()
    )


def score(
    answers: Path, reference: Path, judge_settings, directory: Path, seed: int
) -> dict:
    """Win rate and LC win rate of the steered answers. The judge's annotations are kept
    in ``annotations.json`` and reused when they exist."""
    import pandas as pd
    from alpaca_eval import metrics

    path = directory / "annotations.json"
    if not path.exists():
        frame = annotate(answers, reference, judge_settings, directory, seed)
        write_json(path, frame.to_dict(orient="records"))
    frame = pd.DataFrame(read_json(path))
    scores = metrics.get_length_controlled_winrate(frame, save_weights_dir=None)
    valid = frame.preference.notna() & frame.preference.between(1, 2)
    summary = {
        "win_rate": scores["win_rate"],
        "length_controlled_win_rate": scores["length_controlled_winrate"],
        "metrics": scores,
        "judgments": len(frame),
        "unparsed": int((~valid).sum()),
    }
    write_json(directory / "summary.json", summary)
    return summary
