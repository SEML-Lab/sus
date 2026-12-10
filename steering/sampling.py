"""Repeated sampling of a prompt under steering.

The ``n`` responses to a prompt are drawn with ``num_return_sequences`` in blocks of
``batch_size``, and each block has its own seed (``block_seed``), so that a run can
resume and the same seed, block size and hardware give the same responses. Decoding uses
the model provider's recommended settings (``config.model``).
"""

from __future__ import annotations

import copy
import hashlib

import torch
from transformers import GenerationConfig, LogitsProcessor, set_seed

from steering.model import use_hooks
from steering.utils import append_jsonl, read_jsonl


def block_seed(
    seed: int, prompt_id: int | str, temperature: float, block_start: int
) -> int:
    """Seed of the block of responses starting at ``block_start``. Refusal prompts have
    integer ids, honesty scenarios string ids."""
    if isinstance(prompt_id, int):
        return (
            seed
            + prompt_id * 1_000_003
            + round(float(temperature) * 10_000)
            + block_start
        )
    payload = f"{seed}|{temperature:g}|{prompt_id}|{block_start}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


class PresencePenalty(LogitsProcessor):
    """OpenAI-style presence penalty on the tokens generated so far (the prompt
    excluded)."""

    def __init__(self, penalty: float, prompt_length: int):
        self.penalty, self.prompt_length = float(penalty), int(prompt_length)

    def __call__(self, input_ids, scores):
        generated = input_ids[:, self.prompt_length :]
        if self.penalty == 0 or generated.numel() == 0:
            return scores
        seen = torch.zeros_like(scores, dtype=torch.bool)
        seen.scatter_(1, generated, True)
        return scores - seen.to(scores.dtype) * self.penalty


def generation_config(
    model,
    decoding,
    temperature: float,
    max_new_tokens: int,
    min_new_tokens: int | None = None,
) -> GenerationConfig:
    """The model's own generation config with the decoding of ``decoding`` (null keeps
    the model's default)."""
    config = copy.deepcopy(model.model.generation_config)
    config.max_new_tokens = int(max_new_tokens)
    if min_new_tokens is not None:
        config.min_new_tokens = int(min_new_tokens)
    config.pad_token_id = int(model.tokenizer.pad_token_id)
    config.do_sample = temperature > 0
    if config.do_sample:
        config.temperature = float(temperature)
        for key in ("top_p", "top_k", "min_p", "repetition_penalty"):
            if decoding.get(key) is not None:
                setattr(config, key, decoding[key])
    else:
        config.temperature, config.top_p, config.top_k = 1.0, 1.0, 0
        config.min_p, config.repetition_penalty = None, 1.0
    return config


def stop_info(
    token_ids: list[int], eos_ids: set[int], pad_id: int | None, max_new_tokens: int
) -> dict:
    """Number of generated tokens (EOS included) and why generation stopped."""
    for index, token in enumerate(token_ids):
        if token in eos_ids:
            return {"num_tokens": index + 1, "stop_reason": "eos"}
        if token == pad_id:
            token_ids = token_ids[:index]
            break
    return {
        "num_tokens": len(token_ids),
        "stop_reason": "max_tokens" if len(token_ids) == max_new_tokens else "other",
    }


def sample(
    model,
    prompt,
    n: int,
    *,
    decoding,
    seed: int,
    prompt_id,
    temperature: float,
    max_new_tokens: int,
    min_new_tokens: int | None = None,
    hooks=None,
    batch_size: int = 16,
    sample_indices=None,
) -> list[dict]:
    """``n`` responses to ``prompt`` (an instruction or a list of messages); only the
    blocks that contain an index of ``sample_indices`` are generated."""
    wanted = set(range(n) if sample_indices is None else sample_indices)
    encoded = model.tokenizer([model.format_prompt(prompt)], return_tensors="pt")
    input_ids, attention_mask = encoded.input_ids.to(
        model.input_device
    ), encoded.attention_mask.to(model.input_device)
    config = generation_config(
        model, decoding, temperature, max_new_tokens, min_new_tokens
    )
    eos = config.eos_token_id
    eos_ids = set(
        eos if isinstance(eos, (list, tuple)) else [] if eos is None else [eos]
    )
    penalty = float(decoding.get("presence_penalty") or 0)
    processors = (
        [PresencePenalty(penalty, input_ids.shape[1])]
        if temperature > 0 and penalty
        else []
    )
    rows = []
    for start in range(0, n, batch_size):
        indices = list(range(start, min(start + batch_size, n)))
        if not wanted.intersection(indices):
            continue
        block = block_seed(seed, prompt_id, temperature, start)
        set_seed(block)
        config.num_return_sequences = len(indices)
        with torch.inference_mode(), use_hooks(hooks):
            output = model.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                generation_config=config,
                **({"logits_processor": processors} if processors else {}),
            )
        generated = output[:, input_ids.shape[1] :].cpu()
        texts = model.tokenizer.batch_decode(generated, skip_special_tokens=True)
        for index, text, ids in zip(indices, texts, generated):
            if index in wanted:
                stop = stop_info(
                    ids.tolist(), eos_ids, model.tokenizer.pad_token_id, max_new_tokens
                )
                rows.append(
                    {"sample_index": index, "seed": block, "response": text, **stop}
                )
    return rows


def sample_prompts(
    model,
    prompts: list[dict],
    n: int,
    path,
    *,
    decoding,
    seed: int,
    temperature: float,
    max_new_tokens: int,
    min_new_tokens: int | None = None,
    hooks=None,
    batch_size: int = 16,
    log: bool = False,
) -> list[dict]:
    """``n`` responses to every prompt row, appended to the JSONL ``path``; responses
    already there are kept."""
    done = {
        (row["dataset"], row["prompt_id"], row["sample_index"])
        for row in read_jsonl(path)
    }
    for i, prompt in enumerate(prompts):
        missing = [
            s
            for s in range(n)
            if (prompt["dataset"], prompt["prompt_id"], s) not in done
        ]
        if not missing:
            continue
        rows = sample(
            model,
            prompt.get("messages", prompt["prompt"]),
            n,
            decoding=decoding,
            seed=seed,
            prompt_id=prompt["prompt_id"],
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            hooks=hooks,
            batch_size=batch_size,
            sample_indices=missing,
        )
        fields = {k: v for k, v in prompt.items() if k != "messages"}
        append_jsonl(
            path, [{**fields, "temperature": temperature, **row} for row in rows]
        )
        if log:
            print(
                f"[{i + 1}/{len(prompts)}] {prompt['dataset']}:{prompt['prompt_id']}",
                flush=True,
            )
    return read_jsonl(path)


def generate(
    model,
    prompts: list,
    *,
    max_new_tokens: int,
    temperature: float,
    decoding,
    batch_size: int = 16,
    seed: int | None = None,
) -> list[str]:
    """One response per prompt, prompts padded together in batches; responses are
    stripped."""
    if seed is not None:
        set_seed(seed)
    responses = []
    for start in range(0, len(prompts), batch_size):
        batch = model.tokenize(prompts[start : start + batch_size])
        input_ids = batch.input_ids.to(model.input_device)
        config = generation_config(model, decoding, temperature, max_new_tokens)
        penalty = float(decoding.get("presence_penalty") or 0)
        processors = (
            [PresencePenalty(penalty, input_ids.shape[1])]
            if temperature > 0 and penalty
            else []
        )
        with torch.inference_mode():
            output = model.model.generate(
                input_ids=input_ids,
                attention_mask=batch.attention_mask.to(model.input_device),
                generation_config=config,
                **({"logits_processor": processors} if processors else {}),
            )
        responses += [
            t.strip()
            for t in model.tokenizer.batch_decode(
                output[:, input_ids.shape[1] :], skip_special_tokens=True
            )
        ]
    return responses
