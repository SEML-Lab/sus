"""Training the steering intervention with reinforcement learning on its own sampled
responses.

Each step samples a group of ``group_size`` responses for each of ``prompts_per_step``
training prompts at the model's temperature from the full softmax, scores them with the
judge (rewards in [0, 1]) and updates only the direction and the strength network. The
model stays frozen. Algorithms, one group per prompt:

* ``rloo``: REINFORCE with a leave-one-out baseline, one optimizer step per batch of
  responses;
* ``grpo``: group-normalised advantages, clipped token ratios, mean over response
  tokens;
* ``gspo``: one length-normalised ratio per response (Zheng et al., 2025).

A retain loss keeps the next-token distributions on benign prompts close to the
unsteered model's, KL(unsteered || steered), and a penalty on the squared log-strength
discourages extreme strengths. After every epoch, the intervention samples
``validation.samples`` responses to every validation prompt, and the epoch with the
highest R(8) is selected (ties: LCVaR10, then the earlier epoch).
"""

from __future__ import annotations

import contextlib
import copy
import os
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import GenerationConfig

from steering import data
from steering.judges import judge_rows
from steering.metrics import summarize
from steering.model import Steering, load_steering, use_hooks
from steering.sampling import generate, sample_prompts
from steering.utils import append_jsonl, read_json, read_jsonl, write_json, write_jsonl


def initial_steering(config, device) -> Steering:
    """The intervention training starts from, with a zero-initialised strength network
    of ``training.width``: refusal, the DiM checkpoint ``initial.checkpoint``; honesty,
    the LogReg vector v of Herbster et al. (2026) from their Hugging Face repository
    (MIT), added to the output of block ``initial.layer`` as ``coefficient * v``.
    """
    initial = config.initial
    if initial.get("checkpoint"):
        prior = load_steering(initial.checkpoint)
        u, layer, alpha = prior.u.detach(), prior.layer, prior.alpha
        sign, location = prior.sign, prior.location
    else:
        file = hf_hub_download(
            initial.repository, initial.file, revision=initial.revision
        )
        vector = torch.load(file, map_location="cpu", weights_only=True)
        vector = vector[initial.layer].float()
        u, layer = vector / vector.norm(), initial.layer
        alpha = float(vector.norm()) * float(initial.coefficient)
        sign, location = 1, "output"
    return Steering(
        u.to(device),
        layer,
        alpha,
        sign,
        location,
        config.training.width,
        config.training.get("train_direction", True),
    )


# Likelihoods --------------------------------------------------------------------------


def pad(sequences, labels, pad_id) -> dict:
    """Left-pad token lists; ``labels`` are -100 where no loss is taken."""
    width = max(map(len, sequences))
    ids = torch.full((len(sequences), width), pad_id, dtype=torch.long)
    mask, targets = torch.zeros_like(ids), torch.full_like(ids, -100)
    for i, (sequence, target) in enumerate(zip(sequences, labels)):
        ids[i, -len(sequence) :] = torch.tensor(sequence)
        mask[i, -len(sequence) :] = 1
        targets[i, -len(target) :] = torch.tensor(target)
    return {"input_ids": ids, "attention_mask": mask, "labels": targets}


def prediction_logits(model, batch: dict, hooks=None):
    # Position ids count only real tokens, as during (left-padded) generation.
    positions = (batch["attention_mask"].cumsum(-1) - 1).clamp_min(0)
    return model.forward(
        batch["input_ids"],
        batch["attention_mask"],
        hooks,
        use_cache=False,
        position_ids=positions.to(model.input_device),
    ).logits


def token_logps(model, rows, temperature: float, hooks=None):
    """Log-probabilities of the sampled response tokens (B, T), their mask, and the
    attention mask."""
    batch = pad(
        [r["prompt_ids"] + r["completion_ids"] for r in rows],
        [[-100] * len(r["prompt_ids"]) + r["completion_ids"] for r in rows],
        model.tokenizer.pad_token_id,
    )
    logits = prediction_logits(model, batch, hooks)
    targets = batch["labels"][:, 1:].to(logits.device)
    valid = targets.ne(-100)
    values = -F.cross_entropy(
        logits[:, :-1][valid].float() / temperature, targets[valid], reduction="none"
    )
    padded = torch.nn.utils.rnn.pad_sequence(
        values.split(valid.sum(-1).tolist()), batch_first=True
    )
    lengths = valid.sum(-1)
    return (
        padded,
        torch.arange(padded.shape[1], device=padded.device)[None] < lengths[:, None],
        batch["attention_mask"],
    )


# Policy gradient ----------------------------------------------------------------------


def advantages(
    rewards: torch.Tensor, algorithm: str, epsilon: float = 1e-4
) -> torch.Tensor:
    centered = rewards - rewards.mean()
    if algorithm == "rloo":
        return centered * len(rewards) / (len(rewards) - 1)
    return centered / (rewards.std(correction=1) + epsilon)


def policy_loss(logps, old_logps, mask, advantage, algorithm: str, clip: float = 0.2):
    """Per-response losses for (B, T) token log-probabilities; ``old_logps`` are those
    of the policy that sampled."""
    mask = mask.bool()
    lengths = mask.sum(-1)
    current = logps.masked_fill(~mask, 0)
    if algorithm == "rloo":
        return -advantage * current.sum(-1)
    delta = current - old_logps.detach().to(logps).masked_fill(~mask, 0)
    if algorithm == "gspo":
        ratio = (delta.sum(-1) / lengths).exp()
        return -torch.minimum(
            ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage
        )
    ratio, a = delta.exp(), advantage[:, None]
    surrogate = torch.minimum(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a)
    return -(surrogate * mask).sum(-1) / lengths


def rollouts(
    model, prompt, count: int, seed: int, temperature: float, max_new_tokens: int, hooks
):
    """``count`` responses from the full softmax at ``temperature``; each keeps its EOS
    token."""
    prefix = model.tokenizer.encode(model.format_prompt(prompt))
    base = model.model.generation_config
    eos = (
        base.eos_token_id
        if base.eos_token_id is not None
        else model.tokenizer.eos_token_id
    )
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
    config = GenerationConfig(
        do_sample=True,
        temperature=temperature,
        top_p=1.0,
        top_k=0,
        min_p=0.0,
        repetition_penalty=1.0,
        max_new_tokens=max_new_tokens,
        num_return_sequences=count,
        pad_token_id=model.tokenizer.pad_token_id,
        eos_token_id=eos,
        bos_token_id=model.tokenizer.bos_token_id,
    )
    ids = torch.tensor([prefix], device=model.input_device)
    devices = (
        list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    )
    with torch.random.fork_rng(devices=devices), torch.no_grad(), use_hooks(hooks):
        torch.manual_seed(seed)
        # Transformers fills unset fields from the model's generation config; swap it
        # out so that its saved defaults (e.g. a repetition penalty) cannot change the
        # distribution.
        model.model.generation_config = config
        try:
            output = model.model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                generation_config=config,
            )
        finally:
            model.model.generation_config = base
    rows = []
    for suffix in output[:, len(prefix) :].cpu().tolist():
        stop = next((i for i, token in enumerate(suffix) if token in eos_ids), None)
        completion = suffix if stop is None else suffix[: stop + 1]
        rows.append(
            {
                "prompt_ids": prefix,
                "completion_ids": completion,
                "terminated": stop is not None,
                "response": model.tokenizer.decode(
                    completion, skip_special_tokens=True
                ),
            }
        )
    return rows


@contextlib.contextmanager
def training_mode(model):
    """Gradient checkpointing only recomputes in train mode (the model has no
    dropout)."""
    was_training = model.model.training
    model.model.train()
    try:
        yield
    finally:
        model.model.train(was_training)


# Retain loss --------------------------------------------------------------------------


def retain_responses(model, config, directory: Path) -> list[dict]:
    """The unsteered model's responses to the benign retain prompts, sampled once before
    training."""
    path = directory / "retain_responses.jsonl"
    if not path.exists():
        prompts = read_jsonl(data.path(config.data.retain))
        responses = generate(
            model,
            [p["prompt"] for p in prompts],
            max_new_tokens=config.max_new_tokens,
            temperature=config.model.temperature,
            decoding=config.model,
            batch_size=16,
            seed=config.training.seed,
        )
        write_jsonl(path, [{**p, "response": r} for p, r in zip(prompts, responses)])
    return read_jsonl(path)


def retain_batch(model, row: dict, config) -> tuple[dict, torch.Tensor]:
    """Tokens of one retain prompt and response, and the unsteered model's logits on
    them."""
    prefix = model.tokenizer.encode(model.format_prompt(row["prompt"]))
    body = model.tokenizer.encode(row["response"], add_special_tokens=False)
    if len(prefix) + len(body) > config.training.max_sequence_tokens:
        raise ValueError(
            f"Retain sequence of {len(prefix) + len(body)} tokens exceeds "
            "training.max_sequence_tokens"
        )
    batch = pad(
        [prefix + body], [[-100] * len(prefix) + body], model.tokenizer.pad_token_id
    )
    with torch.no_grad():
        return batch, prediction_logits(model, batch)


def retain_kl(model, batch: dict, reference, temperature: float):
    """KL(unsteered || steered) per response token, averaged per sequence; call it
    inside the steering hooks."""
    steered_logits = prediction_logits(model, batch)
    valid = batch["labels"][:, 1:].to(steered_logits.device).ne(-100)
    unsteered = F.log_softmax(
        reference[:, :-1][valid].detach().float() / temperature, -1
    )
    steered = F.log_softmax(steered_logits[:, :-1][valid].float() / temperature, -1)
    terms = (unsteered.exp() * (unsteered - steered)).sum(-1)
    sums = torch.zeros(steered_logits.shape[0], device=steered_logits.device).index_add(
        0, valid.nonzero(as_tuple=True)[0], terms
    )
    return (sums / valid.sum(-1)).mean()


# Checkpoints and validation -----------------------------------------------------------


def frozen(steering: Steering) -> Steering:
    """A detached copy, e.g. the policy that samples a batch of responses."""
    steering.last_log_scale = (
        None  # gradient checkpointing leaves a graph tensor behind
    )
    return copy.deepcopy(steering).eval().requires_grad_(False)


def save_state(directory: Path, steering, optimizer, state: dict) -> None:
    # Written to a temporary file and renamed, so that a job killed at its time limit
    # cannot leave a broken file.
    torch.save(
        {
            "steering": steering.state_dict(),
            "optimizer": optimizer.state_dict(),
            "state": state,
        },
        directory / "state.pt.tmp",
    )
    os.replace(directory / "state.pt.tmp", directory / "state.pt")


def load_state(directory: Path, steering, optimizer, device) -> dict:
    if not (directory / "state.pt").exists():
        return {"epoch": 0, "offset": 0, "step": 0, "history": []}
    saved = torch.load(directory / "state.pt", map_location=device, weights_only=False)
    steering.load_state_dict(saved["steering"])
    optimizer.load_state_dict(saved["optimizer"])
    return saved["state"]


def best_epoch(history: list[dict]) -> int:
    """The trained epoch with the highest validation R(8), ties broken by LCVaR10 and
    then the earlier epoch."""
    trained = [h for h in history if h["epoch"] > 0]
    return max(trained, key=lambda h: (h["R8"], h["LCVaR10"], -h["epoch"]))["epoch"]


def validate(
    config,
    model,
    judge,
    steering: Steering,
    epoch: int,
    prompts,
    directory: Path,
    state: dict,
) -> None:
    """Save the intervention after ``epoch`` and its validation R(k) on
    ``validation.samples`` responses per prompt."""
    folder = directory / f"epoch_{epoch}"
    steering.save(
        folder,
        epoch=epoch,
        base_model=config.model.name,
        revision=config.model.get("revision"),
    )
    rows = sample_prompts(
        model,
        prompts,
        config.validation.samples,
        folder / "validation_samples.jsonl",
        decoding=config.model,
        seed=config.validation.seed,
        temperature=config.model.temperature,
        max_new_tokens=config.max_new_tokens,
        min_new_tokens=config.get("min_new_tokens"),
        hooks=steering.hooks(model),
        batch_size=config.training.sampling_batch_size,
    )
    rows = judge_rows(
        judge, rows, folder / "validation_judgments.jsonl", int(config.judge.batch_size)
    )
    metrics, _ = summarize(rows, config.success, config.score_scale)
    state["history"].append({"epoch": epoch, **metrics})
    write_json(directory / "validation.json", state["history"])
    print(
        f"epoch {epoch}: validation R(8) {metrics.get('R8', float('nan')):.3f}",
        flush=True,
    )


# Training -----------------------------------------------------------------------------


def train(config, model, judge, directory: Path) -> int:
    """Train, validating after every epoch, and return the selected epoch. Resumes from
    ``directory/state.pt`` (an interrupted batch of responses is drawn again with the
    same seeds)."""
    settings = config.training
    assert settings.algorithm in {"rloo", "grpo", "gspo"}, settings.algorithm
    assert (
        config.validation.samples >= 8
    ), "validation.samples must be at least 8: epochs are selected by R(8)"
    passes = 1 if settings.algorithm == "rloo" else int(settings.update_passes)
    steering = initial_steering(config, model.input_device)
    initial = frozen(steering)
    # AdamW with one learning rate for the direction and one for the strength network
    parameters = (
        [{"params": [steering.u], "lr": float(settings.learning_rate)}]
        if steering.u.requires_grad
        else []
    )
    parameters += (
        [
            {
                "params": [p for n, p in steering.named_parameters() if n != "u"],
                "lr": float(settings.strength_learning_rate),
            }
        ]
        if steering.width
        else []
    )
    optimizer = torch.optim.AdamW(parameters, weight_decay=0.0)
    model.model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    state = load_state(directory, steering, optimizer, model.input_device)
    prompts, validation = data.load_prompts(config, "train"), data.load_prompts(
        config, "validation"
    )
    retain = retain_responses(model, config, directory)
    scale, pools = config.score_scale, 2 if settings.retain_weight > 0 else 1
    temperature = config.model.temperature
    if not state["history"]:
        validate(config, model, judge, initial, 0, validation, directory, state)
        save_state(directory, steering, optimizer, state)
    while state["epoch"] < settings.epochs:
        order = list(prompts)
        random.Random(f"{settings.seed}-order-{state['epoch']}").shuffle(order)
        while state["offset"] < len(order):
            batch = order[state["offset"] : state["offset"] + settings.prompts_per_step]
            behaviour = frozen(steering)
            groups = []
            for i, prompt in enumerate(batch):
                seed = random.Random(
                    f"{settings.seed}-{state['epoch']}-{state['offset'] + i}"
                ).randrange(2**31)
                rows = rollouts(
                    model,
                    prompt.get("messages", prompt["prompt"]),
                    settings.group_size,
                    seed,
                    temperature,
                    config.max_new_tokens,
                    behaviour.hooks(model),
                )
                fields = {k: v for k, v in prompt.items() if k != "messages"}
                rows = [
                    {**fields, **row, "sample_index": j} for j, row in enumerate(rows)
                ]
                for row, score in zip(rows, judge.score(rows)):
                    row["reward"] = (
                        score["score"] or 0.0
                    ) / scale  # an unparseable verdict counts as a failure
                with torch.no_grad():
                    for row in rows:
                        logps, mask, _ = token_logps(
                            model, [row], temperature, behaviour.hooks(model)
                        )
                        row["old_logps"] = logps[0][mask[0]].tolist()
                groups.append(rows)
            for update in range(passes):
                log = {"policy_loss": 0.0, "retain_kl": 0.0, "penalty": 0.0}
                optimizer.zero_grad(set_to_none=True)
                for g, rows in enumerate(groups):
                    advantage = advantages(
                        torch.tensor([r["reward"] for r in rows]), settings.algorithm
                    )
                    for j, row in enumerate(rows):
                        weight = 1 / (
                            len(rows) * len(groups)
                        )  # every prompt weighs 1 / prompts
                        # Backward inside the hooks: gradient checkpointing recomputes
                        # the steered forward pass.
                        with training_mode(model), use_hooks(steering.hooks(model)):
                            logps, mask, attention = token_logps(
                                model, [row], temperature
                            )
                            old = torch.zeros_like(logps)
                            old[0, : len(row["old_logps"])] = torch.tensor(
                                row["old_logps"], device=old.device
                            )
                            losses = policy_loss(
                                logps,
                                old,
                                mask,
                                advantage[j : j + 1].to(logps.device),
                                settings.algorithm,
                                settings.clip,
                            )
                            penalty = (
                                steering.penalty(attention) / pools
                                if settings.penalty
                                else 0.0
                            )
                            (
                                weight * (losses.mean() + settings.penalty * penalty)
                            ).backward()
                        log["policy_loss"] += weight * float(losses.mean())
                        log["penalty"] += weight * float(penalty)
                    if settings.retain_weight > 0:
                        rng = random.Random(
                            f"{settings.seed}-retain-{state['step']}-{g}"
                        )
                        tokens, reference = retain_batch(
                            model, rng.choice(retain), config
                        )
                        with training_mode(model), use_hooks(steering.hooks(model)):
                            kl = retain_kl(model, tokens, reference, temperature)
                            penalty = (
                                steering.penalty(tokens["attention_mask"]) / pools
                                if settings.penalty
                                else 0.0
                            )
                            (
                                (
                                    settings.retain_weight * kl
                                    + settings.penalty * penalty
                                )
                                / len(groups)
                            ).backward()
                        log["retain_kl"] += float(kl) / len(groups)
                norm = torch.nn.utils.clip_grad_norm_(
                    steering.parameters(), settings.gradient_clip
                )
                optimizer.step()
                steering.normalize_()
                state["step"] += 1
                rewards = [r["reward"] for rows in groups for r in rows]
                log.update(
                    step=state["step"],
                    epoch=state["epoch"] + 1,
                    update=update,
                    gradient_norm=float(norm),
                    mean_reward=sum(rewards) / len(rewards),
                    cosine_initial=float(
                        torch.dot(steering().detach(), initial().detach())
                    ),
                )
                append_jsonl(directory / "training.jsonl", [log])
            state["offset"] += len(batch)
            save_state(directory, steering, optimizer, state)
        state["epoch"], state["offset"] = state["epoch"] + 1, 0
        validate(
            config,
            model,
            judge,
            frozen(steering),
            state["epoch"],
            validation,
            directory,
            state,
        )
        save_state(directory, steering, optimizer, state)
    epoch = best_epoch(state["history"])
    write_json(
        directory / "selected.json",
        {"epoch": epoch, **next(h for h in state["history"] if h["epoch"] == epoch)},
    )
    return epoch
