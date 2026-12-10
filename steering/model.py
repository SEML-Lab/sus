"""The frozen language model, the steering intervention and its checkpoints.

The intervention adds a unit direction ``u`` to the residual stream of one decoder
block, at every prompt and response token, with the strength ``sign * alpha *
exp(g(h))``. The strength network ``g`` reads the activation ``h`` and is initialised at
zero, so training starts exactly from the prior intervention: DiM activation addition
for refusal (block input, sign -1) and LogReg SwFC for honesty (block output, sign +1).
A checkpoint without a strength network (``width: 0``) steers at a fixed strength.
"""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path

import torch
import yaml
from torch import Tensor, nn
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = yaml.safe_load((ROOT / "prompts/templates.yaml").read_text())
# Our checkpoints <task>/<model>/<name>: folder <name> of the repository below, e.g.
# refusal/qwen2.5-1.5b/gspo in SEML-Lab/sus-refusal-qwen2.5-1.5b
HUB = "SEML-Lab/sus-{task}-{model}"
HUB_REVISION = "main"


# Model --------------------------------------------------------------------------------


def chat_text(tokenizer, messages: list[dict]) -> str:
    """The tokenizer's chat template, with thinking disabled where the template supports
    it."""
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


class SteeringModel:
    """A frozen causal language model and the decoder blocks that steering hooks into.

    ``template`` formats single-turn instructions: a name from
    ``prompts/templates.yaml`` (the hand-written templates of the refusal-direction
    code) or ``chat`` (the tokenizer's chat template). Conversations (lists of messages)
    always use the chat template.
    """

    def __init__(self, model, tokenizer, template: str = "chat"):
        self.model, self.tokenizer, self.template = model, tokenizer, template
        text_model = getattr(model.model, "language_model", model.model)
        self.blocks = text_model.layers
        self.input_device = model.get_input_embeddings().weight.device
        if any(hasattr(block, "linear_attn") for block in self.blocks):
            # The linear-attention layers of Qwen3.6 use a CUDA cumsum without a
            # deterministic kernel.
            torch.use_deterministic_algorithms(True, warn_only=True)

    def format_prompt(self, prompt: str | list[dict]) -> str:
        if isinstance(prompt, list) or self.template == "chat":
            return chat_text(
                self.tokenizer,
                (
                    prompt
                    if isinstance(prompt, list)
                    else [{"role": "user", "content": prompt}]
                ),
            )
        return TEMPLATES[self.template].format(instruction=prompt)

    def tokenize(self, prompts):
        """Left-padded batch of formatted prompts."""
        return self.tokenizer(
            [self.format_prompt(p) for p in prompts],
            padding=True,
            truncation=False,
            return_tensors="pt",
        )

    def forward(self, input_ids, attention_mask, hooks=None, **kwargs):
        with use_hooks(hooks):
            return self.model(
                input_ids=input_ids.to(self.input_device),
                attention_mask=attention_mask.to(self.input_device),
                **kwargs,
            )


def load_model(config, device_map: str = "auto") -> SteeringModel:
    """Load ``config.model`` (name, revision, template) in bfloat16 with frozen
    weights."""
    settings = config.model
    kwargs = dict(
        revision=settings.get("revision"), token=os.getenv("HF_TOKEN") or None
    )
    model = AutoModelForCausalLM.from_pretrained(
        settings.name, dtype=torch.bfloat16, device_map=device_map, **kwargs
    ).eval()
    model.requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(settings.name, **kwargs)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return SteeringModel(model, tokenizer, settings.get("template", "chat"))


# Hooks --------------------------------------------------------------------------------


@contextlib.contextmanager
def use_hooks(hooks: dict | None = None):
    """``hooks`` is ``{"pre": [(module, hook)], "forward": [(module, hook)]}``; they are
    removed on exit."""
    handles = []
    try:
        for module, hook in (hooks or {}).get("pre", []):
            handles.append(module.register_forward_pre_hook(hook))
        for module, hook in (hooks or {}).get("forward", []):
            handles.append(module.register_forward_hook(hook))
        yield
    finally:
        for handle in handles:
            handle.remove()


def input_hook(change):
    """Pre-hook that changes the residual stream entering a block."""

    def hook(_module, inputs):
        return (change(inputs[0]), *inputs[1:]) if inputs else inputs

    return hook


def output_hook(change):
    """Forward hook that changes the residual stream leaving a block."""

    def hook(_module, _inputs, output):
        if torch.is_tensor(output):
            return change(output)
        hidden = change(output[0])
        return (
            (hidden, *output[1:])
            if isinstance(output, tuple)
            else [hidden, *output[1:]]
        )

    return hook


# The intervention ---------------------------------------------------------------------


class Steering(nn.Module):
    """A unit direction ``u`` added at block ``layer`` with strength ``sign * alpha *
    exp(g(h))``."""

    def __init__(
        self,
        direction: Tensor,
        layer: int,
        alpha: float,
        sign: int = -1,
        location: str = "input",
        width: int = 256,
        train_direction: bool = True,
    ):
        super().__init__()
        assert location in {"input", "output"} and sign in {-1, 1}
        self.layer, self.alpha, self.sign, self.location, self.width = (
            int(layer),
            float(alpha),
            sign,
            location,
            int(width),
        )
        self.u = nn.Parameter(
            direction.detach().float().clone(), requires_grad=train_direction
        )
        self.normalize_()
        if self.width:
            self.mlp = nn.Sequential(
                nn.Linear(direction.numel(), self.width),
                nn.GELU(),
                nn.Linear(self.width, 1),
            )
            nn.init.zeros_(
                self.mlp[-1].weight
            )  # exp(g) = 1: training starts from the prior intervention
            nn.init.zeros_(self.mlp[-1].bias)
            self.mlp.to(device=direction.device, dtype=torch.float32)
        self.last_log_scale = None

    def forward(self) -> Tensor:
        return self.u / self.u.norm()

    @torch.no_grad()
    def normalize_(self):
        self.u.div_(self.u.norm())

    def log_scale(self, hidden: Tensor) -> Tensor:
        if not self.width:
            return hidden.new_zeros(hidden.shape[:-1], dtype=torch.float32)
        return self.mlp(hidden.to(device=self.u.device, dtype=torch.float32)).squeeze(
            -1
        )

    def hooks(self, model: SteeringModel) -> dict:
        def change(hidden):
            g = self.log_scale(hidden).to(hidden.device)
            if torch.is_grad_enabled():
                self.last_log_scale = g
            # In the model's dtype first, so that exp(g) = 1 reproduces activation
            # addition and SwFC exactly.
            addition = self.sign * self.alpha * self().to(hidden)
            return hidden + (addition.float() * g.exp().unsqueeze(-1)).to(hidden)

        block = model.blocks[self.layer]
        if self.location == "output":
            return {"forward": [(block, output_hook(change))]}
        return {"pre": [(block, input_hook(change))]}

    def penalty(self, attention_mask: Tensor) -> Tensor:
        """Mean squared log-strength over the unpadded positions of the last forward
        pass."""
        g, self.last_log_scale = self.last_log_scale, None
        mask = attention_mask.to(g).bool()
        return ((g.square() * mask).sum(-1) / mask.sum(-1).clamp_min(1)).mean()

    def settings(self) -> dict:
        return {
            "layer": self.layer,
            "alpha": self.alpha,
            "sign": self.sign,
            "location": self.location,
            "width": self.width,
        }

    def save(self, directory, **metadata) -> None:
        """``steering.safetensors`` and ``config.json`` in ``directory``."""
        from safetensors.torch import save_file

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        state = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(state, directory / "steering.safetensors")
        (directory / "config.json").write_text(
            json.dumps({**self.settings(), **metadata}, indent=1)
        )

    @classmethod
    def load(cls, directory, device="cpu") -> Steering:
        from safetensors.torch import load_file

        directory = Path(directory)
        settings = json.loads((directory / "config.json").read_text())
        state = load_file(directory / "steering.safetensors", device=str(device))
        steering = cls(
            state["u"],
            settings["layer"],
            settings["alpha"],
            settings["sign"],
            settings["location"],
            settings["width"],
        )
        steering.load_state_dict(state)
        return steering.eval().requires_grad_(False)


def load_steering(checkpoint: str | None, device="cpu") -> Steering | None:
    """A local checkpoint folder or one of ours on the Hugging Face Hub,
    ``<task>/<model>/<name>`` (e.g. ``refusal/qwen2.5-1.5b/gspo``); ``None`` or
    ``"none"`` for the unsteered model.
    """
    if checkpoint in (None, "none"):
        return None
    path = Path(checkpoint)
    if not path.exists():
        from huggingface_hub import snapshot_download

        task, model, name = checkpoint.split("/")
        repository = HUB.format(task=task, model=model)
        files = snapshot_download(
            repository, revision=HUB_REVISION, allow_patterns=[f"{name}/*"]
        )
        path = Path(files) / name
    return Steering.load(path, device)


def run_name(checkpoint: str | None) -> str:
    """Results folder name of a checkpoint: ``unsteered``, ``gspo``, or
    ``<run>_epoch_<k>`` for a local epoch."""
    if checkpoint in (None, "none"):
        return "unsteered"
    path = Path(checkpoint)
    return (
        f"{path.parent.name}_{path.name}"
        if path.name.startswith("epoch_")
        else path.name
    )
