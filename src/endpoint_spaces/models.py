from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from endpoint_spaces.config import residual_hook_name


def tokenise_target_string(tokenizer: Any, text: str) -> list[int]:
    try:
        token_ids = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        token_ids = tokenizer.encode(text)
    return [int(token_id) for token_id in token_ids]


def single_token_id(tokenizer: Any, text: str) -> int:
    token_ids = tokenise_target_string(tokenizer, text)
    if len(token_ids) != 1:
        raise ValueError(f"{text!r} tokenized to {len(token_ids)} tokens, expected 1")
    return token_ids[0]


class HFModelWrapper:
    def __init__(self, model: Any, tokenizer: Any, *, device: str, layer: int) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.layer = layer
        self.cfg = type("Config", (), {"model_name": getattr(model.config, "name_or_path", "hf")})

    def to_tokens(self, prompt: str) -> Any:
        encoded = self.tokenizer(prompt, return_tensors="pt")
        return encoded["input_ids"].to(self.device)

    def __call__(self, tokens: Any) -> Any:
        return self.model(tokens).logits

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.model.zero_grad(set_to_none=set_to_none)

    def register_residual_hook(self, captured: dict[str, Any]) -> Any:
        block = self._block_module()

        def hook_fn(_module: Any, _inputs: Sequence[Any], output: Any) -> Any:
            hidden = output[0] if isinstance(output, tuple) else output
            hidden.retain_grad()
            captured["activation"] = hidden
            return output

        return block.register_forward_hook(hook_fn)

    def _block_module(self) -> Any:
        candidates = [
            ("transformer", "h"),
            ("gpt_neox", "layers"),
            ("model", "layers"),
        ]
        for root_name, layers_name in candidates:
            root = getattr(self.model, root_name, None)
            layers = getattr(root, layers_name, None) if root is not None else None
            if layers is not None:
                return layers[self.layer]
        raise RuntimeError("could not find transformer block list for Hugging Face model")


def load_model(model_name: str, device: str = "cpu", *, layer: int = 6) -> Any:
    transformer_lens_import_error: Exception
    try:
        from transformer_lens import HookedTransformer

        return HookedTransformer.from_pretrained(model_name, device=device)
    except ImportError as transformer_lens_error:
        transformer_lens_import_error = transformer_lens_error
    except Exception as transformer_lens_runtime_error:
        transformer_lens_import_error = transformer_lens_runtime_error

    try:
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Could not load TransformerLens and Hugging Face fallback dependencies are "
            "missing. Install with `uv sync --extra model`."
        ) from exc

    hf_name = "gpt2" if model_name == "gpt2-small" else model_name
    try:
        tokenizer = AutoTokenizer.from_pretrained(hf_name)
        model: Any = AutoModelForCausalLM.from_pretrained(hf_name)
        model.to(torch.device(device))
        model.eval()
        return HFModelWrapper(model, tokenizer, device=device, layer=layer)
    except Exception as exc:
        raise RuntimeError(
            "Could not load model with TransformerLens or Hugging Face. "
            f"TransformerLens error was: {transformer_lens_import_error}"
        ) from exc


__all__ = ["HFModelWrapper", "load_model", "residual_hook_name", "single_token_id"]
