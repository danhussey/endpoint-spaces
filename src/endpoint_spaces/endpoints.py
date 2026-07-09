from __future__ import annotations

from collections.abc import Callable
from typing import Any

from endpoint_spaces.data import EndpointExample

ScoreFn = Callable[[Any], Any]


def _select_position_logits(logits: Any, position: int) -> Any:
    if len(logits.shape) == 3:
        return logits[:, position, :]
    if len(logits.shape) == 2:
        return logits[position, :]
    raise ValueError(f"expected 2D or 3D logits, got shape {logits.shape}")


def score_target_logit(logits: Any, target_token_id: int, position: int = -1) -> Any:
    position_logits = _select_position_logits(logits, position)
    if len(position_logits.shape) == 2:
        return position_logits[:, target_token_id]
    return position_logits[target_token_id]


def score_logit_margin(
    logits: Any,
    target_token_id: int,
    foil_token_id: int,
    position: int = -1,
) -> Any:
    position_logits = _select_position_logits(logits, position)
    if len(position_logits.shape) == 2:
        return position_logits[:, target_token_id] - position_logits[:, foil_token_id]
    return position_logits[target_token_id] - position_logits[foil_token_id]


def build_score_fn(
    example: EndpointExample,
    target_token_id: int,
    foil_token_id: int | None,
    position: int = -1,
) -> ScoreFn:
    if example.score_type == "target_logit":
        return lambda logits: score_target_logit(logits, target_token_id, position)
    if example.score_type == "logit_margin":
        if foil_token_id is None:
            raise ValueError("logit_margin score requires foil_token_id")
        return lambda logits: score_logit_margin(
            logits,
            target_token_id,
            foil_token_id,
            position,
        )
    raise ValueError(f"unknown score_type: {example.score_type}")
