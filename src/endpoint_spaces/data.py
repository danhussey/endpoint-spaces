from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from endpoint_spaces.utils import ensure_dir

VALID_SCORE_TYPES = {"target_logit", "logit_margin"}


class EndpointDataError(ValueError):
    """Raised when an endpoint JSONL row is malformed."""


class TokenizerLike(Protocol):
    def encode(self, text: str, add_special_tokens: bool = False) -> Sequence[int]:
        """Return token ids for text."""


@dataclass(frozen=True)
class EndpointExample:
    id: str
    family: str
    prompt: str
    target: str
    foil: str | None
    score_type: str

    def to_json(self) -> dict[str, str | None]:
        return asdict(self)


def validate_endpoint_example(raw: dict[str, Any]) -> EndpointExample:
    required = {"id", "family", "prompt", "target", "foil", "score_type"}
    missing = required - set(raw)
    if missing:
        raise EndpointDataError(f"missing fields: {sorted(missing)}")

    for field in ["id", "family", "prompt", "target", "score_type"]:
        if not isinstance(raw[field], str) or not raw[field]:
            raise EndpointDataError(f"{field} must be a non-empty string")

    foil = raw["foil"]
    if foil is not None and not isinstance(foil, str):
        raise EndpointDataError("foil must be null or a string")

    score_type = raw["score_type"]
    if score_type not in VALID_SCORE_TYPES:
        raise EndpointDataError(f"unknown score_type: {score_type}")
    if score_type == "logit_margin" and not foil:
        raise EndpointDataError("logit_margin examples require a foil")

    return EndpointExample(
        id=raw["id"],
        family=raw["family"],
        prompt=raw["prompt"],
        target=raw["target"],
        foil=foil,
        score_type=score_type,
    )


def load_jsonl(path: Path) -> list[EndpointExample]:
    examples: list[EndpointExample] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise EndpointDataError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(raw, dict):
                raise EndpointDataError(f"{path}:{line_number}: row must be an object")
            try:
                examples.append(validate_endpoint_example(raw))
            except EndpointDataError as exc:
                raise EndpointDataError(f"{path}:{line_number}: {exc}") from exc
    return examples


def load_endpoint_specs(spec_dir: Path) -> list[EndpointExample]:
    paths = sorted(spec_dir.glob("*.jsonl"))
    if not paths:
        raise EndpointDataError(f"no endpoint specs found in {spec_dir}")
    examples: list[EndpointExample] = []
    for path in paths:
        examples.extend(load_jsonl(path))
    return examples


def write_jsonl(path: Path, examples: Sequence[EndpointExample]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example.to_json(), sort_keys=True) + "\n")


def split_by_family(examples: Sequence[EndpointExample]) -> dict[str, list[EndpointExample]]:
    grouped: dict[str, list[EndpointExample]] = defaultdict(list)
    for example in examples:
        grouped[example.family].append(example)
    return {family: sorted(items, key=lambda item: item.id) for family, items in grouped.items()}


def deterministic_train_test_split(
    examples: Sequence[EndpointExample],
    *,
    train_per_family: int,
    test_per_family: int,
    seed: int,
) -> tuple[list[EndpointExample], list[EndpointExample]]:
    train: list[EndpointExample] = []
    test: list[EndpointExample] = []
    for family, family_examples in sorted(split_by_family(examples).items()):
        items = list(family_examples)
        rng = random.Random(f"{seed}:{family}")
        rng.shuffle(items)
        needed = train_per_family + test_per_family
        if len(items) < needed:
            raise EndpointDataError(f"family {family!r} has {len(items)} examples, needs {needed}")
        train.extend(sorted(items[:train_per_family], key=lambda item: item.id))
        test.extend(sorted(items[train_per_family:needed], key=lambda item: item.id))
    return train, test


def tokenizer_ids(tokenizer: TokenizerLike, text: str) -> list[int]:
    try:
        token_ids = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        token_ids = tokenizer.encode(text)
    return [int(token_id) for token_id in token_ids]


def is_single_token(tokenizer: TokenizerLike, text: str) -> bool:
    return len(tokenizer_ids(tokenizer, text)) == 1


def filter_single_token_examples(
    examples: Sequence[EndpointExample],
    tokenizer: TokenizerLike,
) -> list[EndpointExample]:
    filtered: list[EndpointExample] = []
    for example in examples:
        if not is_single_token(tokenizer, example.target):
            continue
        if example.foil is not None and not is_single_token(tokenizer, example.foil):
            continue
        filtered.append(example)
    return filtered


def save_split(
    train: Sequence[EndpointExample],
    test: Sequence[EndpointExample],
    output_dir: Path,
) -> None:
    write_jsonl(output_dir / "train_split.jsonl", train)
    write_jsonl(output_dir / "test_split.jsonl", test)
