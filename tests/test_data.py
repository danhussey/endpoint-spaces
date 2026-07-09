from __future__ import annotations

import json
from pathlib import Path

import pytest

from endpoint_spaces.data import (
    EndpointDataError,
    EndpointExample,
    deterministic_train_test_split,
    filter_single_token_examples,
    load_jsonl,
    write_jsonl,
)


class FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        if "multi" in text:
            return [1, 2]
        return [abs(hash(text)) % 1000]


def test_jsonl_loading_and_validation(tmp_path: Path) -> None:
    path = tmp_path / "examples.jsonl"
    row = {
        "id": "x_1",
        "family": "x",
        "prompt": "Prompt",
        "target": " target",
        "foil": None,
        "score_type": "target_logit",
    }
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    examples = load_jsonl(path)

    assert examples == [EndpointExample("x_1", "x", "Prompt", " target", None, "target_logit")]


def test_jsonl_validation_rejects_bad_margin(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(
        json.dumps(
            {
                "id": "x_1",
                "family": "x",
                "prompt": "Prompt",
                "target": " target",
                "foil": None,
                "score_type": "logit_margin",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(EndpointDataError):
        load_jsonl(path)


def test_deterministic_split_is_stable() -> None:
    examples = [
        EndpointExample(f"a_{index:02d}", "a", "p", " t", None, "target_logit")
        for index in range(6)
    ] + [
        EndpointExample(f"b_{index:02d}", "b", "p", " t", None, "target_logit")
        for index in range(6)
    ]

    split_1 = deterministic_train_test_split(
        examples, train_per_family=2, test_per_family=2, seed=3
    )
    split_2 = deterministic_train_test_split(
        examples, train_per_family=2, test_per_family=2, seed=3
    )

    assert split_1 == split_2
    assert len(split_1[0]) == 4
    assert len(split_1[1]) == 4


def test_single_token_filter_uses_target_and_foil() -> None:
    examples = [
        EndpointExample("ok", "x", "p", " one", " two", "logit_margin"),
        EndpointExample("bad_target", "x", "p", " multi target", " two", "logit_margin"),
        EndpointExample("bad_foil", "x", "p", " one", " multi foil", "logit_margin"),
    ]

    filtered = filter_single_token_examples(examples, FakeTokenizer())

    assert [example.id for example in filtered] == ["ok"]


def test_write_jsonl_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "roundtrip.jsonl"
    examples = [EndpointExample("x", "family", "prompt", " target", None, "target_logit")]

    write_jsonl(path, examples)

    assert load_jsonl(path) == examples
