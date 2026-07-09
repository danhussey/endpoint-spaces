from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any

from endpoint_spaces.utils import ensure_dir, make_run_id, write_json


@dataclass(frozen=True)
class ModelConfig:
    model_name: str = "gpt2-small"
    layer: int = 6
    residual_hook_name: str = "blocks.6.hook_resid_post"
    device: str = "cpu"


@dataclass(frozen=True)
class EndpointConfig:
    spec_dir: str = "data/endpoint_specs"
    train_examples_per_family: int = 8
    test_examples_per_family: int = 4
    require_single_token: bool = True


@dataclass(frozen=True)
class SubspaceConfig:
    rank: int = 16
    normalize_rows: bool = True
    random_controls: int = 1


@dataclass(frozen=True)
class EvaluationConfig:
    alpha_values: list[float] = field(default_factory=lambda: [0.25, 0.5, 1.0])
    include_interventions: bool = False


@dataclass(frozen=True)
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    endpoints: EndpointConfig = field(default_factory=EndpointConfig)
    subspace: SubspaceConfig = field(default_factory=SubspaceConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    seed: int = 0
    output_dir: str = "runs"
    run_id: str = field(default_factory=make_run_id)
    synthetic_d_model: int = 64
    synthetic_smoke: bool = False


@dataclass(frozen=True)
class RunPaths:
    root: Path

    @property
    def config(self) -> Path:
        return self.root / "config.json"

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def gradients(self) -> Path:
        return self.root / "gradients"

    @property
    def subspaces(self) -> Path:
        return self.root / "subspaces"

    @property
    def metrics(self) -> Path:
        return self.root / "metrics"

    @property
    def figures(self) -> Path:
        return self.root / "figures"

    @property
    def summary(self) -> Path:
        return self.root / "summary.md"

    @property
    def one_page_blog(self) -> Path:
        return self.root / "one_page_blog.md"

    def create(self) -> None:
        for path in [
            self.root,
            self.data,
            self.gradients,
            self.subspaces,
            self.metrics,
            self.figures,
        ]:
            ensure_dir(path)


def residual_hook_name(layer: int) -> str:
    return f"blocks.{layer}.hook_resid_post"


def make_config(
    *,
    model_name: str = "gpt2-small",
    layer: int = 6,
    rank: int = 16,
    seed: int = 0,
    device: str = "cpu",
    output_dir: str = "runs",
    train_examples_per_family: int = 8,
    test_examples_per_family: int = 4,
    synthetic_smoke: bool = False,
    synthetic_d_model: int = 64,
    run_id: str | None = None,
) -> ExperimentConfig:
    return ExperimentConfig(
        model=ModelConfig(
            model_name=model_name,
            layer=layer,
            residual_hook_name=residual_hook_name(layer),
            device=device,
        ),
        endpoints=EndpointConfig(
            train_examples_per_family=train_examples_per_family,
            test_examples_per_family=test_examples_per_family,
        ),
        subspace=SubspaceConfig(rank=rank),
        seed=seed,
        output_dir=output_dir,
        run_id=run_id or make_run_id("smoke" if synthetic_smoke else "run"),
        synthetic_smoke=synthetic_smoke,
        synthetic_d_model=synthetic_d_model,
    )


def to_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return {key: to_jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [to_jsonable(item) for item in value]
    return value


def run_paths(config: ExperimentConfig, base_dir: Path | None = None) -> RunPaths:
    output_dir = Path(config.output_dir)
    if base_dir is not None and not output_dir.is_absolute():
        output_dir = base_dir / output_dir
    return RunPaths(output_dir / config.run_id)


def save_config(config: ExperimentConfig, paths: RunPaths) -> None:
    write_json(paths.config, to_jsonable(config))
