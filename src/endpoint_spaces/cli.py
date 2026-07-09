from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from endpoint_spaces.config import ExperimentConfig, make_config, run_paths, save_config
from endpoint_spaces.data import (
    deterministic_train_test_split,
    filter_single_token_examples,
    load_endpoint_specs,
    save_split,
    split_by_family,
)
from endpoint_spaces.gradients import (
    collect_gradients_for_family,
    load_gradient_array,
    save_gradients_by_family,
    synthetic_gradients_by_family,
)
from endpoint_spaces.interventions import evaluate_linearized_interventions
from endpoint_spaces.metrics import (
    compute_diagonal_advantage,
    compute_projection_energy_matrix,
    read_csv,
    write_csv,
)
from endpoint_spaces.models import load_model
from endpoint_spaces.plotting import save_diagonal_advantage_bars, save_projection_heatmap
from endpoint_spaces.reporting import write_reports
from endpoint_spaces.spaces import (
    Subspace,
    fit_subspace,
    load_subspace,
    random_subspace,
    save_subspace,
)
from endpoint_spaces.specs import write_default_endpoint_specs

REPO_ROOT = Path(__file__).resolve().parents[2]


def _spec_dir(config: ExperimentConfig, repo_root: Path) -> Path:
    spec_dir = Path(config.endpoints.spec_dir)
    return spec_dir if spec_dir.is_absolute() else repo_root / spec_dir


def _load_or_create_specs(config: ExperimentConfig, repo_root: Path) -> Any:
    spec_dir = _spec_dir(config, repo_root)
    if not list(spec_dir.glob("*.jsonl")):
        write_default_endpoint_specs(spec_dir)
    return load_endpoint_specs(spec_dir)


def _fit_and_save_subspaces(
    config: ExperimentConfig,
    gradients_by_family: dict[str, Any],
    *,
    d_model: int,
    subspace_dir: Path,
) -> dict[str, Subspace]:
    subspaces: dict[str, Subspace] = {}
    for family, gradients in sorted(gradients_by_family.items()):
        subspace = fit_subspace(
            gradients,
            config.subspace.rank,
            normalize_rows=config.subspace.normalize_rows,
            name=family,
            source_family=family,
            layer=config.model.layer,
            model_name=config.model.model_name,
        )
        save_subspace(subspace, subspace_dir)
        subspaces[subspace.name] = subspace
    random_control = random_subspace(
        d_model,
        config.subspace.rank,
        config.seed + 10_000,
        name="random",
        layer=config.model.layer,
        model_name=config.model.model_name,
    )
    save_subspace(random_control, subspace_dir)
    subspaces[random_control.name] = random_control
    return subspaces


def run_pipeline(config: ExperimentConfig, *, repo_root: Path = REPO_ROOT) -> Path:
    paths = run_paths(config, base_dir=repo_root)
    paths.create()
    save_config(config, paths)

    examples = _load_or_create_specs(config, repo_root)
    model = None
    if not config.synthetic_smoke:
        model = load_model(config.model.model_name, config.model.device, layer=config.model.layer)
        tokenizer = getattr(model, "tokenizer", None)
        if tokenizer is None:
            raise RuntimeError("loaded model does not expose a tokenizer")
        if config.endpoints.require_single_token:
            examples = filter_single_token_examples(examples, tokenizer)

    train, test = deterministic_train_test_split(
        examples,
        train_per_family=config.endpoints.train_examples_per_family,
        test_per_family=config.endpoints.test_examples_per_family,
        seed=config.seed,
    )
    save_split(train, test, paths.data)
    train_examples_by_family = split_by_family(train)
    test_examples_by_family = split_by_family(test)

    if config.synthetic_smoke:
        train_gradients = synthetic_gradients_by_family(
            train,
            d_model=config.synthetic_d_model,
            seed=config.seed,
        )
        test_gradients = synthetic_gradients_by_family(
            test,
            d_model=config.synthetic_d_model,
            seed=config.seed,
        )
        d_model = config.synthetic_d_model
        save_gradients_by_family(
            paths.gradients,
            train_gradients,
            train_examples_by_family,
            split_name="train",
        )
        save_gradients_by_family(
            paths.gradients,
            test_gradients,
            test_examples_by_family,
            split_name="test",
        )
    else:
        if model is None:
            raise RuntimeError("model was not loaded")
        train_gradients = {}
        test_gradients = {}
        for family, items in sorted(train_examples_by_family.items()):
            train_gradients[family] = collect_gradients_for_family(
                model,
                items,
                hook_name=config.model.residual_hook_name,
                output_dir=paths.gradients,
                split_name="train",
            )
        for family, items in sorted(test_examples_by_family.items()):
            test_gradients[family] = collect_gradients_for_family(
                model,
                items,
                hook_name=config.model.residual_hook_name,
                output_dir=paths.gradients,
                split_name="test",
            )
        first_family = next(iter(train_gradients))
        d_model = int(train_gradients[first_family].shape[1])

    subspaces = _fit_and_save_subspaces(
        config,
        train_gradients,
        d_model=d_model,
        subspace_dir=paths.subspaces,
    )
    projection_rows = compute_projection_energy_matrix(test_gradients, subspaces)
    advantage_rows = compute_diagonal_advantage(projection_rows)
    write_csv(paths.metrics / "projection_energy.csv", projection_rows)
    write_csv(paths.metrics / "diagonal_advantage.csv", advantage_rows)

    intervention_rows = evaluate_linearized_interventions(
        test_gradients,
        subspaces,
        alpha=config.evaluation.alpha_values[0],
    )
    write_csv(paths.metrics / "intervention_relative_delta.csv", intervention_rows)

    save_projection_heatmap(projection_rows, paths.figures / "projection_energy_heatmap.png")
    save_diagonal_advantage_bars(advantage_rows, paths.figures / "diagonal_advantage.png")
    write_reports(
        config=config,
        paths=paths,
        projection_rows=projection_rows,
        advantage_rows=advantage_rows,
        docs_generated_dir=repo_root / "docs" / "generated",
    )
    return paths.root


def fit_spaces_from_run(run_dir: Path, *, rank: int, seed: int) -> None:
    gradients_dir = run_dir / "gradients"
    train_paths = sorted(gradients_dir.glob("*_train.pt"))
    if not train_paths:
        raise RuntimeError(f"no train gradients found in {gradients_dir}")
    gradients_by_family = {
        path.name.removesuffix("_train.pt"): load_gradient_array(path) for path in train_paths
    }
    first = next(iter(gradients_by_family.values()))
    config = make_config(rank=rank, seed=seed, output_dir=str(run_dir.parent), run_id=run_dir.name)
    _fit_and_save_subspaces(
        config,
        gradients_by_family,
        d_model=int(first.shape[1]),
        subspace_dir=run_dir / "subspaces",
    )


def evaluate_run(run_dir: Path) -> None:
    gradients_dir = run_dir / "gradients"
    subspace_dir = run_dir / "subspaces"
    test_gradients = {
        path.name.removesuffix("_test.pt"): load_gradient_array(path)
        for path in sorted(gradients_dir.glob("*_test.pt"))
    }
    subspaces = {path.stem: load_subspace(path) for path in sorted(subspace_dir.glob("*.pt"))}
    projection_rows = compute_projection_energy_matrix(test_gradients, subspaces)
    advantage_rows = compute_diagonal_advantage(projection_rows)
    write_csv(run_dir / "metrics" / "projection_energy.csv", projection_rows)
    write_csv(run_dir / "metrics" / "diagonal_advantage.csv", advantage_rows)
    save_projection_heatmap(projection_rows, run_dir / "figures" / "projection_energy_heatmap.png")


def report_run(run_dir: Path) -> None:
    projection_rows = read_csv(run_dir / "metrics" / "projection_energy.csv")
    advantage_rows = read_csv(run_dir / "metrics" / "diagonal_advantage.csv")
    config = make_config(output_dir=str(run_dir.parent), run_id=run_dir.name)
    paths = run_paths(config)
    write_reports(
        config=config,
        paths=paths,
        projection_rows=projection_rows,
        advantage_rows=advantage_rows,
        docs_generated_dir=REPO_ROOT / "docs" / "generated",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="endpoint-spaces")
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate-data", help="write default endpoint specs")
    generate.add_argument("--spec-dir", default=str(REPO_ROOT / "data" / "endpoint_specs"))

    collect = subparsers.add_parser("collect-gradients", help="collect model-backed gradients")
    collect.add_argument("--model", default="gpt2-small")
    collect.add_argument("--layer", type=int, default=6)
    collect.add_argument("--rank", type=int, default=16)
    collect.add_argument("--seed", type=int, default=0)
    collect.add_argument("--device", default="cpu")
    collect.add_argument("--train-per-family", type=int, default=8)
    collect.add_argument("--test-per-family", type=int, default=4)

    fit = subparsers.add_parser("fit-spaces", help="fit subspaces from a run directory")
    fit.add_argument("--run-dir", required=True)
    fit.add_argument("--rank", type=int, default=16)
    fit.add_argument("--seed", type=int, default=0)

    evaluate = subparsers.add_parser("evaluate", help="evaluate a run directory")
    evaluate.add_argument("--run-dir", required=True)

    report = subparsers.add_parser("report", help="write reports for a run directory")
    report.add_argument("--run-dir", required=True)

    run_all = subparsers.add_parser("run-all", help="run data, gradients, spaces, metrics, report")
    run_all.add_argument("--model", default="gpt2-small")
    run_all.add_argument("--layer", type=int, default=6)
    run_all.add_argument("--rank", type=int, default=16)
    run_all.add_argument("--seed", type=int, default=0)
    run_all.add_argument("--device", default="cpu")
    run_all.add_argument("--train-per-family", type=int, default=8)
    run_all.add_argument("--test-per-family", type=int, default=4)
    run_all.add_argument("--synthetic-smoke", action="store_true")
    run_all.add_argument("--synthetic-d-model", type=int, default=64)
    run_all.add_argument("--run-id")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "generate-data":
        written = write_default_endpoint_specs(Path(args.spec_dir))
        for path in written:
            print(path)
        return
    if args.command == "collect-gradients":
        config = make_config(
            model_name=args.model,
            layer=args.layer,
            rank=args.rank,
            seed=args.seed,
            device=args.device,
            train_examples_per_family=args.train_per_family,
            test_examples_per_family=args.test_per_family,
        )
        run_dir = run_pipeline(config)
        print(run_dir)
        return
    if args.command == "fit-spaces":
        fit_spaces_from_run(Path(args.run_dir), rank=args.rank, seed=args.seed)
        return
    if args.command == "evaluate":
        evaluate_run(Path(args.run_dir))
        return
    if args.command == "report":
        report_run(Path(args.run_dir))
        return
    if args.command == "run-all":
        config = make_config(
            model_name=args.model,
            layer=args.layer,
            rank=args.rank,
            seed=args.seed,
            device=args.device,
            train_examples_per_family=args.train_per_family,
            test_examples_per_family=args.test_per_family,
            synthetic_smoke=args.synthetic_smoke,
            synthetic_d_model=args.synthetic_d_model,
            run_id=args.run_id,
        )
        run_dir = run_pipeline(config)
        print(run_dir)
        return
    raise AssertionError(f"unhandled command: {args.command}")


if __name__ == "__main__":
    main()
