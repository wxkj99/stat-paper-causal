from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

import pandas as pd

from stat_paper.config import MethodConfig, load_config
from stat_paper.data import load_dataset
from stat_paper.diagnostics import build_experiment_diagnostics
from stat_paper.evaluation import bootstrap_evaluation, evaluate_scores
from stat_paper.evaluation_nuisance import EvaluationNuisanceModel
from stat_paper.hyperparams import resolve_budgets, resolve_method_config
from stat_paper.methods.direct_ratio import DirectRatioBaseline
from stat_paper.methods.ignore_cost import IgnoreCostBaseline
from stat_paper.methods.linear_parametric import LinearParametricMethod
from stat_paper.run_utils import (
    build_base_metadata,
    build_method_cache_key,
    clear_outputs,
    collect_run_fingerprint,
    data_file_signature,
    load_cached_method_outputs,
    method_cache_dir,
    restore_cached_method_artifacts,
    save_method_artifacts,
    save_method_cache,
    write_effective_config_and_metadata,
    write_run_status,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run baseline experiments for the stat paper.")
    parser.add_argument("--config", required=True, help="Path to a YAML config file.")
    return parser.parse_args()


def build_method(config: MethodConfig, seed: int, feature_names: list[str]):
    if config.name == "ignore_cost":
        return IgnoreCostBaseline(
            causal_forest_params=dict(config.params["causal_forest"]),
            seed=seed,
        )
    if config.name == "direct_ratio":
        return DirectRatioBaseline(
            causal_forest_params=dict(config.params["causal_forest"]),
            cost_forest_params=dict(config.params["cost_forest"]),
            cost_mode=str(config.params.get("cost_mode", "zero_control")),
            eps=float(config.params["eps"]),
            seed=seed,
        )
    if config.name == "linear_parametric":
        return LinearParametricMethod(
            cross_fit_folds=int(config.params.get("cross_fit_folds", 5)),
            ridge=float(config.params.get("ridge", 1e-8)),
            add_intercept=bool(config.params.get("add_intercept", False)),
            outcome_forest_params=dict(config.params["outcome_forest"]),
            cost_forest_params=dict(config.params["cost_forest"]),
            propensity_forest_params=dict(config.params["propensity_forest"]),
            seed=seed,
            feature_names=feature_names,
        )
    if config.name == "instrumental_forest":
        from stat_paper.methods.instrumental_forest import InstrumentalForestMethod
        return InstrumentalForestMethod(
            forest_params=dict(config.params["forest"]),
            outcome_forest_params=dict(config.params["outcome_forest"]),
            cost_forest_params=dict(config.params["cost_forest"]),
            propensity_forest_params=dict(config.params["propensity_forest"]),
            seed=seed,
        )
    raise ValueError(f"Unsupported method: {config.name}")


def get_method_feature_cols(config, method_config: MethodConfig) -> list[str]:
    return list(method_config.params.get("feature_cols", config.data.feature_cols))


def get_method_matrices(dataset, feature_cols: list[str]):
    X_train = dataset.train[feature_cols].to_numpy(dtype=float)
    X_test = dataset.test[feature_cols].to_numpy(dtype=float)
    return X_train, X_test


def build_evaluation_nuisance(config, seed: int) -> EvaluationNuisanceModel | None:
    if config.mode != "dr":
        return None
    nuisance = config.nuisance or {}
    outcome_forest = dict(nuisance.get("outcome_forest", {}))
    cost_forest = dict(nuisance.get("cost_forest", outcome_forest))
    return EvaluationNuisanceModel(
        outcome_forest_params=outcome_forest,
        cost_forest_params=cost_forest,
        seed=seed,
    )


def save_metadata(
    output_dir: Path,
    raw_config: dict,
    config_path: str | Path,
    resolved_runtime: dict | None = None,
) -> None:
    metadata = build_base_metadata(
        config_path=config_path,
        package_names=["econml", "numpy", "pandas", "scikit-learn", "PyYAML"],
        resolved_runtime=resolved_runtime,
    )
    metadata.update(
        {
            "evaluation_mode": raw_config.get("evaluation", {}).get("mode", "ipw"),
            "bootstrap": raw_config.get("evaluation", {}).get("bootstrap"),
        }
    )
    write_effective_config_and_metadata(output_dir=output_dir, raw_config=raw_config, metadata=metadata)


def main() -> None:
    args = parse_args()
    config, raw_config = load_config(args.config)
    output_dir = config.output_dir / config.run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    _clear_run_outputs(output_dir)
    _write_run_status(output_dir=output_dir, status="running", config_path=args.config, run_name=config.run_name)

    try:
        dataset = load_dataset(config.data, seed=config.seed)
        resolved_budgets = resolve_budgets(config.evaluation, dataset)
        resolved_method_configs = [resolve_method_config(m, dataset) for m in config.methods]
        run_fingerprint = collect_run_fingerprint(config_path=args.config)
        eval_nuisance_model = build_evaluation_nuisance(config.evaluation, seed=config.seed)
        eval_nuisance = None
        if eval_nuisance_model is not None:
            eval_nuisance_model.fit(
                X=dataset.X_train,
                W=dataset.W_train,
                Y=dataset.Y_train,
                C=dataset.C_train,
            )
            eval_nuisance = eval_nuisance_model.predict(dataset.X_test)
        resolved_runtime = {
            "budgets": resolved_budgets,
            "methods": {
                method.name: deepcopy(method.params) for method in resolved_method_configs
            },
            "cache": {
                "enabled": True,
                "root": str(config.output_dir / "_cache" / "paper1" / config.run_name),
            },
        }
        save_metadata(
            output_dir=output_dir,
            raw_config=raw_config,
            config_path=args.config,
            resolved_runtime=resolved_runtime,
        )
        build_experiment_diagnostics(
            config=config,
            dataset=dataset,
            resolved_budgets=resolved_budgets,
            resolved_method_configs=resolved_method_configs,
        ).to_csv(output_dir / "experiment_diagnostics.csv", index=False)
        all_metrics = []
        all_bootstrap_metrics = []
        cache_events: list[dict[str, object]] = []

        for method_config in resolved_method_configs:
            method_feature_cols = get_method_feature_cols(config, method_config)
            X_train, X_test = get_method_matrices(dataset, method_feature_cols)
            cache_key = build_method_cache_key(
                _method_cache_payload(
                    runner_name="paper1",
                    config=config,
                    method_config=method_config,
                    feature_cols=method_feature_cols,
                    train_n=len(dataset.train),
                    test_n=len(dataset.test),
                    x_train_shape=X_train.shape,
                    x_test_shape=X_test.shape,
                    run_fingerprint=run_fingerprint,
                )
            )
            cache_dir = method_cache_dir(
                output_root=config.output_dir,
                runner_name="paper1",
                run_name=config.run_name,
                method_name=method_config.name,
                cache_key=cache_key,
            )
            cached = load_cached_method_outputs(cache_dir)
            cache_hit = cached is not None
            if cache_hit:
                scores, components = cached
                restore_cached_method_artifacts(
                    cache_dir=cache_dir,
                    output_dir=output_dir,
                    method_name=method_config.name,
                )
            else:
                method = build_method(
                    config=method_config,
                    seed=config.seed,
                    feature_names=method_feature_cols,
                )
                method.fit(
                    X=X_train,
                    W=dataset.W_train,
                    Y=dataset.Y_train,
                    C=dataset.C_train,
                )
                components = method.predict_components(X_test)
                scores = method.predict_score(X_test)
                artifacts = method.get_artifacts()
                save_method_artifacts(output_dir=output_dir, method_name=method_config.name, artifacts=artifacts)
                save_method_cache(
                    cache_dir=cache_dir,
                    method_name=method_config.name,
                    scores=scores,
                    components=components,
                    artifacts=artifacts,
                    manifest={
                        "method": method_config.name,
                        "cache_key": cache_key,
                        "runner": "paper1",
                        "run_name": config.run_name,
                    },
                )
            if not (scores.shape[0] == X_test.shape[0]):
                raise RuntimeError(f"{method_config.name} returned an invalid score shape.")
            cache_events.append(
                {
                    "method": method_config.name,
                    "cache_hit": cache_hit,
                    "cache_key": cache_key,
                    "cache_dir": str(cache_dir),
                }
            )

            result = evaluate_scores(
                scores=scores,
                W=dataset.W_test,
                Y=dataset.Y_test,
                C=dataset.C_test,
                propensity=dataset.p_test,
                budgets=resolved_budgets,
                mode=config.evaluation.mode,
                nuisance=eval_nuisance,
            )

            scores_df = result.scores.copy()
            for key, values in components.items():
                scores_df[key] = values
            scores_df.to_csv(output_dir / f"{method_config.name}_scores.csv", index=False)
            result.curve.to_csv(output_dir / f"{method_config.name}_curve.csv", index=False)

            method_metrics = result.metrics.copy()
            method_metrics.insert(0, "method", method_config.name)
            method_metrics["score_cache_hit"] = bool(cache_hit)
            method_metrics["score_cache_key"] = cache_key
            all_metrics.append(method_metrics)

            bootstrap_cfg = config.evaluation.bootstrap or {}
            if bootstrap_cfg.get("enabled", False):
                bootstrap_df = bootstrap_evaluation(
                    scores=scores,
                    W=dataset.W_test,
                    Y=dataset.Y_test,
                    C=dataset.C_test,
                    propensity=dataset.p_test,
                    budgets=resolved_budgets,
                    mode=config.evaluation.mode,
                    nuisance=eval_nuisance,
                    cluster=dataset.cluster_test if bootstrap_cfg.get("cluster", False) else None,
                    n_bootstrap=int(bootstrap_cfg.get("n_bootstrap", 200)),
                    alpha=float(bootstrap_cfg.get("alpha", 0.05)),
                    seed=config.seed,
                )
                bootstrap_df.insert(0, "method", method_config.name)
                bootstrap_df.to_csv(output_dir / f"{method_config.name}_bootstrap.csv", index=False)
                all_bootstrap_metrics.append(bootstrap_df)

        if all_metrics:
            combined = pd.concat(all_metrics, ignore_index=True)
            combined.to_csv(output_dir / "metrics.csv", index=False)
        if all_bootstrap_metrics:
            combined_bootstrap = pd.concat(all_bootstrap_metrics, ignore_index=True)
            combined_bootstrap.to_csv(output_dir / "bootstrap_metrics.csv", index=False)
            target_budget = 1.0
            mask = (combined["budget"] - target_budget).abs() < 1e-9
            if mask.any():
                reproduction = combined.loc[mask].merge(
                    combined_bootstrap.loc[(combined_bootstrap["budget"] - target_budget).abs() < 1e-9],
                    on=["method", "budget"],
                    how="left",
                )
                reproduction.to_csv(output_dir / "ohie_reproduction_table.csv", index=False)
        _write_cache_summary(output_dir=output_dir, cache_events=cache_events)
        _write_run_status(
            output_dir=output_dir,
            status="complete",
            config_path=args.config,
            run_name=config.run_name,
            extra=_cache_status_extra(cache_events),
        )
    except Exception as exc:
        _write_run_status(
            output_dir=output_dir,
            status="failed",
            config_path=args.config,
            run_name=config.run_name,
            error=str(exc),
        )
        raise


def _clear_run_outputs(output_dir: Path) -> None:
    patterns = [
        "metrics.csv",
        "bootstrap_metrics.csv",
        "ohie_reproduction_table.csv",
        "effective_config.yaml",
        "metadata.json",
        "run_status.json",
        "experiment_diagnostics.csv",
        "cache_summary.json",
        "*_scores.csv",
        "*_curve.csv",
        "*_bootstrap.csv",
        "*_training_history.csv",
        "*_scaling.json",
        "*_beta_table.csv",
        "*_summary.json",
    ]
    clear_outputs(output_dir, patterns)


def _write_run_status(
    *,
    output_dir: Path,
    status: str,
    config_path: str | Path,
    run_name: str,
    extra: dict[str, object] | None = None,
    error: str | None = None,
) -> None:
    write_run_status(
        output_dir=output_dir,
        status=status,
        config_path=config_path,
        run_name=run_name,
        extra=extra,
        error=error,
    )


def _method_cache_payload(
    *,
    runner_name: str,
    config,
    method_config: MethodConfig,
    feature_cols: list[str],
    train_n: int,
    test_n: int,
    x_train_shape: tuple[int, int],
    x_test_shape: tuple[int, int],
    run_fingerprint: dict[str, object],
) -> dict[str, object]:
    return {
        "runner": runner_name,
        "method": method_config.name,
        "method_params": method_config.params,
        "seed": config.seed,
        "feature_cols": feature_cols,
        "data": {
            "dataset_type": config.data.dataset_type,
            "path": data_file_signature(config.data.path),
            "split_col": config.data.split_col,
            "train_value": config.data.train_value,
            "test_value": config.data.test_value,
            "treatment_col": config.data.treatment_col,
            "outcome_col": config.data.outcome_col,
            "cost_col": config.data.cost_col,
            "sample_filter_col": config.data.sample_filter_col,
            "propensity_mode": config.data.propensity.mode,
            "propensity_feature_cols": config.data.propensity.feature_cols,
            "train_n": int(train_n),
            "test_n": int(test_n),
            "x_train_shape": list(x_train_shape),
            "x_test_shape": list(x_test_shape),
        },
        "source": {
            "git_commit": run_fingerprint.get("git_commit"),
            "git_cache_source_sha256": run_fingerprint.get("git_cache_source_sha256"),
            "config_sha256": run_fingerprint.get("config_sha256"),
        },
    }


def _write_cache_summary(*, output_dir: Path, cache_events: list[dict[str, object]]) -> None:
    summary = {
        "enabled": True,
        "hits": sum(1 for event in cache_events if event["cache_hit"]),
        "misses": sum(1 for event in cache_events if not event["cache_hit"]),
        "events": cache_events,
    }
    with (output_dir / "cache_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)


def _cache_status_extra(cache_events: list[dict[str, object]]) -> dict[str, object]:
    return {
        "cache": {
            "enabled": True,
            "hits": sum(1 for event in cache_events if event["cache_hit"]),
            "misses": sum(1 for event in cache_events if not event["cache_hit"]),
        }
    }


if __name__ == "__main__":
    main()
