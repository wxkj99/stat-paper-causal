from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pandas as pd

from stat_paper.cli import build_evaluation_nuisance
from stat_paper.config import MethodConfig, load_config
from stat_paper.data import load_dataset
from stat_paper.diagnostics import build_experiment_diagnostics
from stat_paper.evaluation import evaluate_scores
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
from stat_paper_2.methods import DirectROIPaper2Method, GBTIgnoreCost, GBTDirectRatio, GBTDirectROI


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
    if config.name in ("direct_roi_paper2", "direct_roi_paper2_noweight",
                        "drp_ipw_eps0.1", "drp_ipw_eps0.5", "drp_ipw_eps1.0",
                        "drp_noweight_eps0", "drp_ipw_eps0"):
        return DirectROIPaper2Method(
            model_type=str(config.params.get("model_type", "mlp")),
            hidden_dims=[int(x) for x in config.params.get("hidden_dims", [64, 32])],
            dropout=float(config.params.get("dropout", 0.0)),
            batch_size=int(config.params.get("batch_size", 1024)),
            epochs=int(config.params.get("epochs", 30)),
            lr=float(config.params.get("lr", 1e-3)),
            weight_decay=float(config.params.get("weight_decay", 1e-5)),
            patience=int(config.params.get("patience", 5)),
            val_fraction=float(config.params.get("val_fraction", 0.2)),
            seed=seed,
            cost_eps=float(config.params.get("cost_eps", 0.0)),
            group_weight_mode=str(config.params.get("group_weight_mode", "none")),
            skip_zero=bool(config.params.get("skip_zero", False)),
            min_lr_ratio=float(config.params.get("min_lr_ratio", 0.01)),
            name=config.name,
        )
    if config.name == "gbt_ignore_cost":
        return GBTIgnoreCost(
            max_iter=int(config.params.get("max_iter", 200)),
            max_leaf_nodes=int(config.params.get("max_leaf_nodes", 63)),
            learning_rate=float(config.params.get("learning_rate", 0.1)),
            min_samples_leaf=int(config.params.get("min_samples_leaf", 100)),
            l2_regularization=float(config.params.get("l2_regularization", 1.0)),
            seed=seed,
        )
    if config.name == "gbt_direct_ratio":
        return GBTDirectRatio(
            max_iter=int(config.params.get("max_iter", 200)),
            max_leaf_nodes=int(config.params.get("max_leaf_nodes", 63)),
            learning_rate=float(config.params.get("learning_rate", 0.1)),
            min_samples_leaf=int(config.params.get("min_samples_leaf", 100)),
            l2_regularization=float(config.params.get("l2_regularization", 1.0)),
            eps=float(config.params.get("eps", 0.0005)),
            seed=seed,
        )
    if config.name == "gbt_direct_roi":
        return GBTDirectROI(
            num_leaves=int(config.params.get("num_leaves", 255)),
            learning_rate=float(config.params.get("learning_rate", 0.05)),
            num_boost_round=int(config.params.get("num_boost_round", 1000)),
            min_child_samples=int(config.params.get("min_child_samples", 100)),
            feature_fraction=float(config.params.get("feature_fraction", 0.8)),
            bagging_fraction=float(config.params.get("bagging_fraction", 0.8)),
            bagging_freq=int(config.params.get("bagging_freq", 5)),
            early_stopping_rounds=int(config.params.get("early_stopping_rounds", 50)),
            val_fraction=float(config.params.get("val_fraction", 0.2)),
            seed=seed,
        )
    raise ValueError(f"Unsupported method: {config.name}")


def save_metadata(
    output_dir: Path,
    raw_config: dict,
    config_path: str | Path,
    resolved_runtime: dict | None = None,
) -> None:
    metadata = build_base_metadata(
        config_path=config_path,
        package_names=["econml", "numpy", "pandas", "scikit-learn", "PyYAML", "torch", "lightgbm"],
        resolved_runtime=resolved_runtime,
    )
    metadata.update(
        {
            "evaluation_mode": raw_config.get("evaluation", {}).get("mode", "ipw"),
        }
    )
    write_effective_config_and_metadata(output_dir=output_dir, raw_config=raw_config, metadata=metadata)


def run_from_config(path: str | Path) -> Path:
    config, raw_config = load_config(path)
    output_dir = config.output_dir / config.run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    _clear_run_outputs(output_dir)
    _write_run_status(output_dir=output_dir, status="running", config_path=path, run_name=config.run_name)

    try:
        dataset = load_dataset(config.data, seed=config.seed)
        resolved_budgets = resolve_budgets(config.evaluation, dataset)
        resolved_method_configs = [resolve_method_config(m, dataset) for m in config.methods]
        run_fingerprint = collect_run_fingerprint(config_path=path)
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
                "root": str(config.output_dir / "_cache" / "paper2" / config.run_name),
            },
        }
        save_metadata(
            output_dir=output_dir,
            raw_config=raw_config,
            config_path=path,
            resolved_runtime=resolved_runtime,
        )
        build_experiment_diagnostics(
            config=config,
            dataset=dataset,
            resolved_budgets=resolved_budgets,
            resolved_method_configs=resolved_method_configs,
        ).to_csv(output_dir / "experiment_diagnostics.csv", index=False)
        all_metrics = []
        cache_events: list[dict[str, object]] = []

        for method_config in resolved_method_configs:
            cache_key = build_method_cache_key(
                _method_cache_payload(
                    config=config,
                    method_config=method_config,
                    train_n=len(dataset.train),
                    test_n=len(dataset.test),
                    x_train_shape=dataset.X_train.shape,
                    x_test_shape=dataset.X_test.shape,
                    run_fingerprint=run_fingerprint,
                )
            )
            cache_dir = method_cache_dir(
                output_root=config.output_dir,
                runner_name="paper2",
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
                    feature_names=config.data.feature_cols,
                )
                _fit_method(method=method, method_config=method_config, dataset=dataset)
                components = method.predict_components(dataset.X_test)
                scores = method.predict_score(dataset.X_test)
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
                        "runner": "paper2",
                        "run_name": config.run_name,
                    },
                )
            if not (scores.shape[0] == dataset.X_test.shape[0]):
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

        if all_metrics:
            combined = pd.concat(all_metrics, ignore_index=True)
            combined.to_csv(output_dir / "metrics.csv", index=False)
        _write_cache_summary(output_dir=output_dir, cache_events=cache_events)
        _write_run_status(
            output_dir=output_dir,
            status="complete",
            config_path=path,
            run_name=config.run_name,
            extra=_cache_status_extra(cache_events),
        )
    except Exception as exc:
        _write_run_status(
            output_dir=output_dir,
            status="failed",
            config_path=path,
            run_name=config.run_name,
            error=str(exc),
        )
        raise
    return output_dir


def _clear_run_outputs(output_dir: Path) -> None:
    patterns = [
        "metrics.csv",
        "effective_config.yaml",
        "metadata.json",
        "run_status.json",
        "experiment_diagnostics.csv",
        "cache_summary.json",
        "*_scores.csv",
        "*_curve.csv",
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


def _fit_method(*, method, method_config: MethodConfig, dataset) -> None:
    if _method_uses_propensity(method_config.name):
        method.fit(
            X=dataset.X_train,
            W=dataset.W_train,
            Y=dataset.Y_train,
            C=dataset.C_train,
            P=dataset.p_train,
        )
        return
    method.fit(
        X=dataset.X_train,
        W=dataset.W_train,
        Y=dataset.Y_train,
        C=dataset.C_train,
    )


def _method_uses_propensity(method_name: str) -> bool:
    return method_name in (
        "direct_roi_paper2",
        "direct_roi_paper2_noweight",
        "drp_ipw_eps0.1",
        "drp_ipw_eps0.5",
        "drp_ipw_eps1.0",
        "drp_noweight_eps0",
        "drp_ipw_eps0",
        "gbt_direct_roi",
    )


def _method_cache_payload(
    *,
    config,
    method_config: MethodConfig,
    train_n: int,
    test_n: int,
    x_train_shape: tuple[int, int],
    x_test_shape: tuple[int, int],
    run_fingerprint: dict[str, object],
) -> dict[str, object]:
    return {
        "runner": "paper2",
        "method": method_config.name,
        "method_params": method_config.params,
        "seed": config.seed,
        "feature_cols": config.data.feature_cols,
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
