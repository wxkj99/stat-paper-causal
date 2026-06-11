from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from stat_paper.run_utils import collect_run_fingerprint


MANUSCRIPT_RUNS = {
    "paper1_ohie_rx": "primary",
    "paper1_ohie_doc": "primary",
    "paper2_criteo_full_gbt": "primary",
    "paper3_ohie_ewm": "primary",
    "paper3_ohie_alignment": "diagnostic",
}

OPTIONAL_NOT_CURRENT = {
    "paper2_criteo_full": (
        "Full causal-forest/DRP run is intentionally excluded from the current "
        "manuscript-ready batch; use paper2_criteo_full_gbt for the thesis Paper 2 result."
    ),
    "paper2_criteo_small": (
        "The thesis-ready Paper 2 exports now use only the full-data GBT run; "
        "the 100K neural run is retained only as an old optional artifact."
    ),
    "paper2_criteo_s42": (
        "Paper 2 multi-seed robustness is retained only as an old optional artifact."
    ),
    "paper2_criteo_s123": (
        "Paper 2 multi-seed robustness is retained only as an old optional artifact."
    ),
    "paper2_criteo_s456": (
        "Paper 2 multi-seed robustness is retained only as an old optional artifact."
    ),
    "paper2_criteo_s789": (
        "Paper 2 multi-seed robustness is retained only as an old optional artifact."
    ),
    "paper2_criteo_s2024": (
        "Paper 2 multi-seed robustness is retained only as an old optional artifact."
    ),
    "paper3_ohie_ewm_spend": (
        "The thesis-ready Paper 3 exports now use only the per-enrollee main cost; "
        "the spending-cost run is retained only as an old optional artifact."
    ),
}

EXPECTED_FILES = {
    "paper1": [
        "metrics.csv",
        "bootstrap_metrics.csv",
        "experiment_diagnostics.csv",
        "cache_summary.json",
        "metadata.json",
        "run_status.json",
    ],
    "paper2": [
        "metrics.csv",
        "experiment_diagnostics.csv",
        "cache_summary.json",
        "metadata.json",
        "run_status.json",
    ],
    "paper3": [
        "policy_catalog.csv",
        "selected_policies.csv",
        "paper3_main_table.csv",
        "paper3_diagnostics.csv",
        "metadata.json",
        "run_status.json",
    ],
    "alignment": [
        "paper3_sample_funnel.csv",
        "paper3_alignment_table.csv",
        "metadata.json",
        "run_status.json",
    ],
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit current manuscript-ready experiment runs.")
    parser.add_argument("--configs-dir", type=Path, default=Path("configs"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    parser.add_argument("--strict", action="store_true", help="Exit nonzero when manuscript runs are incomplete.")
    args = parser.parse_args()

    rows = build_manifest(args.configs_dir)
    manifest = pd.DataFrame(rows).sort_values(["role", "run_name"], kind="mergesort")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "current_run_manifest.csv"
    json_path = args.output_dir / "current_run_manifest.json"
    manifest.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    print(f"Wrote {csv_path}")
    print(f"Wrote {json_path}")

    incomplete = manifest.loc[
        manifest["role"].isin(["primary", "robustness", "diagnostic"])
        & (~manifest["is_current_usable"])
    ]
    if not incomplete.empty:
        print("Incomplete manuscript runs:")
        print(incomplete.loc[:, ["run_name", "role", "status", "missing_files", "note"]].to_string(index=False))
        if args.strict:
            raise SystemExit(1)


def build_manifest(configs_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for config_path in sorted(configs_dir.rglob("*.yaml")):
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        run_name = raw["run_name"]
        output_dir = Path(raw.get("output_dir", "runs")) / run_name
        role = MANUSCRIPT_RUNS.get(run_name, "optional")
        expected_status = "not_run_current_version" if run_name in OPTIONAL_NOT_CURRENT else "complete"
        expected_files = _expected_files_for_run(run_name)
        status_payload = _read_json(output_dir / "run_status.json")
        metadata_payload = _read_json(output_dir / "metadata.json")
        status = status_payload.get("status") if status_payload else "missing"
        missing_files = [file_name for file_name in expected_files if not (output_dir / file_name).exists()]
        cache_payload = _read_json(output_dir / "cache_summary.json")
        cache_hits = cache_payload.get("hits") if cache_payload else None
        cache_misses = cache_payload.get("misses") if cache_payload else None
        fingerprint = (status_payload or metadata_payload or {}).get("run_fingerprint", {})
        current_fingerprint = collect_run_fingerprint(config_path=config_path)
        config_match = fingerprint.get("config_sha256") == current_fingerprint.get("config_sha256")
        source_match = _source_match_for_run(run_name, fingerprint, current_fingerprint)
        data_match = fingerprint.get("data_sha256") == current_fingerprint.get("data_sha256")
        stale_reason = _stale_reason(
            status=status,
            expected_status=expected_status,
            missing_files=missing_files,
            config_match=config_match,
            source_match=source_match,
            data_match=data_match,
            fingerprint=fingerprint,
        )
        is_traceable = (
            status == expected_status
            and not missing_files
            and bool(fingerprint.get("git_diff_sha256"))
            and bool(fingerprint.get("source_tree_sha256"))
            and config_match
            and source_match
            and data_match
        )
        is_current_usable = is_traceable and status == "complete"
        note = OPTIONAL_NOT_CURRENT.get(run_name, "")
        rows.append(
            {
                "config_path": str(config_path),
                "run_name": run_name,
                "role": role,
                "output_dir": str(output_dir),
                "status": status,
                "expected_status": expected_status,
                "is_current_usable": bool(is_current_usable),
                "is_traceable_exception": bool(is_traceable and status != "complete"),
                "missing_files": ";".join(missing_files),
                "cache_hits": cache_hits,
                "cache_misses": cache_misses,
                "git_commit": fingerprint.get("git_commit"),
                "git_dirty": fingerprint.get("git_dirty"),
                "config_sha256": fingerprint.get("config_sha256"),
                "current_config_sha256": current_fingerprint.get("config_sha256"),
                "config_match": bool(config_match),
                "source_tree_sha256": fingerprint.get("source_tree_sha256"),
                "current_source_tree_sha256": current_fingerprint.get("source_tree_sha256"),
                "source_match": bool(source_match),
                "git_diff_sha256": fingerprint.get("git_diff_sha256"),
                "git_cache_source_sha256": fingerprint.get("git_cache_source_sha256"),
                "data_path": fingerprint.get("data_path"),
                "data_sha256": fingerprint.get("data_sha256"),
                "current_data_sha256": current_fingerprint.get("data_sha256"),
                "data_match": bool(data_match),
                "stale_reason": stale_reason,
                "note": note,
            }
        )
    return rows


def _expected_files_for_run(run_name: str) -> list[str]:
    if run_name == "paper3_ohie_alignment":
        return EXPECTED_FILES["alignment"]
    if run_name == "paper3_ohie_ewm":
        return [
            *EXPECTED_FILES["paper3"],
            "paper3_monte_carlo_draws.csv",
            "paper3_monte_carlo_summary.csv",
        ]
    if run_name.startswith("paper3_"):
        return EXPECTED_FILES["paper3"]
    if run_name.startswith("paper2_"):
        if run_name in OPTIONAL_NOT_CURRENT:
            return ["run_status.json"]
        return EXPECTED_FILES["paper2"]
    if run_name.startswith("paper1_"):
        return EXPECTED_FILES["paper1"]
    return ["metadata.json"]


def _source_match_for_run(
    run_name: str,
    fingerprint: dict[str, Any],
    current_fingerprint: dict[str, Any],
) -> bool:
    if run_name.startswith(("paper1_", "paper2_")):
        return fingerprint.get("cache_source_tree_sha256") == current_fingerprint.get("cache_source_tree_sha256")
    return fingerprint.get("source_tree_sha256") == current_fingerprint.get("source_tree_sha256")


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _stale_reason(
    *,
    status: str,
    expected_status: str,
    missing_files: list[str],
    config_match: bool,
    source_match: bool,
    data_match: bool,
    fingerprint: dict[str, Any],
) -> str:
    reasons: list[str] = []
    if status != expected_status:
        reasons.append(f"status={status}, expected={expected_status}")
    if missing_files:
        reasons.append("missing_files")
    if not fingerprint.get("source_tree_sha256"):
        reasons.append("missing_source_tree_sha256")
    if not fingerprint.get("data_sha256"):
        reasons.append("missing_data_sha256")
    if not config_match:
        reasons.append("config_changed")
    if not source_match:
        reasons.append("source_changed")
    if not data_match:
        reasons.append("data_changed")
    return ";".join(reasons)


if __name__ == "__main__":
    main()
