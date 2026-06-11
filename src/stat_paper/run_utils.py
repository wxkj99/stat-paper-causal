from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


CACHE_FORMAT_VERSION = 1
METHOD_COMPONENTS_FILE = "method_components.csv"
METHOD_CACHE_MANIFEST = "cache_manifest.json"
RUN_FINGERPRINT_PATHS = [
    "src",
    "configs",
    "preprocess",
    "pyproject.toml",
    "uv.lock",
]
CACHE_SOURCE_PATHS = [
    "src/stat_paper/methods",
    "src/stat_paper_2/methods",
    "src/stat_paper/data.py",
    "src/stat_paper/config.py",
    "src/stat_paper/hyperparams.py",
    "src/stat_paper_2/config.py",
    "pyproject.toml",
    "uv.lock",
]
_SHA256_FILE_CACHE: dict[tuple[str, int, int], str] = {}


def utc_timestamp() -> str:
    return datetime.now(UTC).isoformat()


def clear_outputs(output_dir: Path, patterns: list[str]) -> None:
    for pattern in patterns:
        for path in output_dir.glob(pattern):
            if path.is_file():
                path.unlink()


def write_run_status(
    *,
    output_dir: Path,
    status: str,
    config_path: str | Path,
    run_name: str,
    extra: dict[str, Any] | None = None,
    error: str | None = None,
) -> None:
    payload: dict[str, Any] = {
        "status": status,
        "timestamp_utc": utc_timestamp(),
        "run_name": run_name,
        "config_path": str(config_path),
        "run_fingerprint": collect_run_fingerprint(config_path=config_path),
    }
    if extra:
        payload.update(extra)
    if error is not None:
        payload["error"] = error
    with (output_dir / "run_status.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def build_base_metadata(
    *,
    config_path: str | Path,
    package_names: list[str],
    resolved_runtime: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "timestamp_utc": utc_timestamp(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "package_versions": safe_package_versions(package_names),
        "run_fingerprint": collect_run_fingerprint(config_path=config_path),
    }
    if resolved_runtime is not None:
        metadata["resolved_runtime"] = resolved_runtime
    return metadata


def write_effective_config_and_metadata(
    *,
    output_dir: Path,
    raw_config: dict[str, Any],
    metadata: dict[str, Any],
) -> None:
    with (output_dir / "effective_config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(raw_config, handle, sort_keys=False)
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)


def safe_package_versions(package_names: list[str]) -> dict[str, str]:
    versions: dict[str, str] = {}
    for package_name in package_names:
        try:
            versions[package_name] = version(package_name)
        except PackageNotFoundError:
            versions[package_name] = "not-installed"
    return versions


def collect_run_fingerprint(config_path: str | Path | None = None) -> dict[str, Any]:
    config_file = Path(config_path) if config_path is not None else None
    fingerprint: dict[str, Any] = {
        "config_sha256": sha256_file(config_file) if config_file is not None else None,
    }
    fingerprint.update(_config_data_fingerprint(config_file))
    repo_root = _git_output(["rev-parse", "--show-toplevel"])
    if repo_root is None:
        fingerprint.update(
            {
                "git_available": False,
                "git_commit": None,
                "git_branch": None,
                "git_dirty": None,
                "git_diff_sha256": None,
                "git_status": [],
            }
        )
        return fingerprint

    repo_path = Path(repo_root)
    status = _git_output(["status", "--porcelain"], cwd=repo_path) or ""
    fingerprint.update(
        {
            "git_available": True,
            "git_commit": _git_output(["rev-parse", "HEAD"], cwd=repo_path),
            "git_branch": _git_output(["branch", "--show-current"], cwd=repo_path),
            "git_dirty": bool(status.strip()),
            "source_tree_sha256": source_tree_sha256(repo_path=repo_path, paths=RUN_FINGERPRINT_PATHS),
            "git_diff_sha256": _git_diff_sha256(repo_path=repo_path, paths=RUN_FINGERPRINT_PATHS),
            "cache_source_tree_sha256": source_tree_sha256(repo_path=repo_path, paths=CACHE_SOURCE_PATHS),
            "git_cache_source_sha256": _git_diff_sha256(repo_path=repo_path, paths=CACHE_SOURCE_PATHS),
            "git_status": status.splitlines(),
        }
    )
    return fingerprint


def sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    stat = path.stat()
    cache_key = (str(path.resolve()), int(stat.st_size), int(stat.st_mtime_ns))
    if cache_key in _SHA256_FILE_CACHE:
        return _SHA256_FILE_CACHE[cache_key]
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    digest = hasher.hexdigest()
    _SHA256_FILE_CACHE[cache_key] = digest
    return digest


def source_tree_sha256(*, repo_path: Path, paths: list[str]) -> str:
    items: list[dict[str, str]] = []
    for raw_path in paths:
        path = repo_path / raw_path
        if not path.exists():
            items.append({"path": raw_path.replace("\\", "/"), "sha256": "missing"})
            continue
        if path.is_file():
            digest = sha256_file(path)
            items.append({"path": raw_path.replace("\\", "/"), "sha256": digest or "missing"})
            continue
        for file_path in sorted(p for p in path.rglob("*") if p.is_file()):
            if "__pycache__" in file_path.parts or file_path.suffix in {".pyc", ".pyo"}:
                continue
            rel = file_path.relative_to(repo_path).as_posix()
            digest = sha256_file(file_path)
            items.append({"path": rel, "sha256": digest or "missing"})
    return stable_sha256(items)


def stable_sha256(payload: Any) -> str:
    encoded = json.dumps(_to_jsonable(payload), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def data_file_signature(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.exists():
        return {"path": str(resolved), "exists": False}
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "exists": True,
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def _config_data_fingerprint(config_path: Path | None) -> dict[str, Any]:
    if config_path is None or not config_path.exists():
        return {
            "data_path": None,
            "data_exists": None,
            "data_sha256": None,
        }
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except Exception:
        return {
            "data_path": None,
            "data_exists": None,
            "data_sha256": None,
        }
    data_path_raw = (raw.get("data") or {}).get("path")
    if not data_path_raw:
        return {
            "data_path": None,
            "data_exists": None,
            "data_sha256": None,
        }
    data_path = Path(data_path_raw)
    candidates = [data_path]
    if not data_path.is_absolute():
        candidates.append(config_path.parent / data_path)
    resolved = next((candidate for candidate in candidates if candidate.exists()), data_path)
    resolved = resolved.resolve()
    return {
        "data_path": str(resolved),
        "data_exists": resolved.exists(),
        "data_sha256": sha256_file(resolved),
    }


def build_method_cache_key(payload: dict[str, Any]) -> str:
    cache_payload = {
        "cache_format_version": CACHE_FORMAT_VERSION,
        **payload,
    }
    return stable_sha256(cache_payload)


def method_cache_dir(
    *,
    output_root: Path,
    runner_name: str,
    run_name: str,
    method_name: str,
    cache_key: str,
) -> Path:
    return output_root / "_cache" / runner_name / run_name / method_name / cache_key


def load_cached_method_outputs(cache_dir: Path) -> tuple[np.ndarray, dict[str, np.ndarray]] | None:
    components_path = cache_dir / METHOD_COMPONENTS_FILE
    manifest_path = cache_dir / METHOD_CACHE_MANIFEST
    if not components_path.exists() or not manifest_path.exists():
        return None
    components_df = pd.read_csv(components_path)
    if "__score__" not in components_df.columns:
        return None
    scores = components_df.pop("__score__").to_numpy(dtype=float)
    components = {col: components_df[col].to_numpy() for col in components_df.columns}
    return scores, components


def save_method_cache(
    *,
    cache_dir: Path,
    method_name: str,
    scores: np.ndarray,
    components: dict[str, np.ndarray],
    artifacts: dict[str, Any],
    manifest: dict[str, Any],
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_df = pd.DataFrame({"__score__": np.array(scores, dtype=float, copy=True)})
    for key, values in components.items():
        values_array = np.array(values, copy=True)
        if values_array.ndim != 1 or values_array.shape[0] != len(cache_df):
            raise RuntimeError(f"{method_name} component {key} has an invalid cache shape.")
        cache_df[key] = values_array
    cache_df.to_csv(cache_dir / METHOD_COMPONENTS_FILE, index=False)
    save_method_artifacts(output_dir=cache_dir, method_name=method_name, artifacts=artifacts)
    with (cache_dir / METHOD_CACHE_MANIFEST).open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)


def restore_cached_method_artifacts(
    *,
    cache_dir: Path,
    output_dir: Path,
    method_name: str,
) -> None:
    for path in cache_dir.glob(f"{method_name}_*"):
        if path.is_file():
            shutil.copy2(path, output_dir / path.name)


def save_method_artifacts(output_dir: Path, method_name: str, artifacts: dict[str, Any]) -> None:
    if not artifacts:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    for artifact_name, artifact_value in artifacts.items():
        stem = f"{method_name}_{artifact_name}"
        if isinstance(artifact_value, pd.DataFrame):
            artifact_value.to_csv(output_dir / f"{stem}.csv", index=False)
            continue
        with (output_dir / f"{stem}.json").open("w", encoding="utf-8") as handle:
            json.dump(_to_jsonable(artifact_value), handle, indent=2)


def _git_output(args: list[str], cwd: Path | None = None) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip()


def _git_diff_sha256(*, repo_path: Path, paths: list[str]) -> str:
    unstaged_diff = _git_output(["diff", "--", *paths], cwd=repo_path) or ""
    staged_diff = _git_output(["diff", "--cached", "--", *paths], cwd=repo_path) or ""
    return stable_sha256({"unstaged": unstaged_diff, "staged": staged_diff})


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value
