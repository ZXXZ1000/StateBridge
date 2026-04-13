#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from statebridge.config import load_yaml_config, resolve_path
from statebridge.utils import ensure_dir, write_json_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Copy model/data resources into StateBridge-local paths.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    return parser.parse_args()


def copy_path(source: Path, target: Path, overwrite: bool) -> dict[str, object]:
    if not source.exists():
        raise FileNotFoundError(f"Missing source: {source}")
    if target.exists():
        if not overwrite:
            return {"source": str(source), "target": str(target), "action": "skipped_exists"}
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        shutil.copytree(source, target)
    else:
        shutil.copy2(source, target)
    return {"source": str(source), "target": str(target), "action": "copied"}


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    overwrite = bool(config.get("overwrite", False))
    migrations = list(config.get("migrations", []))
    if not migrations:
        raise RuntimeError("No migrations configured.")
    results = []
    for item in migrations:
        source = resolve_path(ROOT_DIR, item["source"])
        target = resolve_path(ROOT_DIR, item["target"])
        if source is None or target is None:
            raise RuntimeError("Both source and target must be provided.")
        results.append(copy_path(source, target, overwrite=overwrite))
    report_path = resolve_path(ROOT_DIR, config.get("report_path", "artifacts/prepare/migration_report.json"))
    if report_path is None:
        raise RuntimeError("report_path must be provided.")
    ensure_dir(report_path.parent)
    write_json_report({"migrations": results, "overwrite": overwrite}, report_path)
    print(f"[migrate] completed={len(results)} report={report_path}", flush=True)


if __name__ == "__main__":
    main()

