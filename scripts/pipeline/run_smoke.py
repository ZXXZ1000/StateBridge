#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from statebridge.config import load_yaml_config, resolve_path
from statebridge.utils import write_json_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the full StateBridge smoke pipeline.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    return parser.parse_args()


def run_step(script_path: Path, config_path: Path) -> dict[str, object]:
    started = time.time()
    command = [sys.executable, str(script_path), "--config", str(config_path)]
    result = subprocess.run(command, cwd=str(ROOT_DIR), check=False)
    finished = time.time()
    return {
        "script": str(script_path),
        "config": str(config_path),
        "returncode": int(result.returncode),
        "seconds": round(finished - started, 3),
    }


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    report_path = resolve_path(ROOT_DIR, config.get("report_path", "artifacts/pipeline/smoke_report.json"))
    if report_path is None:
        raise RuntimeError("report_path must be provided.")

    records: list[dict[str, object]] = []
    for step in config.get("steps", []):
        step_name = str(step["name"])
        script_path = resolve_path(ROOT_DIR, step["script"])
        config_path = resolve_path(ROOT_DIR, step["config"])
        if script_path is None or config_path is None:
            raise RuntimeError(f"Step `{step_name}` is missing script or config.")
        print(f"[pipeline] start step={step_name} script={script_path.name}", flush=True)
        record = {"name": step_name, **run_step(script_path, config_path)}
        records.append(record)
        if int(record["returncode"]) != 0:
            write_json_report({"success": False, "steps": records}, report_path)
            raise SystemExit(f"[pipeline] failed step={step_name} returncode={record['returncode']}")
        print(f"[pipeline] complete step={step_name} seconds={record['seconds']}", flush=True)

    write_json_report({"success": True, "steps": records}, report_path)
    print(f"[pipeline] complete report={report_path}", flush=True)


if __name__ == "__main__":
    main()
