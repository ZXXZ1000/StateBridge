#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from statebridge.config import load_yaml_config, resolve_path
from statebridge.data import (
    build_history_rows,
    build_prev_history_rows,
    build_trajectory_rows,
    build_update_verification_rows,
    build_updater_task_rows,
    standardize_personamem_split,
    write_jsonl,
)
from statebridge.utils import set_seed, write_json_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare PersonaMem-v2 assets for StateBridge.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    data_cfg = config["data"]
    prepare_cfg = config.get("prepare", {})
    set_seed(int(prepare_cfg.get("sample_seed", data_cfg.get("sample_seed", 7))))

    raw_root = resolve_path(ROOT_DIR, data_cfg["raw_root"])
    if raw_root is None:
        raise RuntimeError("raw_root must be provided.")
    include_history_text = bool(prepare_cfg.get("include_history_text", True))
    if not include_history_text:
        raise RuntimeError("StateBridge prepare requires include_history_text=true.")
    distance_bins = [int(v) for v in prepare_cfg.get("distance_bins", data_cfg.get("distance_bins", [0, 8192, 16384, 24576, 999999]))]
    distance_labels = [str(v) for v in prepare_cfg.get("distance_labels", data_cfg.get("distance_labels", ["0-8k", "8-16k", "16-24k", "24k+"]))]

    train_qa_rows = standardize_personamem_split(
        raw_root=raw_root,
        csv_relative_path=str(data_cfg["train_csv"]),
        split_name="train",
        distance_bins=distance_bins,
        distance_labels=distance_labels,
        include_history_text=include_history_text,
        row_limit=int(prepare_cfg["train_limit"]) if prepare_cfg.get("train_limit") else None,
        sample_seed=int(prepare_cfg.get("sample_seed", 7)),
    )
    val_qa_rows = standardize_personamem_split(
        raw_root=raw_root,
        csv_relative_path=str(data_cfg["val_csv"]),
        split_name="val",
        distance_bins=distance_bins,
        distance_labels=distance_labels,
        include_history_text=include_history_text,
        row_limit=int(prepare_cfg["val_limit"]) if prepare_cfg.get("val_limit") else None,
        sample_seed=int(prepare_cfg.get("sample_seed", 7)) + 1,
    )

    train_history_rows = build_history_rows(qa_rows=train_qa_rows, raw_root=raw_root, include_history_text=include_history_text)
    val_history_rows = build_history_rows(qa_rows=val_qa_rows, raw_root=raw_root, include_history_text=include_history_text)
    train_prev_rows, train_prev_report = build_prev_history_rows(qa_rows=train_qa_rows, raw_root=raw_root)
    val_prev_rows, val_prev_report = build_prev_history_rows(qa_rows=val_qa_rows, raw_root=raw_root)
    train_update_rows = build_update_verification_rows(qa_rows=train_qa_rows, prev_history_rows=train_prev_rows)
    val_update_rows = build_update_verification_rows(qa_rows=val_qa_rows, prev_history_rows=val_prev_rows)
    train_updater_rows = build_updater_task_rows(qa_rows=train_qa_rows, update_rows=train_update_rows)
    val_updater_rows = build_updater_task_rows(qa_rows=val_qa_rows, update_rows=val_update_rows)
    train_trajectory_rows = build_trajectory_rows(train_history_rows, source="current")
    val_trajectory_rows = build_trajectory_rows(val_history_rows, source="current")
    train_prev_trajectory_rows = build_trajectory_rows(train_prev_rows, source="prev")
    val_prev_trajectory_rows = build_trajectory_rows(val_prev_rows, source="prev")

    outputs = {
        "train_qa": resolve_path(ROOT_DIR, data_cfg["train_qa_output"]),
        "val_qa": resolve_path(ROOT_DIR, data_cfg["val_qa_output"]),
        "train_histories": resolve_path(ROOT_DIR, data_cfg["train_histories_output"]),
        "val_histories": resolve_path(ROOT_DIR, data_cfg["val_histories_output"]),
        "train_prev_histories": resolve_path(ROOT_DIR, data_cfg["train_prev_histories_output"]),
        "val_prev_histories": resolve_path(ROOT_DIR, data_cfg["val_prev_histories_output"]),
        "train_trajectories": resolve_path(ROOT_DIR, data_cfg["train_trajectories_output"]),
        "val_trajectories": resolve_path(ROOT_DIR, data_cfg["val_trajectories_output"]),
        "train_prev_trajectories": resolve_path(ROOT_DIR, data_cfg["train_prev_trajectories_output"]),
        "val_prev_trajectories": resolve_path(ROOT_DIR, data_cfg["val_prev_trajectories_output"]),
        "train_update_tasks": resolve_path(ROOT_DIR, data_cfg["train_update_tasks_output"]),
        "val_update_tasks": resolve_path(ROOT_DIR, data_cfg["val_update_tasks_output"]),
        "train_updater_tasks": resolve_path(ROOT_DIR, data_cfg["train_updater_tasks_output"]),
        "val_updater_tasks": resolve_path(ROOT_DIR, data_cfg["val_updater_tasks_output"]),
        "report": resolve_path(ROOT_DIR, prepare_cfg.get("report_path", "artifacts/prepare/personamem_prepare_report.json")),
    }
    if any(path is None for path in outputs.values()):
        raise RuntimeError("All output paths must be provided.")

    write_jsonl(train_qa_rows, outputs["train_qa"])
    write_jsonl(val_qa_rows, outputs["val_qa"])
    write_jsonl(train_history_rows, outputs["train_histories"])
    write_jsonl(val_history_rows, outputs["val_histories"])
    write_jsonl(train_prev_rows, outputs["train_prev_histories"])
    write_jsonl(val_prev_rows, outputs["val_prev_histories"])
    write_jsonl(train_trajectory_rows, outputs["train_trajectories"])
    write_jsonl(val_trajectory_rows, outputs["val_trajectories"])
    write_jsonl(train_prev_trajectory_rows, outputs["train_prev_trajectories"])
    write_jsonl(val_prev_trajectory_rows, outputs["val_prev_trajectories"])
    write_jsonl(train_update_rows, outputs["train_update_tasks"])
    write_jsonl(val_update_rows, outputs["val_update_tasks"])
    write_jsonl(train_updater_rows, outputs["train_updater_tasks"])
    write_jsonl(val_updater_rows, outputs["val_updater_tasks"])

    report = {
        "schema_version": "statebridge_prepare_personamem_v1",
        "train_qa_rows": len(train_qa_rows),
        "val_qa_rows": len(val_qa_rows),
        "train_history_rows": len(train_history_rows),
        "val_history_rows": len(val_history_rows),
        "train_prev_history_rows": len(train_prev_rows),
        "val_prev_history_rows": len(val_prev_rows),
        "train_update_rows": len(train_update_rows),
        "val_update_rows": len(val_update_rows),
        "train_updater_rows": len(train_updater_rows),
        "val_updater_rows": len(val_updater_rows),
        "train_prev_report": train_prev_report,
        "val_prev_report": val_prev_report,
        "outputs": {key: str(value) for key, value in outputs.items()},
    }
    write_json_report(report, outputs["report"])
    print(
        f"[prepare] train_qa={len(train_qa_rows)} val_qa={len(val_qa_rows)} "
        f"train_updater={len(train_updater_rows)} val_updater={len(val_updater_rows)} "
        f"train_prev={len(train_prev_rows)} val_prev={len(val_prev_rows)}",
        flush=True,
    )


if __name__ == "__main__":
    main()

