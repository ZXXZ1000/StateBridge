#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from statebridge.config import load_yaml_config, resolve_path
from statebridge.data import load_jsonl
from statebridge.models.qwen import (
    freeze_model,
    load_peft_adapter,
    load_qwen_model,
    load_tokenizer,
)
from statebridge.training.text import chunk_text, pad_token_lists
from statebridge.updater.model import StateBridgeUpdater
from statebridge.utils import require_dependency, write_json_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract final updater states for trajectories.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    return parser.parse_args()


def rollout_state(
    *,
    updater: StateBridgeUpdater,
    tokenizer: Any,
    history_text: str,
    chunk_size: int,
    max_history_chunks: int | None,
    device: str,
) -> Any:
    chunks = chunk_text(tokenizer, history_text, chunk_size=chunk_size, max_chunks=max_history_chunks)
    state = updater.initial_state(batch_size=1, device=device)
    if not chunks:
        return state
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    for chunk in chunks:
        input_ids, attention_mask = pad_token_lists([chunk], pad_token_id=pad_token_id, device=device)
        state = updater.step(state, input_ids, attention_mask)
    return state


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    model_cfg = config["model"]
    extract_cfg = config["extract"]
    bundle_path = resolve_path(ROOT_DIR, extract_cfg["updater_bundle_path"])
    trajectory_path = resolve_path(ROOT_DIR, extract_cfg["trajectory_path"])
    output_path = resolve_path(ROOT_DIR, extract_cfg["output_path"])
    report_path = resolve_path(ROOT_DIR, extract_cfg.get("report_path", "artifacts/prepare/extract_states_report.json"))
    if None in {bundle_path, trajectory_path, output_path, report_path}:
        raise RuntimeError("Missing required paths.")

    torch = require_dependency("torch")
    tokenizer = load_tokenizer(resolve_path(ROOT_DIR, model_cfg["model_path"]))
    base_model = load_qwen_model(
        model_path=resolve_path(ROOT_DIR, model_cfg["model_path"]),
        device=str(extract_cfg.get("device", "cuda")),
        dtype_name=str(model_cfg.get("dtype", "bfloat16")),
        load_in_4bit=bool(model_cfg.get("load_in_4bit", False)),
        gradient_checkpointing=False,
    )
    freeze_model(base_model)
    adapter_path = resolve_path(ROOT_DIR, extract_cfg.get("updater_adapter_path"))
    if adapter_path is not None and adapter_path.exists():
        base_model = load_peft_adapter(base_model, adapter_path)
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    state_modules = bundle["updater"]
    updater = StateBridgeUpdater(
        base_model=base_model,
        state_token_count=int(state_modules["state_token_count"]),
        state_dropout=0.0,
    )
    updater.load_state_modules(state_modules)
    if not bool(model_cfg.get("load_in_4bit", False)):
        updater.to(str(extract_cfg.get("device", "cuda")))
    updater.eval()

    rows = load_jsonl(trajectory_path)
    if extract_cfg.get("limit"):
        rows = rows[: int(extract_cfg["limit"])]
    history_ids: list[str] = []
    states: list[Any] = []
    with torch.no_grad():
        for idx, row in enumerate(rows, start=1):
            state = rollout_state(
                updater=updater,
                tokenizer=tokenizer,
                history_text=str(row["history_text"]),
                chunk_size=int(extract_cfg.get("history_chunk_tokens", 256)),
                max_history_chunks=int(extract_cfg["max_history_chunks"]) if extract_cfg.get("max_history_chunks") else None,
                device=str(extract_cfg.get("device", "cuda")),
            )
            history_ids.append(str(row["history_id"]))
            states.append(state.squeeze(0).detach().cpu())
            if idx % int(extract_cfg.get("log_every", 50)) == 0:
                print(f"[extract-states] progress={idx}/{len(rows)}", flush=True)
    payload = {
        "history_ids": history_ids,
        "states": torch.stack(states, dim=0),
        "state_token_count": int(states[0].shape[0]) if states else 0,
        "hidden_size": int(states[0].shape[1]) if states else 0,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_path)
    write_json_report(
        {"count": len(history_ids), "output_path": str(output_path), "trajectory_path": str(trajectory_path)},
        report_path,
    )
    print(f"[extract-states] saved={len(history_ids)} output={output_path}", flush=True)


if __name__ == "__main__":
    main()
