#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from statebridge.config import load_yaml_config, resolve_path
from statebridge.data import load_jsonl
from statebridge.executor.model import StateExecutorScorer, StateReaderBridge, save_executor_bundle
from statebridge.models.qwen import freeze_model, load_qwen_model, load_tokenizer, maybe_apply_lora
from statebridge.utils import count_trainable_parameters, require_dependency, set_seed, write_json_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train StateBridge executor.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    return parser.parse_args()


def evaluate(rows: list[dict[str, Any]], scorer: StateExecutorScorer, state_map: dict[str, Any], device: str) -> dict[str, float]:
    torch = require_dependency("torch")
    scorer.eval()
    total = 0
    correct = 0
    total_loss = 0.0
    with torch.no_grad():
        for row in rows:
            history_id = str(row["history_id"])
            if history_id not in state_map:
                continue
            state = state_map[history_id].unsqueeze(0).to(device)
            logits = scorer.score(state, str(row["query"]), list(row["candidate_answers"]))
            label = torch.tensor([int(row["gold_index"])], dtype=torch.long, device=device)
            total_loss += float(torch.nn.functional.cross_entropy(logits.unsqueeze(0), label).item())
            correct += int(int(logits.argmax(dim=-1).item()) == int(row["gold_index"]))
            total += 1
    return {"loss": total_loss / max(total, 1), "acc": correct / max(total, 1), "count": float(total)}


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    model_cfg = config["model"]
    train_cfg = config["training"]
    lora_cfg = config.get("lora", {})
    set_seed(int(train_cfg.get("seed", 7)))
    device = str(train_cfg.get("device", "cuda"))

    torch = require_dependency("torch")
    tokenizer = load_tokenizer(resolve_path(ROOT_DIR, model_cfg["model_path"]))
    executor_model = load_qwen_model(
        model_path=resolve_path(ROOT_DIR, model_cfg["model_path"]),
        device=device,
        dtype_name=str(model_cfg.get("dtype", "bfloat16")),
        load_in_4bit=bool(model_cfg.get("load_in_4bit", False)),
        gradient_checkpointing=bool(train_cfg.get("gradient_checkpointing", True)),
    )
    freeze_model(executor_model)
    executor_model = maybe_apply_lora(executor_model, lora_cfg)

    train_state_cache = torch.load(
        resolve_path(ROOT_DIR, train_cfg["train_state_cache_path"]),
        map_location="cpu",
        weights_only=False,
    )
    val_state_cache = torch.load(
        resolve_path(ROOT_DIR, train_cfg["val_state_cache_path"]),
        map_location="cpu",
        weights_only=False,
    )
    train_state_map = {
        str(history_id): train_state_cache["states"][idx]
        for idx, history_id in enumerate(train_state_cache["history_ids"])
    }
    val_state_map = {
        str(history_id): val_state_cache["states"][idx]
        for idx, history_id in enumerate(val_state_cache["history_ids"])
    }
    hidden_size = int(train_state_cache["hidden_size"])
    state_token_count = int(train_state_cache["state_token_count"])

    state_reader = StateReaderBridge(
        state_token_count=state_token_count,
        hidden_size=hidden_size,
        prefix_token_count=int(train_cfg.get("prefix_token_count", 8)),
    ).to(device)
    scorer = StateExecutorScorer(executor_model=executor_model, tokenizer=tokenizer, state_reader=state_reader)
    train_rows = load_jsonl(resolve_path(ROOT_DIR, train_cfg["train_tasks_path"]))
    val_rows = load_jsonl(resolve_path(ROOT_DIR, train_cfg["val_tasks_path"]))
    if train_cfg.get("train_limit"):
        train_rows = train_rows[: int(train_cfg["train_limit"])]
    if train_cfg.get("val_limit"):
        val_rows = val_rows[: int(train_cfg["val_limit"])]

    parameters = [parameter for parameter in state_reader.parameters() if parameter.requires_grad]
    parameters.extend(parameter for parameter in executor_model.parameters() if parameter.requires_grad)
    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(train_cfg.get("learning_rate", 2e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
    )
    output_dir = resolve_path(ROOT_DIR, train_cfg.get("output_dir", "artifacts/train_executor/run1"))
    if output_dir is None:
        raise RuntimeError("output_dir must be provided.")

    best_val_acc = -1.0
    history: list[dict[str, float]] = []
    for epoch in range(int(train_cfg.get("num_epochs", 1))):
        random.shuffle(train_rows)
        scorer.train()
        running_loss = 0.0
        running_correct = 0
        running_count = 0
        for idx, row in enumerate(train_rows, start=1):
            history_id = str(row["history_id"])
            if history_id not in train_state_map:
                continue
            state = train_state_map[history_id].unsqueeze(0).to(device)
            logits = scorer.score(state, str(row["query"]), list(row["candidate_answers"]))
            label = torch.tensor([int(row["gold_index"])], dtype=torch.long, device=device)
            loss = torch.nn.functional.cross_entropy(logits.unsqueeze(0), label)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
            running_correct += int(int(logits.argmax(dim=-1).item()) == int(row["gold_index"]))
            running_count += 1
            if idx % int(train_cfg.get("log_every", 20)) == 0:
                print(
                    f"[train-executor] epoch={epoch + 1} step={idx} "
                    f"loss={running_loss / max(running_count, 1):.4f} acc={running_correct / max(running_count, 1):.4f}",
                    flush=True,
                )
        val_metrics = evaluate(val_rows, scorer, val_state_map, device=device)
        history.append(
            {
                "epoch": float(epoch + 1),
                "train_loss": float(running_loss / max(running_count, 1)),
                "train_acc": float(running_correct / max(running_count, 1)),
                "val_loss": val_metrics["loss"],
                "val_acc": val_metrics["acc"],
            }
        )
        if val_metrics["acc"] > best_val_acc:
            best_val_acc = val_metrics["acc"]
            saved = save_executor_bundle(scorer=scorer, output_dir=output_dir)
            write_json_report(
                {
                    "best_val_acc": best_val_acc,
                    "history": history,
                    "trainable_parameters": count_trainable_parameters(state_reader) + count_trainable_parameters(executor_model),
                    "saved": saved,
                },
                output_dir / "training_report.json",
            )
        print(
            f"[train-executor] epoch={epoch + 1} val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['acc']:.4f}",
            flush=True,
        )
    print(f"[train-executor] complete best_val_acc={best_val_acc:.4f} output={output_dir}", flush=True)


if __name__ == "__main__":
    main()
