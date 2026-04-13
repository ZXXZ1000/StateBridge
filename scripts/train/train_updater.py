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
from statebridge.models.qwen import (
    freeze_model,
    load_qwen_model,
    load_peft_adapter,
    load_tokenizer,
    maybe_apply_lora,
    maybe_prepare_model_for_kbit_training,
)
from statebridge.training.text import chunk_text, mean_pool, pad_token_lists, tokenize_text
from statebridge.updater.model import StateBridgeUpdater, StateTaskHead, save_updater_bundle
from statebridge.utils import count_trainable_parameters, require_dependency, set_seed, write_json_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train StateBridge updater.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    return parser.parse_args()


def encode_mean_text(model: Any, tokenizer: Any, text: str, max_length: int, device: str) -> Any:
    batch = tokenize_text(tokenizer, text, max_length=max_length)
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    embeddings = model.get_input_embeddings()(input_ids)
    return mean_pool(embeddings, attention_mask)


def encode_mean_token_ids(model: Any, token_ids: list[int], pad_token_id: int, device: str) -> Any:
    input_ids, attention_mask = pad_token_lists([token_ids], pad_token_id=pad_token_id, device=device)
    embeddings = model.get_input_embeddings()(input_ids)
    return mean_pool(embeddings, attention_mask)


def rollout_state(
    *,
    updater: StateBridgeUpdater,
    tokenizer: Any,
    history_text: str,
    chunk_size: int,
    max_history_chunks: int | None,
    history_chunk_count: int | None,
    device: str,
) -> Any:
    chunks = chunk_text(
        tokenizer,
        history_text,
        chunk_size=chunk_size,
        max_chunks=max_history_chunks,
        chunk_count=history_chunk_count,
    )
    if not chunks:
        return updater.initial_state(batch_size=1, device=device)
    state = updater.initial_state(batch_size=1, device=device)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    for chunk in chunks:
        input_ids, attention_mask = pad_token_lists([chunk], pad_token_id=pad_token_id, device=device)
        state = updater.step(state, input_ids, attention_mask)
    return state


def rollout_state_from_chunks(
    *,
    updater: StateBridgeUpdater,
    history_chunks: list[list[int]],
    tokenizer: Any,
    device: str,
) -> Any:
    if not history_chunks:
        return updater.initial_state(batch_size=1, device=device)
    state = updater.initial_state(batch_size=1, device=device)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    for chunk in history_chunks:
        input_ids, attention_mask = pad_token_lists([chunk], pad_token_id=pad_token_id, device=device)
        state = updater.step(state, input_ids, attention_mask)
    return state


def group_rows_by_history(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for row in rows:
        history_id = str(row["history_id"])
        group = grouped.setdefault(
            history_id,
            {
                "history_id": history_id,
                "history_text": str(row["history_text"]),
                "tasks": [],
            },
        )
        group["tasks"].append(row)
    return list(grouped.values())


def infer_group_kind(tasks: list[dict[str, Any]]) -> str:
    task_types = {str(task.get("task_type", "")) for task in tasks}
    if task_types == {"update_verification_prev"}:
        return "prev"
    return "current"


def prepare_group_cache(groups: list[dict[str, Any]], tokenizer: Any, task_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    query_max_tokens = int(task_cfg.get("query_max_tokens", 128))
    candidate_max_tokens = int(task_cfg.get("candidate_max_tokens", 128))
    history_chunk_tokens = int(task_cfg.get("history_chunk_tokens", 256))
    max_history_chunks = int(task_cfg["max_history_chunks"]) if task_cfg.get("max_history_chunks") else None
    history_chunk_count = int(task_cfg["history_chunk_count"]) if task_cfg.get("history_chunk_count") else None
    total_groups = len(groups)
    log_every = int(task_cfg.get("prepare_log_every", 100))
    for idx, group in enumerate(groups, start=1):
        prepared_tasks = []
        for row in list(group["tasks"]):
            prepared_tasks.append(
                {
                    **row,
                    "query_token_ids": tokenizer.encode(
                        str(row["query"]),
                        add_special_tokens=False,
                        truncation=True,
                        max_length=query_max_tokens,
                    ),
                    "candidate_token_ids": [
                        tokenizer.encode(
                            str(answer),
                            add_special_tokens=False,
                            truncation=True,
                            max_length=candidate_max_tokens,
                        )
                        for answer in list(row["candidate_answers"])
                    ],
                }
            )
        prepared.append(
            {
                "history_id": str(group["history_id"]),
                "group_kind": infer_group_kind(group["tasks"]),
                "history_chunks": chunk_text(
                    tokenizer,
                    str(group["history_text"]),
                    chunk_size=history_chunk_tokens,
                    max_chunks=max_history_chunks,
                    chunk_count=history_chunk_count,
                ),
                "tasks": prepared_tasks,
            }
        )
        if idx % max(log_every, 1) == 0 or idx == total_groups:
            print(
                f"[prepare-groups] prepared={idx}/{total_groups}",
                flush=True,
            )
    return prepared


def init_task_stats() -> dict[str, dict[str, float]]:
    return {}


def merge_task_stats(target: dict[str, dict[str, float]], source: dict[str, dict[str, float]]) -> None:
    for task_type, values in source.items():
        current = target.setdefault(task_type, {"loss_sum": 0.0, "correct": 0.0, "count": 0.0})
        current["loss_sum"] += float(values.get("loss_sum", 0.0))
        current["correct"] += float(values.get("correct", 0.0))
        current["count"] += float(values.get("count", 0.0))


def flatten_task_metrics(prefix: str, task_stats: dict[str, dict[str, float]]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for task_type, values in sorted(task_stats.items()):
        safe_key = task_type.lower().replace("-", "_")
        count = float(values.get("count", 0.0))
        metrics[f"{prefix}_{safe_key}_count"] = count
        metrics[f"{prefix}_{safe_key}_loss"] = float(values.get("loss_sum", 0.0) / max(count, 1.0))
        metrics[f"{prefix}_{safe_key}_acc"] = float(values.get("correct", 0.0) / max(count, 1.0))
    prev_key = f"{prefix}_update_verification_prev_acc"
    current_key = f"{prefix}_update_verification_current_acc"
    if prev_key in metrics and current_key in metrics:
        metrics[f"{prefix}_update_gap_acc"] = metrics[current_key] - metrics[prev_key]
    return metrics


def format_task_metrics(prefix: str, metrics: dict[str, float]) -> str:
    parts: list[str] = []
    qa_key = f"{prefix}_qa_current_acc"
    prev_key = f"{prefix}_update_verification_prev_acc"
    current_key = f"{prefix}_update_verification_current_acc"
    gap_key = f"{prefix}_update_gap_acc"
    pair_key = f"{prefix}_update_pair_acc"
    if qa_key in metrics:
        parts.append(f"qa_acc={metrics[qa_key]:.4f}")
    if prev_key in metrics:
        parts.append(f"up_prev_acc={metrics[prev_key]:.4f}")
    if current_key in metrics:
        parts.append(f"up_cur_acc={metrics[current_key]:.4f}")
    if gap_key in metrics:
        parts.append(f"up_gap={metrics[gap_key]:+.4f}")
    if pair_key in metrics:
        parts.append(f"up_pair_acc={metrics[pair_key]:.4f}")
    return " ".join(parts)


def sample_epoch_groups(groups: list[dict[str, Any]], task_cfg: dict[str, Any], seed: int, epoch: int) -> list[dict[str, Any]]:
    rng = random.Random(seed + epoch)
    current_groups = [group for group in groups if str(group.get("group_kind", "current")) == "current"]
    if not current_groups:
        epoch_groups = list(groups)
    else:
        epoch_groups = list(current_groups)
    rng.shuffle(epoch_groups)
    return epoch_groups


def build_prev_task_lookup(groups: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for group in groups:
        if str(group.get("group_kind", "current")) != "prev":
            continue
        for task in list(group["tasks"]):
            base_sample_id = str(task.get("base_sample_id", ""))
            if not base_sample_id:
                continue
            lookup[base_sample_id] = {
                "group": group,
                "task": task,
            }
    return lookup


def partition_current_group_tasks(
    group: dict[str, Any],
    *,
    qa_tasks_per_group: int | None,
    update_tasks_per_group: int | None,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    qa_tasks: list[dict[str, Any]] = []
    update_tasks: list[dict[str, Any]] = []
    for task in list(group["tasks"]):
        task_type = str(task.get("task_type", ""))
        if task_type == "qa_current":
            qa_tasks.append(task)
        elif task_type == "update_verification_current":
            update_tasks.append(task)
    if qa_tasks_per_group is not None and qa_tasks_per_group > 0 and len(qa_tasks) > qa_tasks_per_group:
        qa_tasks = rng.sample(qa_tasks, qa_tasks_per_group)
    if update_tasks_per_group is not None and update_tasks_per_group > 0 and len(update_tasks) > update_tasks_per_group:
        update_tasks = rng.sample(update_tasks, update_tasks_per_group)
    return qa_tasks, update_tasks


def score_task(
    *,
    state: Any,
    task: dict[str, Any],
    updater: StateBridgeUpdater,
    task_head: StateTaskHead,
    tokenizer: Any,
    device: str,
) -> tuple[Any, int]:
    torch = require_dependency("torch")
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    query_repr = encode_mean_token_ids(
        updater.base_model,
        list(task["query_token_ids"]),
        pad_token_id,
        device,
    )
    candidate_reprs = []
    for answer_token_ids in list(task["candidate_token_ids"]):
        candidate_reprs.append(
            encode_mean_token_ids(
                updater.base_model,
                list(answer_token_ids),
                pad_token_id,
                device,
            ).squeeze(0)
        )
    candidate_tensor = torch.stack(candidate_reprs, dim=0)
    scores = task_head(state, query_repr, candidate_tensor)
    pred = int(scores.argmax(dim=-1).item())
    return scores, pred


def compute_group_loss(
    *,
    group: dict[str, Any],
    updater: StateBridgeUpdater,
    task_head: StateTaskHead,
    tokenizer: Any,
    task_cfg: dict[str, Any],
    device: str,
    prev_lookup: dict[str, dict[str, Any]] | None = None,
    qa_tasks_per_group: int | None = None,
    rng: random.Random | None = None,
) -> tuple[Any, int, float, int, dict[str, dict[str, float]]]:
    torch = require_dependency("torch")
    rng = rng or random.Random(0)
    state = rollout_state_from_chunks(
        updater=updater,
        history_chunks=list(group["history_chunks"]),
        tokenizer=tokenizer,
        device=device,
    )
    total_loss = torch.zeros((), dtype=torch.float32, device=device)
    total_correct = 0
    total_tasks = 0
    task_stats = init_task_stats()
    group_kind = str(group.get("group_kind", "current"))
    if group_kind == "prev":
        for row in list(group["tasks"]):
            scores, pred = score_task(
                state=state,
                task=row,
                updater=updater,
                task_head=task_head,
                tokenizer=tokenizer,
                device=device,
            )
            label = torch.tensor([int(row["gold_index"])], dtype=torch.long, device=device)
            raw_loss = torch.nn.functional.cross_entropy(scores.unsqueeze(0), label)
            loss = raw_loss * float(task_cfg.get("update_loss_weight", 1.0))
            total_loss = total_loss + loss.float()
            is_correct = int(pred == int(row["gold_index"]))
            total_correct += is_correct
            total_tasks += 1
            task_type = str(row.get("task_type", "unknown"))
            stats = task_stats.setdefault(task_type, {"loss_sum": 0.0, "correct": 0.0, "count": 0.0})
            stats["loss_sum"] += float(loss.detach().item())
            stats["correct"] += float(is_correct)
            stats["count"] += 1.0
        mean_loss = total_loss / max(total_tasks, 1)
        return mean_loss, total_correct, float(total_loss.item()), total_tasks, task_stats

    qa_tasks, update_tasks = partition_current_group_tasks(
        group,
        qa_tasks_per_group=qa_tasks_per_group,
        update_tasks_per_group=(
            int(task_cfg["update_tasks_per_group"]) if task_cfg.get("update_tasks_per_group") else None
        ),
        rng=rng,
    )

    qa_weight = float(task_cfg.get("qa_loss_weight", 1.0))
    update_ce_weight = float(task_cfg.get("update_loss_weight", 1.0))
    paired_update_weight = float(task_cfg.get("paired_update_loss_weight", 1.0))
    paired_margin = float(task_cfg.get("paired_update_margin", 1.0))

    for row in qa_tasks:
        scores, pred = score_task(
            state=state,
            task=row,
            updater=updater,
            task_head=task_head,
            tokenizer=tokenizer,
            device=device,
        )
        label = torch.tensor([int(row["gold_index"])], dtype=torch.long, device=device)
        raw_loss = torch.nn.functional.cross_entropy(scores.unsqueeze(0), label)
        loss = raw_loss * qa_weight
        total_loss = total_loss + loss.float()
        is_correct = int(pred == int(row["gold_index"]))
        total_correct += is_correct
        total_tasks += 1
        stats = task_stats.setdefault("qa_current", {"loss_sum": 0.0, "correct": 0.0, "count": 0.0})
        stats["loss_sum"] += float(loss.detach().item())
        stats["correct"] += float(is_correct)
        stats["count"] += 1.0

    prev_state_cache: dict[str, Any] = {}
    for row in update_tasks:
        scores_cur, pred_cur = score_task(
            state=state,
            task=row,
            updater=updater,
            task_head=task_head,
            tokenizer=tokenizer,
            device=device,
        )
        label_cur = torch.tensor([int(row["gold_index"])], dtype=torch.long, device=device)
        raw_loss_cur = torch.nn.functional.cross_entropy(scores_cur.unsqueeze(0), label_cur)
        loss_cur = raw_loss_cur * update_ce_weight
        total_loss = total_loss + loss_cur.float()
        is_correct_cur = int(pred_cur == int(row["gold_index"]))
        total_correct += is_correct_cur
        total_tasks += 1
        stats_cur = task_stats.setdefault("update_verification_current", {"loss_sum": 0.0, "correct": 0.0, "count": 0.0})
        stats_cur["loss_sum"] += float(loss_cur.detach().item())
        stats_cur["correct"] += float(is_correct_cur)
        stats_cur["count"] += 1.0

        base_sample_id = str(row.get("base_sample_id", ""))
        paired = (prev_lookup or {}).get(base_sample_id)
        if paired is None:
            continue
        prev_group = paired["group"]
        prev_task = paired["task"]
        prev_history_id = str(prev_group["history_id"])
        prev_state = prev_state_cache.get(prev_history_id)
        if prev_state is None:
            prev_state = rollout_state_from_chunks(
                updater=updater,
                history_chunks=list(prev_group["history_chunks"]),
                tokenizer=tokenizer,
                device=device,
            )
            prev_state_cache[prev_history_id] = prev_state
        scores_prev, pred_prev = score_task(
            state=prev_state,
            task=prev_task,
            updater=updater,
            task_head=task_head,
            tokenizer=tokenizer,
            device=device,
        )
        label_prev = torch.tensor([int(prev_task["gold_index"])], dtype=torch.long, device=device)
        raw_loss_prev = torch.nn.functional.cross_entropy(scores_prev.unsqueeze(0), label_prev)
        loss_prev = raw_loss_prev * update_ce_weight
        total_loss = total_loss + loss_prev.float()
        is_correct_prev = int(pred_prev == int(prev_task["gold_index"]))
        total_correct += is_correct_prev
        total_tasks += 1
        stats_prev = task_stats.setdefault("update_verification_prev", {"loss_sum": 0.0, "correct": 0.0, "count": 0.0})
        stats_prev["loss_sum"] += float(loss_prev.detach().item())
        stats_prev["correct"] += float(is_correct_prev)
        stats_prev["count"] += 1.0

        cur_delta = scores_cur[1] - scores_cur[0]
        prev_delta = scores_prev[1] - scores_prev[0]
        pair_loss = torch.relu(torch.tensor(paired_margin, dtype=cur_delta.dtype, device=device) - (cur_delta - prev_delta))
        pair_loss = pair_loss * paired_update_weight
        total_loss = total_loss + pair_loss.float()
        pair_stats = task_stats.setdefault("update_pair", {"loss_sum": 0.0, "correct": 0.0, "count": 0.0})
        pair_stats["loss_sum"] += float(pair_loss.detach().item())
        pair_stats["correct"] += float((cur_delta.item() > prev_delta.item()))
        pair_stats["count"] += 1.0
    mean_loss = total_loss / max(total_tasks, 1)
    return mean_loss, total_correct, float(total_loss.item()), total_tasks, task_stats


def evaluate(
    *,
    rows: list[dict[str, Any]],
    updater: StateBridgeUpdater,
    task_head: StateTaskHead,
    tokenizer: Any,
    task_cfg: dict[str, Any],
    device: str,
    prev_lookup: dict[str, dict[str, Any]] | None = None,
) -> dict[str, float]:
    torch = require_dependency("torch")
    updater.eval()
    task_head.eval()
    total = 0
    correct = 0
    total_loss = 0.0
    task_stats = init_task_stats()
    with torch.no_grad():
        for group in rows:
            if str(group.get("group_kind", "current")) != "current" and prev_lookup is not None:
                continue
            _, group_correct, group_loss, group_count, group_task_stats = compute_group_loss(
                group=group,
                updater=updater,
                task_head=task_head,
                tokenizer=tokenizer,
                task_cfg=task_cfg,
                device=device,
                prev_lookup=prev_lookup,
            )
            total += group_count
            total_loss += group_loss
            correct += group_correct
            merge_task_stats(task_stats, group_task_stats)
    metrics = {
        "loss": float(total_loss / max(total, 1)),
        "acc": float(correct / max(total, 1)),
        "count": float(total),
    }
    metrics.update(flatten_task_metrics("val", task_stats))
    return metrics


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    model_cfg = config["model"]
    train_cfg = config["training"]
    lora_cfg = config.get("lora", {})
    set_seed(int(train_cfg.get("seed", 7)))

    device = str(train_cfg.get("device", "cuda"))
    model_path = resolve_path(ROOT_DIR, model_cfg["model_path"])
    if model_path is None:
        raise RuntimeError("model_path must be provided.")
    tokenizer = load_tokenizer(model_path)
    base_model = load_qwen_model(
        model_path=model_path,
        device=device,
        dtype_name=str(model_cfg.get("dtype", "bfloat16")),
        load_in_4bit=bool(model_cfg.get("load_in_4bit", False)),
        gradient_checkpointing=bool(train_cfg.get("gradient_checkpointing", True)),
    )
    freeze_model(base_model)
    if bool(model_cfg.get("load_in_4bit", False)):
        base_model = maybe_prepare_model_for_kbit_training(base_model)
    resume_adapter_path = resolve_path(ROOT_DIR, train_cfg.get("resume_adapter_path"))
    if resume_adapter_path is not None and Path(resume_adapter_path).exists():
        base_model = load_peft_adapter(base_model, resume_adapter_path, is_trainable=True)
    else:
        base_model = maybe_apply_lora(base_model, lora_cfg)

    updater = StateBridgeUpdater(
        base_model=base_model,
        state_token_count=int(train_cfg.get("state_token_count", 8)),
        state_dropout=float(train_cfg.get("state_dropout", 0.0)),
    )
    task_head = StateTaskHead(
        hidden_size=updater.hidden_size,
        mlp_hidden_size=int(train_cfg.get("task_head_hidden_size", updater.hidden_size)),
    )
    if not bool(model_cfg.get("load_in_4bit", False)):
        updater.to(device)
        task_head.to(device)
    else:
        task_head.to(device)
    resume_bundle_path = resolve_path(ROOT_DIR, train_cfg.get("resume_bundle_path"))
    if resume_bundle_path is not None and Path(resume_bundle_path).exists():
        torch = require_dependency("torch")
        payload = torch.load(str(resume_bundle_path), map_location="cpu")
        updater.load_state_modules(payload["updater"])
        task_head.load_state_dict(payload["task_head"])

    train_rows = load_jsonl(resolve_path(ROOT_DIR, train_cfg["train_tasks_path"]))
    val_rows = load_jsonl(resolve_path(ROOT_DIR, train_cfg["val_tasks_path"]))
    if train_cfg.get("train_limit"):
        limit = int(train_cfg["train_limit"])
        if limit < len(train_rows):
            train_rows = random.Random(int(train_cfg.get("seed", 7))).sample(train_rows, limit)
        else:
            train_rows = train_rows[:limit]
    if train_cfg.get("val_limit"):
        limit = int(train_cfg["val_limit"])
        if limit < len(val_rows):
            val_rows = random.Random(int(train_cfg.get("seed", 7)) + 1).sample(val_rows, limit)
        else:
            val_rows = val_rows[:limit]
    train_groups = prepare_group_cache(group_rows_by_history(train_rows), tokenizer, train_cfg)
    val_groups = prepare_group_cache(group_rows_by_history(val_rows), tokenizer, train_cfg)
    train_prev_lookup = build_prev_task_lookup(train_groups)
    val_prev_lookup = build_prev_task_lookup(val_groups)

    parameters = [parameter for parameter in updater.parameters() if parameter.requires_grad]
    parameters.extend(parameter for parameter in task_head.parameters() if parameter.requires_grad)
    optimizer = require_dependency("torch").optim.AdamW(
        parameters,
        lr=float(train_cfg.get("learning_rate", 2e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
    )

    output_dir = resolve_path(ROOT_DIR, train_cfg.get("output_dir", "artifacts/train_updater/run1"))
    if output_dir is None:
        raise RuntimeError("output_dir must be provided.")

    best_val_acc = -1.0
    history: list[dict[str, float]] = []
    global_step = 0
    grad_accum = int(train_cfg.get("gradient_accumulation_steps", 1))
    torch = require_dependency("torch")
    for epoch in range(int(train_cfg.get("num_epochs", 1))):
        epoch_groups = sample_epoch_groups(
            train_groups,
            train_cfg,
            seed=int(train_cfg.get("seed", 7)),
            epoch=epoch,
        )
        updater.train()
        task_head.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        running_correct = 0
        running_count = 0
        running_task_stats = init_task_stats()
        for idx, group in enumerate(epoch_groups, start=1):
            loss, group_correct, group_loss, group_count, group_task_stats = compute_group_loss(
                group=group,
                updater=updater,
                task_head=task_head,
                tokenizer=tokenizer,
                task_cfg=train_cfg,
                device=device,
                prev_lookup=train_prev_lookup,
                qa_tasks_per_group=(
                    int(train_cfg["qa_tasks_per_group"]) if train_cfg.get("qa_tasks_per_group") else None
                ),
                rng=random.Random(int(train_cfg.get("seed", 7)) + epoch * 100000 + idx),
            )
            (loss / grad_accum).backward()
            global_step += 1
            running_loss += group_loss
            running_correct += group_correct
            running_count += group_count
            merge_task_stats(running_task_stats, group_task_stats)
            if idx % grad_accum == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if idx % int(train_cfg.get("log_every", 20)) == 0:
                train_task_metrics = flatten_task_metrics("train", running_task_stats)
                print(
                    f"[train-updater] epoch={epoch + 1} step={idx} "
                    f"loss={running_loss / max(running_count, 1):.4f} "
                    f"acc={running_correct / max(running_count, 1):.4f} "
                    f"{format_task_metrics('train', train_task_metrics)}",
                    flush=True,
                )
        if len(epoch_groups) % grad_accum != 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        val_metrics = evaluate(
            rows=val_groups,
            updater=updater,
            task_head=task_head,
            tokenizer=tokenizer,
            task_cfg=train_cfg,
            device=device,
            prev_lookup=val_prev_lookup,
        )
        train_task_metrics = flatten_task_metrics("train", running_task_stats)
        epoch_report = {
            "epoch": float(epoch + 1),
            "train_loss": float(running_loss / max(running_count, 1)),
            "train_acc": float(running_correct / max(running_count, 1)),
            "train_count": float(running_count),
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["acc"],
            "val_count": val_metrics["count"],
        }
        epoch_report.update(train_task_metrics)
        epoch_report.update({key: value for key, value in val_metrics.items() if key.startswith("val_")})
        history.append(epoch_report)
        print(
            f"[train-updater] epoch={epoch + 1} "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['acc']:.4f} "
            f"{format_task_metrics('val', val_metrics)}",
            flush=True,
        )
        if val_metrics["acc"] > best_val_acc:
            best_val_acc = val_metrics["acc"]
            saved = save_updater_bundle(updater=updater, task_head=task_head, output_dir=output_dir)
            write_json_report(
                {
                    "best_val_acc": best_val_acc,
                    "history": history,
                    "trainable_parameters": count_trainable_parameters(updater) + count_trainable_parameters(task_head),
                    "saved": saved,
                },
                output_dir / "training_report.json",
            )
    print(f"[train-updater] complete best_val_acc={best_val_acc:.4f} output={output_dir}", flush=True)


if __name__ == "__main__":
    main()
