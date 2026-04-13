from __future__ import annotations

from typing import Any

from statebridge.utils import require_dependency


def tokenize_text(tokenizer: Any, text: str, max_length: int) -> dict[str, Any]:
    return tokenizer(
        text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )


def chunk_text(
    tokenizer: Any,
    text: str,
    chunk_size: int,
    max_chunks: int | None = None,
    chunk_count: int | None = None,
) -> list[list[int]]:
    encoded = tokenizer(text, add_special_tokens=False)["input_ids"]
    if not encoded:
        return []
    if chunk_count is not None and chunk_count > 0:
        actual_chunk_count = min(int(chunk_count), len(encoded))
        boundaries = [
            (idx * len(encoded)) // actual_chunk_count
            for idx in range(actual_chunk_count + 1)
        ]
        chunks = [
            encoded[boundaries[idx] : boundaries[idx + 1]]
            for idx in range(actual_chunk_count)
        ]
    else:
        chunks = [encoded[start : start + chunk_size] for start in range(0, len(encoded), chunk_size)]
        if max_chunks is not None and max_chunks > 0:
            chunks = chunks[:max_chunks]
    return [chunk for chunk in chunks if chunk]


def pad_token_lists(token_lists: list[list[int]], pad_token_id: int, device: str) -> tuple[Any, Any]:
    torch = require_dependency("torch")
    max_len = max(len(item) for item in token_lists)
    input_ids = torch.full((len(token_lists), max_len), pad_token_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((len(token_lists), max_len), dtype=torch.long, device=device)
    for idx, token_ids in enumerate(token_lists):
        input_ids[idx, : len(token_ids)] = torch.tensor(token_ids, dtype=torch.long, device=device)
        attention_mask[idx, : len(token_ids)] = 1
    return input_ids, attention_mask


def mean_pool(hidden_states: Any, attention_mask: Any) -> Any:
    torch = require_dependency("torch")
    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    denom = mask.sum(dim=1).clamp_min(1.0)
    return (hidden_states * mask).sum(dim=1) / denom


def build_mcq_prompt(query: str, candidates: list[str]) -> str:
    labels = ["A", "B", "C", "D"]
    lines = [
        "You are a helpful assistant. Read the memory prefix and choose the best answer.",
        "",
        f"Question: {query}",
        "",
        "Options:",
    ]
    for idx, answer in enumerate(candidates):
        label = labels[idx] if idx < len(labels) else f"X{idx}"
        lines.append(f"{label}. {answer}")
    lines.append("")
    lines.append("Answer:")
    return "\n".join(lines)
