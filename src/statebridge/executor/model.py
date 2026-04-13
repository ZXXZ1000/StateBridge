from __future__ import annotations

from pathlib import Path
from typing import Any

from statebridge.models.qwen import get_choice_token_ids
from statebridge.training.text import build_mcq_prompt
from statebridge.utils import ensure_dir, require_dependency


class StateReaderBridge(require_dependency("torch").nn.Module):
    def __init__(self, *, state_token_count: int, hidden_size: int, prefix_token_count: int) -> None:
        torch = require_dependency("torch")
        super().__init__()
        self.state_token_count = int(state_token_count)
        self.hidden_size = int(hidden_size)
        self.prefix_token_count = int(prefix_token_count)
        self.state_norm = torch.nn.LayerNorm(self.hidden_size)
        self.prefix_queries = torch.nn.Parameter(torch.randn(self.prefix_token_count, self.hidden_size) * 0.02)
        self.token_mlp = torch.nn.Sequential(
            torch.nn.Linear(self.hidden_size, self.hidden_size),
            torch.nn.SiLU(),
            torch.nn.Linear(self.hidden_size, self.hidden_size),
        )

    def forward(self, state: Any) -> Any:
        torch = require_dependency("torch")
        batch_size = int(state.shape[0])
        normalized_state = self.state_norm(state.float())
        query = self.prefix_queries.unsqueeze(0).expand(batch_size, -1, -1)
        attention_scores = torch.matmul(query, normalized_state.transpose(1, 2)) / (self.hidden_size ** 0.5)
        attention_weights = torch.softmax(attention_scores, dim=-1)
        pooled = torch.matmul(attention_weights, normalized_state)
        return self.token_mlp(pooled)


class StateExecutorScorer(require_dependency("torch").nn.Module):
    def __init__(self, *, executor_model: Any, tokenizer: Any, state_reader: StateReaderBridge) -> None:
        super().__init__()
        self.executor_model = executor_model
        self.tokenizer = tokenizer
        self.state_reader = state_reader
        self.choice_token_ids = get_choice_token_ids(tokenizer)

    def score(self, state: Any, query: str, candidates: list[str]) -> Any:
        torch = require_dependency("torch")
        prompt = build_mcq_prompt(query, candidates)
        encoded = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
        input_ids = encoded["input_ids"].to(state.device)
        attention_mask = encoded["attention_mask"].to(state.device)
        prompt_embeds = self.executor_model.get_input_embeddings()(input_ids)
        prefix = self.state_reader(state).to(dtype=prompt_embeds.dtype, device=prompt_embeds.device)
        inputs_embeds = torch.cat([prefix, prompt_embeds], dim=1)
        prefix_mask = torch.ones((1, prefix.shape[1]), dtype=attention_mask.dtype, device=attention_mask.device)
        full_mask = torch.cat([prefix_mask, attention_mask], dim=1)
        outputs = self.executor_model(
            inputs_embeds=inputs_embeds,
            attention_mask=full_mask,
            use_cache=False,
            return_dict=True,
        )
        logits = outputs.logits[:, -1, self.choice_token_ids]
        return logits.squeeze(0)


def save_executor_bundle(
    *,
    scorer: StateExecutorScorer,
    output_dir: str | Path,
) -> dict[str, str]:
    torch = require_dependency("torch")
    target = ensure_dir(output_dir)
    bundle_path = target / "statebridge_executor_bridge.pt"
    torch.save({"state_reader": scorer.state_reader.state_dict()}, bundle_path)
    adapter_dir = target / "executor_lora"
    if getattr(scorer.executor_model, "peft_config", None):
        scorer.executor_model.save_pretrained(str(adapter_dir))
    return {
        "bundle_path": str(bundle_path),
        "adapter_path": str(adapter_dir) if adapter_dir.exists() else "",
    }
