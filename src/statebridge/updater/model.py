from __future__ import annotations

from pathlib import Path
from typing import Any

from statebridge.models.qwen import get_hidden_size
from statebridge.utils import ensure_dir, require_dependency


class StateBridgeUpdater(require_dependency("torch").nn.Module):
    def __init__(
        self,
        *,
        base_model: Any,
        state_token_count: int,
        state_dropout: float = 0.0,
    ) -> None:
        torch = require_dependency("torch")
        super().__init__()
        self.base_model = base_model
        self.state_token_count = int(state_token_count)
        self.hidden_size = get_hidden_size(base_model)
        self.model_dtype = base_model.get_input_embeddings().weight.dtype
        self.state_init = torch.nn.Parameter(
            torch.randn(self.state_token_count, self.hidden_size, dtype=self.model_dtype) * 0.02
        )
        self.state_out_slots = torch.nn.Parameter(
            torch.randn(self.state_token_count, self.hidden_size, dtype=self.model_dtype) * 0.02
        )
        self.state_in_norm = torch.nn.LayerNorm(self.hidden_size).to(self.model_dtype)
        self.state_out_norm = torch.nn.LayerNorm(self.hidden_size).to(self.model_dtype)
        self.state_delta = torch.nn.Linear(self.hidden_size, self.hidden_size).to(self.model_dtype)
        self.state_gate = torch.nn.Linear(self.hidden_size, self.hidden_size).to(self.model_dtype)
        self.dropout = torch.nn.Dropout(float(state_dropout))

    def initial_state(self, batch_size: int, device: str) -> Any:
        return self.state_init.unsqueeze(0).expand(batch_size, -1, -1).to(device)

    def _embed(self, input_ids: Any) -> Any:
        embed_layer = self.base_model.get_input_embeddings()
        return embed_layer(input_ids)

    def step(self, state: Any, chunk_input_ids: Any, chunk_attention_mask: Any) -> Any:
        torch = require_dependency("torch")
        batch_size = int(chunk_input_ids.shape[0])
        state = state.to(self.model_dtype)
        state_prefix = self.state_in_norm(state)
        chunk_embeds = self._embed(chunk_input_ids)
        out_slots = self.state_out_slots.unsqueeze(0).expand(batch_size, -1, -1).to(chunk_embeds.device, dtype=chunk_embeds.dtype)
        inputs_embeds = torch.cat([state_prefix, chunk_embeds, out_slots], dim=1)
        inputs_embeds = inputs_embeds.to(chunk_embeds.dtype)
        prefix_mask = torch.ones((batch_size, self.state_token_count), dtype=chunk_attention_mask.dtype, device=chunk_attention_mask.device)
        out_mask = torch.ones((batch_size, self.state_token_count), dtype=chunk_attention_mask.dtype, device=chunk_attention_mask.device)
        attention_mask = torch.cat([prefix_mask, chunk_attention_mask, out_mask], dim=1)
        outputs = self.base_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
            logits_to_keep=1,
            return_dict=True,
        )
        hidden = outputs.hidden_states[-1][:, -self.state_token_count :, :]
        hidden = self.state_out_norm(hidden.to(self.model_dtype))
        delta = self.state_delta(hidden)
        gate = torch.sigmoid(self.state_gate(hidden))
        updated = gate * delta + (1.0 - gate) * state
        return self.dropout(updated)

    def export_state_modules(self) -> dict[str, Any]:
        return {
            "state_token_count": self.state_token_count,
            "hidden_size": self.hidden_size,
            "state_init": self.state_init.detach().cpu(),
            "state_out_slots": self.state_out_slots.detach().cpu(),
            "state_in_norm": self.state_in_norm.state_dict(),
            "state_out_norm": self.state_out_norm.state_dict(),
            "state_delta": self.state_delta.state_dict(),
            "state_gate": self.state_gate.state_dict(),
        }

    def load_state_modules(self, payload: dict[str, Any]) -> None:
        torch = require_dependency("torch")
        self.state_init.data.copy_(payload["state_init"].to(self.state_init.device, dtype=self.state_init.dtype))
        self.state_out_slots.data.copy_(payload["state_out_slots"].to(self.state_out_slots.device, dtype=self.state_out_slots.dtype))
        self.state_in_norm.load_state_dict(payload["state_in_norm"])
        self.state_out_norm.load_state_dict(payload["state_out_norm"])
        self.state_delta.load_state_dict(payload["state_delta"])
        self.state_gate.load_state_dict(payload["state_gate"])


class StateTaskHead(require_dependency("torch").nn.Module):
    def __init__(self, hidden_size: int, mlp_hidden_size: int) -> None:
        torch = require_dependency("torch")
        super().__init__()
        self.mlp = torch.nn.Sequential(
            torch.nn.LayerNorm(hidden_size * 5),
            torch.nn.Linear(hidden_size * 5, mlp_hidden_size),
            torch.nn.SiLU(),
            torch.nn.Linear(mlp_hidden_size, 1),
        )

    def forward(self, state: Any, query_repr: Any, candidate_reprs: Any) -> Any:
        torch = require_dependency("torch")
        pooled_state = state.mean(dim=1)
        state_repeat = pooled_state.expand(candidate_reprs.shape[0], -1)
        query_repeat = query_repr.expand(candidate_reprs.shape[0], -1)
        features = [
            state_repeat,
            query_repeat,
            candidate_reprs,
            state_repeat * candidate_reprs,
            query_repeat * candidate_reprs,
        ]
        return self.mlp(torch.cat(features, dim=-1).float()).squeeze(-1)


def save_updater_bundle(
    *,
    updater: StateBridgeUpdater,
    task_head: StateTaskHead,
    output_dir: str | Path,
) -> dict[str, str]:
    torch = require_dependency("torch")
    target = ensure_dir(output_dir)
    bundle_path = target / "statebridge_updater_modules.pt"
    torch.save(
        {
            "updater": updater.export_state_modules(),
            "task_head": task_head.state_dict(),
        },
        bundle_path,
    )
    adapter_dir = target / "updater_lora"
    if getattr(updater.base_model, "peft_config", None):
        updater.base_model.save_pretrained(str(adapter_dir))
    return {
        "bundle_path": str(bundle_path),
        "adapter_path": str(adapter_dir) if adapter_dir.exists() else "",
    }
