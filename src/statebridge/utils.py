from __future__ import annotations

import importlib
import json
import random
from pathlib import Path
from typing import Any


def require_dependency(module_name: str, install_hint: str | None = None) -> Any:
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        hint = install_hint or f"Install `{module_name}` before running this command."
        raise RuntimeError(hint) from exc


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        torch = require_dependency("torch")
    except RuntimeError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def write_json_report(payload: dict[str, Any], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def count_trainable_parameters(model: Any) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

