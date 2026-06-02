"""Configuration loading with ``${a.b}`` interpolation, env overrides and dotted sets."""
from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

import yaml

_INTERP = re.compile(r"\$\{([^}]+)\}")


class Config(dict):
    """A dict that also supports attribute access (``cfg.model.encoder``)."""

    def __getattr__(self, key: str) -> Any:
        try:
            val = self[key]
        except KeyError as exc:  # pragma: no cover - defensive
            raise AttributeError(key) from exc
        return Config(val) if isinstance(val, dict) else val

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def get_path(self, dotted: str, default: Any = None) -> Any:
        cur: Any = self
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur


def _get(root: dict, dotted: str) -> Any:
    cur: Any = root
    for part in dotted.split("."):
        cur = cur[part]
    return cur


def _resolve(raw: dict) -> dict:
    """Fixed-point resolution of ``${dotted.path}`` references."""
    data = copy.deepcopy(raw)
    for _ in range(10):
        changed = [False]

        def walk(value: Any) -> Any:
            if isinstance(value, str):
                def repl(match: re.Match) -> str:
                    changed[0] = True
                    return str(_get(data, match.group(1)))
                return _INTERP.sub(repl, value)
            if isinstance(value, dict):
                return {k: walk(v) for k, v in value.items()}
            if isinstance(value, list):
                return [walk(v) for v in value]
            return value

        data = walk(data)
        if not changed[0]:
            break
    return data


def _coerce(text: str) -> Any:
    """Best-effort scalar coercion for CLI ``--set key=value`` overrides."""
    try:
        return yaml.safe_load(text)
    except Exception:
        return text


def set_dotted(cfg: dict, dotted: str, value: Any) -> None:
    cur = cfg
    parts = dotted.split(".")
    for part in parts[:-1]:
        cur = cur.setdefault(part, {})
    cur[parts[-1]] = value


def load_config(path: str | Path = "configs/default.yaml",
                overrides: dict[str, Any] | None = None) -> Config:
    """Load YAML config, resolve interpolations, apply env + CLI overrides."""
    path = Path(path)
    with open(path) as fh:
        raw = yaml.safe_load(fh)

    if overrides:  # apply before resolution so interpolations see overrides
        for key, val in overrides.items():
            set_dotted(raw, key, _coerce(val) if isinstance(val, str) else val)

    raw = _resolve(raw)
    cfg = Config(raw)

    # BDSA key: env var wins over the file fallback
    key_env = cfg.get_path("bdsa.api_key_env")
    if key_env and os.environ.get(key_env):
        cfg["bdsa"]["api_key"] = os.environ[key_env]

    return cfg
