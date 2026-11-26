"""Zero-dependency TOML loader with Python 3.11+ `tomllib` / `tomli` primary support and a stdlib fallback for Python 3.8-3.10."""

from __future__ import annotations

import ast
from typing import Any

try:
    import tomllib as _toml_mod  # type: ignore[import-not-found]
except ModuleNotFoundError:
    try:
        import tomli as _toml_mod  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        _toml_mod = None


def loads(text: str) -> dict[str, Any]:
    if _toml_mod is not None:
        return _toml_mod.loads(text)
    return _fallback_loads(text)


def _parse_value(val_str: str) -> Any:
    val_str = val_str.strip()
    if val_str in ("true", "false"):
        return val_str == "true"
    if val_str.startswith("[") and val_str.endswith("]"):
        inner = val_str[1:-1].strip()
        if not inner:
            return []
        return [_parse_value(part) for part in inner.split(",") if part.strip()]
    return ast.literal_eval(val_str)


def _fallback_loads(text: str) -> dict[str, Any]:
    root: dict[str, Any] = {}
    current: dict[str, Any] = root
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[[") and line.endswith("]]"):
            sec = line[2:-2].strip()
            arr = root.setdefault(sec, [])
            new_table: dict[str, Any] = {}
            arr.append(new_table)
            current = new_table
        elif line.startswith("[") and line.endswith("]"):
            sec = line[1:-1].strip()
            current = root.setdefault(sec, {})
        elif "=" in line:
            k, v = line.split("=", 1)
            current[k.strip()] = _parse_value(v)
    return root
