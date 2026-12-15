"""Resolve a task against its manifest. Only the engine owns physical semantics."""
import json
import math
import re
from pathlib import Path


def leaves(obj, prefix=""):
    if not isinstance(obj, dict):
        raise ValueError(f"Expected object at {prefix}")
    for key, value in obj.items():
        if not re.fullmatch("[a-z][a-z0-9_]*", key):
            raise ValueError(f"Invalid parameter {key}")
        if isinstance(value, dict) and not value:
            raise ValueError(f"Empty parameter group: {prefix+key}")
        if isinstance(value, dict):
            yield from leaves(value, prefix+key+".")
        else:
            yield prefix+key, value


def resolve(item, task, path, overrides):
    spec = item["tasks"][task]
    cfg = json.loads(path.read_text(encoding="utf8"))
    kind = item["kind"]
    if cfg.get("schema") != "rcr.task/1" or cfg.get(kind) != item["id"] or cfg.get("task") != task:
        raise ValueError("Configuration schema, component or task mismatch")
    extra = cfg.keys() - {"schema", kind, "task", "parameters", "execution", "name"}
    if extra:
        raise ValueError(f"Unknown task keys: {extra}")
    params = spec["defaults"].copy()
    supplied = dict(leaves(cfg.get("parameters", {})))
    supplied.update(leaves(cfg.get("execution", {}), "execution."))
    for override in overrides:
        key, sep, value = override.partition("=")
        if not sep:
            raise ValueError("Use --set key=value")
        try:
            supplied[key] = json.loads(value)
        except json.JSONDecodeError:
            supplied[key] = value
    for key, value in supplied.items():
        if key not in params:
            raise ValueError(f"Unknown parameter {key}")
        default = params[key]
        if default is not None and type(value) is not type(default):
            if type(default) is not float or type(value) is not int:
                raise ValueError(f"Invalid parameter type for {key}")
        params[key] = value
    for key, value in params.items():
        if value is None:
            if key in spec.get("required", []):
                raise ValueError(f"Missing {key}")
            continue
        if type(value) not in (int, float, str, bool) or isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"Invalid value for {key}")
        if key in spec.get("choices", {}) and value not in spec["choices"][key]:
            raise ValueError(f"Unsupported {key}={value}")
        if key in spec.get("paths", []):
            file = (path.parent / value).resolve(strict=True)
            if not file.is_file():
                raise ValueError(f"Expected input file: {file}")
            params[key] = str(file)
    resolved = {"schema": "rcr.task/1", kind: item["id"], "task": task,
                "name": cfg.get("name", path.stem), "parameters": {}, "execution": {}}
    for key, value in params.items():
        parts = key.split(".")
        obj = resolved if parts[0] == "execution" else resolved["parameters"]
        for sub in parts[:-1]:
            obj = obj.setdefault(sub, {})
        obj[parts[-1]] = value
    return resolved, params
