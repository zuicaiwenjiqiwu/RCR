"""Discover components without importing their dependencies."""
import json
import re
from rcr.execution import ROOT


def discover(root=ROOT):
    found = {}
    for kind in ("engine", "production"):
        for path in sorted((root / (kind+"s")).glob(f"*/{kind}.json")):
            item = json.loads(path.read_text(encoding="utf8"))
            name = item["id"]
            if (item["schema"] != f"rcr.{kind}/1" or name != path.parent.name
                    or not re.fullmatch("[a-z][a-z0-9_]*", name)
                    or name in found or not item["tasks"]):
                raise ValueError(f"Invalid or duplicate component: {path}")
            found[name] = dict(item, kind=kind)
    return found
