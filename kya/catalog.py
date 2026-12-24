"""Versioned, exact model/API pairs. Missing evidence never enables a check."""

import hashlib
import json
from dataclasses import dataclass, replace
from datetime import date
from importlib.resources import files
from pathlib import Path

from . import reasoning
from .common import label, parse_json
from .contract import APIS, auto_tools_only
from .core import Builtin

FORMAT = "kya.models/1"
FEATURES = (
    "text",
    "stream",
    "tools",
    "choice",
    "forced",
    "refs",
    "parallel",
    "structured",
    "image",
    "pdf",
    "reasoning",
    "reasoning_off",
    "usage",
    "limits",
)
_TOOL = ("tools", "choice")
_FORCED = (*_TOOL, "forced")
_NEEDS = {
    "text": (),
    "dialogue": (),
    "usage": ("usage",),
    "limit": ("limits", "usage"),
    "reject_limit": ("limits",),
    "structured": ("structured",),
    "tool": _FORCED,
    "no_tool": _TOOL,
    "auto": _TOOL,
    "required": _FORCED,
    "refs": (*_FORCED, "refs"),
    "parallel": (*_FORCED, "parallel"),
    "image": ("image",),
    "pdf": ("pdf",),
    "reasoning": ("reasoning",),
    "reasoning_off": ("reasoning", "reasoning_off"),
}


def uses_tools(name):
    return "tools" in _NEEDS.get(name.partition(".")[0], ())


def _without_reasoning(case):
    # Bind the setting to the whole scenario, including the tool result turn.
    def check(api, model, send):
        return case.check(api, model, lambda body: send(dict(body, reasoning_effort="none")))

    return replace(case, check=check)


def _flags(items):
    if (
        not isinstance(items, list)
        or not all(item in FEATURES for item in items)
        or len(set(items)) != len(items)
    ):
        raise ValueError("invalid feature list")
    return frozenset(items)


@dataclass(frozen=True)
class Entry:
    id: str
    api: str
    source: str
    as_of: str
    mode: str
    check: frozenset[str]
    exclude: frozenset[str]
    chat_policy: str | None = None

    @classmethod
    def read(cls, row):
        if not isinstance(row, dict) or row.keys() - {"chat_policy"} != {
            "id",
            "api",
            "source",
            "as_of",
            "mode",
            "check",
            "exclude",
        }:
            raise ValueError("invalid model fields")
        api, mode, stamp = row["api"], row["mode"], row["as_of"]
        if api not in APIS or not isinstance(stamp, str) or date.fromisoformat(stamp).isoformat() != stamp:
            raise ValueError("invalid API or source date")
        yes, no = _flags(row["check"]), _flags(row["exclude"])
        if yes & no or "text" not in yes:
            raise ValueError("contradictory capabilities")
        if (
            not isinstance(mode, str)
            or mode != "none"
            and (api not in reasoning.MODE_APIS.get(mode, ()) or "reasoning" not in yes)
        ):
            raise ValueError("incompatible reasoning mode")
        if "reasoning_off" in yes and ("reasoning" not in yes or mode in ("none", "level", "level_high")):
            raise ValueError("invalid reasoning off setting")
        if "tools" in no and yes.intersection({"choice", "forced", "parallel", "refs"}):
            raise ValueError("incompatible tool settings")
        if "forced" in yes and "choice" in no:
            raise ValueError("forced choice without tool choice")
        policy = row.get("chat_policy")
        if "chat_policy" in row:
            if api != "chat" or policy not in ("gateway_only", "gateway_tools", "tools_effort_none"):
                raise ValueError("invalid Chat policy")
            if policy != "gateway_only" and not yes.issuperset(_TOOL):
                raise ValueError("Chat policy needs tool choice")
            if policy == "tools_effort_none" and "reasoning_off" not in yes:
                raise ValueError("Chat policy needs reasoning off")
        return cls(label(row["id"]), api, label(row["source"]), stamp, mode, yes, no, policy)

    def document(self):
        return {
            "id": self.id,
            "api": self.api,
            "source": self.source,
            "as_of": self.as_of,
            "mode": self.mode,
            "check": [f for f in FEATURES if f in self.check],
            "exclude": [f for f in FEATURES if f in self.exclude],
            **({"chat_policy": self.chat_policy} if self.chat_policy else {}),
        }

    def skip_reason(self, case, *, gateway_chat=False):
        group, _, encoding = case.name.rpartition(".")
        if (
            not isinstance(case, Builtin)
            or group not in _NEEDS
            or encoding != ("sse" if case.stream else "json")
        ):
            return "unknown_scenario"
        if not gateway_chat:
            if self.chat_policy == "gateway_only":
                return "excluded/native_chat"
            if self.chat_policy == "gateway_tools" and uses_tools(case.name):
                return "excluded/native_chat_tools"
        required = _NEEDS[group]
        if group == "parallel" and self.api == "messages" and auto_tools_only(self.id):
            required = (*_TOOL, "parallel")
        needs = ("text", *required) + (("stream",) if case.stream else ())
        for name in needs:
            if name in self.exclude:
                return "excluded/" + name
        for name in needs:
            if name not in self.check:
                return "unknown/" + name
        if group in ("reasoning", "reasoning_off") and self.mode == "none":
            return "unknown/mode"
        return None


@dataclass(frozen=True)
class Catalog:
    entries: tuple[Entry, ...]

    @classmethod
    def read(cls, doc):
        if not isinstance(doc, dict) or doc.keys() != {"format", "models"} or doc["format"] != FORMAT:
            raise ValueError("invalid catalog format")
        if not isinstance(doc["models"], list) or not doc["models"]:
            raise ValueError("empty catalog")
        rows = [Entry.read(row) for row in doc["models"]]
        keys = {(row.id, row.api) for row in rows}
        if len(keys) != len(rows):
            raise ValueError("duplicate model and API")
        return cls(tuple(sorted(rows, key=lambda row: (APIS.index(row.api), row.id))))

    def document(self):
        return {"format": FORMAT, "models": [entry.document() for entry in self.entries]}

    def export(self):
        # One model/API per line to keep review diffs small.
        rows = ",\n".join("    " + json.dumps(row.document()) for row in self.entries)
        return '{\n  "format": "' + FORMAT + '",\n  "models": [\n' + rows + "\n  ]\n}"

    @property
    def revision(self):
        return hashlib.sha256(self.export().encode("utf-8")).hexdigest()

    def allocation(self, target, cases):
        matches = [row for row in self.entries if row.id == target.model]
        rule = next((row for row in matches if row.api == target.api), None)
        missing = "unknown_api" if matches else "unknown_model"
        skip, selected = {}, {}
        for case in cases:
            reason = rule.skip_reason(case, gateway_chat=target.gateway_chat) if rule else missing
            if reason:
                skip[case.name] = reason
            else:
                if case.name.partition(".")[0] in ("reasoning", "reasoning_off"):
                    case = reasoning.for_mode(case, rule.mode)
                elif rule.chat_policy == "tools_effort_none" and uses_tools(case.name):
                    case = _without_reasoning(case)
                selected[case.name] = case
        info = {
            "model": target.model,
            "api": target.api,
            "source": rule.source if rule else None,
            "as_of": rule.as_of if rule else None,
            "mode": rule.mode if rule else None,
            "skip": skip,
            "run": list(selected),
            "max_calls": sum(case.calls for case in selected.values()),
        }
        if rule and rule.chat_policy:
            info["chat_policy"] = rule.chat_policy
        if target.gateway_chat:
            info["gateway_chat"] = True
        return info, selected


def load_catalog(path=None):
    """Read the bundled catalog or an explicitly supplied local replacement."""
    resource = files("kya").joinpath("models.json") if path is None else Path(path)
    with resource.open("rb") as handle:
        raw = handle.read(4 * 1024 * 1024 + 1)
    if len(raw) > 4 * 1024 * 1024:
        raise ValueError("catalog too large")
    return Catalog.read(parse_json(raw))


def update(catalog, rows):
    """Merge a reviewed draft by exact key. No implicit deletions or older evidence."""
    incoming = Catalog.read({"format": FORMAT, "models": rows})
    merged = {(e.id, e.api): e for e in catalog.entries}
    for entry in incoming.entries:
        key = entry.id, entry.api
        if key in merged and merged[key].as_of > entry.as_of:
            raise ValueError("older source")
        merged[key] = entry
    return Catalog.read({"format": FORMAT, "models": [e.document() for e in merged.values()]})
