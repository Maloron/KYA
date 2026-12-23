"""Small, explicit allowlist for identifiers shown in reports."""

import json
import math
import re


def label(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,127}", value):
        raise ValueError("invalid label")
    if (
        ":/" in value
        or {".", ".."}.intersection(value.split("/"))
        or re.search(r"(?i)(?:^|[/.:_-])(?:sk-|bearer|gh[pousr]_|github_pat_|AIza|AKIA)", value)
    ):
        raise ValueError("sensitive label")
    return value


def parse_json(raw):
    """Reject ambiguous objects before a decoder can silently overwrite a field."""

    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON field")
        return obj

    def finite(token):
        value = float(token)
        if not math.isfinite(value):
            raise ValueError("invalid JSON number")
        return value

    return json.loads(raw, object_pairs_hook=unique, parse_constant=finite, parse_float=finite)
