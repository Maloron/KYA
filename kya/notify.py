"""Opt-in HTTPS notifications. Use only a trusted URL, including its DNS resolution."""

import http.client
import json
import os
import re
from contextlib import closing
from urllib.parse import urlsplit

from .baseline import valid_tag
from .common import label


def _destination(url):
    if not re.fullmatch(r"[!-~]{1,4096}", url) or "\\" in url or "#" in url:
        raise ValueError
    parts = urlsplit(url)
    if parts.scheme != "https" or not re.fullmatch(r"[A-Za-z0-9.-]+(?::[0-9]{1,5})?", parts.netloc):
        raise ValueError
    host = parts.hostname
    # Require a DNS name. Reject literals (including abbreviated IPv4), single
    # labels and common local suffixes. This cannot validate where DNS points.
    if (
        not re.fullmatch(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}", host)
        or host == "home.arpa"
        or host.endswith((".localhost", ".local", ".localdomain", ".lan", ".internal", ".home.arpa"))
        or parts.port == 0
    ):
        raise ValueError
    return host, parts.port, (parts.path or "/") + ("?" + parts.query if parts.query else "")


def deliver(event: dict) -> bool:
    """Send only a state transition. Never follow redirects, retry or expose exceptions."""
    try:
        data = {field: event[field] for field in ("id", "target", "at", "previous", "state")}
        if not valid_tag(data["target"]):
            return False
        for field in ("id", "at"):
            if type(data[field]) is not int or not 0 <= data[field] < 2**63:
                return False
        for field in ("previous", "state"):
            if not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", label(data[field])):
                return False
        host, port, path = _destination(os.environ["KYA_MONITOR_WEBHOOK"])
        body = json.dumps(data, separators=(",", ":")).encode()
        with closing(http.client.HTTPSConnection(host, port=port, timeout=5)) as conn:
            conn.set_debuglevel(0)
            conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
            return 200 <= conn.getresponse().status < 300
    except Exception:  # noqa: BLE001 - even URL parsing and TLS errors can contain private data
        return False
