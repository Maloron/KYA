"""Optional trusted host binding to KYA's existing provider transport. No environment lookups."""

import re
from dataclasses import dataclass
from types import SimpleNamespace

from . import core, fingerprint_api, live
from .monitor_config import integer
from .service_checks import DispatchCancelled
from .timing import Timing


@dataclass(frozen=True)
class _Reply(core.Reply):
    ttft_ms: float | None
    output_tokens: int | None


class ProviderAdapter:
    """Bind the host's target and credential resolver before accepting any UI configuration."""

    def __init__(
        self,
        *,
        target,
        api,
        model,
        key_source,
        base_url=None,
        provider_model=None,
        auth="native",
        detector=None,
        timeout_sec=90,
    ):
        if not callable(key_source) or api not in live.DEFAULTS or auth not in ("native", "bearer"):
            raise ValueError("invalid binding")
        if base_url is None and (provider_model is not None or auth != "native"):
            raise ValueError("a custom endpoint is required")
        self.target = core.Target(target, api, model)
        wire_model = model.removeprefix("google/") if api == "gemini" else model
        options = SimpleNamespace(
            api=api, model=wire_model, base_url=base_url, gateway_model=provider_model, gateway_auth=auth
        )
        self._endpoint = live._endpoint(options, base_url is not None)
        self._resolve = key_source
        self.timeout = integer(timeout_sec, 1, 300)
        self.detector = detector

    def _key(self, target):
        if target != self.target:
            raise ValueError("unexpected target")
        try:
            key = self._resolve()
        except Exception:  # noqa: BLE001 - resolver errors may expose private host settings
            raise DispatchCancelled from None
        if not isinstance(key, str) or not re.fullmatch(r"[!-~]{1,4096}", key):
            raise DispatchCancelled
        return key

    def send(self, request, *, max_tokens, before_dispatch=None):
        clock = Timing(include_usage=request.scenario == "text.sse" and request.target.api == "chat")
        key = self._key(request.target)
        if before_dispatch is not None:
            before_dispatch()
        reply = live._post(
            request,
            self._endpoint,
            key,
            max_tokens,
            timing=clock,
            timeout=self.timeout,
        )
        metrics = clock.metrics()
        return _Reply(
            reply.status, reply.content_type, reply.body, metrics["ttft_ms"], metrics["output_tokens"]
        )

    def ask(self, target, prompt, *, max_tokens, before_dispatch=None):
        key = self._key(target)
        if before_dispatch is not None:
            before_dispatch()
        return fingerprint_api.ask(target, self._endpoint, key, prompt, max_tokens, timeout=self.timeout)
