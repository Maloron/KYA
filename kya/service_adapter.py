"""Optional trusted host binding to KYA's existing provider transport. No environment lookups."""

import re
from dataclasses import dataclass
from types import SimpleNamespace
from urllib.parse import urlsplit

from . import baseline, core, fingerprint_api, hosting, live
from .catalog import Catalog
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
        platform=None,
        verified_controls=(),
        comparison_profile="strict",
        comparison_catalog=None,
        comparison_gateway_chat=False,
        detector=None,
        timeout_sec=90,
    ):
        if not callable(key_source) or api not in live.DEFAULTS or auth not in ("native", "bearer"):
            raise ValueError("invalid binding")
        if base_url is None and (provider_model is not None or auth != "native"):
            raise ValueError("a custom endpoint is required")
        if platform is not None and platform not in hosting.PLATFORMS:
            raise ValueError("unknown platform")
        self.platform = platform
        if not isinstance(verified_controls, (list, tuple, set, frozenset)) or not all(
            baseline.valid_tag(tag) and tag not in ("reference", target) for tag in verified_controls
        ):
            raise ValueError("invalid verified controls")
        self.verified_controls = frozenset(verified_controls)
        self.target = core.Target(target, api, model)
        if comparison_catalog is not None and not isinstance(comparison_catalog, Catalog):
            raise ValueError("invalid catalog")
        self.comparison_catalog = comparison_catalog
        self.comparison_target = core.Target(target, api, model, stream_profile=comparison_profile)
        wire_model = model.removeprefix("google/") if api == "gemini" else model
        options = SimpleNamespace(
            api=api, model=wire_model, base_url=base_url, gateway_model=provider_model, gateway_auth=auth
        )
        self._endpoint = live._endpoint(options, base_url is not None)
        self.direct = self._endpoint.host.rstrip(".") == urlsplit(live.DEFAULTS[api][0]).hostname
        if type(comparison_gateway_chat) is not bool or (
            comparison_gateway_chat and (comparison_catalog is None or api != "chat" or self.direct)
        ):
            raise ValueError("gateway Chat requires a catalog and a separate Chat endpoint")
        self.gateway_chat = comparison_gateway_chat
        self._resolve = key_source
        self.timeout = integer(timeout_sec, 1, 300)
        self.detector = detector
        self.last_unscored_reason = None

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
        # A bank comparison must send the same stream options as live._Session.
        clock = Timing(
            include_usage=self._endpoint.observations is None
            and request.scenario == "text.sse"
            and request.target.api == "chat"
        )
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
        self.last_unscored_reason = None
        key = self._key(target)
        if before_dispatch is not None:
            before_dispatch()
        diag = {}
        ask_fn = fingerprint_api.ask
        if ask_fn is fingerprint_api._DEFAULT_ASK:
            result = ask_fn(
                target, self._endpoint, key, prompt, max_tokens, timeout=self.timeout, diagnostic=diag
            )
        else:
            result = ask_fn(target, self._endpoint, key, prompt, max_tokens, timeout=self.timeout)
        self.last_unscored_reason = diag.get("unscored_reason")
        return result
