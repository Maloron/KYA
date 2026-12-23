"""Private, in-memory evidence for one scheduled run. Never dispatch or replay a request."""

import hashlib
import json
from copy import copy, deepcopy
from dataclasses import replace

from . import bank, baseline, cadence_run, core, fingerprint_flow, hosting, identity, live, trust
from .monitor_config import integer
from .service_adapter import ProviderAdapter
from .service_checks import DispatchCancelled


def _groups(data):
    groups = {}
    for (model, api, _), entry in bank._index(deepcopy(data)).items():
        group = groups.setdefault((model, api), {"format": bank.FORMAT, "entries": []})
        group["entries"].append(entry)
    return groups


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class ReferenceBank:
    """Host-owned snapshot. UI settings cannot select files, replace controls or attest routing."""

    def __init__(self, data, *, fp_bank=None, max_age_days=30):
        self.max_age_days = integer(max_age_days, 1, 3650)
        self._api = _groups(data)
        self._fp = _groups(fp_bank) if fp_bank is not None else {}
        if fp_bank is not None:
            ids = {run["id"] for r in data["entries"] for run in r["runs"]}
            if any(run["id"] in ids for r in fp_bank["entries"] for run in r["runs"]):
                raise ValueError("shared control runs")
            if any(r["scenarios"] for r in fp_bank["entries"]) or any(
                "fingerprint" in r
                for pair in self._api.keys() & self._fp.keys()
                for r in self._api[pair]["entries"]
            ):
                raise ValueError("overlapping or mixed control sets")
        self.snapshot = _digest([data, fp_bank])


def _quality(trend):
    """A latched alert is not independent evidence of a drop in this run."""
    result = {k: trend[k] for k in ("status", "correct", "graded", "missed_stable", "confirmation")}
    if trend["signal"] == "incomplete":
        result["status"] = "INCOMPLETE"
    elif trend["status"] == "DROP" and not trend["confirmation"]:
        result["status"] = "WATCH"
    return result


def _unknown(reason):
    return {"status": "INCONCLUSIVE", "reason": reason, "action": trust._ACTIONS["INCONCLUSIVE"]}


def _explain(report):
    """Distinguish a missing control from a missing candidate or a warm-up period."""
    fp = report["fingerprint"]
    if report["status"] == "INCONCLUSIVE":
        states = set(report["controls"].values()) | set(fp["control_status"].values())
        if not report["controls"]:
            report.update(reason="no_platform_control", action="Добавьте эталон для этой площадки.")
        elif not report["aligned"] and states & {"VERIFY_ROUTES", "SAME_ROUTE"}:
            report.update(reason="check_routes", action="Проверьте независимость контрольного маршрута.")
        elif not report["aligned"] and "STALE" in states:
            report.update(reason="stale_control", action="Обновите устаревшие эталоны.")
        elif not fp["runs"]:
            report.update(reason="no_fingerprint", action="Проверьте план и покрытие модели в Dubias.")
        elif not fp["controls"] or set(fp["controls"].values()) == {"NO_EVIDENCE"}:
            report.update(reason="no_fingerprint_control", action="Добавьте независимый контроль Dubias.")
        elif not report["aligned"]:
            report.update(
                reason="unaligned_controls", action="Сверьте маршруты, параметры и давность эталонов."
            )
        else:
            report.update(
                reason="quality_history", action="Проверьте полноту и устойчивость серий качества."
            )
    return report


def allowed(adapter, event):
    """Check matrix exclusions before reserving the monthly budget."""
    if not isinstance(adapter, ProviderAdapter):
        return True
    if adapter.target != core.Target(event["target"], event["api"], event["model"]):
        return False
    if adapter.comparison_catalog is None:
        return True
    target = replace(adapter.comparison_target, gateway_chat=adapter.gateway_chat)
    cases = [cadence_run._CASES[name] for name in event["steps"][0]["cases"]]
    info, _ = adapter.comparison_catalog.allocation(target, cases)
    return not info["skip"]


def _pin(resolve):
    """Re-check availability on every exchange but never combine two credentials in a job."""
    first = None

    def same_key():
        nonlocal first
        current = resolve()
        if first is None:
            first = current
        if current != first:
            raise DispatchCancelled
        return current

    return same_key


class Capture:
    """Job-local copy. Keep only the counters and score fields needed by the live validators."""

    def __init__(self, adapter):
        self.adapter = copy(adapter)
        self.adapter._resolve = _pin(adapter._resolve)
        self.markers = []
        self.quality = hosting.Observations()
        self.series = []
        self.api = self._start()

    def _start(self):
        adapter = self.adapter
        endpoint = adapter._endpoint
        observations = {k: hosting.Observations() for k in ("api", "fingerprint")}
        self.markers.extend(observations.values())
        adapter._endpoint = replace(endpoint, observations=observations)
        run = baseline.stamp(adapter.target.name, endpoint)
        run["auth_mode"] = "bearer" if endpoint.bearer else "native"
        if adapter.platform:
            run["platform"] = adapter.platform
        return {
            "run": run,
            "api": adapter.target.api,
            "model": adapter.target.model,
            "sent": True,
            "reference": None,
            "rows": [],
            "limits": {},
            "plan": {"targets": ["candidate"], "scenarios": {}},
        }

    def _observations(self):
        return {"candidate": {k: obs.report() for k, obs in self.adapter._endpoint.observations.items()}}

    def select(self, target, step):
        """Use the host's actual probe settings, never infer them from the expected answers."""
        if target != self.adapter.target:
            raise ValueError("unbound comparison target")
        self.adapter.target = bound = self.adapter.comparison_target
        catalog = self.adapter.comparison_catalog
        candidate = replace(
            bound,
            name="candidate",
            gateway_chat=catalog is not None and self.adapter.gateway_chat,
        )
        cases = [cadence_run._CASES[name] for name in step["cases"]]
        plan, active = core._schedule([candidate], cases, catalog)
        if plan["max_calls"] != step["calls"]:
            raise ValueError("catalog excludes a scheduled check")
        self.api["plan"] = plan
        return bound, active["candidate"]

    def record_api(self, plan, step):
        doc = self.api
        doc["hosting"] = self._observations()
        doc["limits"] = {
            name: live.FIXED.get(name.partition(".")[0], plan.get("max_tokens", 2048))
            for name in plan["cases"]
        }
        doc["rows"] = [
            dict(row, target="candidate", api=doc["api"], model=doc["model"]) for row in step["rows"]
        ]
        doc["calls"] = sum(row["calls"] for row in step["rows"])
        # quality.json also uses the API transport. Don't pool its observations with API scenarios.
        self.adapter._endpoint.observations["api"] = self.quality

    def start_series(self, detector, cap):
        self.current = doc = self._start()
        doc["plan"].update(
            max_calls=fingerprint_flow.SAMPLES,
            fingerprint={
                "available": True,
                "bank": getattr(detector, "built_at", None),
                "bank_sha256": getattr(detector, "bank_sha256", None),
                "max_calls": fingerprint_flow.SAMPLES,
                "max_tokens": cap,
                "auth_mode": doc["run"]["auth_mode"],
            },
        )

    def record_series(self, raw):
        doc = self.current
        doc["plan"]["fingerprint"]["model"] = raw["model"]
        doc.update(scores=[raw], calls=len(raw["statuses"]), hosting=self._observations())
        self.series.append(doc)

    def _hint(self):
        return hosting.summarize(k for obs in self.markers for k in obs.signals)

    def conflict(self):
        hint, platform = self._hint(), self.adapter.platform
        if hint == "conflicting" or (platform and hint not in ("unknown", f"{platform}_possible")):
            return "platform_conflict"
        if self.quality.report()["hint"] not in ("unknown", hint):
            return "quality_platform_conflict"
        return None

    def binding(self):
        run = self.api["run"]
        observed = "unknown" if self.conflict() else self._hint()
        return _digest([run["route_hash"], run["auth_mode"], run.get("platform"), observed])

    def assess(self, references, result, trend, schedule):
        pair = self.api["model"], self.api["api"]
        data = references._api.get(pair)
        if not data:
            return _unknown("no_reference")
        if self.adapter.direct:
            return _unknown("direct_endpoint")
        if self.adapter.platform == "bedrock":
            return _unknown("unsupported_platform")
        if conflict := self.conflict():
            return _unknown(conflict)
        if result.get("reason") == "invalid_plan":
            return _unknown("invalid_plan")
        api, quality, fp = result["steps"]
        if api["status"] not in ("PASS", "FAIL") or quality["status"] != "PASS":
            return _unknown("incomplete_checks")
        if fp["status"] not in ("PASS", "NO_COVERAGE"):
            return _unknown("incomplete_fingerprint")
        if fp["status"] == "PASS" and len(self.series) != identity.MIN_RUNS:
            return _unknown("incomplete_fingerprint")
        fp_bank = references._fp.get(pair) if self.series else None
        same_host = {
            r["route_tag"]
            for group in (data, fp_bank)
            if group
            for r in group["entries"]
            if r.get("route_hash") == self.api["run"]["route_hash"]
        }
        return trust._assess(
            data,
            [self.api],
            fp_reports=self.series or None,
            fp_bank=fp_bank,
            routes_verified=same_host <= self.adapter.verified_controls,
            max_age_days=references.max_age_days,
            schedule=schedule,
            read_quality=lambda *_: _quality(trend),
        )


def prepare(adapter, references):
    if references is None or not isinstance(adapter, ProviderAdapter):
        return None
    return Capture(adapter)


def conclude(references, capture, result, trend, schedule):
    if result["mode"] == "simulation":
        return {"status": "NOT_EVALUATED", "reason": "simulation"}
    if references is None:
        return _unknown("no_bank")
    if capture is None:
        return _unknown("unverified_adapter")
    if schedule is None:
        return _unknown("settings_changed")
    try:
        decision = capture.assess(references, result, trend, schedule)
        if "fingerprint" in decision:
            decision = _explain(decision)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError, RecursionError):
        # Bad or incomplete evidence must not lose the charged job or expose an adapter exception.
        decision = _unknown("invalid_evidence")
    return dict(decision, bank_id=references.snapshot, max_age_days=references.max_age_days)
