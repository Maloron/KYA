"""Exercise all evidence paths with synthetic reports and a local SQLite ledger."""

import json
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from test_bank import group, report, two_platforms

from kya import bank, baseline, monitor, monitor_config, quality, trust
from kya.__main__ import main
from kya.monitor_store import Ledger, connect


def series(top="other", **kw):
    return group(21, api_tests=False, top=top, **kw)


def inputs(top="other"):
    return {
        "data": bank.build(reports=group(1, tag=None)),
        "reports": [report(15)],
        "fp_bank": bank.build(reports=group(8, tag=None, api_tests=False, top="model-a")),
        "fp_reports": series(top),
    }


def fail(doc):
    doc["rows"][0].update(status="FAIL", reason="wrong_receipt")
    return doc


def test_two_sources_needed():
    args = inputs()
    assert trust.assess(**args)["status"] == "RECHECK_IDENTITY"
    fail(args["reports"][0])
    result = trust.assess(**args)
    assert result["status"] == "SUSPECTED_SUBSTITUTION"
    assert result["api_checks"]["common_failures"] == ["text.json"]
    assert result["quality"]["status"] == "NO_DATA"
    assert "Подмена не доказана" in trust.describe(result)
    args["fp_reports"].pop()
    assert trust.assess(**args)["status"] == "API_DIFF"
    args["fp_reports"].pop()
    assert trust.assess(**args)["status"] == "API_DIFF"
    assert trust.assess(args["data"], args["reports"])["status"] == "API_DIFF"


def test_api_is_flaky_or_paired_official_also_failed():
    args = inputs()
    doc = fail(args["reports"][0])
    args["reports"].append(report(16))
    assert trust.assess(**args)["status"] == "RECHECK_IDENTITY"
    args["reports"].pop()
    doc["plan"].update(targets=["reference", "candidate"], max_calls=2)
    doc.update(reference="reference", calls=2)
    doc["rows"].insert(0, {**doc["rows"][0], "target": "reference"})
    r = trust.assess(**args)
    assert r["status"] == "RECHECK_IDENTITY"
    assert r["api_checks"]["paired_unconfirmed"] == ["text.json"]
    doc["rows"][0].update(status="PASS", reason=None)
    assert trust.assess(**args)["status"] == "SUSPECTED_SUBSTITUTION"


@pytest.mark.parametrize(
    "reason",
    [
        "upstream_error",
        "upstream_quota",
        "upstream_access",
        "upstream_unknown",
        "wrong_content_type",
        "invalid_stream",
        "refusal",
        "missing_usage",
    ],
)
def test_service_fault_is_not_identity_evidence(reason):
    args = inputs()
    fail(args["reports"][0])["rows"][0]["reason"] = reason
    result = trust.assess(**args)
    assert result["status"] == "API_DIFF"
    assert not result["api_checks"]["identity_evidence"]


def test_cannot_override_or_reuse_control():
    args = inputs()
    args["data"] = bank.build(reports=group(1, tag=None, top="other"))
    with pytest.raises(ValueError):
        trust.assess(**args)
    args["data"] = bank.build(reports=group(8, tag=None))
    with pytest.raises(ValueError):
        trust.assess(**args)


def test_control_authentication_is_bound():
    controls = group(1, tag="gateway", platform="anthropic", api="messages")
    for doc in controls:
        doc["run"]["auth_mode"] = "native"
    data = bank.build(reports=controls, gateway_control=True)
    assert data["entries"][0]["auth_mode"] == "native"
    candidate = report(15, api="messages")
    candidate["run"]["auth_mode"] = "bearer"
    assert bank.compare(data, [candidate])["status"] == "NO_COMPARABLE"
    candidate["run"]["auth_mode"] = "native"
    assert bank.compare(data, [candidate])["status"] == "MATCH"
    controls[0]["run"]["auth_mode"] = "bearer"
    with pytest.raises(ValueError):
        bank.build(reports=controls, gateway_control=True)
    controls[0]["run"]["auth_mode"] = "native"
    data["entries"][0]["auth_mode"] = "other"
    with pytest.raises(ValueError):
        bank.inventory(data)


def test_combined_reports_and_missing_data():
    data = bank.build(reports=group(1, tag=None, top="model-a"))
    docs = group(20, top="model-a")
    r = trust.assess(data, docs)
    assert r["aligned"] == ["openai"] and r["status"] == "INCONCLUSIVE"
    for doc in docs:
        fail(doc)
    assert trust.assess(data, docs)["status"] == "API_DIFF"
    with pytest.raises(ValueError):
        trust.assess(data, docs, fp_reports=series())
    with pytest.raises(ValueError):
        trust.assess(data, [report(50)], db=Path("no-such-ledger"))


@pytest.mark.parametrize(
    "case", ["missing", "cloud", "upstream", "sha", "old", "stale", "unstable", "auth", "different"]
)
def test_missing_or_unreliable_control_does_not_confirm_identity(case):
    args = inputs()
    fail(args["reports"][0])
    if case == "missing":
        args["data"] = two_platforms()
    elif case == "cloud":
        for key in ("data", "fp_bank"):
            args[key] = bank.build(
                reports=group(
                    3 if key == "data" else 8,
                    tag="cloud",
                    platform="azure",
                    api_tests=key == "data",
                    top="model-a" if key == "fp_bank" else None,
                ),
                gateway_control=True,
            )
    elif case == "upstream":
        args["data"] = bank.build(
            reports=group(3, tag="control", platform="openai"),
            gateway_control=True,
            upstream_api="responses",
        )
    elif case == "sha":
        args["fp_bank"]["entries"][0]["fingerprint"]["bank_sha256"] = "f" * 64
    elif case == "old":
        args["reports"][0]["run"]["at"] = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
    elif case == "stale":
        args["fp_bank"]["entries"][0]["runs"][0]["at"] = "2020-01-02T00:00:00Z"
    elif case == "unstable":
        args["fp_reports"][0] = series("model-a")[0]
    elif case == "auth":
        for doc in args["fp_reports"]:
            del doc["plan"]["fingerprint"]["auth_mode"]
    elif case == "different":
        for doc in args["reports"] + args["fp_reports"]:
            doc["run"]["platform"] = "azure"
    assert trust.assess(**args)["status"] not in ("CONSISTENT", "SUSPECTED_SUBSTITUTION")


@pytest.mark.parametrize(
    "field", ["route_hash", "route_tag", "id", "auth_mode", "platform", "used", "model"]
)
def test_binding(field):
    args = inputs()
    doc = args["reports"][0]
    if field == "used":
        doc["run"]["id"] = args["fp_bank"]["entries"][0]["runs"][0]["id"]
    elif field == "model":
        args["reports"] = [report(15, model="model-b")]
    else:
        doc["run"][field] = {
            "route_hash": "f" * 64,
            "route_tag": "other",
            "id": args["fp_reports"][0]["run"]["id"],
            "auth_mode": "native",
            "platform": "azure",
        }[field]
    with pytest.raises(ValueError):
        trust.assess(**args)


@pytest.mark.parametrize(
    "outcomes,expected",
    [
        ([0], "INCONCLUSIVE"),
        ([0, 0, 0, 0], "CONSISTENT"),
        ([0, 0, 0, 2], "WATCH"),
        ([0, 0, 0, 2, 2], "QUALITY_DROP"),
        ([0, 0, 0, 2, 2], "SUSPECTED_SUBSTITUTION"),
    ],
)
def test_weekly_quality_join(tmp_path, outcomes, expected):
    config = {
        "daily_calls": 8,
        "daily_budget_usd": "1",
        "targets": [
            {
                "id": "unknown",
                "model": "model-a",
                "api": "chat",
                "base_url": "https://provider.example/v1",
                "key_env": "KYA_MONITOR_KEY_TEST",
                "case": "quality.json",
                "interval_sec": 604800,
                "reserve_usd_per_call": "0.001",
            }
        ],
    }
    schedule = monitor_config.parse(config)
    p = schedule.probes[0]
    db = tmp_path / "bench.db"
    with closing(connect(db)) as conn:
        ledger = Ledger(conn)
        ledger.initialize(schedule, "send")
        for i, misses in enumerate(outcomes):
            at = int(time.time()) - (len(outcomes) - 1 - i) * 604800
            sid, block, _ = ledger.claim(p, schedule, at, configured=True)
            result = monitor._measure(p, None, at, block)
            result["quality"] = quality.score(
                {task.id: j >= misses for j, task in enumerate(quality.TASKS)}
            )
            ledger.finish(p, sid, result, ended=at)
    args = inputs("other" if expected == "SUSPECTED_SUBSTITUTION" else "model-a")
    args.update(config=config, db=db)
    with pytest.raises(ValueError):
        trust.assess(**args)
    digest = baseline.stamp(p.name, p.endpoint)["route_hash"]
    for doc in args["reports"] + args["fp_reports"]:
        doc["run"]["route_hash"] = digest
    r = trust.assess(**args)
    assert digest not in repr(r) and "_auth_mode" not in repr(r)
    assert r["status"] == expected
    if expected == "SUSPECTED_SUBSTITUTION":
        args["reports"][0]["rows"][0].update(status="INCONCLUSIVE", http=[429], reason="limited")
        assert trust.assess(**args)["status"] == "QUALITY_DROP"
    with closing(connect(db)) as conn:
        conn.execute("UPDATE kya_monitor SET mode='simulate'")
        conn.commit()
    with pytest.raises(ValueError):
        trust.assess(**args)


def test_scheduled_case_coverage():
    settings = json.loads((Path(__file__).resolve().parents[1] / "cadence.example.json").read_text())
    target = settings["targets"][0]
    target.update(id="unknown", model="model-a")
    args = inputs()
    with pytest.raises(ValueError):
        trust.assess(**args, schedule=settings)
    target["cases"] = ["text.json"]
    assert trust.assess(**args, schedule=settings)["schedule_checked"]
    target.update(dubias_max_tokens=128, api_max_tokens=128)
    assert trust.assess(**args, schedule=settings)["schedule_checked"]
    for field in ("api_max_tokens", "dubias_max_tokens"):
        for value in (255, 0, True):
            target[field] = value
            with pytest.raises(ValueError):
                trust.assess(**args, schedule=settings)
        target[field] = 128
    del target["dubias_max_tokens"]
    target["dubias_usd"] = None
    with pytest.raises(ValueError):
        trust.assess(**args, schedule=settings)


def test_cli(tmp_path, capsys):
    def save(name, data):
        path = tmp_path / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return str(path)

    args = inputs()
    cmd = [
        "trust",
        "--bank",
        save("bank", args["data"]),
        "--report",
        save("candidate", fail(args["reports"][0])),
        "--fp-bank",
        save("bankfp", args["fp_bank"]),
        "--fp-report",
        *(save(str(i), d) for i, d in enumerate(args["fp_reports"])),
        "--json",
    ]
    assert main(cmd) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "SUSPECTED_SUBSTITUTION"
    assert main([*cmd, "--out", cmd[2]]) == 2
    assert main([*cmd, "--db", str(tmp_path / "missing")]) == 2
    assert not (tmp_path / "missing").exists()


def test_public_example(capsys):
    path = str(Path(__file__).resolve().parents[1] / "cadence.example.json")
    for action in ("simulate", "events", "template", "plan"):
        cmd = ["cadence", action, "--config", path]
        if action == "plan":
            cmd.extend(["--month", "2027-01", "--include-onboarding", "--json"])
        elif action != "template":
            cmd.extend(["--date", "2027-01-04"])
        assert main(cmd) == 0
        data = json.loads(capsys.readouterr().out)
        if action == "simulate":
            assert data["live_calls"] == 0 and data["dubias_reserved_calls"] == 9
        elif action == "events":
            assert len(data["events"]) == 8
        elif action == "template":
            assert len(monitor_config.parse(data).probes) == 4
        else:
            assert data["summary"]["weekly_runs"] == 8 and data["summary"]["daily_runs"] == 186
