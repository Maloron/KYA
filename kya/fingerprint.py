"""Opt-in, offline Dubias adapter. Use only a trusted local SDK and reference bank."""

import hashlib
import json
import os
import subprocess
import sys
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

_MAX_BYTES = 256 * 1024
_SDK = Path("sdk/python/src")
# Explicit alternate spellings only. Never infer a different release or strip a date.
_ALIASES = {
    "claude-haiku-4-5": "claude-haiku-4.5",
    "claude-haiku-5-5": "claude-haiku-5.5",
    "claude-sonnet-4-5": "claude-sonnet-4.5",
    "claude-sonnet-4-6": "claude-sonnet-4.6",
    "claude-sonnet-5-5": "claude-sonnet-5.5",
    "claude-sonnet-5-6": "claude-sonnet-5.6",
    "claude-opus-4-5": "claude-opus-4.5",
    "claude-opus-4-6": "claude-opus-4.6",
    "claude-opus-4-7": "claude-opus-4.7",
    "claude-opus-4-8": "claude-opus-4.8",
    "claude-opus-5-5": "claude-opus-5.5",
    "claude-opus-5-6": "claude-opus-5.6",
    "claude-fable-5-1": "claude-fable-5.1",
    "claude-fable-5-2": "claude-fable-5.2",
}


class DetectorError(ValueError):
    """Fixed messages only. Do not copy SDK errors or samples to the caller."""


def _offline(event, args):
    # Guard against accidental SDK downloads. This is not a sandbox for untrusted code.
    if event.startswith("socket.") or event in {"subprocess.Popen", "os.system", "os.posix_spawn"}:
        raise PermissionError("offline")


def _bank_digest(data):
    """Bind the pair of bank files even when their build timestamps are identical."""
    digest = hashlib.sha256()
    for name in ("unified_bank.json", "shared_detector.bin"):
        part = hashlib.sha256()
        with (data / name).open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                part.update(block)
        digest.update(part.digest())
    return digest.hexdigest()


def _worker(request):
    root = Path.cwd()
    sys.path.insert(0, str(root / _SDK))
    import lmfpd

    if Path(lmfpd.__file__).resolve() != (root / _SDK / "lmfpd/__init__.py").resolve(strict=True):
        raise ValueError
    if request["op"] == "generate":
        return [[c["prompt"], c["expected_count"]] for c in lmfpd.generate_challenges(3)]
    data = root / "data"
    digest = _bank_digest(data)
    if request["op"] == "score" and digest != request["bank_sha256"]:
        raise ValueError
    detector = lmfpd.load(source=str(data))
    if request["op"] == "inspect":
        bank = json.loads((data / "unified_bank.json").read_bytes())
        return detector.built_at, [m["id"] for m in bank["models"]], digest
    if request["op"] != "score" or request["built_at"] != detector.built_at:
        raise ValueError
    result = detector.analyze(request["outputs"], strict=True)
    # Only the fields consumed by dubias.analyze cross the process boundary.
    return {
        "decision": result["decision"],
        "used_outputs": result["used_outputs"],
        "results": [{"model": r["model"]} for r in result["results"]],
        "probability": result["probability"],
        "probability_scope": result["probability_scope"],
    }


def _call(root, op, **args):
    env = {k: v for k, v in os.environ.items() if k.upper() in {"SYSTEMROOT", "WINDIR"}}
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    payload = json.dumps({"op": op, **args}).encode("ascii")
    if len(payload) > _MAX_BYTES:
        raise DetectorError("Слишком большой объём данных для Dubias.")
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-B", str(Path(__file__).resolve())],
            check=True,
            cwd=root,
            env=env,
            input=payload,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=90,
        )
        if len(proc.stdout) <= _MAX_BYTES:
            return json.loads(proc.stdout)
    except (OSError, ValueError, subprocess.SubprocessError, RecursionError):
        pass
    raise DetectorError("Проверьте локальный SDK Dubias, зависимости и файлы банка.")


class _Scorer:
    """Expose the SDK's strict analyze method to the existing score validator."""

    def __init__(self, root, built_at, models, bank_sha256):
        self.root, self.built_at, self.models = root, built_at, models
        self.bank_sha256 = bank_sha256

    def analyze(self, outputs, *, strict):
        if not strict:
            raise DetectorError("Нужны три ответа для строгой проверки.")
        result = _call(
            self.root, "score", built_at=self.built_at, outputs=outputs, bank_sha256=self.bank_sha256
        )
        if result["decision"] == "scored":
            ranked = [r["model"] for r in result["results"]]
            if len(ranked) != len(self.models) or set(ranked) != self.models:
                raise DetectorError("Рейтинг не соответствует локальному банку.")
        return result


class Detector:
    """Keep the original order of the three challenges and their expected counts."""

    def __init__(self, root):
        from .common import label

        try:
            path = os.fspath(root)
            if not path or path.replace("\\", "/").startswith("//") or "://" in path:
                raise ValueError
            self._root = Path(path).resolve(strict=True)
            for name in (
                _SDK / "lmfpd/__init__.py",
                _SDK / "lmfpd/templates.json",
                "data/unified_bank.json",
                "data/shared_detector.bin",
            ):
                file = (self._root / name).resolve(strict=True)
                if not file.is_relative_to(self._root) or not file.is_file():
                    raise ValueError
            built_at, models, self.bank_sha256 = _call(self._root, "inspect")
            datetime.fromisoformat(built_at.replace("Z", "+00:00"))
            self.built_at = built_at
            self._models = {label(m) for m in models}
            if not self._models or len(self._models) != len(models):
                raise ValueError
        except DetectorError:
            raise
        except (OSError, TypeError, ValueError, RuntimeError, AttributeError):
            raise DetectorError("Нужен локальный каталог Dubias с SDK и банком моделей.") from None
        self._counts = None

    def bank_model(self, model):
        if isinstance(model, str):
            if model in self._models:
                return model
            if _ALIASES.get(model) in self._models:
                return _ALIASES[model]
        raise DetectorError("В локальном банке Dubias нет эталона этой модели.")

    def supports(self, model):
        try:
            self.bank_model(model)
        except DetectorError:
            return False
        return True

    def challenges(self):
        self._counts = None
        batch = _call(self._root, "generate")
        if not (
            isinstance(batch, list)
            and len(batch) == 3
            and all(
                isinstance(c, list)
                and len(c) == 2
                and isinstance(c[0], str)
                and c[0].strip()
                and type(c[1]) is int
                and 292 <= c[1] <= 332
                for c in batch
            )
            and len({c[1] for c in batch}) == 3
        ):
            raise DetectorError("Некорректная серия заданий Dubias.")
        self._counts = [c[1] for c in batch]
        return [c[0] for c in batch]

    def analyze(self, outputs, *, tag, model):
        from . import dubias

        target = self.bank_model(model)
        if (
            self._counts is None
            or not isinstance(outputs, (list, tuple))
            or len(outputs) != 3
            or not all(isinstance(s, str) for s in outputs)
        ):
            raise DetectorError("Сначала создайте задания и передайте три текстовых ответа по порядку.")
        if sum(map(len, outputs)) > _MAX_BYTES:
            raise DetectorError("Слишком большой объём данных для Dubias.")
        batch = [{"text": s, "expected_count": n} for s, n in zip(outputs, self._counts)]
        try:
            return dubias.analyze(
                _Scorer(self._root, self.built_at, self._models, self.bank_sha256),
                batch,
                tag=tag,
                model=target,
            )
        except DetectorError:
            raise
        except (ValueError, KeyError, TypeError, AttributeError):
            raise DetectorError("Не удалось проверить результат Dubias.") from None


if __name__ == "__main__":
    try:
        sys.addaudithook(_offline)
        payload = sys.stdin.buffer.read(_MAX_BYTES + 1)
        if len(payload) > _MAX_BYTES:
            raise ValueError
        with open(os.devnull, "w", encoding="utf-8") as sink, redirect_stdout(sink):
            answer = _worker(json.loads(payload))
        sys.stdout.buffer.write(json.dumps(answer, allow_nan=False).encode("ascii"))
    except Exception:  # noqa: BLE001 - SDK tracebacks may include raw samples or local paths.
        sys.exit(1)
