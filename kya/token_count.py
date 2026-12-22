"""Independent counts for text only. Never fetch model files or resolve a model name."""

import base64
import hashlib
import re
import stat
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath

from .common import parse_json

# Ordinary-text splits and published file digests from OpenAI's tiktoken 0.12.0
# (tiktoken_ext/openai_public.py). Its registry constructors may download data.
_DIGESTS = {
    "cl100k_base": "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
    "o200k_base": "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d",
}
_UPPER = r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]"
_LOWER = r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]"
_SUFFIX = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
_PREFIX = r"[^\r\n\p{L}\p{N}]?"
_PATTERNS = {
    "cl100k_base": (
        r"'(?i:[sdmt]|ll|ve|re)|" + _PREFIX + r"+\p{L}++|\p{N}{1,3}|"
        r" ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s"
    ),
    "o200k_base": (
        f"{_PREFIX}{_UPPER}*{_LOWER}+{_SUFFIX}|{_PREFIX}{_UPPER}+{_LOWER}*{_SUFFIX}|"
        r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    ),
}
_MAX_BYTES = 64 * 1024 * 1024


class MissingReference(ValueError):
    """No known length for these exact UTF-8 bytes."""


@dataclass(frozen=True)
class Counter:
    kind: str
    digest: str
    _count: Callable[[str], int] = field(repr=False, compare=False)

    def count(self, text: str) -> int:
        try:
            text.encode("utf-8", errors="strict")
            return self._count(text)
        except MissingReference:
            raise
        except Exception:  # noqa: BLE001 - SDK diagnostics may include the input text.
            raise ValueError("text could not be counted") from None


def _reference(raw):
    lengths = parse_json(raw)
    if not isinstance(lengths, dict) or not lengths:
        raise ValueError
    for digest, count in lengths.items():
        if not re.fullmatch("[0-9a-f]{64}", digest) or type(count) is not int or not 0 <= count < 2**31:
            raise ValueError

    def count(text):
        key = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if key not in lengths:
            raise MissingReference("no reference count")
        return lengths[key]

    return count, "sha256-utf8"


def _tokenizers(raw):
    import tokenizers

    tokenizer = tokenizers.Tokenizer.from_str(raw.decode("utf-8"))
    # BPE dropout can change the reference length between identical probes.
    if getattr(tokenizer.model, "dropout", None) not in (None, 0):
        raise ValueError
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids), tokenizers.__version__


def _tiktoken(kind, raw):
    if hashlib.sha256(raw).hexdigest() != _DIGESTS[kind]:
        raise ValueError
    import tiktoken

    ranks = {}
    for line in raw.splitlines():
        token, rank = line.split()
        ranks[base64.b64decode(token, validate=True)] = int(rank)
    encoding = tiktoken.Encoding(kind, pat_str=_PATTERNS[kind], mergeable_ranks=ranks, special_tokens={})
    return lambda text: len(encoding.encode_ordinary(text)), tiktoken.__version__ + _PATTERNS[kind]


def _read(directory, name):
    # The config's directory is trusted. Do not follow links or UNC paths in the filename.
    if not isinstance(name, str) or not name or ":" in name or PureWindowsPath(name).anchor:
        raise ValueError
    relative = Path(name)
    if not relative.parts or ".." in relative.parts:
        raise ValueError
    path = Path(directory)
    for part in relative.parts:
        path = path / part
        info = path.lstat()
        if (
            stat.S_ISLNK(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError
    if not stat.S_ISREG(info.st_mode):
        raise ValueError
    with path.open("rb") as file:
        raw = file.read(_MAX_BYTES + 1)
    if not 0 < len(raw) <= _MAX_BYTES:
        raise ValueError
    return raw


def load_counter(spec, directory: Path) -> Counter:
    """Load one trusted local asset. Identity includes the counting rules, not the path."""
    try:
        if not isinstance(spec, dict) or spec.keys() != {"kind", "path"}:
            raise ValueError
        kind = spec["kind"]
        if kind not in (*_DIGESTS, "reference", "tokenizers"):
            raise ValueError
        raw = _read(directory, spec["path"])
        if kind == "reference":
            count, version = _reference(raw)
        elif kind == "tokenizers":
            count, version = _tokenizers(raw)
        else:
            count, version = _tiktoken(kind, raw)
        digest = hashlib.sha256(f"kya.text/1\0{kind}\0{version}\0".encode())
        digest.update(raw)
        return Counter(kind, digest.hexdigest(), count)
    except ImportError:
        raise ValueError("optional tokenizer package unavailable") from None
    except Exception:  # noqa: BLE001 - hide local paths, file contents and arbitrary SDK errors.
        raise ValueError("invalid local tokenizer configuration or file") from None
