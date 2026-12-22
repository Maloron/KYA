"""A local counter never looks up an encoding or contacts an online registry."""

import hashlib
import json
import socket
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from kya import token_count
from kya.token_count import MissingReference, load_counter


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected network operation")

    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)


def load(tmp_path, raw, kind="reference", name="table"):
    (tmp_path / name).write_bytes(raw)
    return load_counter({"kind": kind, "path": name}, tmp_path)


def test_reference_exact_utf8_missing_text_and_identity(tmp_path):
    text = "А\té 😊\r\n"
    raw = json.dumps({digest(text): 6, digest(""): 0}).encode()
    counter = load(tmp_path, raw)
    assert counter.kind == "reference" and len(counter.digest) == 64
    assert counter.count(text) == 6 and counter.count("") == 0
    assert load(tmp_path, raw, name="copy").digest == counter.digest
    assert load(tmp_path, raw.replace(b": 6", b": 7")).digest != counter.digest
    assert counter.count(text) == 6  # Same immutable snapshot as the digest, no re-read.
    for missing in (text.rstrip(), text.replace("é", "e\u0301"), "unlisted"):
        with pytest.raises(MissingReference) as error:
            counter.count(missing)
        assert missing not in str(error.value)
    with pytest.raises(ValueError):
        counter.count("\ud800")


@pytest.mark.parametrize("value", [True, False, 1.0, -1, 2**31, "1", None, {}, []])
def test_bad_token_count(tmp_path, value):
    with pytest.raises(ValueError):
        load(tmp_path, json.dumps({digest("test"): value}).encode())


@pytest.mark.parametrize("raw", [b"", b"{}", b"[]", b"\xff", b'{"a":1}', b'{"a":1,"a":2}'])
def test_bad_reference_file(tmp_path, raw):
    with pytest.raises(ValueError):
        load(tmp_path, raw)


def test_duplicate_digest_and_size_limit(tmp_path, monkeypatch):
    pair = f'"{digest("sample")}":123'
    with pytest.raises(ValueError):
        load(tmp_path, f"{{{pair},{pair}}}".encode())
    monkeypatch.setattr(token_count, "_MAX_BYTES", 10)
    with pytest.raises(ValueError):
        load(tmp_path, f"{{{pair}}}".encode())


@pytest.mark.parametrize(
    "spec",
    [
        {},
        {"path": "https://example.org"},
        {"path": "/outside"},
        {"path": "C:/outside"},
        {"path": r"\\example.org\asset"},
        {"path": "nested/../table"},
        {"path": "table", "extra": True},
        {"path": "table", "kind": "guess"},
        {"path": None},
        {"path": "."},
    ],
)
def test_invalid_config_and_nonlocal_paths(tmp_path, spec):
    load(tmp_path, json.dumps({digest("test"): 1}).encode())
    with pytest.raises(ValueError):
        load_counter({"kind": "reference", **spec}, tmp_path)


@pytest.mark.parametrize("kind", ["cl100k_base", "o200k_base"])
def test_ranks_are_verified_before_parsing_and_never_looked_up(tmp_path, monkeypatch, kind):
    raw = b"YQ== 0\nYg== 1\n"
    sdk = SimpleNamespace(Encoding=Mock(), __version__="test")
    monkeypatch.setitem(sys.modules, "tiktoken", sdk)
    with pytest.raises(ValueError):
        load(tmp_path, raw, kind)
    sdk.Encoding.assert_not_called()
    monkeypatch.setitem(token_count._DIGESTS, kind, hashlib.sha256(raw).hexdigest())
    counter = load(tmp_path, raw, kind)
    assert sdk.Encoding.call_args.kwargs["mergeable_ranks"] == {b"a": 0, b"b": 1}
    assert sdk.Encoding.call_args.kwargs["special_tokens"] == {}
    encode = sdk.Encoding.return_value.encode_ordinary
    encode.return_value = [0, 1]
    assert counter.count("ab") == 2
    encode.assert_called_once_with("ab")
    with pytest.raises(ValueError):
        load(tmp_path, raw + b"Yw== 2\n", kind)


def test_tokenizer_disables_wrapping_padding_and_truncation(tmp_path, monkeypatch):
    sdk = SimpleNamespace(Tokenizer=Mock(), __version__="test")
    sdk.Tokenizer.from_str.return_value.model = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "tokenizers", sdk)
    counter = load(tmp_path, b"{}", "tokenizers")
    tokenizer = sdk.Tokenizer.from_str.return_value
    tokenizer.no_truncation.assert_called_once_with()
    tokenizer.no_padding.assert_called_once_with()
    tokenizer.encode.return_value.ids = [7]
    assert counter.count("sample") == 1
    tokenizer.encode.assert_called_once_with("sample", add_special_tokens=False)
    tokenizer.encode.side_effect = RuntimeError("private-text")
    with pytest.raises(ValueError) as error:
        counter.count("private-text")
    assert "private-text" not in str(error.value)
    sdk.Tokenizer.from_str.side_effect = Exception("private-path")
    with pytest.raises(ValueError) as error:
        load(tmp_path, b"{}", "tokenizers")
    assert "private-path" not in str(error.value)


@pytest.mark.parametrize("dropout", [None, 0.0, 0.01, 0.25, 1.0])
def test_bpe_dropout_rejected_at_load_time(tmp_path, monkeypatch, dropout):
    sdk = SimpleNamespace(Tokenizer=Mock(), __version__="test")
    tokenizer = sdk.Tokenizer.from_str.return_value
    tokenizer.model = SimpleNamespace(dropout=dropout)
    monkeypatch.setitem(sys.modules, "tokenizers", sdk)
    raw = json.dumps({"model": {"type": "BPE", "dropout": dropout}}).encode()
    if dropout:
        with pytest.raises(ValueError):
            load(tmp_path, raw, "tokenizers")
    else:
        assert load(tmp_path, raw, "tokenizers").kind == "tokenizers"
    tokenizer.encode.assert_not_called()


def test_missing_optional_package_never_falls_back_to_an_estimate(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "tokenizers", None)
    with pytest.raises(ValueError, match="optional tokenizer"):
        load(tmp_path, b"{}", "tokenizers")
