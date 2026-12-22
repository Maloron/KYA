import base64
import json
import re
import struct
import zlib

import pytest

from kya import Reply, Request, Scenario, Target, Violation, demo, media, run_suite
from kya.contract import APIS, decode, final_text


def _reply(request, data):
    if request.stream:
        return Reply(200, data["content_type"], data["sse"])
    return Reply(200, "application/json", json.dumps(data))


def _run(api, kind, stream, check, peer=media.demo_reply):
    target = Target("local", api, "test-model")
    case = Scenario(kind + (".sse" if stream else ".json"), 1, check, stream=stream)
    seen = []

    def transport(request):
        seen.append(request)
        return _reply(request, peer(request))

    result = run_suite([target], {"local": transport}, scenarios=[case], max_calls=1)
    assert result["calls"] == len(seen) == 1
    return seen[0], result["rows"][0]


def _inspect(request, kind):
    api, body = request.target.api, request.body.copy()
    mime = "image/png" if kind == "image" else "application/pdf"
    if request.stream and api != "gemini":
        assert body.pop("stream") is True
    if api == "gemini":
        (message,) = body.pop("contents")
        part, text = message["parts"]
        data = part["inlineData"]["data"]
        assert part == {"inlineData": {"mimeType": mime, "data": data}}
        assert set(text) == {"text"}
    else:
        assert body.pop("model") == "test-model"
        (message,) = body.pop("input" if api == "responses" else "messages")
        part, text = message["content"]
        assert text["type"] == ("input_text" if api == "responses" else "text")
        if api == "messages":
            assert body.pop("max_tokens") > 0
            data = part["source"]["data"]
            assert part["type"] == ("image" if kind == "image" else "document")
            assert part["source"] == {"type": "base64", "data": data, "media_type": mime}
        else:
            if api == "responses":
                assert body.pop("store") is False
                assert part["type"] == ("input_image" if kind == "image" else "input_file")
                if kind == "pdf":
                    assert part["filename"] == "page.pdf"
                uri = part["image_url" if kind == "image" else "file_data"]
            elif kind == "image":
                assert part["type"] == "image_url"
                uri = part["image_url"]["url"]
            else:
                assert part["type"] == "file" and part["file"]["filename"] == "page.pdf"
                uri = part["file"]["file_data"]
            prefix, data = uri.split(",")
            assert prefix == f"data:{mime};base64"
    assert not body and message["role"] == "user" and text["text"].strip()
    assert data not in repr(request)
    return data


def _read_png(raw):
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")
    chunks = []
    pos = 8
    for name in (b"IHDR", b"IDAT", b"IEND"):
        size = int.from_bytes(raw[pos : pos + 4], "big")
        block = raw[pos + 4 : pos + 8 + size]
        assert block[:4] == name
        chunks.append(block[4:])
        pos += 12 + size
        assert zlib.crc32(block) == int.from_bytes(raw[pos - 4 : pos], "big")
    assert pos == len(raw) and chunks[2] == b""
    assert struct.unpack(">IIBBBBB", chunks[0]) == (320, 128, 8, 2, 0, 0, 0)
    raster = zlib.decompress(chunks[1])
    assert raster == raster[:961] * 128 and raster[0] == 0
    palette = {
        "ff0000": "RED",
        "00c000": "GREEN",
        "0000ff": "BLUE",
        "000000": "BLACK",
        "ffff00": "YELLOW",
        "800080": "PURPLE",
    }
    names = []
    for pos in range(1, 961, 192):
        pixel = raster[pos : pos + 3]
        assert raster[pos : pos + 192] == pixel * 64
        names.append(palette[pixel.hex()])
    assert len(set(names)) == 5
    return " ".join(names)


def _read_pdf(raw):
    assert raw.startswith(b"%PDF-1.4\n") and raw.endswith(b"%%EOF\n")
    xref = int(raw.split(b"startxref\n")[1].splitlines()[0])
    lines = raw[xref:].splitlines(keepends=True)
    assert lines[:3] == [b"xref\n", b"0 6\n", b"0000000000 65535 f \n"]
    for index, line in enumerate(lines[3:8], 1):
        assert len(line) == 20 and raw[int(line[:10]) :].startswith(b"%d 0 obj\n" % index)
    assert b"/Count 1" in raw and b"/Contents 5 0 R" in raw
    match = re.search(rb"/Length (\d+) >>\nstream\n(.*?)endstream", raw, re.DOTALL)
    assert int(match[1]) == len(match[2])
    return re.fullmatch(rb"BT /F1 36 Tf 54 68 Td \(([1-9][0-9]{5})\) Tj ET\n", match[2])[1].decode()


@pytest.mark.parametrize("kind", ["image", "pdf"])
def test_native_envelopes_and_visible_answer_are_identical_across_a_plan(kind):
    check = media.make_check(kind)
    payloads = set()
    for api in APIS:
        for stream in (False, True):
            request, row = _run(api, kind, stream, check)
            assert row["status"] == "PASS"
            data = _inspect(request, kind)
            payloads.add(data)
            raw = base64.b64decode(data, validate=True)
            assert len(raw) < 2048
            expected = _read_png(raw) if kind == "image" else _read_pdf(raw)
            assert final_text(api, decode(api, media.demo_reply(request), tool=False)) == expected
            assert expected not in json.dumps(request.body).replace(data, "")
            assert data not in repr(row) and expected not in repr(row)
    assert len(payloads) == 1


@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("kind", ["image", "pdf"])
def test_demo_rejects_bad_mime_data_and_extra_fields(api, kind):
    req, _ = _run(api, kind, True, media.make_check(kind))
    data = _inspect(req, kind)
    mime = "image/png" if kind == "image" else "application/pdf"
    raw = base64.b64decode(data)
    corrupt = base64.b64encode(raw[:-1] + b"!").decode()
    body = json.dumps(req.body)
    for old, new in ((mime, "text/plain"), (data, "private!"), (data, ""), (data, corrupt)):
        changed = json.loads(body.replace(old, new))
        with pytest.raises(Violation, match="^invalid_attachment$"):
            media.demo_reply(Request(req.target, req.scenario, 1, True, changed))
    req.body["tools"] = []
    with pytest.raises(Violation, match="^invalid_attachment$"):
        media.demo_reply(req)


@pytest.mark.parametrize("kind", ["image", "pdf"])
@pytest.mark.parametrize("stream", [False, True])
def test_peer_reads_changed_attachment_and_wrong_answer_is_private(kind, stream, monkeypatch):
    colors = iter(
        [["BLUE", "RED", "YELLOW", "GREEN", "BLACK"], ["BLACK", "RED", "BLUE", "PURPLE", "GREEN"]]
    )
    digits = iter([123456, 654321])
    monkeypatch.setattr(media.secrets.SystemRandom, "sample", lambda *_: next(colors))
    monkeypatch.setattr(media.secrets, "randbelow", lambda _: next(digits))
    old, _ = _run("messages", kind, stream, media.make_check(kind))
    check = media.make_check(kind)
    req, row = _run("messages", kind, stream, check, lambda _: media.demo_reply(old))
    assert _inspect(req, kind) != _inspect(old, kind)
    assert row["status"] == "FAIL" and row["reason"] == f"wrong_{kind}_answer"
    assert "223456" not in repr(row) and "754321" not in repr(row)
    assert "BLUE" not in repr(row) and "BLACK" not in repr(row)
    _, row = _run("messages", kind, stream, check, lambda _: demo._text("messages", "private", stream))
    assert row["status"] == "FAIL" and "private" not in repr(row)


@pytest.mark.parametrize("api", APIS)
def test_invalid_stream_never_passes_even_after_correct_text(api):
    def corrupt(req):
        reply = media.demo_reply(req)
        reply["sse"] += "data: {private\n\n"
        return reply

    _, row = _run(api, "pdf", True, media.make_check("pdf"), corrupt)
    assert row["status"] == "FAIL" and row["reason"] == "invalid_stream"
