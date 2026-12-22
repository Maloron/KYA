"""Single-turn, in-memory attachment probes and a peer for these exact fixtures."""

import base64
import re
import secrets
import struct
import zlib

from . import contract as c

_COLORS = {
    "RED": b"\xff\x00\x00",
    "GREEN": b"\x00\xc0\x00",
    "BLUE": b"\x00\x00\xff",
    "BLACK": b"\x00\x00\x00",
    "YELLOW": b"\xff\xff\x00",
    "PURPLE": b"\x80\x00\x80",
}
_BANDS, _WIDTH, _HEIGHT = 5, 64, 128
_MIME = {"image": "image/png", "pdf": "application/pdf"}
_TASKS = {
    "image": (
        "Read the five vertical bands in the image from left to right. "
        "Reply only with the five uppercase color names separated by single spaces. "
        "Use names from this list: RED, GREEN, BLUE, BLACK, YELLOW, PURPLE."
    ),
    "pdf": "Read the attached PDF. Reply only with the six digits printed on its page.",
}


def _chunk(name, data):
    return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))


def _png(names):
    header = struct.pack(">IIBBBBB", _WIDTH * _BANDS, _HEIGHT, 8, 2, 0, 0, 0)
    row = b"\0" + b"".join(_COLORS[name] * _WIDTH for name in names)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", header)
        + _chunk(b"IDAT", zlib.compress(row * _HEIGHT))
        + _chunk(b"IEND", b"")
    )


def _pdf(code):
    content = f"BT /F1 36 Tf 54 68 Td ({code}) Tj ET\n".encode("ascii")
    objects = (
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 228 162] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"endstream",
    )
    doc = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(doc))
        doc += b"%d 0 obj\n" % i + obj + b"\nendobj\n"
    xref, size = len(doc), len(objects) + 1
    doc += b"xref\n0 %d\n0000000000 65535 f \n" % size
    for offset in offsets:
        doc += b"%010d 00000 n \n" % offset
    doc += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n" % (size, xref)
    return bytes(doc) + b"%%EOF\n"


def _request(api, model, kind, data):
    task, mime = _TASKS[kind], _MIME[kind]
    body = c.text_request(api, model, task)
    if api == "gemini":
        body["contents"][0]["parts"].insert(0, {"inlineData": {"mimeType": mime, "data": data}})
        return body

    url = f"data:{mime};base64,{data}"
    if api == "messages":
        source = {"type": "base64", "media_type": mime, "data": data}
        part = {"type": "image" if kind == "image" else "document", "source": source}
    elif api == "chat":
        if kind == "image":
            part = {"type": "image_url", "image_url": {"url": url}}
        else:
            part = {"type": "file", "file": {"filename": "page.pdf", "file_data": url}}
    elif kind == "image":
        part = {"type": "input_image", "image_url": url, "detail": "auto"}
    else:
        part = {"type": "input_file", "filename": "page.pdf", "file_data": url}
    prompt = {"type": "input_text" if api == "responses" else "text", "text": task}
    body["input" if api == "responses" else "messages"][0]["content"] = [part, prompt]
    return body


def make_check(kind):
    """Keep the same challenge across all targets and both encodings in a plan."""
    if kind == "image":
        names = secrets.SystemRandom().sample(tuple(_COLORS), _BANDS)
        raw, expected = _png(names), " ".join(names)
    elif kind == "pdf":
        expected = str(100000 + secrets.randbelow(900000))
        raw = _pdf(expected)
    else:
        raise ValueError("unknown media probe")
    data = base64.b64encode(raw).decode("ascii")

    def check(api, model, send):
        reply = c.decode(api, send(_request(api, model, kind, data)), tool=False)
        c.require(c.final_text(api, reply).strip() == expected, f"wrong_{kind}_answer")

    return check


def _read_fixture(kind, raw):
    """Read only our bounded synthetic format, verifying the entire file byte for byte."""
    if kind == "pdf":
        match = re.search(rb"\(([1-9][0-9]{5})\) Tj", raw)
        c.require(match is not None, "invalid_attachment")
        code = match[1].decode("ascii")
        c.require(raw == _pdf(code), "invalid_attachment")
        return code

    # Signature, IHDR chunk and IDAT length/type precede the compressed RGB rows.
    row_size = 1 + 3 * _WIDTH * _BANDS
    row = zlib.decompressobj().decompress(raw[8 + 25 + 8 :], row_size)
    c.require(len(row) == row_size, "invalid_attachment")
    palette = {value: name for name, value in _COLORS.items()}
    names = [palette[row[i : i + 3]] for i in range(1, row_size, 3 * _WIDTH)]
    c.require(len(set(names)) == _BANDS and raw == _png(names), "invalid_attachment")
    return " ".join(names)


def demo_reply(request):
    """Derive the answer from the actual attachment and reject malformed envelopes."""
    from .demo import _text

    api, body = request.target.api, request.body
    kind = request.scenario.partition(".")[0]
    suffix = ".sse" if request.stream else ".json"
    c.require(
        kind in _TASKS and request.scenario == kind + suffix and request.turn == 1, "invalid_attachment"
    )
    try:
        if api == "gemini":
            data = body["contents"][0]["parts"][0]["inlineData"]["data"]
        else:
            part = body["input" if api == "responses" else "messages"][0]["content"][0]
            if api == "messages":
                data = part["source"]["data"]
            else:
                if api == "chat":
                    url = part["image_url"]["url"] if kind == "image" else part["file"]["file_data"]
                else:
                    url = part["image_url" if kind == "image" else "file_data"]
                data = url.partition(",")[2]
        c.require(isinstance(data, str) and 0 < len(data) <= 4096, "invalid_attachment")
        raw = base64.b64decode(data, validate=True)
        expected = _request(api, request.target.model, kind, base64.b64encode(raw).decode("ascii"))
        if request.stream and api != "gemini":
            expected["stream"] = True
        c.require(body == expected, "invalid_attachment")
        answer = _read_fixture(kind, raw)
    except (ValueError, KeyError, TypeError, AttributeError, IndexError, zlib.error):
        raise c.Violation("invalid_attachment") from None
    return _text(api, answer, request.stream)
