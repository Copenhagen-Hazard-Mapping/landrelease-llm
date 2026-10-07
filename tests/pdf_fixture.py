# Copyright 2026 Copenhagen Hazard Mapping and GeoLambda GmbH
# SPDX-License-Identifier: Apache-2.0

"""Synthetic PDFs for the tests, written byte by byte — no PDF library, no source content.

Each page is a list of lines (text, bold, size), drawn top-down in Helvetica or Helvetica-Bold with
WinAnsi encoding, so typographic quotes (’ ”) are available. A line's text may instead be a list of
(segment, bold) pairs, drawn in turn on one line, to mix fonts (the line's own bold is then not read).
A page may carry a 1×1 image.
"""

Segment = tuple[str, bool]
Line = tuple[str | list[Segment], bool, int]


def _escape(text: str) -> bytes:
    raw = text.encode("cp1252")
    return raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")


def _content(lines: list[Line], image: bool) -> bytes:
    parts, y = [], 760
    for text, bold, size in lines:
        segments = text if isinstance(text, list) else [(text, bold)]
        shown = b" ".join(
            (b"/F2" if seg_bold else b"/F1") + b" %d Tf (" % size + _escape(segment) + b") Tj"
            for segment, seg_bold in segments
        )
        parts.append(b"BT 72 %d Td " % y + shown + b" ET")
        y -= size + 6
    if image:
        parts.append(b"q 50 0 0 50 300 300 cm /Im1 Do Q")
    return b"\n".join(parts)


def make_pdf(pages: list[list[Line]], image_pages: frozenset[int] = frozenset()) -> bytes:
    """A PDF with the given pages; `image_pages` are 1-based page numbers that get an image."""
    fonts = b"/Font << /F1 3 0 R /F2 4 0 R >>"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"",  # the page tree, filled in below
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
        (
            b"<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray "
            b"/BitsPerComponent 8 /Length 1 >>\nstream\n\x80\nendstream"
        ),
    ]
    kids = []
    for number, lines in enumerate(pages, start=1):
        stream = _content(lines, number in image_pages)
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
        resources = fonts + (b" /XObject << /Im1 5 0 R >>" if number in image_pages else b"")
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << "
            + resources
            + b" >> /Contents %d 0 R >>" % len(objects)
        )
        kids.append(len(objects))
    objects[1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (b" ".join(b"%d 0 R" % k for k in kids), len(kids))
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for index, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % index + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    return bytes(out)
