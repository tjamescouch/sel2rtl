"""A link that opens Verilog sources in hosted owaveform.

The page reads its sources from the URL fragment, compressed the way the
lz-string library's compressToEncodedURIComponent does it. This is that
function, so the command needs no JavaScript. A fragment is the part of a
URL the browser keeps to itself: it is not sent to the server.
"""
import os

PAGE = "https://tjamescouch.github.io/owaveform/waveform.html"
LONGEST = 200_000


def link(sources: list) -> str:
    """The page's address with the sources in its fragment."""
    base = os.environ.get("OWAVEFORM_URL") or PAGE
    return base + "#src=" + compress_uri("\n".join(sources))


_URI = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+-$"


def compress_uri(text: str) -> str:
    """lz-string's compressToEncodedURIComponent, on UTF-16 code units."""
    units = []
    for ch in text:
        o = ord(ch)
        if o > 0xFFFF:
            o -= 0x10000
            units += [0xD800 + (o >> 10), 0xDC00 + (o & 0x3FF)]
        else:
            units.append(o)
    out, val, pos = [], 0, 0

    def bit(b):
        nonlocal val, pos
        val = (val << 1) | b
        if pos == 5:
            out.append(_URI[val])
            val, pos = 0, 0
        else:
            pos += 1

    def bits(value, n):
        for _ in range(n):
            bit(value & 1)
            value >>= 1

    table, fresh = {}, set()
    w, enlarge, size, nbits = (), 2, 3, 2

    def grow():
        nonlocal enlarge, nbits
        enlarge -= 1
        if enlarge == 0:
            enlarge = 1 << nbits
            nbits += 1

    def emit(w):
        if w in fresh:
            c = w[0]
            if c < 256:
                bits(0, nbits)
                bits(c, 8)
            else:
                bits(1, nbits)
                bits(c, 16)
            grow()
            fresh.discard(w)
        else:
            bits(table[w], nbits)
        grow()

    for c in units:
        k = (c,)
        if k not in table:
            table[k] = size
            size += 1
            fresh.add(k)
        wc = w + k
        if wc in table:
            w = wc
            continue
        emit(w)
        table[wc] = size
        size += 1
        w = k
    if w:
        emit(w)
    bits(2, nbits)
    while True:
        val <<= 1
        if pos == 5:
            out.append(_URI[val])
            break
        pos += 1
    return "".join(out)

