#!/usr/bin/env python3
"""Ask the board for grid prices before and after a load step. Stdlib only.

    python3 talk.py lmp5 [/dev/tty.usbmodem*]
    python3 talk.py lmp5 --replay lmp5.icarus   a simulated board's answers

Each line is one answer: the registers n steps after the load changed (first,
two steps after a reset), as bus prices. Every answer is compared with the
exact integer reference, and the prices at rest, before and after, with the
certified solution. Both are in out/prices_<core>.json, written by gen_tb.py.
"""
import json
import os
import pathlib
import struct
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def prices(q: dict, registers: list) -> list:
    """Bus prices in $/MWh: lam, less what the limited lines charge."""
    r = [v / 2 ** q["fraction"] for v in registers]
    k = len(r) // 2          # lam, then k upper and k lower line prices
    net = [r[1 + i] - r[1 + k + i] for i in range(k)]
    return [r[0] - sum(m * row[b] for m, row in zip(net, q["ptdf"]))
            for b in range(len(q["price_before"]))]


def ask(fd: int, send: list) -> bytes:
    data = struct.pack("<4i", *send)
    while data:
        data = data[os.write(fd, data):]
    buf, deadline = b"", time.monotonic() + 5
    while len(buf) < 20 and time.monotonic() < deadline:
        buf += os.read(fd, 20 - len(buf))
    if len(buf) < 20:
        sys.exit(f"timed out with {len(buf)} of 20 answer bytes")
    return buf


def main() -> None:
    core, *rest = sys.argv[1:] or sys.exit(__doc__)
    q = json.loads((HERE.parents[2] / "out" / f"prices_{core}.json").read_text())
    if rest[:1] == ["--replay"]:
        wire = bytes(int(ln.split()[1]) for ln in open(rest[1])
                     if ln.startswith("BYTE"))
        answers = [wire[i:i + 20] for i in range(0, len(wire), 20)]
        print(f"{core}: answers replayed from {rest[1]}, not from a board")
    else:
        from serial_port import find_port, open_port
        path = rest[0] if rest else find_port()
        fd = open_port(path)
        time.sleep(0.2)      # longer than the silence that drops stray bytes
        answers = [ask(fd, p["send"]) for p in q["packets"]]
        os.close(fd)
        print(f"{core}: answers from {path}")
    if [len(a) for a in answers] != [20] * len(q["packets"]):
        sys.exit("the answers are cut short")

    print(f"load +{q['step_mw']:g} MW; $/MWh at {len(q['price_before'])} buses")
    bad, seen = [], []
    for p, a in zip(q["packets"], answers):
        got = list(struct.unpack("<5i", a))
        _, rest, _, n = p["send"]
        since = "after" if rest else "from reset"
        if got != p["registers"] + [0] * (5 - len(p["registers"])):
            bad.append(f"{n} steps {since}: {got}, reference {p['registers']}")
        bus = prices(q, got[:len(q["registers"])])
        print(f"  {n:4d} steps {since:10s} " + " ".join(f"{v:7.3f}" for v in bus))
        if rest:
            seen.append(bus)
    for what, have in (("price_before", seen[0]), ("price_after", seen[-1])):
        err = max(abs(h - w) for h, w in zip(have, q[what]))
        print(f"  {what}: within {err:.4f} $/MWh of the certified solution")
        if err >= q["tolerance"]:
            bad.append(f"{what} is off by {err:.4f} $/MWh")
    if max(abs(a - b) for a, b in zip(seen[0], seen[-1])) <= q["tolerance"]:
        bad.append("the prices did not move")
    if bad:
        sys.exit("MISMATCH\n  " + "\n  ".join(bad))
    print(f"MATCH: {len(answers)} answers equal the integer reference")


if __name__ == "__main__":
    main()
