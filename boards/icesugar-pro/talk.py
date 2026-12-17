#!/usr/bin/env python3
"""Talk to the transformer on the board. Stdlib only.

    python3 talk.py [/dev/tty.usbmodem*]

Sends block4 reference sample 0 (16 Q5.11 words) over the iCELink CDC
serial port and prints the four logits the FPGA answers. Inputs and
expected logits are read from out/block4_ref.json -- the solve is
re-run per machine and the quantized integers differ between hosts, so
nothing is hardcoded here (review finding F32).
"""
import glob
import json
import os
import pathlib
import struct
import sys
import termios
import time

_ref = json.load((pathlib.Path(__file__).resolve().parents[2] / "out"
                  / "block4_ref.json").open())
XS = [round(v * 2048) for row in _ref["test_features"][0] for v in row]
EXPECTED = _ref["refs"][0]["outs"]


def open_port(path: str) -> int:
    fd = os.open(path, os.O_RDWR | os.O_NOCTTY)
    attrs = termios.tcgetattr(fd)
    attrs[0] = 0                      # iflag: raw
    attrs[1] = 0                      # oflag: raw
    attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
    attrs[3] = 0                      # lflag: raw
    attrs[4] = attrs[5] = termios.B115200
    attrs[6][termios.VMIN] = 0
    attrs[6][termios.VTIME] = 20      # 2 s read timeout
    termios.tcsetattr(fd, termios.TCSANOW, attrs)
    return fd


def main() -> None:
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        ports = glob.glob("/dev/tty.usbmodem*") + glob.glob("/dev/ttyACM*")
        if not ports:
            sys.exit("no serial port found; pass it explicitly")
        path = ports[0]
    fd = open_port(path)
    print(f"port {path}: sending sample 0 ({len(XS)} Q5.11 words)")
    os.write(fd, struct.pack("<16i", *XS))
    deadline = time.time() + 5.0
    buf = b""
    while len(buf) < 16 and time.time() < deadline:
        buf += os.read(fd, 16 - len(buf))
    os.close(fd)
    if len(buf) < 16:
        sys.exit(f"timed out with {len(buf)}/16 answer bytes")
    logits = list(struct.unpack("<4i", buf))
    print(f"logits   {logits}")
    print(f"expected {EXPECTED}")
    print("MATCH -- the transformer on the FPGA agrees with the reference"
          if logits == EXPECTED else "MISMATCH")


if __name__ == "__main__":
    main()
