"""The iCELink serial port, 115200 8N1 raw. Stdlib only."""
import glob
import os
import sys
import termios
import time


def find_port() -> str:
    # cu, not tty: on macOS opening tty.* waits for a carrier that never comes
    ports = glob.glob("/dev/cu.usbmodem*") + glob.glob("/dev/ttyACM*")
    if not ports:
        sys.exit("no serial port found; pass it explicitly")
    return ports[0]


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
    # loading the FPGA glitches its TX pin, which leaves a stray byte queued
    time.sleep(0.2)
    termios.tcflush(fd, termios.TCIFLUSH)
    return fd
