#!/usr/bin/env python3
"""Talk to the 4 x 4 spin-glass annealer on the iCESugar-Pro. Stdlib only.

    python3 talk.py [/dev/cu.usbmodem*]          # deterministic run ('A', seed=7)
    python3 talk.py --next [/dev/cu.usbmodem*]   # fresh RNG run ('N')
    python3 talk.py --replay icarus.out          # replay simulated UART bytes

Triggers a 257-step cooling sweep over 115200 8N1 UART (771 bytes back in ~67 ms),
prints the live ASCII 4 x 4 ↑/↓ spin torus cooling from +2 down to the exact ground
state -22, verifies every single step bit-for-bit against model.py (on 'A'), and
writes silicon_capture.vcd for drag-and-drop inspection in owaveform!
"""
import json
import os
import pathlib
import struct
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))

N_STEPS = 257
PACKET_BYTES = N_STEPS * 3  # 771 bytes: {spins_lo, spins_hi, signed_energy} per step

# 16 cooling thresholds q2 (table[::4] in model.py) for VCD export
Q2_TABLE = [26300, 15923, 8729, 4491, 2230, 1087, 525, 252, 121, 58, 28, 13, 6, 3, 1, 1]


def decode_trajectory(raw: bytes) -> list:
    assert len(raw) == PACKET_BYTES, f"expected {PACKET_BYTES} bytes, got {len(raw)}"
    out = []
    for t in range(N_STEPS):
        lo, hi, e_s8 = struct.unpack_from("<BBb", raw, 3 * t)
        spins = lo | (hi << 8)
        q2 = 0 if t == 0 else Q2_TABLE[(t - 1) >> 4]
        out.append({"step": t, "spins": spins, "energy": e_s8, "q2": q2})
    return out


def format_grid(mask: int) -> list:
    rows = []
    for r in range(4):
        cells = " ".join("↑" if (mask >> (4 * r + c)) & 1 else "↓" for c in range(4))
        rows.append(cells)
    return rows


def write_capture_vcd(path: pathlib.Path, trajectory: list) -> None:
    lines = [
        "$date today $end",
        "$version iCESugar-Pro ECP5 annealer4 UART capture $end",
        "$timescale 40ns $end",
        "$scope module silicon_annealer4 $end",
        "$var wire 1 ! clk $end",
        "$var wire 9 \" step [8:0] $end",
        "$var wire 16 # chance [15:0] $end",
        "$var wire 8 $ energy [7:0] $end",
        "$var wire 16 % spins [15:0] $end",
    ]
    chars = [chr(38 + i) for i in range(16)]
    for i in range(16):
        r, c = divmod(i, 4)
        lines.append(f"$var wire 1 {chars[i]} spin_{r}{c} $end")
    lines += ["$upscope $end", "$enddefinitions $end"]

    for item in trajectory:
        t = item["step"]
        e_u8 = item["energy"] & 0xFF
        mask = item["spins"]
        q2 = item["q2"] & 0xFFFF
        lines.append(f"#{2 * t}")
        lines.append("1!")
        lines.append(f"b{t:09b} \"")
        lines.append(f"b{q2:016b} #")
        lines.append(f"b{e_u8:08b} $")
        lines.append(f"b{mask:016b} %")
        for i in range(16):
            lines.append(f"{(mask >> i) & 1}{chars[i]}")
        lines.append(f"#{2 * t + 1}")
        lines.append("0!")
    lines.append(f"#{2 * len(trajectory)}")
    path.write_text("\n".join(lines) + "\n")


def load_reference():
    ref_path = ROOT / "out" / "annealer_board_ref.json"
    if ref_path.exists():
        return json.loads(ref_path.read_text())
    return None


def main() -> None:
    args = sys.argv[1:]
    cmd = b"A"
    if "--next" in args:
        args.remove("--next")
        cmd = b"N"

    is_replay = args[:1] == ["--replay"]
    if is_replay:
        src_file = args[1]
        wire = bytes(int(ln.split()[1]) for ln in open(src_file) if ln.startswith("BYTE"))
        offset = PACKET_BYTES if (cmd == b"N" and len(wire) >= 2 * PACKET_BYTES) else 0
        raw = wire[offset:offset + PACKET_BYTES]
        elapsed_ms = 0.0
        source_desc = f"replay ({src_file}, cmd={cmd.decode()})"
    else:
        from serial_port import find_port, open_port
        port = args[0] if args else find_port()
        fd = open_port(port)
        t0 = time.monotonic()
        os.write(fd, cmd)
        buf = b""
        deadline = t0 + 5.0
        while len(buf) < PACKET_BYTES and time.monotonic() < deadline:
            chunk = os.read(fd, PACKET_BYTES - len(buf))
            if chunk:
                buf += chunk
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        os.close(fd)
        if len(buf) < PACKET_BYTES:
            sys.exit(f"timed out after {len(buf)}/{PACKET_BYTES} bytes from {port}")
        raw = buf
        source_desc = f"{port} ({elapsed_ms:.1f} ms over 115200 8N1, cmd={cmd.decode()})"

    traj = decode_trajectory(raw)
    print(f"annealer4 (4x4 Ising spin glass, seed 1, ground = -22) via {source_desc}")
    print("-" * 70)

    # Display key cooling milestones (step 0 init + end of each temperature level)
    milestones = [0, 1, 2, 16, 32, 48, 64, 96, 128, 192, 256]
    snapshots = [traj[t] for t in milestones]
    for i in range(0, len(snapshots), 4):
        batch = snapshots[i:i + 4]
        hdr = "   ".join(f"step {s['step']:3d} (E={s['energy']:+3d})" for s in batch)
        qhdr = "   ".join(f"q2={s['q2']:5d}        " for s in batch)
        print(hdr)
        print(qhdr)
        grids = [format_grid(s["spins"]) for s in batch]
        for r in range(4):
            print("   ".join(f"  {g[r]}     " for g in grids))
        print()

    energies = [s["energy"] for s in traj]
    print(f"Start energy : {energies[0]:+d}  (spins = 0x{traj[0]['spins']:04x})")
    print(f"Min energy   : {min(energies):+d}")
    print(f"Final energy : {energies[-1]:+d}  (spins = 0x{traj[-1]['spins']:04x})"
          + ("  <-- EXACT GROUND STATE (-22)!" if energies[-1] == -22 else ""))

    vcd_name = "silicon_replay.vcd" if is_replay else "silicon_capture.vcd"
    vcd_path = HERE / vcd_name
    write_capture_vcd(vcd_path, traj)
    print(f"Wrote VCD    : {vcd_path}  (drag and drop into owaveform)")

    ref = load_reference()
    if ref is not None and cmd == b"A":
        want = ref["runs"][0]["trajectory"]
        mismatches = [
            t for t in range(N_STEPS)
            if traj[t]["spins"] != want[t]["spins"] or traj[t]["energy"] != want[t]["energy"]
        ]
        if mismatches:
            t = mismatches[0]
            sys.exit(
                f"MISMATCH at step {t}: got spins=0x{traj[t]['spins']:04x} E={traj[t]['energy']} "
                f"vs reference spins=0x{want[t]['spins']:04x} E={want[t]['energy']}"
            )
        print(f"BIT-EXACT MATCH: all {N_STEPS} steps (spins & energy) match model.py!")


if __name__ == "__main__":
    main()
