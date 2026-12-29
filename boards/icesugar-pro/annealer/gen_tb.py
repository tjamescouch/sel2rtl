#!/usr/bin/env python3
"""Generate the board testbench and reference trajectory for the 4 x 4 spin-glass annealer.

    python3 gen_tb.py

Writes:
  ../../../out/annealer_board_ref.json  -- 257-step reference spins + energies from model.py
  top_tb.v                              -- bit-level UART testbench (autonomous boot + 'A' + 'N')
  ../../../out/annealer/annealer4.vcd   -- standalone VCD trace of the cooling trajectory
"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ANNEALER = ROOT / "examples" / "annealer"
sys.path[:0] = [str(ANNEALER), str(ROOT / "src")]

import check  # noqa: E402
import model  # noqa: E402
from sel2rtl import slice as sl  # noqa: E402

DIV = 4
BOOT_WAIT = 2
PERIOD = 2


def ensure_core_verilog() -> pathlib.Path:
    core_path = ROOT / "out" / "annealer" / "rtl" / "annealer4.v"
    core_path.parent.mkdir(parents=True, exist_ok=True)
    core_path.write_text(sl.emit_verilog(check.design(4, 1)))
    return core_path


def simulate_reference() -> dict:
    jr, jd = check.instance(4, 1)
    table = model.thresholds(model.default_betas())[::4]
    sweeps = 8

    def run_once(a: model.Annealer) -> list:
        steps = []

        def rec(step_idx: int, level: int, q2: int, q4: int) -> None:
            mask = sum(int(a.s[i]) << i for i in range(16))
            e = int(a.energy())
            steps.append({"step": step_idx, "level": level, "q2": q2, "q4": q4,
                          "spins": mask, "energy": e})

        a.init()
        rec(0, 0, 0, 0)
        t = 1
        for lvl, (q2, q4) in enumerate(table):
            for _ in range(sweeps):
                a.half(a.even, q2, q4)
                rec(t, lvl, q2, q4)
                t += 1
                a.half(a.odd, q2, q4)
                rec(t, lvl, q2, q4)
                t += 1
        return steps

    a = model.Annealer(4, jr, jd, table=table, seed=7)
    run0 = run_once(a)  # matches reset + 'A' (deterministic seed=7)
    assert run0[0]["energy"] == 2 and run0[-1]["energy"] == -22, (run0[0], run0[-1])

    return {
        "n": 4,
        "instance_seed": 1,
        "rng_seed": 7,
        "ground": -22,
        "jr": jr,
        "jd": jd,
        "steps_per_run": len(run0),
        "runs": [
            {"cmd": "A", "byte": 0x41, "desc": "reset seed=7 cooling sweep", "trajectory": run0},
            {"cmd": "R", "byte": 0x52, "desc": "replay buffered trajectory", "trajectory": run0},
        ],
    }


def write_vcd(path: pathlib.Path, trajectory: list) -> None:
    """Write a clean standalone VCD waveform of the 257-step cooling run for owaveform."""
    lines = [
        "$date today $end",
        "$version sel2rtl annealer4 reference/capture VCD $end",
        "$timescale 40ns $end",
        "$scope module annealer4 $end",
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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def make_tb(ref: dict) -> str:
    bit = DIV * PERIOD
    boot_clocks = 20 + 257 * (BOOT_WAIT + 3) + 40
    reply_clocks = 257 * 3 * 12 * DIV + 400

    L = [
        "module top_tb;",
        "  reg clk, btn_n, rx, mrst;",
        "  wire tx, lr, lg, lb, mv;",
        "  wire [7:0] md;",
        f"  top #(.DIV({DIV}), .BOOT_WAIT({BOOT_WAIT})) dut(",
        "    .clk25(clk), .btn_n(btn_n), .uart_rx_i(rx), .uart_tx_o(tx),",
        "    .led_r_n(lr), .led_g_n(lg), .led_b_n(lb)",
        "  );",
        f"  uart_rx #(.DIV({DIV})) mon(.clk(clk), .rst(mrst), .rx(tx), .data(md), .valid(mv));",
        '  always @(posedge clk) if (mv) $display("BYTE %0d", md);',
        f"  always #{PERIOD // 2} clk = ~clk;",
        "  initial begin",
        "    clk = 0; btn_n = 1; rx = 1; mrst = 1;",
        f"    #{20 * PERIOD} mrst = 0;",
        '    $display("LED_BOOT %0d %0d %0d", lr, lg, lb);',
        f"    #{boot_clocks * PERIOD};",
        '    $display("LED_IDLE %0d %0d %0d", lr, lg, lb);',
    ]

    def send_byte(b: int) -> None:
        for level in [0, *((b >> i) & 1 for i in range(8)), 1]:
            L.append(f"    rx = {level}; #{bit};")

    for run in ref["runs"]:
        send_byte(run["byte"])
        L.append(f"    #{reply_clocks * PERIOD};")
        L.append('    $display("LED_AFTER %0d %0d %0d", lr, lg, lb);')

    L += ['    $display("DONE");', "    $finish;", "  end", "endmodule"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ensure_core_verilog()
    ref = simulate_reference()
    ref_path = ROOT / "out" / "annealer_board_ref.json"
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    ref_path.write_text(json.dumps(ref, indent=1) + "\n")
    write_vcd(ROOT / "out" / "annealer" / "annealer4.vcd", ref["runs"][0]["trajectory"])
    (HERE / "top_tb.v").write_text(make_tb(ref))
