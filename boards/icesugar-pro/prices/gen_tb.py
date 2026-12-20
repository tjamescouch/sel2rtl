#!/usr/bin/env python3
"""Write what the board is asked and what it must answer, for one core:

    python3 gen_tb.py lmp5

out/prices_<core>.json   each packet, the registers the exact integer
                         reference holds after it, and the certified prices
<core>_tb.v              the same packets bit by bit on the serial line

A packet holds the base load until the prices rest, steps the load, and reads
the registers n1 steps later, so the sweep over n1 is the price moving. The
run must also end on a fresh solve of the stepped case, or there is no file.
The first packet instead looks two steps out of reset, where line prices that
are zero at rest are not. lmp5's mup__1 and mum__0 are zero from reset at every
constant load tried, so no packet here could tell those two apart.
"""
import dataclasses
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GRID = ROOT / "examples" / "grid"
sys.path[:0] = [str(GRID), str(ROOT / "src")]

import reference  # noqa: E402
from cases import CASES  # noqa: E402
from sel2rtl import slice as sl  # noqa: E402
from talk import prices  # noqa: E402

# core: (case, steps to rest, load step in MW, when to look after the step)
CORES = {
    "dispatch14": ("ieee14", 128, 30.0, [1, 2, 4, 8, 16, 32, 100]),
    "lmp5": ("pjm5q", 1200, 50.0, [1, 3, 10, 30, 100, 200, 600]),
    "lmp14": ("ieee14c", 800, 50.0, [1, 3, 10, 30, 100, 200, 800]),
}
TOLERANCE = 0.02     # $/MWh at every bus, the bound run_lmp.py holds
DIV, IDLE = 8, 8     # clocks per bit and log2 of the silence, under test
PERIOD = 2


def question(core: str) -> dict:
    case_name, rest, mw, looks = CORES[core]
    case = CASES[case_name]
    base = case.base_mva
    side = json.loads((GRID / f"{core}.json").read_text())
    w, f = side["format"]["width"], side["format"]["fraction"]
    d = sl.read_function((GRID / f"{core}.sel").read_text(), side["function"],
                         side["streams"], side["constants"], w, f, core)
    step = mw / base
    trace = sl.reference_run(
        d, {"dload": [0.0] * rest + [step] * (max(looks) + 1)})
    names = [n for n, _, _ in d.regs]     # trace[t] is after step t + 1

    stepped = dataclasses.replace(
        case, load=case.load * (1.0 + step / float(np.sum(case.load))))
    rows = [k for k in range(case.n_line) if np.isfinite(case.line_limit[k])]
    q = {
        "core": core, "case": case_name, "fraction": f, "registers": names,
        "step_mw": mw, "tolerance": TOLERANCE,
        "ptdf": case.ptdf()[rows].tolist(),
        "price_before": (reference.solve(case)[2] / base).tolist(),
        "price_after": (reference.solve(stepped)[2] / base).tolist(),
        "packets": [{"send": [0, rest, round(step * 2 ** f), n],
                     "registers": [int(trace[r][rest + n - 1]) for r in names]}
                    for n in [0, *looks]],
    }
    start = sl.reference_run(d, {"dload": [0.0] * 2})
    q["packets"].insert(0, {"send": [0, 0, 0, 2],
                            "registers": [int(start[r][1]) for r in names]})
    for p, want in ((q["packets"][1], "price_before"),
                    (q["packets"][-1], "price_after")):
        err = np.max(np.abs(np.array(prices(q, p["registers"])) - q[want]))
        assert err < TOLERANCE, (core, want, err)
    return q


def words(values, n=None) -> list:
    """32-bit little-endian bytes, padded with zero words to n of them."""
    values = list(values) + [0] * ((n or len(values)) - len(values))
    return [v >> 8 * i & 0xFF for v in values for i in range(4)]


def testbench(q: dict) -> str:
    core = {"lmp5": 5, "lmp14": 14, "dispatch14": 1}[q["core"]]
    bit = DIV * PERIOD
    L = ["module prices_tb;",
         "  reg clk, btn_n, rx, mrst;",
         "  wire tx, lr, lg, lb, mv;",
         "  wire [7:0] md;",
         f"  prices #(.CORE({core}), .PLL(0), .DIV({DIV}), .IDLE({IDLE})) dut"
         "(.clk25(clk), .btn_n(btn_n), .uart_rx_i(rx), .uart_tx_o(tx),"
         " .led_r_n(lr), .led_g_n(lg), .led_b_n(lb));",
         f"  uart_rx #(.DIV({DIV})) mon(.clk(clk), .rst(mrst), .rx(tx),"
         " .data(md), .valid(mv));",
         '  always @(posedge clk) if (mv) $display("BYTE %d", md);',
         f"  always #{PERIOD // 2} clk = ~clk;",
         "  initial begin",
         "    clk = 0; btn_n = 0; rx = 1; mrst = 1;",
         f"    #{8 * PERIOD} btn_n = 1; mrst = 0; #{4 * bit};"]

    def send(data):
        for b in data:
            for level in [0, *(b >> i & 1 for i in range(8)), 1]:
                L.append(f"    rx = {level}; #{bit};")

    # three stray bytes, then silence: they must not shift the first packet
    send([0x55, 0x00, 0xFF])
    L.append(f"    #{(2 ** IDLE + 20) * PERIOD};")
    for p in q["packets"]:
        send(words(p["send"]))
        steps = p["send"][1] + p["send"][3]
        L.append(f"    #{(steps + 22 * 11 * DIV) * PERIOD};")
    L += ['    $display("DONE");', "    $finish;", "  end", "endmodule"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    q = question(sys.argv[1])
    (ROOT / "out" / f"prices_{q['core']}.json").write_text(
        json.dumps(q, indent=1) + "\n")
    (HERE / f"{q['core']}_tb.v").write_text(testbench(q))
