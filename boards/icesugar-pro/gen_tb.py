#!/usr/bin/env python3
"""Generate the straight-line board testbench (top_tb.v): feed samples 0
and 1 of the block4 reference set through the UART protocol bit by bit,
back to back without a reset, and print every byte the design answers.
Two packets, because the first board bug this bench caught (F25) was a
stale done: packet 2 was answered with packet 1's logits. Straight-line
because the owaveform kernel's testbench subset is straight-line initial
blocks.

Inputs are the reference json's test_features quantized to Q5.11
(x 2048), the same arithmetic the solve used; a guard asserts sample 0
reproduces the stimulus in the generated out/block4_tb.v, so the two
artifacts can never drift apart. The solve is re-run in CI and the
quantized weights are not bit-identical across platforms, so nothing
here is hardcoded.
"""
import json
import pathlib
import re

DIV = 8          # uart divider under test (217 on the real board)
PERIOD = 2       # testbench clock period in time units
BIT = DIV * PERIOD

OUT = pathlib.Path(__file__).resolve().parents[2] / "out"
_ref = json.load((OUT / "block4_ref.json").open())


def q511(sample):
    return [round(v * 2048) for row in sample for v in row]


PACKETS = [
    (q511(_ref["test_features"][i]), _ref["refs"][i]["outs"]) for i in (0, 1)
]

# guard: packet 0 must spell exactly the stimulus block4_tb.v carries
_tb = (OUT / "block4_tb.v").read_text()
_stim = re.search(r"x0_0 = (.*?)start = 1;", _tb, re.S).group(1)
_vals = re.findall(r"(-?)32'sd(\d+)", "x0_0 = " + _stim)
_xs = [int(d) * (-1 if s == "-" else 1) for s, d in _vals]
assert PACKETS[0][0] == _xs, "quantized features drifted from block4_tb.v"


def le_bytes(v: int) -> list[int]:
    return [(v >> (8 * i)) & 0xFF for i in range(4)]


def main() -> None:
    lines = []
    w = lines.append
    w("module top_tb;")
    w("  reg clk, btn_n, rx;")
    w("  wire tx, lr, lg, lb;")
    w(f"  top #(.DIV({DIV})) dut (.clk25(clk), .btn_n(btn_n), .uart_rx_i(rx),")
    w("    .uart_tx_o(tx), .led_r_n(lr), .led_g_n(lg), .led_b_n(lb));")
    w("  // monitor: decode the answer bytes with the same receiver")
    w("  wire [7:0] md; wire mv; reg mrst;")
    w(f"  uart_rx #(.DIV({DIV})) mon (.clk(clk), .rst(mrst), .rx(tx), .data(md), .valid(mv));")
    w("  always @(posedge clk) if (mv) $display(\"BYTE %d\", md);")
    w(f"  always #{PERIOD // 2} clk = ~clk;")
    w("  initial begin")
    w("    clk = 0; btn_n = 0; rx = 1; mrst = 1;")
    w(f"    #{4 * PERIOD} btn_n = 1; mrst = 0;")
    w(f"    #{4 * BIT};")
    t = 0

    def hold(level: int, dur: int) -> None:
        nonlocal t
        w(f"    rx = {level}; #{dur};")
        t += dur

    exp = []
    for xs, outs in PACKETS:
        for word in xs:
            for b in le_bytes(word):
                hold(0, BIT)                  # start
                for i in range(8):
                    hold((b >> i) & 1, BIT)   # data, LSB first
                hold(1, 2 * BIT)              # stop + a breath
        # wait for compute: the sequential engine takes ~5 cycles per
        # micro-op plus the divider and normalize iterations -- well
        # under 16000 time units per packet
        w("    #16000;")
        w(f"    #{16 * 12 * BIT};")
        exp += [b for v in outs for b in le_bytes(v)]
    w(f"    $display(\"EXPECT {' '.join(str(b) for b in exp)}\");")
    w("    $display(\"DONE\");")
    w("    $finish;")
    w("  end")
    w("endmodule")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
