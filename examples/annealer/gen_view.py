# Origin: written by Claude Opus 5.6, 2026-12-28.
"""The bench that `check.py view` shows in owaveform. It wraps the annealer4 that sel2rtl wrote,
plays its inputs, and names what is on screen. It is a harness: it defines no part of the design."""


def bench(streams, steps, jr, jd):
    """annealer4 with every spin on its own trace, and the energy they add up to under jr and jd."""
    bonds = [(i, j, b) for i in range(16) for j, b in
             ((i // 4 * 4 + (i + 1) % 4, jr[i]), ((i + 4) % 16, jd[i]))]
    f = 1 << 16
    ports = ", ".join(f".in_{k}({k})" for k in streams) + ", .r_x_hi__0(x0)" + \
        "".join(f", .r_s__{i}(s{i})" for i in range(16))
    rom = "\n".join(f"    {k}_at[{t}] = {round(v * f)};" for k, vs in streams.items() for t, v in enumerate(vs))
    return f"""// annealer4 cooling, for looking at: one trace a spin, and the energy they add up to.
module anneal;
  reg clk = 0, rst = 1;
  integer t = 0;
{"".join(f"  reg signed [19:0] {k}_at [0:{steps - 1}];" + chr(10) for k in streams)}
{"".join(f"  wire signed [19:0] {k} = {k}_at[t < {steps} ? t : {steps - 1}];" + chr(10) for k in streams)}
  wire signed [19:0] x0{"".join(f", s{i}" for i in range(16))};
  annealer4 dut(.clk(clk), .rst(rst), {ports});

  wire start = ini[16], odd_turn = odd[16];
  wire [15:0] chance = q2[15:0];         // of going against a field of 2: the temperature
  wire [15:0] random = x0[15:0];
{"".join(f"  wire spin_{i // 4}{i % 4} = s{i}[16];" + chr(10) for i in range(16))}
  wire [5:0] unhappy = {" + ".join(f"(spin_{i // 4}{i % 4} ^ spin_{j // 4}{j % 4} ^ 1'b{b})" for i, j, b in bonds)};
  wire signed [7:0] energy = 2 * unhappy - 32;

  always #5 clk = ~clk;
  initial begin
{rom}
    #12 rst = 0;
  end
  always @(negedge clk) if (!rst) begin
    $display("energy %0d", energy);
    t = t + 1;
    if (t == {steps}) $finish;
  end
endmodule
"""
