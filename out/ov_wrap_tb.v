// generated testbench: the RTL vs the integer reference, bit for bit
module tb;
  reg clk;
  reg rst;
  reg signed [31:0] t;
  reg signed [31:0] errors;
  wire signed [15:0] o_r;
  reg signed [15:0] m_a [0:3];
  reg signed [15:0] m_b [0:3];
  reg signed [15:0] e_r [0:3];
  wire signed [31:0] ti = (t > 3) ? 3 : t;
  wire signed [15:0] f_a = m_a[ti];
  wire signed [15:0] f_b = m_b[ti];
  ov_wrap dut(.clk(clk), .rst(rst), .in_a(f_a), .in_b(f_b), .r_r(o_r));
  always #5 clk = ~clk;
  initial begin
    clk = 0; rst = 1; t = 0; errors = 0;
    m_a[0] = 16'sd25600;
    m_a[1] = 16'sd25600;
    m_a[2] = 16'sd25600;
    m_a[3] = 16'sd25600;
    m_b[0] = 16'sd25600;
    m_b[1] = 16'sd25600;
    m_b[2] = 16'sd25600;
    m_b[3] = 16'sd25600;
    e_r[0] = -16'sd3584;
    e_r[1] = -16'sd3584;
    e_r[2] = -16'sd3584;
    e_r[3] = -16'sd3584;
    #12 rst = 0;
  end
  always @(negedge clk) if (!rst) begin
      if (o_r !== e_r[t]) begin errors = errors + 1; if (errors < 5) $display("MISMATCH r at step %0d: got %0d want %0d", t, o_r, e_r[t]); end
      if ((t & 63) == 0) $display("STEP %0d: r=%0d", t, o_r);
    t = t + 1;
    if (t == 4) begin
      if (errors == 0) $display("RTL OK: %0d steps bit-exact", t);
      else $display("RTL FAIL: %0d errors", errors);
      $finish;
    end
  end
endmodule
