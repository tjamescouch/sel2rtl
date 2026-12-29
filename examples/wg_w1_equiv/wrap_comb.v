module gate (input wire [191:0] x_in, output wire [383:0] y_out);
  wg_w1_bitpar_p4_48x96_u60 dut (.clk(1'b0), .x_in(x_in), .y_out(y_out));
endmodule
