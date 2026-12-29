// Separate VCD dumper module for Icarus Verilog (`make sim`), kept out of
// top_tb.v so owaveform's grammar parses top_tb.v cleanly without `ifdef.
module vcd_dump;
  initial begin
    $dumpfile("silicon_sim.vcd");
    $dumpvars(1, top_tb);
    $dumpvars(1, top_tb.dut);
  end
endmodule

