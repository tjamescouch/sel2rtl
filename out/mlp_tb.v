module tb;
  reg clk, rst, valid_in;
  reg signed [31:0] x0;
  reg signed [31:0] x1;
  wire signed [31:0] y0;
  wire signed [31:0] y1;
  wire [31:0] pred;
  wire valid_out;

  mlp_infer dut(
    .clk(clk), .rst(rst), .valid_in(valid_in),
    .x0(x0),
    .x1(x1),
    .y0(y0),
    .y1(y1),
    .pred(pred), .valid_out(valid_out)
  );

  always #1 clk = ~clk;

  initial begin
    clk = 0; rst = 1; valid_in = 0;
    x0 = 32'sd0;
    x1 = 32'sd0;
    #2 rst = 0; valid_in = 1;
    x0 = 32'sd192; x1 = 32'sd192;
    #2 $display("SAMPLE 0: pred=%0d y0=%0d y1=%0d", pred, y0, y1);
    x0 = -32'sd192; x1 = -32'sd192;
    #2 $display("SAMPLE 1: pred=%0d y0=%0d y1=%0d", pred, y0, y1);
    x0 = 32'sd192; x1 = -32'sd192;
    #2 $display("SAMPLE 2: pred=%0d y0=%0d y1=%0d", pred, y0, y1);
    x0 = -32'sd192; x1 = 32'sd192;
    #2 $display("SAMPLE 3: pred=%0d y0=%0d y1=%0d", pred, y0, y1);
    x0 = 32'sd102; x1 = 32'sd154;
    #2 $display("SAMPLE 4: pred=%0d y0=%0d y1=%0d", pred, y0, y1);
    x0 = -32'sd128; x1 = 32'sd90;
    #2 $display("SAMPLE 5: pred=%0d y0=%0d y1=%0d", pred, y0, y1);
    valid_in = 0;
    #2 $finish;
  end
endmodule
