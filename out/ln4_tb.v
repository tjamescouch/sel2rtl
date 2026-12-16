module tb;
  reg clk, rst, start;
  reg signed [31:0] x0, x1, x2, x3;
  wire signed [31:0] out0, out1, out2, out3;
  wire done;
  reg [31:0] sample;

  ln4 dut(.clk(clk), .rst(rst), .start(start),
    .x0(x0), .x1(x1), .x2(x2), .x3(x3),
    .out0(out0), .out1(out1), .out2(out2), .out3(out3), .done(done));

  always #1 clk = ~clk;

  initial begin
    clk = 0; rst = 1; start = 0; sample = 0;
    x0 = 0; x1 = 0; x2 = 0; x3 = 0;
    #2 rst = 0;
    x0 = 32'sd1024; x1 = -32'sd2662; x2 = 32'sd1638; x3 = 32'sd410; start = 1;
    #2 start = 0;
    #44 $display("SAMPLE %0d: o0=%0d o1=%0d o2=%0d o3=%0d done=%0d", sample, out0, out1, out2, out3, done);
    sample = sample + 1;
    x0 = 32'sd4096; x1 = 32'sd4096; x2 = 32'sd4096; x3 = -32'sd4096; start = 1;
    #2 start = 0;
    #44 $display("SAMPLE %0d: o0=%0d o1=%0d o2=%0d o3=%0d done=%0d", sample, out0, out1, out2, out3, done);
    sample = sample + 1;
    x0 = -32'sd20; x1 = 32'sd41; x2 = 32'sd0; x3 = 32'sd20; start = 1;
    #2 start = 0;
    #44 $display("SAMPLE %0d: o0=%0d o1=%0d o2=%0d o3=%0d done=%0d", sample, out0, out1, out2, out3, done);
    sample = sample + 1;
    x0 = 32'sd2048; x1 = 32'sd2048; x2 = 32'sd2048; x3 = 32'sd2048; start = 1;
    #2 start = 0;
    #44 $display("SAMPLE %0d: o0=%0d o1=%0d o2=%0d o3=%0d done=%0d", sample, out0, out1, out2, out3, done);
    sample = sample + 1;
    x0 = 32'sd14; x1 = 32'sd15; x2 = 32'sd14; x3 = 32'sd15; start = 1;
    #2 start = 0;
    #44 $display("SAMPLE %0d: o0=%0d o1=%0d o2=%0d o3=%0d done=%0d", sample, out0, out1, out2, out3, done);
    sample = sample + 1;
    x0 = -32'sd3891; x1 = 32'sd3891; x2 = -32'sd3891; x3 = 32'sd3891; start = 1;
    #2 start = 0;
    #44 $display("SAMPLE %0d: o0=%0d o1=%0d o2=%0d o3=%0d done=%0d", sample, out0, out1, out2, out3, done);
    sample = sample + 1;
    #2 $finish;
  end
endmodule
