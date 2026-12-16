module tb;
  reg clk, rst, start;
  reg signed [31:0] x0_0;
  reg signed [31:0] x0_1;
  reg signed [31:0] x1_0;
  reg signed [31:0] x1_1;
  reg signed [31:0] x2_0;
  reg signed [31:0] x2_1;
  reg signed [31:0] x3_0;
  reg signed [31:0] x3_1;
  wire signed [31:0] out;
  wire done;
  reg [31:0] sample;

  attn_head dut(.clk(clk), .rst(rst), .start(start),
    .x0_0(x0_0),
    .x0_1(x0_1),
    .x1_0(x1_0),
    .x1_1(x1_1),
    .x2_0(x2_0),
    .x2_1(x2_1),
    .x3_0(x3_0),
    .x3_1(x3_1),
    .out(out), .done(done));

  always #1 clk = ~clk;

  initial begin
    clk = 0; rst = 1; start = 0; sample = 0;
    x0_0 = 0; x0_1 = 0; x1_0 = 0; x1_1 = 0; x2_0 = 0; x2_1 = 0; x3_0 = 0; x3_1 = 0;
    #2 rst = 0;
    x0_0 = -32'sd1478; x0_1 = -32'sd1701; x1_0 = -32'sd869; x1_1 = -32'sd786; x2_0 = -32'sd975; x2_1 = -32'sd687; x3_0 = 32'sd1681; x3_1 = 32'sd1469; start = 1;
    #2 start = 0;
    #92 $display("SAMPLE %0d: out=%0d done=%0d", sample, out, done);
    sample = sample + 1;
    x0_0 = -32'sd975; x0_1 = -32'sd1942; x1_0 = 32'sd1371; x1_1 = -32'sd1473; x2_0 = 32'sd1947; x2_1 = 32'sd1508; x3_0 = -32'sd793; x3_1 = -32'sd278; start = 1;
    #2 start = 0;
    #92 $display("SAMPLE %0d: out=%0d done=%0d", sample, out, done);
    sample = sample + 1;
    x0_0 = 32'sd18; x0_1 = 32'sd1515; x1_0 = -32'sd1922; x1_1 = -32'sd337; x2_0 = -32'sd1596; x2_1 = 32'sd1122; x3_0 = -32'sd1831; x3_1 = 32'sd910; start = 1;
    #2 start = 0;
    #92 $display("SAMPLE %0d: out=%0d done=%0d", sample, out, done);
    sample = sample + 1;
    x0_0 = 32'sd1184; x0_1 = -32'sd1048; x1_0 = 32'sd1297; x1_1 = -32'sd804; x2_0 = -32'sd527; x2_1 = -32'sd730; x3_0 = 32'sd1028; x3_1 = 32'sd1365; start = 1;
    #2 start = 0;
    #92 $display("SAMPLE %0d: out=%0d done=%0d", sample, out, done);
    sample = sample + 1;
    x0_0 = 32'sd304; x0_1 = 32'sd139; x1_0 = 32'sd1974; x1_1 = -32'sd773; x2_0 = 32'sd1219; x2_1 = -32'sd1094; x3_0 = -32'sd108; x3_1 = -32'sd461; start = 1;
    #2 start = 0;
    #92 $display("SAMPLE %0d: out=%0d done=%0d", sample, out, done);
    sample = sample + 1;
    x0_0 = -32'sd1326; x0_1 = -32'sd1478; x1_0 = 32'sd627; x1_1 = 32'sd936; x2_0 = -32'sd1988; x2_1 = -32'sd66; x3_0 = 32'sd453; x3_1 = -32'sd1; start = 1;
    #2 start = 0;
    #92 $display("SAMPLE %0d: out=%0d done=%0d", sample, out, done);
    sample = sample + 1;
    x0_0 = -32'sd513; x0_1 = -32'sd1554; x1_0 = -32'sd1279; x1_1 = -32'sd1835; x2_0 = -32'sd1546; x2_1 = 32'sd1518; x3_0 = -32'sd1558; x3_1 = -32'sd1062; start = 1;
    #2 start = 0;
    #92 $display("SAMPLE %0d: out=%0d done=%0d", sample, out, done);
    sample = sample + 1;
    x0_0 = -32'sd549; x0_1 = -32'sd794; x1_0 = -32'sd1276; x1_1 = -32'sd1895; x2_0 = -32'sd1091; x2_1 = 32'sd94; x3_0 = -32'sd1974; x3_1 = -32'sd745; start = 1;
    #2 start = 0;
    #92 $display("SAMPLE %0d: out=%0d done=%0d", sample, out, done);
    sample = sample + 1;
    #2 $finish;
  end
endmodule
