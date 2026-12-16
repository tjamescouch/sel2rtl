module tb;
  reg clk, rst, start;
  reg signed [31:0] x0_0;
  reg signed [31:0] x0_1;
  reg signed [31:0] x0_2;
  reg signed [31:0] x0_3;
  reg signed [31:0] x1_0;
  reg signed [31:0] x1_1;
  reg signed [31:0] x1_2;
  reg signed [31:0] x1_3;
  reg signed [31:0] x2_0;
  reg signed [31:0] x2_1;
  reg signed [31:0] x2_2;
  reg signed [31:0] x2_3;
  reg signed [31:0] x3_0;
  reg signed [31:0] x3_1;
  reg signed [31:0] x3_2;
  reg signed [31:0] x3_3;
  wire signed [31:0] out0;
  wire signed [31:0] out1;
  wire signed [31:0] out2;
  wire signed [31:0] out3;
  wire done;
  reg [31:0] sample;

  pair_attn dut(.clk(clk), .rst(rst), .start(start),
    .x0_0(x0_0),
    .x0_1(x0_1),
    .x0_2(x0_2),
    .x0_3(x0_3),
    .x1_0(x1_0),
    .x1_1(x1_1),
    .x1_2(x1_2),
    .x1_3(x1_3),
    .x2_0(x2_0),
    .x2_1(x2_1),
    .x2_2(x2_2),
    .x2_3(x2_3),
    .x3_0(x3_0),
    .x3_1(x3_1),
    .x3_2(x3_2),
    .x3_3(x3_3),
    .out0(out0),
    .out1(out1),
    .out2(out2),
    .out3(out3),
    .done(done));

  always #1 clk = ~clk;

  initial begin
    clk = 0; rst = 1; start = 0; sample = 0;
    x0_0 = 0; x0_1 = 0; x0_2 = 0; x0_3 = 0; x1_0 = 0; x1_1 = 0; x1_2 = 0; x1_3 = 0; x2_0 = 0; x2_1 = 0; x2_2 = 0; x2_3 = 0; x3_0 = 0; x3_1 = 0; x3_2 = 0; x3_3 = 0;
    #2 rst = 0;
    x0_0 = 32'sd1965; x0_1 = 32'sd1885; x0_2 = 32'sd2048; x0_3 = 32'sd1328; x1_0 = -32'sd1965; x1_1 = 32'sd1885; x1_2 = 32'sd2048; x1_3 = -32'sd1172; x2_0 = 32'sd1658; x2_1 = 32'sd1342; x2_2 = 32'sd2048; x2_3 = 32'sd989; x3_0 = -32'sd1658; x3_1 = 32'sd1342; x3_2 = 32'sd2048; x3_3 = 32'sd532; start = 1;
    #2 start = 0;
    #344 $display("SAMPLE %0d: o0=%0d o1=%0d o2=%0d o3=%0d done=%0d", sample, out0, out1, out2, out3, done);
    sample = sample + 1;
    x0_0 = 32'sd885; x0_1 = 32'sd383; x0_2 = 32'sd2048; x0_3 = 32'sd1751; x1_0 = 32'sd1193; x1_1 = 32'sd694; x1_2 = 32'sd2048; x1_3 = -32'sd1098; x2_0 = -32'sd885; x2_1 = 32'sd383; x2_2 = 32'sd2048; x2_3 = 32'sd1225; x3_0 = -32'sd1193; x3_1 = 32'sd694; x3_2 = 32'sd2048; x3_3 = 32'sd74; start = 1;
    #2 start = 0;
    #344 $display("SAMPLE %0d: o0=%0d o1=%0d o2=%0d o3=%0d done=%0d", sample, out0, out1, out2, out3, done);
    sample = sample + 1;
    x0_0 = 32'sd1827; x0_1 = 32'sd1629; x0_2 = 32'sd2048; x0_3 = -32'sd1100; x1_0 = -32'sd1827; x1_1 = 32'sd1629; x1_2 = 32'sd2048; x1_3 = -32'sd1368; x2_0 = 32'sd1090; x2_1 = 32'sd580; x2_2 = 32'sd2048; x2_3 = -32'sd9; x3_0 = -32'sd1090; x3_1 = 32'sd580; x3_2 = 32'sd2048; x3_3 = 32'sd339; start = 1;
    #2 start = 0;
    #344 $display("SAMPLE %0d: o0=%0d o1=%0d o2=%0d o3=%0d done=%0d", sample, out0, out1, out2, out3, done);
    sample = sample + 1;
    x0_0 = 32'sd1913; x0_1 = 32'sd1786; x0_2 = 32'sd2048; x0_3 = -32'sd1293; x1_0 = -32'sd1913; x1_1 = 32'sd1786; x1_2 = 32'sd2048; x1_3 = -32'sd1987; x2_0 = -32'sd1046; x2_1 = 32'sd534; x2_2 = 32'sd2048; x2_3 = -32'sd118; x3_0 = 32'sd1046; x3_1 = 32'sd534; x3_2 = 32'sd2048; x3_3 = 32'sd935; start = 1;
    #2 start = 0;
    #344 $display("SAMPLE %0d: o0=%0d o1=%0d o2=%0d o3=%0d done=%0d", sample, out0, out1, out2, out3, done);
    sample = sample + 1;
    x0_0 = 32'sd1035; x0_1 = 32'sd523; x0_2 = 32'sd2048; x0_3 = 32'sd1715; x1_0 = -32'sd1035; x1_1 = 32'sd523; x1_2 = 32'sd2048; x1_3 = 32'sd514; x2_0 = -32'sd1450; x2_1 = 32'sd1026; x2_2 = 32'sd2048; x2_3 = 32'sd1709; x3_0 = 32'sd1450; x3_1 = 32'sd1026; x3_2 = 32'sd2048; x3_3 = 32'sd1494; start = 1;
    #2 start = 0;
    #344 $display("SAMPLE %0d: o0=%0d o1=%0d o2=%0d o3=%0d done=%0d", sample, out0, out1, out2, out3, done);
    sample = sample + 1;
    x0_0 = 32'sd1120; x0_1 = 32'sd613; x0_2 = 32'sd2048; x0_3 = -32'sd1154; x1_0 = -32'sd1817; x1_1 = 32'sd1612; x1_2 = 32'sd2048; x1_3 = 32'sd1500; x2_0 = -32'sd1120; x2_1 = 32'sd613; x2_2 = 32'sd2048; x2_3 = 32'sd945; x3_0 = 32'sd1817; x3_1 = 32'sd1612; x3_2 = 32'sd2048; x3_3 = -32'sd910; start = 1;
    #2 start = 0;
    #344 $display("SAMPLE %0d: o0=%0d o1=%0d o2=%0d o3=%0d done=%0d", sample, out0, out1, out2, out3, done);
    sample = sample + 1;
    #2 $finish;
  end
endmodule
