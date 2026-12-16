module tb;
  reg clk, rst, start;
  reg signed [31:0] x0;
  reg signed [31:0] x1;
  wire signed [31:0] y0;
  wire signed [31:0] y1;
  wire [31:0] pred;
  wire done;
  reg [31:0] sample;

  mlp_seq dut(.clk(clk), .rst(rst), .start(start),
    .x0(x0),
    .x1(x1),
    .y0(y0),
    .y1(y1),
    .pred(pred), .done(done));

  always #1 clk = ~clk;

  initial begin
    clk = 0; rst = 1; start = 0; sample = 0;
    x0 = 32'sd0;
    x1 = 32'sd0;
    #2 rst = 0;
    x0 = 32'sd192; x1 = 32'sd192; start = 1;
    #2 start = 0;
    #40 $display("SAMPLE %0d: pred=%0d y0=%0d y1=%0d done=%0d", sample, pred, y0, y1, done);
    sample = sample + 1;
    x0 = -32'sd192; x1 = -32'sd192; start = 1;
    #2 start = 0;
    #40 $display("SAMPLE %0d: pred=%0d y0=%0d y1=%0d done=%0d", sample, pred, y0, y1, done);
    sample = sample + 1;
    x0 = 32'sd192; x1 = -32'sd192; start = 1;
    #2 start = 0;
    #40 $display("SAMPLE %0d: pred=%0d y0=%0d y1=%0d done=%0d", sample, pred, y0, y1, done);
    sample = sample + 1;
    x0 = -32'sd192; x1 = 32'sd192; start = 1;
    #2 start = 0;
    #40 $display("SAMPLE %0d: pred=%0d y0=%0d y1=%0d done=%0d", sample, pred, y0, y1, done);
    sample = sample + 1;
    x0 = 32'sd102; x1 = 32'sd154; start = 1;
    #2 start = 0;
    #40 $display("SAMPLE %0d: pred=%0d y0=%0d y1=%0d done=%0d", sample, pred, y0, y1, done);
    sample = sample + 1;
    x0 = -32'sd128; x1 = 32'sd90; start = 1;
    #2 start = 0;
    #40 $display("SAMPLE %0d: pred=%0d y0=%0d y1=%0d done=%0d", sample, pred, y0, y1, done);
    sample = sample + 1;
    #2 $finish;
  end
endmodule
