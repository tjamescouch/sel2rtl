// Grid prices on the iCESugar-Pro: one of the three slice builds
// (dispatch14, lmp5, lmp14) behind the serial port. This file is pins,
// reset and framing; the arithmetic is in out/<core>.v.
//
// Protocol, 115200 8N1, little-endian 32-bit words:
//   host -> fpga  d0 n0 d1 n1      16 bytes
//   fpga -> host  lam r1 r2 r3 r4  20 bytes
// Each packet resets the core, holds its load input at d0 for n0 clocks and
// at d1 for the next n1, then answers with the registers as they stand. One
// clock is one step of the .sel program, so the answer is its step n0 + n1.
// The r words are the core's other registers in port order, 0 where it has none.
//
// A packet that stops part way is dropped after 2^IDLE clocks of silence.
// LEDs (active low): red = waiting, blue = stepping, green = answered.

module prices(
  input clk25,
  input btn_n,
  input uart_rx_i,
  output uart_tx_o,
  output led_r_n,
  output led_g_n,
  output led_b_n
);
  parameter CORE = 5;     // 5: lmp5, 14: lmp14, 1: dispatch14
  parameter PLL = 1;      // 0 in simulation: the clock pin drives the logic
  parameter DIV = 87;     // 10 MHz / 115200
  parameter IDLE = 20;    // 0.1 s at 10 MHz

  wire clk, locked;
  generate
    if (PLL) begin : g_pll
      pll10 pll(.clk25(clk25), .clk(clk), .locked(locked));   // pll.v
    end else begin : g_sim
      assign clk = clk25;
      assign locked = 1'b1;
    end
  endgenerate

  // the button, the lock and the serial line belong to no clock of ours
  reg [1:0] rst_s, rx_s;
  always @(posedge clk) begin
    rst_s <= {rst_s[0], ~btn_n | ~locked};
    rx_s <= {rx_s[0], uart_rx_i};
  end
  wire rst = rst_s[1];

  wire [7:0] rxd;
  wire rxv;
  uart_rx #(.DIV(DIV)) rx0 (.clk(clk), .rst(rst), .rx(rx_s[1]), .data(rxd), .valid(rxv));
  reg txsend;
  wire txbusy;
  reg [159:0] answer;
  uart_tx #(.DIV(DIV)) tx0 (.clk(clk), .rst(rst), .data(answer[7:0]), .send(txsend), .tx(uart_tx_o), .busy(txbusy));

  reg [127:0] packet;     // n1 d1 n0 d0, the first byte lowest
  reg [1:0] state;        // 0 receive, 1 step at d0, 2 step at d1, 3 answer
  reg [4:0] count;        // bytes in, then bytes out
  reg [31:0] left;        // steps still to take at this load
  reg [IDLE:0] quiet;
  reg answered;

  // the core is held in reset except while it is stepping
  wire core_rst = ~(state == 1 || state == 2);
  wire signed [23:0] load = (state == 1) ? packet[23:0] : packet[87:64];
  wire signed [23:0] r0, r1, r2, r3, r4;
  generate
    if (CORE == 5) begin : g_lmp5
      lmp5 core(.clk(clk), .rst(core_rst), .in_dload(load), .r_lam(r0),
        .r_mup__0(r1), .r_mup__1(r2), .r_mum__0(r3), .r_mum__1(r4));
    end else if (CORE == 14) begin : g_lmp14
      lmp14 core(.clk(clk), .rst(core_rst), .in_dload(load), .r_lam(r0),
        .r_mup__0(r1), .r_mum__0(r2));
      assign r3 = 24'sd0;
      assign r4 = 24'sd0;
    end else begin : g_dispatch14
      dispatch14 core(.clk(clk), .rst(core_rst), .in_dload(load), .r_lam(r0));
      assign r1 = 24'sd0;
      assign r2 = 24'sd0;
      assign r3 = 24'sd0;
      assign r4 = 24'sd0;
    end
  endgenerate

  always @(posedge clk) begin
    if (rst) begin
      state <= 0; count <= 0; left <= 0; quiet <= 0; answered <= 0;
      packet <= 0; answer <= 0; txsend <= 0;
    end else begin
      txsend <= 0;
      if (state == 0) begin
        if (rxv) begin
          packet <= {rxd, packet[127:8]};
          quiet <= 0;
          answered <= 0;
          if (count == 15) begin
            // this byte is the top of n1; n0 sits 8 bits above its place
            count <= 0;
            left <= packet[71:40];
            state <= (packet[71:40] == 0) ? 2 : 1;
            if (packet[71:40] == 0) left <= {rxd, packet[127:104]};
          end else count <= count + 1;
        end else if (count != 0) begin
          quiet <= quiet + 1;
          if (quiet[IDLE]) count <= 0;
        end
      end else if (state == 1) begin
        left <= left - 1;
        if (left == 1) begin
          state <= 2;
          left <= packet[127:96];
        end
      end else if (state == 2) begin
        left <= left - 1;
        if (left == 0) begin
          // the registers hold step n0 + n1 now; the core steps once more
          // on this edge and goes back into reset on the next
          answer <= {{8{r4[23]}}, r4, {8{r3[23]}}, r3, {8{r2[23]}}, r2,
                     {8{r1[23]}}, r1, {8{r0[23]}}, r0};
          count <= 0;
          state <= 3;
          txsend <= 1;
        end
      end else begin
        if (txbusy == 0 && txsend == 0) begin
          if (count == 19) begin
            count <= 0;
            quiet <= 0;
            answered <= 1;
            state <= 0;
          end else begin
            count <= count + 1;
            answer <= {8'b0, answer[159:8]};
            txsend <= 1;
          end
        end
      end
    end
  end

  assign led_r_n = ~(state == 0 && !answered);
  assign led_g_n = ~(state == 0 && answered);
  assign led_b_n = ~(state == 1 || state == 2);
endmodule
