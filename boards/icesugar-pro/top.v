// iCESugar-Pro top for the transformer block slice compiles from
// examples/slice/block4.sel (out/block4_s.v): UART in, UART out, one
// inference per packet.
//
// Protocol over the iCELink CDC serial port, 115200 8N1:
//   host -> fpga: 64 bytes = 16 little-endian int32 words, Q7.13
//                 (x0_0 x0_1 x0_2 x0_3 x1_0 ... x3_3)
//   fpga -> host: 16 bytes = 4 little-endian int32 words, Q7.13
//                 (pred0 pred1 pred2 pred3)
//
// LEDs (active low): blue = computing, green = answer sent, red = receiving.
// The reset button (L14, active low) restarts the packet state machine.

module top(
  input clk25,
  input btn_n,
  input uart_rx_i,
  output uart_tx_o,
  output led_r_n,
  output led_g_n,
  output led_b_n
);
  parameter DIV = 217;   // 25 MHz / 115200

  // Reset for 15 clocks after configuration, then whenever the button is
  // down. Without the first, nothing starts until someone presses it.
  reg [3:0] por;
  reg btn_meta, btn_s;
  initial por = 0;
  always @(posedge clk25) begin
    btn_meta <= btn_n; btn_s <= btn_meta;
    if (por != 15) por <= por + 1;
  end
  wire rst = (por != 15) | ~btn_s;

  wire [7:0] rxd;
  wire rxv;
  uart_rx #(.DIV(DIV)) rx0 (.clk(clk25), .rst(rst), .rx(uart_rx_i), .data(rxd), .valid(rxv));

  reg [7:0] txd;
  reg txsend;
  wire txbusy;
  uart_tx #(.DIV(DIV)) tx0 (.clk(clk25), .rst(rst), .data(txd), .send(txsend), .tx(uart_tx_o), .busy(txbusy));

  reg signed [31:0] x0_0, x0_1, x0_2, x0_3;
  reg signed [31:0] x1_0, x1_1, x1_2, x1_3;
  reg signed [31:0] x2_0, x2_1, x2_2, x2_3;
  reg signed [31:0] x3_0, x3_1, x3_2, x3_3;
  reg start;
  wire signed [19:0] p0, p1, p2, p3;
  wire signed [31:0] pred0 = p0, pred1 = p1, pred2 = p2, pred3 = p3;
  wire done;
  // the x registers hold still until done: they load only in state 0
  block4_s core(.clk(clk25), .rst(rst), .start(start), .done(done),
    .in_xs__0(x0_0[19:0]), .in_xs__1(x0_1[19:0]), .in_xs__2(x0_2[19:0]), .in_xs__3(x0_3[19:0]),
    .in_xs__4(x1_0[19:0]), .in_xs__5(x1_1[19:0]), .in_xs__6(x1_2[19:0]), .in_xs__7(x1_3[19:0]),
    .in_xs__8(x2_0[19:0]), .in_xs__9(x2_1[19:0]), .in_xs__10(x2_2[19:0]), .in_xs__11(x2_3[19:0]),
    .in_xs__12(x3_0[19:0]), .in_xs__13(x3_1[19:0]), .in_xs__14(x3_2[19:0]), .in_xs__15(x3_3[19:0]),
    .r_y__0(p0), .r_y__1(p1), .r_y__2(p2), .r_y__3(p3));

  reg [2:0] state;      // 0 receive, 1 run, 2 wait done, 3 send, 4 sent
  reg [1:0] lane;       // byte lane within the assembling word
  reg [4:0] widx;       // word index 0..15 in, 0..3 out
  reg [31:0] word;
  reg [31:0] outw;
  reg [1:0] olane;

  always @(posedge clk25) begin
    if (rst) begin
      state <= 0; lane <= 0; widx <= 0; word <= 0; start <= 0;
      txsend <= 0; txd <= 0; outw <= 0; olane <= 0;
      x0_0 <= 0; x0_1 <= 0; x0_2 <= 0; x0_3 <= 0;
      x1_0 <= 0; x1_1 <= 0; x1_2 <= 0; x1_3 <= 0;
      x2_0 <= 0; x2_1 <= 0; x2_2 <= 0; x2_3 <= 0;
      x3_0 <= 0; x3_1 <= 0; x3_2 <= 0; x3_3 <= 0;
    end else begin
      start <= 0;
      txsend <= 0;
      if (state == 0) begin
        if (rxv) begin
          if (lane == 3) begin
            lane <= 0;
            case (widx)
              0:  x0_0 <= {rxd, word[31:8]};
              1:  x0_1 <= {rxd, word[31:8]};
              2:  x0_2 <= {rxd, word[31:8]};
              3:  x0_3 <= {rxd, word[31:8]};
              4:  x1_0 <= {rxd, word[31:8]};
              5:  x1_1 <= {rxd, word[31:8]};
              6:  x1_2 <= {rxd, word[31:8]};
              7:  x1_3 <= {rxd, word[31:8]};
              8:  x2_0 <= {rxd, word[31:8]};
              9:  x2_1 <= {rxd, word[31:8]};
              10: x2_2 <= {rxd, word[31:8]};
              11: x2_3 <= {rxd, word[31:8]};
              12: x3_0 <= {rxd, word[31:8]};
              13: x3_1 <= {rxd, word[31:8]};
              14: x3_2 <= {rxd, word[31:8]};
              15: x3_3 <= {rxd, word[31:8]};
            endcase
            if (widx == 15) begin
              widx <= 0;
              state <= 1;
            end else widx <= widx + 1;
          end else begin
            word <= {rxd, word[31:8]};
            lane <= lane + 1;
          end
        end
      end else if (state == 1) begin
        start <= 1;
        state <= 2;
      end else if (state == 2) begin
        start <= 0;  // a one-clock pulse; so is done
        if (done && !start) begin
          state <= 3;
          widx <= 0; olane <= 0;
          outw <= pred0;
        end
      end else if (state == 3) begin
        if (txbusy == 0 && txsend == 0) begin
          txd <= outw[7:0];
          txsend <= 1;
          outw <= {8'b0, outw[31:8]};
          if (olane == 3) begin
            olane <= 0;
            if (widx == 3) state <= 4;
            else begin
              widx <= widx + 1;
              case (widx)
                0: outw <= pred1;
                1: outw <= pred2;
                2: outw <= pred3;
              endcase
            end
          end else olane <= olane + 1;
        end
      end
      // state 4: answer sent; a new packet starts on the next byte
      if (state == 4 && rxv) begin
        state <= 0;
        word <= {rxd, 24'b0};
        lane <= 1;
        widx <= 0;
      end
    end
  end

  assign led_b_n = ~(state == 1 || state == 2);
  assign led_g_n = ~(state == 4);
  assign led_r_n = ~(state == 0);
endmodule
