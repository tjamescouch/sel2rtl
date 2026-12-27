// 8N1 UART, one sample per baud tick at mid-bit. DIV = clk / baud
// (25 MHz / 115200 = 217; the testbench overrides it to 4). Written in
// the sel2rtl synthesizable subset: @(posedge) FSMs, nonblocking assigns.

module uart_rx(
  input clk,
  input rst,
  input rx,
  output reg [7:0] data,
  output reg valid
);
  parameter DIV = 217;
  reg [1:0] state;      // 0 idle, 1 start, 2 bits, 3 stop
  reg [15:0] cnt;
  reg [2:0] bitn;
  reg [7:0] shift;
  // rx is asynchronous to clk: two flops before any logic reads it
  reg rx_meta, rx_s;
  always @(posedge clk) begin
    if (rst) begin
      rx_meta <= 1; rx_s <= 1;
      state <= 0; cnt <= 0; bitn <= 0; valid <= 0; data <= 0; shift <= 0;
    end else begin
      rx_meta <= rx; rx_s <= rx_meta;
      valid <= 0;
      if (state == 0) begin
        cnt <= 0; bitn <= 0;
        if (rx_s == 0) state <= 1;
      end else if (state == 1) begin
        // half a bit in: confirm the start bit, align to mid-bit
        if (cnt == (DIV / 2)) begin
          cnt <= 0;
          if (rx_s == 0) state <= 2; else state <= 0;
        end else cnt <= cnt + 1;
      end else if (state == 2) begin
        if (cnt == DIV - 1) begin
          cnt <= 0;
          shift <= {rx_s, shift[7:1]};
          if (bitn == 7) state <= 3; else bitn <= bitn + 1;
        end else cnt <= cnt + 1;
      end else begin
        if (cnt == DIV - 1) begin
          cnt <= 0; state <= 0; data <= shift; valid <= 1;
        end else cnt <= cnt + 1;
      end
    end
  end
endmodule

module uart_tx(
  input clk,
  input rst,
  input [7:0] data,
  input send,
  output reg tx,
  output reg busy
);
  parameter DIV = 217;
  reg [15:0] cnt;
  reg [3:0] bitn;
  reg [9:0] shift;      // {stop, data[7:0], start}
  always @(posedge clk) begin
    if (rst) begin
      tx <= 1; busy <= 0; cnt <= 0; bitn <= 0; shift <= 0;
    end else if (busy == 0) begin
      if (send) begin
        shift <= {1'b1, data, 1'b0};
        busy <= 1; cnt <= 0; bitn <= 0;
      end
    end else begin
      if (cnt == DIV - 1) begin
        cnt <= 0;
        tx <= shift[0];
        shift <= {1'b1, shift[9:1]};
        if (bitn == 9) busy <= 0; else bitn <= bitn + 1;
      end else cnt <= cnt + 1;
    end
  end
endmodule
