// Spin-glass annealer on the iCESugar-Pro (ECP5 LFE5U-25F, CABGA256).
// Wraps out/annealer/rtl/annealer4.v, compiled by sel2rtl from
// examples/annealer/annealer.sel (4 x 4 torus, seed 1, exact ground state -22).
//
// Autonomous + Interactive UART protocol (115200 8N1 over iCELink CDC serial):
//   - On power-on or onboard button L14 (btn_n), runs an initial 257-step
//     cooling sweep (step 0 init + 16 temperature levels x 8 sweeps x 2 phases)
//     slowed visibly (~0.27 s) so the physical RGB LED transitions from
//     Blue (annealing hot -> cold) to Solid Green (exact ground state -22!).
//   - Host -> FPGA (1 byte):
//       'A' (0x41) : reset core to deterministic seed=7 and run the exact
//                    257-step cooling sweep matching check.py rtl / model.py.
//       'N' (0x4E) : continue RNG from current state for a fresh independent
//                    257-step cooling run.
//   - FPGA -> Host (771 bytes = 257 steps x 3 bytes):
//       per step t in 0..256: {spins[7:0], spins[15:8], signed_energy[7:0]}
//
// LEDs (active low):
//   Blue  = annealing sweep in progress (hot -> cold)
//   Green = sweep finished at exact ground state (energy == -22)
//   Red   = sweep finished above ground state (excited / metastable)

module top(
  input clk25,
  input btn_n,
  input uart_rx_i,
  output uart_tx_o,
  output led_r_n,
  output led_g_n,
  output led_b_n
);
  parameter DIV = 217;         // 25 MHz / 115200 (overridden in testbench)
  parameter BOOT_WAIT = 26214; // ~1.05 ms per step on boot/button (~0.27 s blue -> green)

  // Power-on reset (15 clocks) + synchronized active-low button L14
  reg [3:0] por;
  reg btn_meta, btn_s;
  initial por = 0;
  always @(posedge clk25) begin
    btn_meta <= btn_n;
    btn_s <= btn_meta;
    if (por != 15) por <= por + 1;
  end
  wire rst = (por != 15) | ~btn_s;

  wire [7:0] rxd;
  wire rxv;
  uart_rx #(.DIV(DIV)) rx0 (
    .clk(clk25), .rst(rst), .rx(uart_rx_i), .data(rxd), .valid(rxv)
  );

  reg [7:0] txd;
  reg txsend;
  wire txbusy;
  uart_tx #(.DIV(DIV)) tx0 (
    .clk(clk25), .rst(rst), .data(txd), .send(txsend), .tx(uart_tx_o), .busy(txbusy)
  );

  // FSM states:
  //   0 = core reset pulse (1 clock, loads deterministic RNG seed=7)
  //   1 = run 257 consecutive clocks of annealer4 (1 clock = 1 step of annealer.sel!),
  //       recording {spins[15:0], signed_energy[7:0]} at every step into snapshot RAM
  //       and pausing only after step 256 by driving in_odd = 2 (20'sd131072) in state 2/3
  //   2 = pace autonomous boot LED display (~0.27 s Blue -> Green) OR stream
  //       all 257 recorded snapshots (771 bytes) over 115200 8N1 UART
  //   3 = idle after sweep (LED Solid Green when final energy == -22, Red otherwise)
  reg [1:0] state;
  reg stream_en;        // 0 on autonomous boot/button sweep, 1 on UART trigger
  reg [8:0] step;       // 0..257 during state 1, 0..256 during state 2 readout
  reg [1:0] bidx;       // UART byte index 0..2 within each step's 3-byte record
  reg [15:0] wait_cnt;  // pacing counter during autonomous boot sweep

  reg [23:0] traj_mem [0:511];
  reg [23:0] snap_rd;
  reg signed [7:0] final_energy;

  // Cooling schedule matching examples/annealer/check.py rtl (table[::4], 8 sweeps/level):
  //   step == 0    : ini = 1.0, odd = 0, q2 = 0, q4 = 0
  //   step 1..256  : ini = 0, odd = ~step[0], level = (step - 1) >> 4
  //   step == 257  : core output holds step 256; freeze spins with odd = 2.0 (20'sd131072)
  wire [8:0] cstep = step - 9'd1;
  wire [3:0] level = cstep[7:4];
  reg signed [19:0] q2_rom;
  reg signed [19:0] q4_rom;
  always @(*) begin
    case (level)
      4'd0:  begin q2_rom = 20'sd26300; q4_rom = 20'sd20318; end
      4'd1:  begin q2_rom = 20'sd15923; q4_rom = 20'sd6120;  end
      4'd2:  begin q2_rom = 20'sd8729;  q4_rom = 20'sd1512;  end
      4'd3:  begin q2_rom = 20'sd4491;  q4_rom = 20'sd353;   end
      4'd4:  begin q2_rom = 20'sd2230;  q4_rom = 20'sd81;    end
      4'd5:  begin q2_rom = 20'sd1087;  q4_rom = 20'sd19;    end
      4'd6:  begin q2_rom = 20'sd525;   q4_rom = 20'sd4;     end
      4'd7:  begin q2_rom = 20'sd252;   q4_rom = 20'sd1;     end
      4'd8:  begin q2_rom = 20'sd121;   q4_rom = 20'sd0;     end
      4'd9:  begin q2_rom = 20'sd58;    q4_rom = 20'sd0;     end
      4'd10: begin q2_rom = 20'sd28;    q4_rom = 20'sd0;     end
      4'd11: begin q2_rom = 20'sd13;    q4_rom = 20'sd0;     end
      4'd12: begin q2_rom = 20'sd6;     q4_rom = 20'sd0;     end
      4'd13: begin q2_rom = 20'sd3;     q4_rom = 20'sd0;     end
      4'd14: begin q2_rom = 20'sd1;     q4_rom = 20'sd0;     end
      default: begin q2_rom = 20'sd1;   q4_rom = 20'sd0;     end
    endcase
  end

  wire active_step = (state == 2'd1) && (step <= 9'd256);
  wire is_init = (step == 9'd0);
  wire odd_bit = ~step[0];
  // When active_step is 0, in_ini = 0 and in_odd = 2.0 (20'sd131072), so neither
  // black == 0 nor black == 1 matches (black + odd == 1), freezing all 16 spins!
  wire signed [19:0] in_ini = (active_step && is_init) ? 20'sd65536 : 20'sd0;
  wire signed [19:0] in_odd = (!active_step) ? 20'sd131072 :
                              ((!is_init && odd_bit) ? 20'sd65536 : 20'sd0);
  wire signed [19:0] in_q2  = (active_step && !is_init) ? q2_rom : 20'sd0;
  wire signed [19:0] in_q4  = (active_step && !is_init) ? q4_rom : 20'sd0;
  wire core_rst = rst | (state == 2'd0);

  wire signed [19:0] s0,  s1,  s2,  s3;
  wire signed [19:0] s4,  s5,  s6,  s7;
  wire signed [19:0] s8,  s9,  s10, s11;
  wire signed [19:0] s12, s13, s14, s15;

  annealer4 core (
    .clk(clk25),
    .rst(core_rst),
    .in_ini(in_ini),
    .in_odd(in_odd),
    .in_q2(in_q2),
    .in_q4(in_q4),
    .r_s__0(s0),   .r_s__1(s1),   .r_s__2(s2),   .r_s__3(s3),
    .r_s__4(s4),   .r_s__5(s5),   .r_s__6(s6),   .r_s__7(s7),
    .r_s__8(s8),   .r_s__9(s9),   .r_s__10(s10), .r_s__11(s11),
    .r_s__12(s12), .r_s__13(s13), .r_s__14(s14), .r_s__15(s15)
  );

  wire [15:0] spins = {
    s15[16], s14[16], s13[16], s12[16],
    s11[16], s10[16], s9[16],  s8[16],
    s7[16],  s6[16],  s5[16],  s4[16],
    s3[16],  s2[16],  s1[16],  s0[16]
  };

  // Exact Ising energy E = 2 * unhappy - 32 for 4 x 4 instance(4, 1):
  //   jr = [0, 1, 1, 1,  1, 0, 0, 0,  0, 1, 0, 0,  1, 0, 1, 0]
  //   jd = [0, 0, 0, 1,  1, 0, 0, 1,  1, 1, 0, 1,  0, 0, 1, 1]
  wire [5:0] unhappy =
    // Right bonds (jr)
    {5'd0, spins[0]  ^ spins[1]  ^ 1'b0} +
    {5'd0, spins[1]  ^ spins[2]  ^ 1'b1} +
    {5'd0, spins[2]  ^ spins[3]  ^ 1'b1} +
    {5'd0, spins[3]  ^ spins[0]  ^ 1'b1} +
    {5'd0, spins[4]  ^ spins[5]  ^ 1'b1} +
    {5'd0, spins[5]  ^ spins[6]  ^ 1'b0} +
    {5'd0, spins[6]  ^ spins[7]  ^ 1'b0} +
    {5'd0, spins[7]  ^ spins[4]  ^ 1'b0} +
    {5'd0, spins[8]  ^ spins[9]  ^ 1'b0} +
    {5'd0, spins[9]  ^ spins[10] ^ 1'b1} +
    {5'd0, spins[10] ^ spins[11] ^ 1'b0} +
    {5'd0, spins[11] ^ spins[8]  ^ 1'b0} +
    {5'd0, spins[12] ^ spins[13] ^ 1'b1} +
    {5'd0, spins[13] ^ spins[14] ^ 1'b0} +
    {5'd0, spins[14] ^ spins[15] ^ 1'b1} +
    {5'd0, spins[15] ^ spins[12] ^ 1'b0} +
    // Down bonds (jd)
    {5'd0, spins[0]  ^ spins[4]  ^ 1'b0} +
    {5'd0, spins[1]  ^ spins[5]  ^ 1'b0} +
    {5'd0, spins[2]  ^ spins[6]  ^ 1'b0} +
    {5'd0, spins[3]  ^ spins[7]  ^ 1'b1} +
    {5'd0, spins[4]  ^ spins[8]  ^ 1'b1} +
    {5'd0, spins[5]  ^ spins[9]  ^ 1'b0} +
    {5'd0, spins[6]  ^ spins[10] ^ 1'b0} +
    {5'd0, spins[7]  ^ spins[11] ^ 1'b1} +
    {5'd0, spins[8]  ^ spins[12] ^ 1'b1} +
    {5'd0, spins[9]  ^ spins[13] ^ 1'b1} +
    {5'd0, spins[10] ^ spins[14] ^ 1'b0} +
    {5'd0, spins[11] ^ spins[15] ^ 1'b1} +
    {5'd0, spins[12] ^ spins[0]  ^ 1'b0} +
    {5'd0, spins[13] ^ spins[1]  ^ 1'b0} +
    {5'd0, spins[14] ^ spins[2]  ^ 1'b1} +
    {5'd0, spins[15] ^ spins[3]  ^ 1'b1};

  wire signed [7:0] energy = $signed({1'b0, unhappy, 1'b0}) - 8'sd32;
  wire [8:0] rec_idx = step - 9'd1;

  always @(posedge clk25) begin
    if (rst) begin
      state <= 2'd0;
      stream_en <= 1'b0;
      step <= 9'd0;
      bidx <= 2'd0;
      wait_cnt <= 16'd0;
      txd <= 8'd0;
      txsend <= 1'b0;
      snap_rd <= 24'd0;
      final_energy <= 8'sd0;
    end else begin
      txsend <= 1'b0;
      if (state == 2'd0) begin
        step <= 9'd0;
        bidx <= 2'd0;
        wait_cnt <= 16'd0;
        state <= 2'd1;
      end else if (state == 2'd1) begin
        // On clock edge step=0, core registers latch the result of step 0 (ini=1).
        // On clock edge step=k (1..257), core outputs hold result of step k-1!
        if (step != 9'd0) begin
          traj_mem[rec_idx] <= {energy, spins};
          if (step == 9'd1) snap_rd <= {energy, spins};
        end
        if (step == 9'd257) begin
          final_energy <= energy;
          step <= 9'd0;
          bidx <= 2'd0;
          wait_cnt <= 16'd0;
          state <= 2'd2;
        end else begin
          step <= step + 9'd1;
        end
      end else if (state == 2'd2) begin
        if (!stream_en) begin
          if (wait_cnt == BOOT_WAIT) begin
            wait_cnt <= 16'd0;
            if (step == 9'd256) state <= 2'd3;
            else step <= step + 9'd1;
          end else begin
            wait_cnt <= wait_cnt + 16'd1;
          end
        end else begin
          if (!txbusy && !txsend) begin
            txsend <= 1'b1;
            if (bidx == 2'd0) begin
              txd <= snap_rd[7:0];
              bidx <= 2'd1;
            end else if (bidx == 2'd1) begin
              txd <= snap_rd[15:8];
              bidx <= 2'd2;
            end else begin
              txd <= snap_rd[23:16];
              bidx <= 2'd0;
              if (step == 9'd256) begin
                state <= 2'd3;
              end else begin
                step <= step + 9'd1;
                snap_rd <= traj_mem[step + 9'd1];
              end
            end
          end
        end
      end else begin
        // Idle after sweep: trigger fresh 257-step UART-streamed run on any command byte.
        // 'R' / 'r' replays the most recent sweep without stepping RNG; 'N' / 'n'
        // continues from the live RNG state; 'A' (or any other byte) resets to seed=7.
        if (rxv) begin
          stream_en <= 1'b1;
          step <= 9'd0;
          bidx <= 2'd0;
          if (rxd == 8'h52 || rxd == 8'h72) begin
            snap_rd <= traj_mem[0];
            state <= 2'd2;
          end else if (rxd == 8'h4E || rxd == 8'h6E) begin
            state <= 2'd1;
          end else begin
            state <= 2'd0;
          end
        end
      end
    end
  end

  wire annealing = (state != 2'd3);
  wire at_ground = (final_energy == -8'sd22);
  assign led_b_n = ~annealing;
  assign led_g_n = ~(state == 2'd3 && at_ground);
  assign led_r_n = ~(state == 2'd3 && !at_ground);
endmodule
