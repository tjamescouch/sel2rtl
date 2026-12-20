// 25 MHz / 5 * 2 = 10 MHz, VCO 600 MHz (ecppll -i 25 -o 10, the lowest rate
// it will make). An ECP5 primitive: synthesis only, simulated by neither
// simulator, which run prices.v with PLL = 0.
module pll10(input clk25, output clk, output locked);
  (* FREQUENCY_PIN_CLKI="25" *) (* FREQUENCY_PIN_CLKOP="10" *)
  (* ICP_CURRENT="12" *) (* LPF_RESISTOR="8" *)
  (* MFG_ENABLE_FILTEROPAMP="1" *) (* MFG_GMCREF_SEL="2" *)
  EHXPLLL #(
    .PLLRST_ENA("DISABLED"), .INTFB_WAKE("DISABLED"),
    .STDBY_ENABLE("DISABLED"), .DPHASE_SOURCE("DISABLED"),
    .OUTDIVIDER_MUXA("DIVA"), .OUTDIVIDER_MUXB("DIVB"),
    .OUTDIVIDER_MUXC("DIVC"), .OUTDIVIDER_MUXD("DIVD"),
    .CLKI_DIV(5), .CLKFB_DIV(2), .FEEDBK_PATH("CLKOP"),
    .CLKOP_ENABLE("ENABLED"), .CLKOP_DIV(60),
    .CLKOP_CPHASE(30), .CLKOP_FPHASE(0)
  ) pll (
    .CLKI(clk25), .CLKFB(clk), .CLKOP(clk), .LOCK(locked),
    .RST(1'b0), .STDBY(1'b0), .PLLWAKESYNC(1'b0), .ENCLKOP(1'b0),
    .CLKINTFB(), .PHASESEL0(1'b0), .PHASESEL1(1'b0), .PHASEDIR(1'b1),
    .PHASESTEP(1'b1), .PHASELOADREG(1'b1)
  );
endmodule
