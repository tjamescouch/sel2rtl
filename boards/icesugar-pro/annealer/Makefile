# 4 x 4 Spin-Glass Annealer on the iCESugar-Pro (ECP5 LFE5U-25F, CABGA256).
#
#   make sim   -- compile annealer.sel -> annealer4.v and verify bit-exact in
#                 Icarus Verilog (with silicon_sim.vcd) AND in owaveform
#   make bit   -- yosys -> nextpnr-ecp5 -> ecppack => annealer.bit
#   make prog  -- drag-and-drop flash onto /Volumes/iCELink
#
# Core: ../../../out/annealer/rtl/annealer4.v (100% compiled by sel2rtl from
# examples/annealer/annealer.sel; zero hand-written annealer core).

CORE    = ../../../out/annealer/rtl/annealer4.v
LPF     = ../icesugar-pro.lpf
SRCS    = ../uart.v top.v $(CORE)
TSX     = ../../../../owaveform/tools/bench/node_modules/.bin/tsx

OSS_BIN = /Users/jamescouch/tools/fpga/suite/oss-cad-suite/bin
pick    = $(shell [ -x "$(OSS_BIN)/$(1)" ] && echo "$(OSS_BIN)/$(1)" || command -v $(1) || echo yowasp-$(1))
IVERILOG = $(call pick,iverilog)
VVP      = $(call pick,vvp)
YOSYS    = $(call pick,yosys)
NEXTPNR  = $(call pick,nextpnr-ecp5)
ECPPACK  = $(call pick,ecppack)

sim: FORCE
	python3 gen_tb.py
	$(IVERILOG) -o top_tb.vvp $(SRCS) top_tb.v vcd_dump.v
	$(VVP) top_tb.vvp > icarus.out
	python3 check.py serial icarus.out
	$(TSX) simulate.mjs $(SRCS) top_tb.v > owaveform.out
	python3 check.py serial owaveform.out
	python3 talk.py --replay icarus.out

$(CORE): FORCE
	python3 gen_tb.py

annealer.json: ../uart.v top.v $(CORE)
	$(YOSYS) -q -p "read_verilog $(SRCS); synth_ecp5 -top top -json $@"

annealer_out.config: annealer.json $(LPF)
	$(NEXTPNR) --25k --package CABGA256 --speed 6 \
	  --json $< --textcfg $@ --lpf $(LPF) --freq 25 --report annealer.report.json \
	  || { rm -f $@; exit 1; }
	python3 check.py timing annealer.report.json

annealer.bit: annealer_out.config
	$(ECPPACK) $< $@

bit: annealer.bit

prog: annealer.bit
	cp annealer.bit /Volumes/iCELink/

clean:
	rm -f top_tb.v top_tb.vvp icarus.out owaveform.out silicon_sim.vcd \
	  silicon_replay.vcd silicon_rng_run2.vcd annealer.json annealer_out.config annealer.report.json annealer.bit

FORCE:
.PHONY: sim bit prog clean FORCE
