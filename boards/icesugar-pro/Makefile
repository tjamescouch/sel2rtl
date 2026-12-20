# The transformer on the board: out/block4_s.v (block4.sel in
# Q7.13) behind a UART, for the iCESugar-Pro (ECP5 LFE5U-25F, CABGA256).
#
#   make sim      -- verify the exact design in owaveform AND Icarus
#                    (no FPGA toolchain needed; this is the gate)
#   make bit      -- yosys -> nextpnr-ecp5 -> ecppack => transformer.bit
#   make prog     -- drag-and-drop flash onto the iCELink USB volume
#
# The bitstream flow uses yosys, nextpnr-ecp5 and ecppack from PATH (OSS CAD
# Suite), or the yowasp wheels. Nothing before `make bit` does.
# src/example_block_sel.py writes the core.

SRCS = uart.v top.v ../../out/block4_s.v
TSX  = ../../../owaveform/tools/bench/node_modules/.bin/tsx

pick    = $(shell command -v $(1) || echo yowasp-$(1))
YOSYS   = $(call pick,yosys)
NEXTPNR = $(call pick,nextpnr-ecp5)
ECPPACK = $(call pick,ecppack)

sim: top_tb.v
	iverilog -o top_tb.vvp $(SRCS) top_tb.v
	vvp top_tb.vvp | tee icarus.out
	@grep -q DONE icarus.out
	@python3 check_icarus.py icarus.out
	$(TSX) verify_board.mjs

# always regenerate: the stimulus comes from out/, which CI re-makes
top_tb.v: gen_tb.py FORCE
	python3 gen_tb.py > $@

FORCE:

transformer.json: $(SRCS)
	$(YOSYS) -q -p "read_verilog $(SRCS); synth_ecp5 -top top -json $@"

transformer_out.config: transformer.json icesugar-pro.lpf
	$(NEXTPNR) --25k --package CABGA256 --speed 6 \
	  --json $< --textcfg $@ --lpf icesugar-pro.lpf --freq 25 \
	  || { rm -f $@; exit 1; }

transformer.bit: transformer_out.config
	$(ECPPACK) $< $@

bit: transformer.bit

prog: transformer.bit
	cp transformer.bit /Volumes/iCELink/

clean:
	rm -f top_tb.v top_tb.vvp icarus.out transformer.json \
	  transformer_out.config transformer.bit

.PHONY: sim bit prog clean FORCE
