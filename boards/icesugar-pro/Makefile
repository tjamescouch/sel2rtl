# The transformer on the board: block4 (sel2rtl Q5.11) behind a UART, for
# the iCESugar-Pro (ECP5 LFE5U-25F, CABGA256).
#
#   make sim      -- verify the exact design in owaveform AND Icarus
#                    (no FPGA toolchain needed; this is the gate)
#   make bit      -- yosys -> nextpnr-ecp5 -> ecppack => transformer.bit
#   make prog     -- drag-and-drop flash onto the iCELink USB volume
#
# The bitstream flow needs yosys, nextpnr-ecp5 and ecppack on PATH
# (OSS CAD Suite). Nothing before `make bit` does.

SRCS = uart.v top.v ../../out/block4_seq.v
TSX  = ../../../owaveform/tools/bench/node_modules/.bin/tsx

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
	yosys -p "read_verilog $(SRCS); synth_ecp5 -top top -json $@"

transformer_out.config: transformer.json icesugar-pro.lpf
	nextpnr-ecp5 --25k --package CABGA256 --speed 6 \
	  --json $< --textcfg $@ --lpf icesugar-pro.lpf --freq 25

transformer.bit: transformer_out.config
	ecppack $< $@

bit: transformer.bit

prog: transformer.bit
	cp transformer.bit /Volumes/iCELink/

clean:
	rm -f top_tb.v top_tb.vvp icarus.out transformer.json \
	  transformer_out.config transformer.bit

.PHONY: sim bit prog clean FORCE
