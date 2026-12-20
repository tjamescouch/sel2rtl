# Grid prices on the iCESugar-Pro (ECP5 LFE5U-25F, CABGA256).
#
#   make sim             all three cores in Icarus and in owaveform
#   make bit             three bitstreams, each with 15% clock margin or none
#   make prog CORE=lmp5  flash one over the iCELink USB volume
#   python3 talk.py lmp5 ask it
#
# The cores come from examples/grid/run_dispatch.py and run_lmp.py.

CORES = dispatch14 lmp5 lmp14
OUT   = ../../../out
TSX   = ../../../../owaveform/tools/bench/node_modules/.bin/tsx
SRCS  = ../uart.v prices.v $(OUT)/$*.v

# native tools if they are here, else the yowasp wheels CI uses
pick    = $(shell command -v $(1) || echo yowasp-$(1))
YOSYS   = $(call pick,yosys)
NEXTPNR = $(call pick,nextpnr-ecp5)
ECPPACK = $(call pick,ecppack)

CORE_dispatch14 = 1
CORE_lmp5       = 5
CORE_lmp14      = 14

sim: $(CORES:%=sim-%)
bit: $(CORES:%=%.bit)

# always regenerate: the question comes from the .sel file and the solver
sim-%: FORCE
	python3 gen_tb.py $*
	iverilog -o $*.vvp $(SRCS) $*_tb.v
	vvp $*.vvp > $*.icarus
	python3 check.py serial $* $*.icarus
	$(TSX) simulate.mjs $(SRCS) $*_tb.v > $*.owaveform
	python3 check.py serial $* $*.owaveform
	python3 talk.py $* --replay $*.owaveform

# no multiplier blocks: lmp5 and lmp14 need more than the part has
%.netlist.json: prices.v pll.v ../uart.v $(OUT)/%.v
	$(YOSYS) -q -p "read_verilog pll.v $(SRCS); chparam -set CORE $(CORE_$*) prices; \
	  synth_ecp5 -nodsp -top prices -json $@"

%.config: %.netlist.json ../icesugar-pro.lpf
	$(NEXTPNR) --25k --package CABGA256 --speed 6 --seed 1 -q \
	  --json $< --lpf ../icesugar-pro.lpf --textcfg $@ --report $*.report.json \
	  || { rm -f $@; exit 1; }
	python3 check.py timing $* $*.report.json || { rm -f $@; exit 1; }

%.bit: %.config
	$(ECPPACK) $< $@

prog: $(CORE).bit
	cp $< /Volumes/iCELink/

clean:
	rm -f *_tb.v *.vvp *.icarus *.owaveform *.json *.config *.bit

FORCE:
.PHONY: sim bit prog clean FORCE
.PRECIOUS: %.netlist.json %.config
