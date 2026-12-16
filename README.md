# sel2rtl

Compile solved [SEL](https://github.com/tjamescouch/sel) ReLU-MLP models to Q-format fixed-point Verilog and verify them bit-for-bit in [owaveform](https://github.com/tjamescouch/owaveform).

## How it works
1. **Solve in SEL** (`example_xor.py`): trains a 2-layer ReLU MLP (`lin(2, 4) >> relu >> lin(4, 2)`) on a 2D nonlinear classification task (`1.0000` float64 accuracy).
2. **Quantize & emit Verilog** (`sel2rtl.py`): quantizes weights/biases to `Q8.8` signed 32-bit fixed-point (`32'sd` literals) and emits a self-contained `mlp_infer` module + `tb` testbench (`out/mlp_infer.v`, `out/mlp_tb.v`).
3. **Differential verify in `owaveform`** (`verify.mjs`): parses, elaborates, and simulates the emitted Verilog in `@owaveform/kernel`, asserting bit-exact agreement on every logit and `argmax` prediction against Python's exact integer reference.

## Quickstart

Assuming `sel`, `owaveform`, and `sel2rtl` sit side-by-side in the same parent folder (e.g. `~/dev/`):

```sh
python3 sel2rtl/example_xor.py
owaveform/tools/bench/node_modules/.bin/tsx sel2rtl/verify.mjs
```

You can also paste `sel2rtl/out/mlp_infer.v` + `sel2rtl/out/mlp_tb.v` directly into the `owaveform` browser UI to inspect the waveforms.

## Notes

- **Overflow is proven away, not spot-checked**: `prove_no_overflow` runs interval arithmetic over the quantized weights and shows no input in the declared range can overflow the 32-bit datapath, for any ordering of the combinational sum (current net: 780x headroom). `q_ref_forward` additionally raises `OverflowError` at runtime rather than matching values the RTL would wrap — the belt under the proof's suspenders. Widen the datapath or shrink `frac` if either fires.
- **owaveform `$display` signedness**: older owaveform kernels printed signed operands as their unsigned bit pattern (`4294943139` where Icarus prints `-24157`); this repo's bridge caught that, and it is now fixed in owaveform (`%0d` of a signed operand prints signed, Icarus-matched, with a differential test). `verify.mjs` keeps a `| 0` reinterpretation so it verifies correctly against both old and fixed kernels.
- **The fit carries a logit penalty** (`lam * mean((net x)^2)`): separable-data cross-entropy has no finite minimum (scaling logits up always lowers the loss), and the penalty both removes that plateau and bounds the logit dynamic range — shrinking the worst-case logit 18.5x, which is precisely what Q8.8 wants. The witness may still note a saddle: the ReLU rescaling symmetry (`relu(a z) / a` is invariant) leaves flat directions that only weight decay on the module params could break, and module params aren't addressable in a SEL objective today. Accuracy is exact and the quantized network is what ships.
