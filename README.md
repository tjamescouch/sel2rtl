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

- **Overflow honesty**: the Python reference accumulates in unbounded ints while the RTL wraps at 32 bits, so `q_ref_forward` raises `OverflowError` the moment any MAC would exceed signed 32-bit range rather than matching wrapped garbage. Widen the datapath or shrink `frac` if it fires.
- **owaveform `$display` signedness**: owaveform prints signed operands as their unsigned bit pattern (`4294943139` where Icarus prints `-24157`); `verify.mjs` reinterprets with `| 0` before comparing, so the bit-for-bit check is unaffected.
- The fit note about a saddle point is inherent, not a bug: with perfectly separable data, cross-entropy has no finite minimum (scaling the logits up always lowers the loss), so the gradient vanishes on a plateau. Accuracy is exact and the quantized network is what ships.
