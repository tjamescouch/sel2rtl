"""sel2rtl: compile SEL programs to fixed-point Verilog, with proofs.

- sel2rtl.slice  -- the general compiler: recurrences, streams, vectors,
                    matrices, every register shadowed by a float64 run
- sel2rtl.formal -- z3 no-overflow proofs over the compiled graph
- sel2rtl.equiv  -- emitter equivalence (slice vs the MLP emitter)
- sel2rtl.mlp    -- the original ReLU-MLP emitter (xor, pendulum, ...)
- sel2rtl.block_seq -- the time-shared transformer-block engine

The MLP emitter's API is re-exported here, so
`from sel2rtl import extract_mlp_layers, quantize, emit_verilog` keeps
working as it did when sel2rtl was a single module.
"""
from sel2rtl.mlp import *  # noqa: F401,F403
