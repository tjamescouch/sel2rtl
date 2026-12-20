"""sel2rtl: compile SEL programs to fixed-point Verilog, with proofs.

- sel2rtl.slice  -- the general compiler: recurrences, streams, vectors,
                    matrices, every register shadowed by a float64 run
- sel2rtl.formal -- z3 no-overflow proofs over the compiled graph
- sel2rtl.schedule -- the same program on shared units, over many clocks
- sel2rtl.equiv  -- proofs that the emitted Verilog is the op graph
- sel2rtl.derive -- a learner's update, derived from its objective
- sel2rtl.block_seq -- the time-shared transformer-block engine
"""
