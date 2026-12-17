#!/usr/bin/env python3
"""Check the Icarus run of the board testbench: the BYTE lines must equal
the EXPECT line the testbench prints (the little-endian reference logits).
"""
import sys

lines = open(sys.argv[1]).read().splitlines()
got = [int(l.split()[1]) for l in lines if l.startswith("BYTE")]
exp = next(l for l in lines if l.startswith("EXPECT")).split()[1:]
exp = [int(x) for x in exp]
if got != exp:
    print(f"got      {got}")
    print(f"expected {exp}")
    sys.exit("board top: Icarus serial answer differs from the block4 reference")
words = []
for i in range(0, len(got), 4):
    v = got[i] | got[i + 1] << 8 | got[i + 2] << 16 | got[i + 3] << 24
    words.append(v - (1 << 32) if v >= 1 << 31 else v)
print(f"board top OK: serial answer {words} matches the reference (Icarus)")
