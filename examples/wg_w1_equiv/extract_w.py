"""Recover the ternary weight matrix from the stage-1 wiring of the netlist.
Stage-1 register inputs are emitted row by row, bit plane by bit plane; each
plane lists the row's nonzero columns in increasing order, as a true (xp) or
inverted (xn) input bit. All four planes of a row must agree."""
import re, sys, json
src = open(sys.argv[1]).read()
inst = {}   # output net -> list of input nets (stage-1 compressors)
for m in re.finditer(r"MIRROR1F_POP7_3_GDS \w+ \((.*?)\);", src):
    pins = dict(re.findall(r"\.(\w+)\(([^)]*)\)", m.group(1)))
    ins = [pins[f"X{i}"] for i in range(7)]
    for o in ("C0", "C1", "C2"): inst[pins[o]] = ins
fa_out = {}
for m in re.finditer(r"FA24_1F_CUST (u_s1fa_\w+) \((.*?)\);", src):
    pins = dict(re.findall(r"\.(\w+)\(([^)]*)\)", m.group(2)))
    fa_out[pins["SN"]] = fa_out[pins["CON"]] = [pins["A"], pins["B"], pins["CI"]]
for m in re.finditer(r"INVx1_ASAP7_75t_SL u_s1iv\d_\w+ \(\.A\((\w+)\), \.Y\((\w+)\)\);", src):
    if m.group(1) in fa_out: inst[m.group(2)] = fa_out[m.group(1)]
# stage-1 flop D inputs, in emission order
d_order = []
for m in re.finditer(r"TCFF_1F_QUAD_CUST (u_c1_\w+) \((.*?)\);", src):
    pins = dict(re.findall(r"\.(\w+)\(([^)]*)\)", m.group(2)))
    d_order += [pins[f"D{i}"] for i in range(4)]
groups, seen = [], set()
for d in d_order:
    if d in ("1'b0", "1'b1"): continue
    if d in inst:
        key = id(inst[d])
        if key in seen: continue
        seen.add(key); groups.append(inst[d])
    else:
        groups.append([d])           # a lone bit wired straight to the register
bits = [b for g in groups for b in g if b != "1'b0"]
rows, cur, plane, last = [], {}, None, None
for b in bits:
    pol, k, bit = re.match(r"x([pn])_(\d+)_(\d+)_b\d+$", b).groups(); k = int(k); bit = int(bit)
    if plane is not None and bit < plane:      # bit plane wrapped 3 -> 0: next row
        rows.append(cur); cur = {}
    plane = bit
    cur.setdefault(bit, []).append((k, pol))
rows.append(cur)
W = []
for r, planes in enumerate(rows):
    assert sorted(planes) == [0, 1, 2, 3], (r, sorted(planes))
    ws = []
    for bit in range(4):
        ks = [k for k, _ in planes[bit]]
        assert ks == sorted(set(ks)), (r, bit)
        w = [0] * 48
        for k, pol in planes[bit]:
            neg = (pol == "n") if bit < 3 else (pol == "p")
            w[k] = -1 if neg else 1
        ws.append(w)
    assert ws[0] == ws[1] == ws[2] == ws[3], f"row {r}: bit planes disagree"
    W.append(ws[0])
json.dump(W, open("W.json", "w"))
nz = sum(abs(v) for r in W for v in r)
print(f"rows={len(W)} cols={len(W[0])} nonzero={nz} ({100*nz/(len(W)*48):.1f}%) +1={sum(v==1 for r in W for v in r)} -1={sum(v==-1 for r in W for v in r)}")
print("max nonzeros in a row:", max(sum(abs(v) for v in r) for r in W), " max |row sum bound|:", max(sum(8 if v==1 else 8 if v==-1 else 0 for v in r) for r in W))
