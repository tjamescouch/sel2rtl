"""block_seq: the transformer block as a micro-op engine -- board top v2.

The unrolled block4 netlist wants 256 hardware multipliers; the ECP5
LFE5U-25F has 28. This module emits the same computation as ONE shared
multiplier, a schedule ROM and a scratch RAM: `trace_block` transcribes
example_block.py's `int_block` reference line for line onto a recording
tape, so the schedule *is* the reference's operation order, and the
data-dependent pieces (softmax exp clamp, the restoring divider, the
variance normalize, the post-normalize shift) are single multi-cycle
ops that mirror the reference's own arithmetic.

Honesty chain, same as everywhere in sel2rtl:
  - the tape computes eagerly while it records; its outputs are asserted
    equal to int_block's on every test vector and a 200-sample sweep;
  - a tiny instruction-set simulator (ISS) replays the recorded schedule
    on fresh inputs and is asserted against int_block again -- the
    schedule is input-independent or this fails;
  - every value the ISS writes is asserted to fit in int32, re-proving
    the overflow proof per sample on the sequential order;
  - the emitted Verilog is the ISS in hardware, and the testbench holds
    it to the same reference outputs in owaveform's kernel and Icarus.

The module interface is block4's exactly (clk/rst/start, 16 x-words,
4 preds, done), so the UART board top drops in unchanged.
"""
from __future__ import annotations

# opcodes
HALT, MACZ, MACC, STS, ADD, SUB, SHRI, SHLI, MAX, RELU, EXP, RSQ, DIV, \
    NRM, VSH = range(15)

I32 = 1 << 31


def _chk(v: int) -> int:
    assert -I32 <= v < I32, f"value {v} does not fit in int32"
    return v


def sdiv(num: int, den: int) -> int:
    s = num < 0
    o = (-num if s else num) // den
    return -o if s else o


class Tape:
    """Records micro-ops while computing their values; addresses are
    handles. Inputs live at 0..15, predictions at 16..19, interned
    constants and temporaries above."""

    N_IN = 16
    PRED = 16
    N_PRED = 4

    def __init__(self):
        self.ops: list[tuple] = []
        self.val: dict[int, int] = {}
        self.init: dict[int, int] = {}      # const addr -> value (RAM init)
        self._interned: dict[int, int] = {}
        self.next = self.N_IN + self.N_PRED

    # ---------------------------------------------------------- plumbing
    def _alloc(self) -> int:
        a = self.next
        self.next += 1
        return a

    def set_input(self, i: int, v: int):
        self.val[i] = _chk(int(v))

    def const(self, v: int) -> int:
        v = _chk(int(v))
        if v not in self._interned:
            a = self._alloc()
            self._interned[v] = a
            self.init[a] = v
            self.val[a] = v
        return self._interned[v]

    def _emit(self, op, dst, a, b, imm, value) -> int:
        self.ops.append((op, dst, a, b, imm))
        if dst is not None:
            self.val[dst] = _chk(value)
        return dst

    # ------------------------------------------------------- accumulator
    def dot_shift(self, pairs, shift: int, dst: int | None = None) -> int:
        """(sum of a*b over pairs) >> shift -- the MAC pattern."""
        acc = 0
        for n, (a, b) in enumerate(pairs):
            acc += self.val[a] * self.val[b]
            _chk(acc)
            self.ops.append((MACZ if n == 0 else MACC, None, a, b, 0))
        dst = self._alloc() if dst is None else dst
        return self._emit(STS, dst, None, None, shift, acc >> shift)

    # ----------------------------------------------------------- scalars
    def add(self, a, b):
        return self._emit(ADD, self._alloc(), a, b, 0,
                          self.val[a] + self.val[b])

    def sub(self, a, b):
        return self._emit(SUB, self._alloc(), a, b, 0,
                          self.val[a] - self.val[b])

    def shri(self, a, imm):
        return self._emit(SHRI, self._alloc(), a, None, imm,
                          self.val[a] >> imm)

    def shli(self, a, imm):
        return self._emit(SHLI, self._alloc(), a, None, imm,
                          self.val[a] << imm)

    def max_(self, a, b):
        return self._emit(MAX, self._alloc(), a, b, 0,
                          max(self.val[a], self.val[b]))

    def relu(self, a):
        return self._emit(RELU, self._alloc(), a, None, 0,
                          max(0, self.val[a]))

    def exp_(self, a, elo, elut):
        d = self.val[a]
        v = 0 if d <= elo else elut[min(len(elut) - 1, (d - elo) >> 5)]
        return self._emit(EXP, self._alloc(), a, None, 0, v)

    def rsq(self, a, rlut):
        return self._emit(RSQ, self._alloc(), a, None, 0,
                          rlut[self.val[a] >> 3])

    def div(self, a, b):
        return self._emit(DIV, self._alloc(), a, b, 0,
                          sdiv(self.val[a], self.val[b]))

    def nrm(self, a, q26):
        """Normalize m into [q26, 4*q26) by shifts of 2; writes the
        normalized value to dst and the shift count kk to dst+1."""
        mm, kk = self.val[a], 0
        while mm >= (q26 << 2):
            mm >>= 2
            kk += 1
        while mm < q26:
            mm <<= 2
            kk -= 1
        dst = self._alloc()
        kdst = self._alloc()
        assert kdst == dst + 1
        self.ops.append((NRM, dst, a, None, 0))
        self.val[dst] = _chk(mm)
        self.val[kdst] = _chk(kk)
        return dst, kdst

    def vsh(self, a, b):
        """dst = (sh >= 0) ? a >> sh : a << -sh with sh = val[b]."""
        sh = self.val[b]
        v = (self.val[a] >> sh) if sh >= 0 else (self.val[a] << -sh)
        return self._emit(VSH, self._alloc(), a, b, 0, v)

    def halt(self):
        self.ops.append((HALT, None, None, None, 0))


def trace_block(t: Tape, W: dict, P: dict):
    """int_block, transcribed op for op. W holds the quantized weight
    matrices; P the fixed-point parameters (FRAC, ZSHIFT, Q26, ELO,
    ELUT, RLUT, S, NF, DH, H, SC)."""
    S, NF, DH, H = P["S"], P["NF"], P["DH"], P["H"]
    FRAC, ZSHIFT, Q26, SC = P["FRAC"], P["ZSHIFT"], P["Q26"], P["SC"]
    UQS, WKQ, UVQ, U1Q, U2Q, WRQ = (W[k] for k in
                                    ("UQS", "WKQ", "UVQ", "U1Q", "U2Q", "WRQ"))
    x = lambda i, f: i * NF + f            # input addresses
    c = t.const

    q = [[t.dot_shift([(c(UQS[f][d]), x(i, f)) for f in range(NF)], FRAC)
          for d in range(DH)] for i in range(S)]
    k = [[t.dot_shift([(c(WKQ[d][f]), x(j, f)) for f in range(NF)], FRAC)
          for d in range(DH)] for j in range(S)]
    xv = [[t.dot_shift([(c(UVQ[f][cc]), x(j, f)) for f in range(NF)], FRAC)
           for cc in range(NF)] for j in range(S)]
    s = [[t.dot_shift([(q[i][d], k[j][d]) for d in range(DH)], FRAC)
          for j in range(S)] for i in range(S)]

    for i in range(S):
        m = t.max_(t.max_(s[i][0], s[i][1]), t.max_(s[i][2], s[i][3]))
        e = [t.exp_(t.sub(s[i][j], m), P["ELO"], P["ELUT"]) for j in range(S)]
        esum = t.add(t.add(e[0], e[1]), t.add(e[2], e[3]))
        num = [t.dot_shift([(e[j], xv[j][cc]) for j in range(S)], 0)
               for cc in range(NF)]
        att = [t.div(num[cc], esum) for cc in range(NF)]
        z = [t.add(x(i, cc), att[cc]) for cc in range(NF)]
        zs = [t.shri(z[cc], ZSHIFT) for cc in range(NF)]
        ssum = t.add(t.add(zs[0], zs[1]), t.add(zs[2], zs[3]))
        c2 = [t.sub(t.shli(zs[cc], 2), ssum) for cc in range(NF)]
        var = t.add(t.dot_shift([(c2[cc], c2[cc]) for cc in range(NF)], 2),
                    c(1))
        mm, kk = t.nrm(var, Q26)
        m11 = t.shri(mm, 15)
        y0 = t.rsq(m11, P["RLUT"])
        t1 = t.dot_shift([(m11, y0)], FRAC)
        tn = t.dot_shift([(t1, y0)], FRAC)
        y1 = t.dot_shift([(y0, t.sub(c(3 * SC), tn))], FRAC + 1)
        sh = t.add(c(13), kk)
        L = [t.vsh(t.dot_shift([(c2[cc], y1)], 0), sh) for cc in range(NF)]
        hh = [t.relu(t.dot_shift([(c(U1Q[cc][u]), L[cc]) for cc in range(NF)],
                                 FRAC))
              for u in range(H)]
        mo = [t.dot_shift([(c(U2Q[u][cc]), hh[u]) for u in range(H)], FRAC)
              for cc in range(NF)]
        out = [t.add(z[cc], mo[cc]) for cc in range(NF)]
        t.dot_shift([(c(WRQ[cc]), out[cc]) for cc in range(NF)], FRAC,
                    dst=Tape.PRED + i)
    t.halt()


def simulate(ops, init, xq_flat, P) -> list[int]:
    """The ISS: replay the recorded schedule on fresh inputs. Every write
    is int32-checked; reads of never-written addresses are errors."""
    mem = dict(init)
    for i, v in enumerate(xq_flat):
        mem[i] = _chk(int(v))
    elut, rlut, elo, q26 = P["ELUT"], P["RLUT"], P["ELO"], P["Q26"]
    acc = 0
    for op, dst, a, b, imm in ops:
        ra = mem[a] if a is not None else None
        rb = mem[b] if b is not None else None
        if op == MACZ:
            acc = _chk(ra * rb)
        elif op == MACC:
            acc = _chk(acc + ra * rb)
        elif op == STS:
            mem[dst] = _chk(acc >> imm)
        elif op == ADD:
            mem[dst] = _chk(ra + rb)
        elif op == SUB:
            mem[dst] = _chk(ra - rb)
        elif op == SHRI:
            mem[dst] = _chk(ra >> imm)
        elif op == SHLI:
            mem[dst] = _chk(ra << imm)
        elif op == MAX:
            mem[dst] = max(ra, rb)
        elif op == RELU:
            mem[dst] = max(0, ra)
        elif op == EXP:
            mem[dst] = (0 if ra <= elo
                        else elut[min(len(elut) - 1, (ra - elo) >> 5)])
        elif op == RSQ:
            mem[dst] = rlut[ra >> 3]
        elif op == DIV:
            mem[dst] = _chk(sdiv(ra, rb))
        elif op == NRM:
            mm, kk = ra, 0
            while mm >= (q26 << 2):
                mm >>= 2
                kk += 1
            while mm < q26:
                mm <<= 2
                kk -= 1
            mem[dst], mem[dst + 1] = _chk(mm), kk
        elif op == VSH:
            mem[dst] = _chk((ra >> rb) if rb >= 0 else (ra << -rb))
        elif op == HALT:
            break
    return [mem[Tape.PRED + i] for i in range(Tape.N_PRED)]


# ------------------------------------------------------------------ emission
def _sd(v: int) -> str:
    v = int(v)
    return f"-32'sd{-v}" if v < 0 else f"32'sd{v}"


def encode(op, dst, a, b, imm) -> tuple[int, int]:
    """The op word, split across two ROMs so every memory word stays
    within 32 bits (owaveform refuses wider words): hi[15:12] opcode,
    hi[11:0] dst; lo[31:20] a, lo[19:8] b, lo[7:0] imm."""
    for f in (dst, a, b):
        assert f is None or 0 <= f < 4096
    assert 0 <= imm < 256
    return ((op << 12) | (dst or 0),
            ((a or 0) << 20) | ((b or 0) << 8) | imm)


def emit_verilog(t: Tape, P, lut_n: int) -> str:
    nreg = 1 << max(4, (t.next - 1).bit_length())
    ncode = 1 << max(4, (len(t.ops) - 1).bit_length())
    code_lines = "\n".join(
        f"    code_hi[{i}] = 16'h{encode(*op)[0]:04x}; "
        f"code_lo[{i}] = 32'h{encode(*op)[1]:08x};"
        for i, op in enumerate(t.ops))
    const_lines = "\n".join(
        f"    m[{a}] = {_sd(v)};" for a, v in sorted(t.init.items()))
    elut_lines = "\n".join(f"    elut[{i}] = {_sd(v)};"
                           for i, v in enumerate(P["ELUT"]))
    rlut_lines = "\n".join(f"    rlut[{i}] = {_sd(v)};"
                           for i, v in enumerate(P["RLUT"]))
    ports_in = ",\n".join(f"  input signed [31:0] x{i}_{f}"
                          for i in range(4) for f in range(4))
    out_ports = ",\n".join(f"  output reg signed [31:0] pred{i}"
                           for i in range(4))
    xin_mux = "\n".join(
        f"    : (lidx == 5'd{i}) ? x{i // 4}_{i % 4}"
        for i in range(1, 16))
    pred_store = "\n".join(
        f"          2'd{i}: pred{i} <= ra;" for i in range(4))

    return f"""// Auto-generated by block_seq.py: the transformer block as a
// micro-op engine -- one shared multiplier, a schedule ROM transcribed
// from the int_block reference, a scratch RAM. Same ports as block4.
//
// Every memory access is shaped for block RAM: the scratch RAM m has
// ONE write port (decoded combinationally from the state) and two
// always-on synchronous read registers; the LUT ROMs are read
// synchronously a cycle after their address settles.
module block4(
  input clk,
  input rst,
  input start,
{ports_in},
{out_ports},
  output reg done
);
  reg [15:0] code_hi [0:{ncode - 1}];
  reg [31:0] code_lo [0:{ncode - 1}];
  reg signed [31:0] m [0:{nreg - 1}];
  reg signed [31:0] elut [0:{lut_n - 1}];
  reg signed [31:0] rlut [0:{lut_n - 1}];

  reg [3:0]  state;    // 0 idle, 1 load, 2 fetch, 3 rd, 4 lut, 5 ex,
                       // 6 div, 7 nrm, 8 nrm2, 9 outr, 10 outw, 11 done
  reg [11:0] pc;
  reg [15:0] ir_hi;
  reg [31:0] ir_lo;
  reg [4:0]  lidx;
  reg [2:0]  oidx;
  reg signed [31:0] acc, ra, rb, lv, rv;
  reg signed [31:0] nm, nk;
  reg [31:0] quo, rem, numa;
  reg [5:0]  bit_i;

  wire [3:0]  opc = ir_hi[15:12];
  wire [11:0] fdst = ir_hi[11:0];
  wire [11:0] fa = ir_lo[31:20];
  wire [11:0] fb = ir_lo[19:8];
  wire [7:0]  fim = ir_lo[7:0];

  wire signed [31:0] prod = ra * rb;
  wire [31:0] eidx_raw = (ra - {_sd(P["ELO"])}) >>> 5;
  wire [31:0] eidx = (eidx_raw > {lut_n - 1}) ? {lut_n - 1} : eidx_raw;
  wire signed [31:0] res = (ra < 0) ? (~quo + 1) : quo;
  wire [31:0] rem_next = {{rem[30:0], numa[31]}};
  wire ge = (rem_next >= rb);

  wire signed [31:0] xin =
      (lidx == 5'd0) ? x0_0
{xin_mux}
    : 32'sd0;

  // the single write port, decoded from the state and the opcode
  wire signed [31:0] exres =
      (opc == 4'd3)  ? (acc >>> fim)
    : (opc == 4'd4)  ? (ra + rb)
    : (opc == 4'd5)  ? (ra - rb)
    : (opc == 4'd6)  ? (ra >>> fim)
    : (opc == 4'd7)  ? (ra <<< fim)
    : (opc == 4'd8)  ? ((ra > rb) ? ra : rb)
    : (opc == 4'd9)  ? ((ra < 0) ? 32'sd0 : ra)
    : (opc == 4'd10) ? ((ra <= {_sd(P["ELO"])}) ? 32'sd0 : lv)
    : (opc == 4'd11) ? rv
    : ((rb >= 0) ? (ra >>> rb[4:0]) : (ra <<< ((0 - rb) & 32'd31)));
  wire ex_writes = (opc != 4'd0) && (opc != 4'd1) && (opc != 4'd2)
                && (opc != 4'd12) && (opc != 4'd13);
  wire nrm_done = !(nm >= {_sd(P["Q26"] << 2)}) && !(nm < {_sd(P["Q26"])});
  wire mwe = (state == 4'd1)
          || (state == 4'd5 && ex_writes)
          || (state == 4'd6 && bit_i == 32)
          || (state == 4'd7 && nrm_done)
          || (state == 4'd8);
  wire [11:0] mwa = (state == 4'd1) ? {{7'd0, lidx}}
                  : (state == 4'd8) ? (fdst + 12'd1)
                  : fdst;
  wire signed [31:0] mwd = (state == 4'd1) ? xin
                         : (state == 4'd6) ? res
                         : (state == 4'd7) ? nm
                         : (state == 4'd8) ? nk
                         : exres;
  wire [11:0] mra = (state == 4'd9) ? (12'd{Tape.PRED} + {{9'd0, oidx}}) : fa;

  always @(posedge clk) begin
    if (rst) begin
      state <= 0; done <= 1'b0;
    end else begin
      if (mwe) m[mwa] <= mwd;
      ra <= m[mra];
      rb <= m[fb];
      lv <= elut[eidx];
      rv <= rlut[ra[12:3]];
      case (state)
        4'd0: if (start) begin
          done <= 1'b0; lidx <= 0; pc <= 0; acc <= 0; state <= 4'd1;
        end
        4'd1: begin                         // the write port loads xin
          if (lidx == 15) state <= 4'd2;
          else lidx <= lidx + 1;
        end
        4'd2: begin
          ir_hi <= code_hi[pc]; ir_lo <= code_lo[pc];
          pc <= pc + 1; state <= 4'd3;
        end
        4'd3: state <= 4'd4;                // ra, rb land here
        4'd4: state <= 4'd5;                // lv, rv (addressed by ra) land
        4'd5: begin
          state <= 4'd2;
          case (opc)
            4'd0: begin oidx <= 0; state <= 4'd9; end          // HALT
            4'd1: acc <= prod;                                 // MACZ
            4'd2: acc <= acc + prod;                           // MACC
            4'd12: begin                                       // DIV
              numa <= (ra < 0) ? -ra : ra;
              quo <= 0; rem <= 0; bit_i <= 0; state <= 4'd6;
            end
            4'd13: begin nm <= ra; nk <= 0; state <= 4'd7; end // NRM
          endcase                        // the write port does the rest
        end
        4'd6: begin                         // restoring divide, 32 bits
          if (bit_i < 32) begin
            rem <= ge ? (rem_next - rb) : rem_next;
            quo <= {{quo[30:0], ge}};
            numa <= {{numa[30:0], 1'b0}};
            bit_i <= bit_i + 1;
          end else state <= 4'd2;           // res written this cycle
        end
        4'd7: begin                         // normalize to [Q26, 4*Q26)
          if (nm >= {_sd(P["Q26"] << 2)}) begin
            nm <= nm >>> 2; nk <= nk + 1;
          end else if (nm < {_sd(P["Q26"])}) begin
            nm <= nm <<< 2; nk <= nk - 1;
          end else state <= 4'd8;           // nm written this cycle
        end
        4'd8: state <= 4'd2;                // nk written this cycle
        4'd9: state <= 4'd10;               // ra <= m[PRED + oidx] lands
        4'd10: begin
          case (oidx[1:0])
{pred_store}
          endcase
          if (oidx == 3) state <= 4'd11;
          else begin oidx <= oidx + 1; state <= 4'd9; end
        end
        4'd11: begin done <= 1'b1; state <= 4'd0; end
      endcase
    end
  end

  initial begin
{code_lines}
{const_lines}
{elut_lines}
{rlut_lines}
  end
endmodule
"""


def emit_tb(tests_q, refs, nops: int) -> str:
    # worst case: 5 cycles/op + divider and normalize iterations + io
    wait = 2 * (16 + nops * 5 + 16 * 36 + 4 * 24 + 64)
    tb_lines = []
    for seq in tests_q:
        sets = " ".join(f"x{ti}_{f} = {_sd(int(seq[ti][f]))};"
                        for ti in range(4) for f in range(4))
        tb_lines.append(f"    {sets} start = 1;")
        tb_lines.append("    #2 start = 0;")
        tb_lines.append(f'    #{wait} $display("SAMPLE %0d: o0=%0d o1=%0d '
                        f'o2=%0d o3=%0d done=%0d", sample, pred0, pred1, '
                        f"pred2, pred3, done);")
        tb_lines.append("    sample = sample + 1;")
    tb_regs = "\n".join(f"  reg signed [31:0] x{ti}_{f};"
                        for ti in range(4) for f in range(4))
    tb_conn = ",\n".join(f"    .x{ti}_{f}(x{ti}_{f})"
                         for ti in range(4) for f in range(4))
    tb_outs = "\n".join(f"  wire signed [31:0] pred{i};" for i in range(4))
    tb_conn_o = ",\n".join(f"    .pred{i}(pred{i})" for i in range(4))
    tb_zero = " ".join(f"x{ti}_{f} = 0;" for ti in range(4) for f in range(4))
    return f"""module tb;
  reg clk, rst, start;
{tb_regs}
{tb_outs}
  wire done;
  reg [31:0] sample;

  block4 dut(.clk(clk), .rst(rst), .start(start),
{tb_conn},
{tb_conn_o},
    .done(done));

  always #1 clk = ~clk;

  initial begin
    clk = 0; rst = 1; start = 0; sample = 0;
    {tb_zero}
    #2 rst = 0;
{chr(10).join(tb_lines)}
    #2 $finish;
  end
endmodule
"""


def build(int_block, W, P, tests_q, sweep_q, out_dir):
    """Trace, verify against the reference, emit. Returns (ops, temps)."""
    t = Tape()
    for i, v in enumerate(tests_q[0].reshape(-1)):
        t.set_input(i, int(v))
    trace_block(t, W, P)

    # the tape's own eager values match the reference on the traced input
    got = [t.val[Tape.PRED + i] for i in range(Tape.N_PRED)]
    assert got == list(int_block(tests_q[0])), "tape disagrees with int_block"

    # the recorded schedule replays correctly on every other input
    for seq in list(tests_q) + list(sweep_q):
        iss = simulate(t.ops, {**t.init}, [int(v) for v in seq.reshape(-1)], P)
        assert iss == list(int_block(seq)), "schedule is input-dependent"

    refs = [{"sample": i, "outs": int_block(seq)}
            for i, seq in enumerate(tests_q)]
    (out_dir / "block4_seq.v").write_text(
        emit_verilog(t, P, len(P["ELUT"])))
    (out_dir / "block4_seq_tb.v").write_text(
        emit_tb(tests_q, refs, len(t.ops)))
    return len(t.ops), t.next
