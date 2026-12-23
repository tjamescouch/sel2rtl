// Three-way agreement for every slice-compiled build, at the width it ships
// at: the integer reference (baked into each generated testbench), Icarus
// and owaveform must all tell the same story. Run after the example_*
// drivers that write out/; the pendulum has its own script, which also keeps
// the trace its figure is drawn from.
//
//   verify_slice.mjs          the builds of every driver but the grid's
//   verify_slice.mjs grid     examples/grid's, which are built last
//   verify_slice.mjs examples one build per file in sel/examples/files (out/sel_examples)
//   verify_slice.mjs build DIR NAME [STEPS]
//                             one build of your own: DIR/NAME.v and DIR/NAME_tb.v, as
//                             slice.build wrote them. Without STEPS, whatever step count
//                             the testbench reports bit-exact is accepted and printed.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { elaborate, parse, simulate } from './owaveform.mjs';
import { agreement, crossCheckIcarus } from './icarus.mjs';

const out = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'out');

// build -> steps its testbench must reach. A build that is missing fails
// here, and so does one that exists and is not listed (below).
const CORE = {
  // example_slice.py
  pll_loop: 401, gd_learner: 601, fir8: 301, lms4: 601, ss2: 401,
  deep: 10, negk: 4, ov_wrap: 4,
  // example_finance.py
  kelly: 65, ewma: 601, bhedge: 601, bhedge18: 601,
  // example_pendulum.py: the sine table on every 16-bit word
  every_sin: 65535,
  // example_retimed.py
  bhedge_p: 601, lms4_p: 601, fir8_p: 301, bhedge_i2: 1202, bhedge_i4: 2404,
  // example_derived.py, example_mlp.py, example_mpc.py, example_mpc_loop.py
  gd_learner_d: 601, lms4_d: 601, mlp3: 1201, boxqp4: 401, mpc_loop4: 401,
  // example_softmax.py, example_sqrt.py, primitives_layernorm.py
  softmax2: 601, ratio: 601, root: 32768, rms4: 601, ln4: 2506,
  // example_xor.py, example_attention.py, example_pairs.py
  xor_net: 82, xor_net_s: 82, attn_head: 200, pair_attn: 200,
  // example_map.py, example_block_sel.py, example_router.py
  attn4: 200, attn4_s: 200, mhattn4: 100, block4_sel: 206, block4_s: 206, route8: 200, pool8: 200,
};
const GRID = { dcflow5: 65, dispatch14: 256, lmp5: 2000, lmp14: 1001 };
const ELSEWHERE = {
  pend: 'verify_pendulum.mjs',
};

const mode = process.argv[2] || 'core';
if (mode === 'build' && (!process.argv[3] || !process.argv[4])) {
  throw new Error('usage: verify_slice.mjs build DIR NAME [STEPS]');
}
const targetDir =
  mode === 'build' ? path.resolve(process.argv[3]) : mode === 'examples' ? path.join(out, 'sel_examples') : out;
const EXAMPLES = mode === 'examples'
  ? JSON.parse(fs.readFileSync(path.join(targetDir, 'manifest.json'), 'utf8'))
  : {};
const builds =
  mode === 'build'
    ? [[process.argv[4], process.argv[5] ? Number(process.argv[5]) : null]]
    : Object.entries(mode === 'grid' ? GRID : mode === 'examples' ? EXAMPLES : CORE);
const read = (f) => fs.readFileSync(path.join(targetDir, f), 'utf8');

if (mode !== 'examples' && mode !== 'build') {
  for (const f of fs.readdirSync(out).filter((f) => f.endsWith('_tb.v'))) {
    const name = f.slice(0, -'_tb.v'.length);
    if (name in CORE || name in GRID || name in ELSEWHERE) continue;
    if (!read(f).startsWith('// generated testbench: the RTL vs the integer reference')) continue;
    const what = `out/${f} is a slice build this script does not verify: list it, or delete a stale one`;
    if (process.env.CI) throw new Error(what);
    console.warn(`WARNING: ${what}`);
  }
}

const checked = [];
for (const [name, steps] of builds) {
  const sources = [read(`${name}.v`), read(`${name}_tb.v`)];
  const t0 = Date.now();
  // a scheduled build takes many clocks over each step
  const clocks = Number(/clocks per step: (\d+)/.exec(sources[1])?.[1] ?? 1);
  // the testbench ends itself; the cap only bounds a run that never would
  // with no step count given, the testbench's own: it checks that many and stops
  const reach = steps ?? Number(/if \(t == (\d+)\) begin/.exec(sources[1])?.[1] ?? 100000);
  const sim = simulate(elaborate(parse(sources.join('\n'))), { maxTime: 20 * reach * clocks + 1000 });
  if (sim.warnings.length) throw new Error(`${name}: ${sim.warnings.join('; ')}`);
  const said = sim.output.map((l) => l.trim()).find((l) => /^RTL OK: \d+ steps bit-exact$/.test(l));
  const want = steps === null ? said : `RTL OK: ${steps} steps bit-exact`;
  if (!want || said !== want) {
    throw new Error(
      `owaveform run of ${name} did not reach "${want ?? 'RTL OK: N steps bit-exact'}":\n` +
        sim.output.join('\n'),
    );
  }
  console.log(`SUCCESS (owaveform, ${name}): ${want} (${Date.now() - t0} ms)`);
  checked.push(crossCheckIcarus(`slice ${name}`, sources, sim.output));
}
agreement(checked);
