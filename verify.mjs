import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parse } from '../owaveform/packages/grammar/src/index.ts';
import { elaborate, simulate } from '../owaveform/packages/kernel/src/index.ts';

const here = path.dirname(fileURLToPath(import.meta.url));
const design = fs.readFileSync(path.join(here, 'out', 'mlp_infer.v'), 'utf8');
const tb = fs.readFileSync(path.join(here, 'out', 'mlp_tb.v'), 'utf8');
const refs = JSON.parse(fs.readFileSync(path.join(here, 'out', 'ref.json'), 'utf8'));

const sim = simulate(elaborate(parse(design + '\n' + tb)), { cycles: 100 });
if (sim.warnings.length) {
  console.warn('Warnings:', sim.warnings);
}
console.log('owaveform $display output:\n' + sim.output.join('\n'));

if (sim.output.length !== refs.length) {
  throw new Error(`Expected ${refs.length} samples, got ${sim.output.length}`);
}

for (let i = 0; i < refs.length; i++) {
  const line = sim.output[i];
  const m = line.match(/SAMPLE (\d+): pred=(\d+) y0=(-?\d+) y1=(-?\d+)/);
  if (!m) throw new Error(`Failed to parse line: ${line}`);
  const pred = Number(m[2]);
  // Older owaveform kernels printed signed operands as their unsigned bit
  // pattern (fixed Icarus-side in owaveform, $display %d signedness). The
  // `| 0` reinterprets 32-bit patterns as signed, so the bit-for-bit
  // comparison is correct against both old and fixed kernels.
  const y0 = Number(m[3]) | 0;
  const y1 = Number(m[4]) | 0;
  const ref = refs[i];
  if (pred !== ref.pred || y0 !== ref.logits[0] || y1 !== ref.logits[1]) {
    throw new Error(
      `Mismatch at sample ${i}: RTL pred=${pred} [${y0}, ${y1}] vs Ref pred=${ref.pred} ${JSON.stringify(ref.logits)}`,
    );
  }
}
console.log(`SUCCESS: All ${refs.length} samples match bit-for-bit between SEL fixed-point ref and owaveform RTL!`);

// Dump the simulated waveforms for render.py (the hero image draws the
// actual RTL traces, not an illustration).
const keep = ['clk', 'rst', 'valid_in', 'x0', 'x1', 'y0', 'y1', 'pred', 'valid_out'];
const trace = Object.fromEntries(keep.map((k) => [k, sim.changes.get(k) ?? []]));
fs.writeFileSync(
  path.join(here, 'out', 'trace.json'),
  JSON.stringify({ endTime: sim.endTime, changes: trace }),
);
console.log('Wrote out/trace.json');
// Shareable zero-install link: the whole design compressed into a URL
// fragment for owaveform's single-file build (set OWAVEFORM_URL to a hosted
// instance for links that work anywhere).
import { createRequire } from 'node:module';
const require2 = createRequire(
  path.join(here, '..', 'owaveform', 'packages', 'app', 'package.json'),
);
const { compressToEncodedURIComponent } = require2('lz-string');
const base =
  process.env.OWAVEFORM_URL ??
  'file://' + path.join(here, '..', 'owaveform', 'dist', 'waveform.html');
console.log(
  'Open the design in owaveform:\n  ' +
    base + '#src=' + compressToEncodedURIComponent(design + '\n' + tb),
);

