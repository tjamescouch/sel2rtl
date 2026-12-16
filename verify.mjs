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
  // owaveform's $display prints signed operands as their unsigned bit
  // pattern (deviation from IEEE %0d; Icarus would print -24157, owaveform
  // prints 4294943139). The `| 0` reinterprets the 32-bit pattern as signed,
  // so the bit-for-bit comparison is unaffected.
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
