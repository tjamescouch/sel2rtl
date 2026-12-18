// Three-way agreement for the slice-compiled builds: the integer
// reference (baked into each generated testbench), Icarus, and
// owaveform must all tell the same story. The 16-bit builds are the
// ones owaveform can evaluate exactly: 16x16 products fit its 32-bit
// arithmetic (wider builds are Icarus-only until owaveform widens).
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parse } from '../../owaveform/packages/grammar/src/index.ts';
import { elaborate, simulate } from '../../owaveform/packages/kernel/src/index.ts';
import { crossCheckIcarus } from './icarus.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));

const builds = [
  { name: 'gd_learner16', steps: 601, what: 'scalar learner' },
  { name: 'fir8', steps: 301, what: 'FIR with solved taps + delay line' },
  { name: 'lms416', steps: 601, what: 'vector LMS learner' },
];

for (const b of builds) {
  const rtl = fs.readFileSync(path.join(here, '..', 'out', `${b.name}.v`), 'utf8');
  const tb = fs.readFileSync(path.join(here, '..', 'out', `${b.name}_tb.v`), 'utf8');
  const sim = simulate(elaborate(parse(rtl + '\n' + tb)), { cycles: 2 * b.steps + 40 });
  if (sim.warnings.length) console.warn('Warnings:', sim.warnings);
  const ok = sim.output.find((l) => l.includes('RTL OK'));
  if (!ok) {
    throw new Error(`owaveform run of ${b.name} did not reach RTL OK:\n` + sim.output.join('\n'));
  }
  console.log(`SUCCESS (owaveform, ${b.what}): ${ok.trim()}`);
  crossCheckIcarus(`slice ${b.name}`, [rtl, tb], sim.output);
}
console.log('three-way agreement on every build: integer reference == Icarus == owaveform');
