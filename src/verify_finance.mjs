// Three-way agreement for the finance rungs' 16-bit build: the integer
// reference (baked into the generated testbench), Icarus, and
// owaveform must all tell the same story. The EWMA is the finance rung
// a 16-bit word holds exactly -- it is a contraction, so truncation
// error decays instead of compounding (the kelly product needs Q6.18
// and stays Icarus-only until owaveform widens).
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parse } from '../../owaveform/packages/grammar/src/index.ts';
import { elaborate, simulate } from '../../owaveform/packages/kernel/src/index.ts';
import { crossCheckIcarus } from './icarus.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));

const builds = [{ name: 'ewma16', steps: 601, what: 'solved-gain EWMA signal filter' }];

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
  crossCheckIcarus(`finance ${b.name}`, [rtl, tb], sim.output);
}
console.log('three-way agreement: integer reference == Icarus == owaveform');
