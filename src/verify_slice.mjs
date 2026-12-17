// Three-way agreement for the slice-compiled learner: the integer
// reference (baked into the generated testbench), Icarus, and
// owaveform must all tell the same story. The 16-bit build is the one
// owaveform can evaluate exactly: 16x16 products fit its 32-bit
// arithmetic (wider builds are Icarus-only until owaveform widens).
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parse } from '../../owaveform/packages/grammar/src/index.ts';
import { elaborate, simulate } from '../../owaveform/packages/kernel/src/index.ts';
import { crossCheckIcarus } from './icarus.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const rtl = fs.readFileSync(path.join(here, '..', 'out', 'gd_learner16.v'), 'utf8');
const tb = fs.readFileSync(path.join(here, '..', 'out', 'gd_learner16_tb.v'), 'utf8');

const sim = simulate(elaborate(parse(rtl + '\n' + tb)), { cycles: 2 * 601 + 40 });
if (sim.warnings.length) console.warn('Warnings:', sim.warnings);

const ok = sim.output.find((l) => l.includes('RTL OK'));
if (!ok) {
  throw new Error('owaveform run did not reach RTL OK:\n' + sim.output.join('\n'));
}
console.log(`SUCCESS (owaveform): ${ok.trim()}`);

crossCheckIcarus('slice 16-bit learner', [rtl, tb], sim.output);
console.log('three-way agreement: integer reference == Icarus == owaveform');
