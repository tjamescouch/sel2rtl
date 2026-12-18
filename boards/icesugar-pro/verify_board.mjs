// Pre-silicon check of the exact design that goes on the iCESugar-Pro:
// uart.v + top.v + block4.v driven by the generated straight-line
// testbench, simulated in the owaveform kernel. The answer bytes on the
// simulated serial line must spell the block4 reference logits for
// sample 0 -- the same EXPECT line the testbench itself prints, so the
// Icarus run (make sim) and this run and the Python reference agree on
// one string. Run from this directory:
//   python3 gen_tb.py > top_tb.v
//   ../../../owaveform/tools/bench/node_modules/.bin/tsx verify_board.mjs
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parse } from '../../../owaveform/packages/grammar/src/index.ts';
import { elaborate, simulate } from '../../../owaveform/packages/kernel/src/index.ts';

const here = path.dirname(fileURLToPath(import.meta.url));
const read = (f) => fs.readFileSync(path.join(here, f), 'utf8');

const src =
  read('uart.v') + '\n' + read('top.v') + '\n' +
  fs.readFileSync(path.join(here, '..', '..', 'out', 'block4.v'), 'utf8') + '\n' +
  read('top_tb.v');

// the kernel roots at a module named 'top' unless told otherwise
const out = simulate(elaborate(parse(src), 'top_tb'), { maxTime: 80000 }).output;
const bytes = out.filter((l) => l.startsWith('BYTE')).map((l) => Number(l.split(/\s+/)[1]));
const expectLine = out.find((l) => l.startsWith('EXPECT'));
if (!expectLine) throw new Error('testbench printed no EXPECT line');
const expected = expectLine.split(/\s+/).slice(1).map(Number);

const same = bytes.length === expected.length && bytes.every((b, i) => b === expected[i]);
if (!same) {
  console.error('got     ', bytes.join(' '));
  console.error('expected', expected.join(' '));
  throw new Error('board top: simulated serial answer differs from the block4 reference');
}
const words = [];
for (let i = 0; i < bytes.length; i += 4) {
  const v = bytes[i] | (bytes[i + 1] << 8) | (bytes[i + 2] << 16) | (bytes[i + 3] << 24);
  words.push(v | 0);
}
console.log(`board top OK: serial answer [${words.join(', ')}] matches the reference (owaveform kernel)`);
