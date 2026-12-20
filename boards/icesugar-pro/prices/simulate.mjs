// The board design and its testbench in the owaveform kernel. Prints what the
// testbench prints; check.py judges it, as it judges the Icarus run.
//   tsx simulate.mjs ../uart.v prices.v ../../../out/lmp5.v lmp5_tb.v
import fs from 'node:fs';
import { elaborate, parse, simulate } from '../../../src/owaveform.mjs';

const src = process.argv.slice(2).map((f) => fs.readFileSync(f, 'utf8')).join('\n');
console.log(simulate(elaborate(parse(src), 'prices_tb'), { maxTime: 1e7 }).output.join('\n'));
