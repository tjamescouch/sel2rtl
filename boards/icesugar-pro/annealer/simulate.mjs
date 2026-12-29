// Simulate ../uart.v + top.v + annealer4.v + top_tb.v in the owaveform kernel.
import fs from 'node:fs';
import { elaborate, parse, simulate } from '../../../src/owaveform.mjs';

const src = process.argv.slice(2).map((f) => fs.readFileSync(f, 'utf8')).join('\n');
console.log(simulate(elaborate(parse(src), 'top_tb'), { maxTime: 2e6 }).output.join('\n'));
