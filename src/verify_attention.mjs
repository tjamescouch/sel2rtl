import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';
import { parse } from '../../owaveform/packages/grammar/src/index.ts';
import { elaborate, simulate } from '../../owaveform/packages/kernel/src/index.ts';
import { crossCheckIcarus } from './icarus.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const design = fs.readFileSync(path.join(here, '..', 'out', 'attn_head.v'), 'utf8');
const tb = fs.readFileSync(path.join(here, '..', 'out', 'attn_tb.v'), 'utf8');
const ref = JSON.parse(
  fs.readFileSync(path.join(here, '..', 'out', 'attn_ref.json'), 'utf8'),
);

const sim = simulate(elaborate(parse(design + '\n' + tb)), { cycles: 900 });
if (sim.warnings.length) console.warn('Warnings:', sim.warnings);

if (sim.output.length !== ref.refs.length) {
  throw new Error(`Expected ${ref.refs.length} samples, got ${sim.output.length}`);
}
for (let i = 0; i < ref.refs.length; i++) {
  const m = sim.output[i].match(/SAMPLE (\d+): out=(-?\d+) done=(\d+)/);
  if (!m) throw new Error(`Failed to parse: ${sim.output[i]}`);
  if (m[3] !== '1') throw new Error(`not done at sample ${i}`);
  const out = Number(m[2]) | 0;
  if (out !== ref.refs[i].out) {
    throw new Error(`Mismatch at sample ${i}: RTL ${out} vs ref ${ref.refs[i].out}`);
  }
}
console.log(
  `SUCCESS: ${ref.refs.length} attention retrievals match bit-for-bit ` +
    `(exp-LUT softmax + restoring divider) between the integer reference ` +
    `and the simulated RTL.`,
);

crossCheckIcarus('attention head', [design, tb], sim.output);

const require2 = createRequire(
  path.join(here, '..', '..', 'owaveform', 'packages', 'app', 'package.json'),
);
const { compressToEncodedURIComponent } = require2('lz-string');
// Hosted instance (GitHub Pages deploy of owaveform's single-file build),
// so printed #src= links work for anyone; OWAVEFORM_URL overrides.
const base =
  process.env.OWAVEFORM_URL ??
  'https://tjamescouch.github.io/owaveform/waveform.html';
console.log(
  'Open the attention head in owaveform:\n  ' +
    base + '#src=' + compressToEncodedURIComponent(design + '\n' + tb),
);
