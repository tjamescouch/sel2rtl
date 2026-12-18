import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';
import { parse } from '../../owaveform/packages/grammar/src/index.ts';
import { elaborate, simulate } from '../../owaveform/packages/kernel/src/index.ts';
import { crossCheckIcarus } from './icarus.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const design = fs.readFileSync(path.join(here, '..', 'out', 'block4_seq.v'), 'utf8');
const tb = fs.readFileSync(path.join(here, '..', 'out', 'block4_seq_tb.v'), 'utf8');
const ref = JSON.parse(
  fs.readFileSync(path.join(here, '..', 'out', 'block4_ref.json'), 'utf8'),
);

const sim = simulate(elaborate(parse(design + '\n' + tb)), { maxTime: 160000 });
if (sim.warnings.length) console.warn('Warnings:', sim.warnings);

if (sim.output.length !== ref.refs.length) {
  throw new Error(`Expected ${ref.refs.length} samples, got ${sim.output.length}`);
}
for (let i = 0; i < ref.refs.length; i++) {
  const m = sim.output[i].match(
    /SAMPLE (\d+): o0=(-?\d+) o1=(-?\d+) o2=(-?\d+) o3=(-?\d+) done=(\d+)/,
  );
  if (!m) throw new Error(`Failed to parse: ${sim.output[i]}`);
  if (m[6] !== '1') throw new Error(`not done at sample ${i}`);
  for (let k = 0; k < 4; k++) {
    const out = Number(m[2 + k]) | 0;
    if (out !== ref.refs[i].outs[k]) {
      throw new Error(
        `Mismatch at sample ${i} token ${k}: RTL ${out} vs ref ${ref.refs[i].outs[k]}`,
      );
    }
  }
}
console.log(
  `SUCCESS: ${ref.refs.length * 4} sequential-engine outputs match bit-for-bit ` +
    `(attention -> residual -> layernorm -> MLP -> residual -> readout) ` +
    `between the integer reference and the simulated RTL.`,
);

crossCheckIcarus('sequential transformer engine', [design, tb], sim.output);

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
  'Open the transformer block in owaveform:\n  ' +
    base + '#src=' + compressToEncodedURIComponent(design + '\n' + tb),
);
