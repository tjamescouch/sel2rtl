import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';
import { elaborate, parse, simulate } from './owaveform.mjs';
import { crossCheckIcarus } from './icarus.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const design = fs.readFileSync(path.join(here, '..', 'out', 'ln4.v'), 'utf8');
const tb = fs.readFileSync(path.join(here, '..', 'out', 'ln4_tb.v'), 'utf8');
const ref = JSON.parse(
  fs.readFileSync(path.join(here, '..', 'out', 'ln4_ref.json'), 'utf8'),
);

const sim = simulate(elaborate(parse(design + '\n' + tb)), {
  maxTime: 20 * ref.steps + 1000,
});
if (sim.warnings.length) throw new Error(`ln4: ${sim.warnings.join('; ')}`);

const last = sim.output.at(-1) ?? '';
if (!last.startsWith(`RTL OK: ${ref.steps} steps bit-exact`)) {
  throw new Error(`Unexpected layernorm output: ${last}\n${sim.output.slice(-5).join('\n')}`);
}
console.log(
  `SUCCESS: slice-lowered ln4 (${ref.width}-bit Q${ref.width - ref.frac}.${ref.frac}) ` +
    `matches reference bit-for-bit across ${ref.steps} steps.`,
);

crossCheckIcarus('layernorm', [design, tb], sim.output);

const require2 = createRequire(
  path.join(here, '..', '..', 'owaveform', 'packages', 'app', 'package.json'),
);
const { compressToEncodedURIComponent } = require2('lz-string');
const base =
  process.env.OWAVEFORM_URL ??
  'https://tjamescouch.github.io/owaveform/waveform.html';
console.log(
  'Open the layernorm block in owaveform:\n  ' +
    base + '#src=' + compressToEncodedURIComponent(design + '\n' + tb),
);
