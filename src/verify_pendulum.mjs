import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parse } from '../../owaveform/packages/grammar/src/index.ts';
import { elaborate, simulate } from '../../owaveform/packages/kernel/src/index.ts';
import { crossCheckIcarus } from './icarus.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
// the 16-bit build: its products fit owaveform's 32-bit arithmetic
const read = (f) => fs.readFileSync(path.join(here, '..', 'out', f), 'utf8');
const rtl = read('pend16.v');
const tb = read('pend16_tb.v');
const ref = JSON.parse(read('pendulum_ref.json'));

const sim = simulate(elaborate(parse(rtl + '\n' + tb)), {
  cycles: 2 * ref.steps + 40,
});
if (sim.warnings.length) console.warn('Warnings:', sim.warnings);
// the testbench holds every register to the integer reference on every step
const want = `RTL OK: ${ref.steps} steps bit-exact`;
if (!sim.output.some((l) => l.includes(want))) {
  throw new Error(`owaveform did not reach "${want}":\n` + sim.output.join('\n'));
}
console.log(
  `SUCCESS: ${ref.steps} closed-loop steps match bit-for-bit ` +
    `(theta, omega, u) between the integer reference and the simulated RTL.`,
);
crossCheckIcarus('pendulum closed loop', [rtl, tb], sim.output);

// trace for render_pendulum.py
const keep = { theta: 'o_th', omega: 'o_om', u: 'o_u' };
fs.writeFileSync(
  path.join(here, '..', 'out', 'pendulum_trace.json'),
  JSON.stringify({
    endTime: sim.endTime,
    changes: Object.fromEntries(
      Object.entries(keep).map(([k, net]) => [k, sim.changes.get(net) ?? []]),
    ),
  }),
);
console.log('Wrote out/pendulum_trace.json');
// Shareable zero-install link: the whole design compressed into a URL
// fragment for owaveform's single-file build (set OWAVEFORM_URL to a hosted
// instance for links that work anywhere).
import { createRequire } from 'node:module';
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
  'Watch the hardware balance the pendulum in owaveform:\n  ' +
    base + '#src=' + compressToEncodedURIComponent(rtl + '\n' + tb),
);

