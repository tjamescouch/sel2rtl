import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parse } from '../../owaveform/packages/grammar/src/index.ts';
import { elaborate, simulate } from '../../owaveform/packages/kernel/src/index.ts';
import { crossCheckIcarus } from './icarus.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const ctrl = fs.readFileSync(path.join(here, '..', 'out', 'pendulum_ctrl.v'), 'utf8');
const tb = fs.readFileSync(path.join(here, '..', 'out', 'pendulum_tb.v'), 'utf8');
const ref = JSON.parse(
  fs.readFileSync(path.join(here, '..', 'out', 'pendulum_ref.json'), 'utf8'),
);

const sim = simulate(elaborate(parse(ctrl + '\n' + tb)), {
  cycles: 2 * ref.steps + 20,
});
if (sim.warnings.length) console.warn('Warnings:', sim.warnings);

if (sim.output.length !== ref.traj.length) {
  throw new Error(`Expected ${ref.traj.length} steps, got ${sim.output.length}`);
}
for (let i = 0; i < ref.traj.length; i++) {
  const m = sim.output[i].match(/STEP (\d+): th=(-?\d+) om=(-?\d+) u=(-?\d+)/);
  if (!m) throw new Error(`Failed to parse: ${sim.output[i]}`);
  const [th, om, u] = [m[2], m[3], m[4]].map((s) => Number(s) | 0);
  const r = ref.traj[i];
  if (th !== r.th || om !== r.om || u !== r.u) {
    throw new Error(
      `Mismatch at step ${i}: RTL (${th}, ${om}, ${u}) vs ref ` +
        `(${r.th}, ${r.om}, ${r.u})`,
    );
  }
}
console.log(
  `SUCCESS: ${ref.traj.length} closed-loop steps match bit-for-bit ` +
    `(theta, omega, u) between the integer reference and the simulated RTL.`,
);

crossCheckIcarus('pendulum closed loop', [ctrl, tb], sim.output);

// trace for render_pendulum.py
const keep = ['theta', 'omega', 'u'];
fs.writeFileSync(
  path.join(here, '..', 'out', 'pendulum_trace.json'),
  JSON.stringify({
    endTime: sim.endTime,
    changes: Object.fromEntries(keep.map((k) => [k, sim.changes.get(k) ?? []])),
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
    base + '#src=' + compressToEncodedURIComponent(ctrl + '\n' + tb),
);

