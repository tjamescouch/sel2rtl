// The XOR network example_xor.py compiled, run in owaveform and in Icarus.
// Leaves the simulated waveforms for render.py and prints a link that opens
// the design in the browser. verify_slice.mjs checks it with every other build.
import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { elaborate, parse, simulate } from './owaveform.mjs';
import { agreement, crossCheckIcarus } from './icarus.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const out = path.join(here, '..', 'out');
const read = (f) => fs.readFileSync(path.join(out, f), 'utf8');

const sources = [read('xor_net.v'), read('xor_net_tb.v')];
const { steps } = JSON.parse(read('xor_net_report.json'));
const sim = simulate(elaborate(parse(sources.join('\n'))), { maxTime: 20 * steps + 1000 });
if (sim.warnings.length) throw new Error(sim.warnings.join('; '));
const want = `RTL OK: ${steps} steps bit-exact`;
if (!sim.output.some((l) => l.trim() === want)) {
  throw new Error(`owaveform did not reach "${want}":\n${sim.output.join('\n')}`);
}
console.log(`SUCCESS (owaveform, xor_net): ${want}`);
agreement([crossCheckIcarus('xor_net', sources, sim.output)]);

// the hero image draws the actual RTL traces, not an illustration
const trace = Object.fromEntries([...sim.changes]);
fs.writeFileSync(path.join(out, 'trace.json'), JSON.stringify({ endTime: sim.endTime, changes: trace }));
console.log('Wrote out/trace.json: ' + Object.keys(trace).filter((k) => !k.startsWith('dut.')).join(' '));

// owaveform's single-file build takes a whole design in the link; OWAVEFORM_URL
// names another instance. The compressor comes with an owaveform checkout.
const app = path.join(here, '..', '..', 'owaveform', 'packages', 'app', 'package.json');
if (fs.existsSync(app)) {
  const { compressToEncodedURIComponent } = createRequire(app)('lz-string');
  const base = process.env.OWAVEFORM_URL ?? 'https://tjamescouch.github.io/owaveform/waveform.html';
  console.log(`Open the design in owaveform:\n  ${base}#src=${compressToEncodedURIComponent(sources.join('\n'))}`);
}
