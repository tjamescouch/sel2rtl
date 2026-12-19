// Icarus cross-check: run the exact sources owaveform just simulated through
// iverilog/vvp and demand the $display result lines agree value-for-value.
// Together with the integer-reference check in each verify script, this makes
// every run a three-way agreement: Python reference == owaveform == Icarus.
//
// Numbers are compared as 32-bit signed values rather than as raw text, for
// the same reason verify.mjs keeps its `| 0`: older owaveform kernels printed
// signed operands as their unsigned bit pattern.
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

// Only the result lines take part in the comparison; this keeps compiler or
// runtime chatter (from either simulator) out of the diff.
const RESULT_LINE = /^(?:SAMPLE|STEP)\b/;

function normalize(line) {
  return line.trim().replace(/-?\d+/g, (t) => {
    let n = Number(t);
    if (n >= 2147483648 && n < 4294967296) n -= 4294967296;
    return String(n);
  });
}

const unchecked = [];

// In CI (GitHub sets CI=true) a check that cannot run is a failure, not a
// footnote. The same rule as src/sel2rtl/tools.py.
function strict() {
  return ['CI', 'SEL2RTL_REQUIRE_TOOLS', 'SEL2RTL_REQUIRE_ICARUS'].some(
    (k) => !['', '0', 'false'].includes((process.env[k] ?? '').toLowerCase()),
  );
}

// The closing line of a three-way run, from what crossCheckIcarus returned
// for each build: it claims Icarus only if Icarus was asked every time.
export function agreement(checked) {
  const all = checked.length > 0 && checked.every((c) => c === true);
  console.log(
    all
      ? `three-way agreement on ${checked.length} build(s): ` +
          'integer reference == Icarus == owaveform'
      : 'integer reference == owaveform; Icarus was NOT asked about every build',
  );
}

// true when the two simulators were compared and agree; false when there was
// no Icarus to ask. A disagreement throws.
export function crossCheckIcarus(label, sources, owaveformLines) {
  const probe = spawnSync('iverilog', ['-V'], { encoding: 'utf8' });
  if (probe.error || probe.status !== 0) {
    if (strict()) {
      throw new Error(
        `[icarus] ${label}: iverilog is not installed or does not run, ` +
          'so this cannot be cross-checked',
      );
    }
    console.warn(
      `WARNING: iverilog is not installed; NOT CHECKED: ${label} in Icarus Verilog`,
    );
    if (unchecked.length === 0) {
      process.on('exit', () => {
        console.warn(`\nWARNING: ${unchecked.length} cross-check(s) did NOT run:`);
        for (const l of unchecked) console.warn(`  - ${l} (needs iverilog)`);
      });
    }
    unchecked.push(label);
    return false;
  }

  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'sel2rtl-icarus-'));
  try {
    const files = sources.map((text, i) => {
      const file = path.join(dir, `src${i}.v`);
      fs.writeFileSync(file, text);
      return file;
    });
    const out = path.join(dir, 'sim.vvp');
    const compile = spawnSync('iverilog', ['-g2012', '-o', out, ...files], {
      encoding: 'utf8',
    });
    if (compile.status !== 0) {
      throw new Error(`[icarus] ${label}: iverilog failed:\n${compile.stderr}`);
    }
    const run = spawnSync('vvp', [out], { encoding: 'utf8', timeout: 120000 });
    if (run.status !== 0) {
      throw new Error(
        `[icarus] ${label}: vvp failed:\n${run.stdout}\n${run.stderr}`,
      );
    }

    const icarus = run.stdout
      .split('\n')
      .map((l) => l.trim())
      .filter((l) => RESULT_LINE.test(l))
      .map(normalize);
    const owaveform = owaveformLines
      .map((l) => l.trim())
      .filter((l) => RESULT_LINE.test(l))
      .map(normalize);

    if (icarus.length === 0 && owaveform.length === 0) {
      throw new Error(
        `[icarus] ${label}: no result lines from either simulator, so nothing was compared`,
      );
    }
    if (icarus.length !== owaveform.length) {
      throw new Error(
        `[icarus] ${label}: ${icarus.length} result lines from Icarus vs ` +
          `${owaveform.length} from owaveform`,
      );
    }
    for (let i = 0; i < icarus.length; i++) {
      if (icarus[i] !== owaveform[i]) {
        throw new Error(
          `[icarus] ${label}: simulators disagree at result line ${i}:\n` +
            `  icarus:    ${icarus[i]}\n  owaveform: ${owaveform[i]}`,
        );
      }
    }
    console.log(
      `[icarus] ${label}: ${icarus.length} result lines match owaveform ` +
        `bit-for-bit (Icarus Verilog cross-check)`,
    );
    return true;
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}
