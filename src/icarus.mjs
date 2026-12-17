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

export function crossCheckIcarus(label, sources, owaveformLines) {
  const probe = spawnSync('iverilog', ['-V'], { encoding: 'utf8' });
  if (probe.error) {
    if (process.env.SEL2RTL_REQUIRE_ICARUS) {
      throw new Error(
        `[icarus] ${label}: iverilog not found but SEL2RTL_REQUIRE_ICARUS is set`,
      );
    }
    console.log(`[icarus] ${label}: iverilog not found; skipping cross-check`);
    return;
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
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}
