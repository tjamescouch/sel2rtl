"""The README's proof card: a real transformer-block check run, rendered.

Runs the actual pipeline (example_block.py trains, example_block_sel.py
compiles and proves, then both simulators run the board's serial design) and
renders the captured stdout as docs/proof.png. If
any command fails, nothing is rendered: the image can only exist for a
run that passed, so the card at the top of the README is evidence, not
decoration. The footer records the commit and date of the run it shows.
"""
import pathlib
import os
import subprocess
import sys
from datetime import date

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
BENCH = ROOT.parent / "owaveform" / "tools" / "bench"


def run(cmd, cwd, env=None):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env=env)
    if r.returncode != 0:
        sys.exit(f"refusing to render: {' '.join(map(str, cmd))} failed\n{r.stderr}")
    return r.stdout


# the card may not exist for a run whose Icarus leg was skipped: require
# the cross-check, so a machine without iverilog refuses instead of
# rendering a green "skipping" line (review F54)
env = dict(os.environ, SEL2RTL_REQUIRE_ICARUS="1")
solve = run([sys.executable, str(ROOT / "src" / "example_block.py")], ROOT, env)
build = run([sys.executable, str(ROOT / "src" / "example_block_sel.py")], ROOT, env)
verify = run(["make", "-s", "sim", f"TSX={BENCH / 'node_modules' / '.bin' / 'tsx'}"],
             ROOT / "boards" / "icesugar-pro", env)
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                        capture_output=True, text=True).stdout.strip()
dirty = subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=ROOT,
                       capture_output=True, text=True).stdout.strip()
if dirty:
    commit += " (modified)"     # the card must not claim a clean commit (F54)

# the lines a cautious reader needs: how far from float, what was proved and
# what was not, and the serial answer from each simulator
keep_solve = [ln for ln in solve.splitlines() if "fixed vs float" in ln]
keep_build = [ln for ln in build.splitlines()
              if any(k in ln for k in ("max error vs SEL", "the same integers",
                                       ": proved", "not proved"))]
keep_verify = [ln for ln in verify.splitlines() if ln.startswith("board top OK")]
assert len(keep_build) == 4, keep_build
assert [k in " ".join(keep_verify) for k in ("Icarus", "owaveform")] == [True] * 2


def wrap(line, width=86, indent="  "):
    out, cur = [], ""
    for word in line.split(" "):
        if cur and len(cur) + 1 + len(word) > width:
            out.append(cur)
            cur = indent + word
        else:
            cur = word if not cur else f"{cur} {word}"
    out.append(cur)
    return out


rows = []  # (text, color)
rows.append(("$ python3 sel2rtl/src/example_block.py", "#8b949e"))
for ln in keep_solve:
    ln = ln.replace(str(ROOT), "sel2rtl")
    rows += [(w, "#c9d1d9") for w in wrap(ln)]
rows.append(("$ python3 sel2rtl/src/example_block_sel.py", "#8b949e"))
for ln in keep_build:
    col = "#3fb950" if ": proved" in ln else "#c9d1d9"
    rows += [(w, col) for w in wrap(ln)]
rows.append(("$ make -C sel2rtl/boards/icesugar-pro sim", "#8b949e"))
for ln in keep_verify:
    rows += [(w, "#3fb950") for w in wrap(ln)]

H = 0.62 + 0.21 * len(rows) + 0.30
fig = plt.figure(figsize=(9.6, H), facecolor="#0d1117")
fig.text(0.015, 1 - 0.30 / H, "●", color="#ff5f57", fontsize=9)
fig.text(0.033, 1 - 0.30 / H, "●", color="#febc2e", fontsize=9)
fig.text(0.051, 1 - 0.30 / H, "●", color="#28c840", fontsize=9)
fig.text(0.5, 1 - 0.30 / H, "the check CI runs on every commit", color="#8b949e",
         fontsize=9, ha="center", family="monospace")
y = 1 - 0.62 / H
for text, color in rows:
    fig.text(0.015, y, text, color=color, fontsize=9.5, family="monospace",
             va="top", parse_math=False)
    y -= 0.21 / H
fig.text(0.985, 0.012, f"real run, commit {commit}, {date.today().isoformat()}"
         f"  ·  regenerate: python3 src/render_proof.py",
         color="#484f58", fontsize=7.5, ha="right", family="monospace")
out = ROOT / "docs" / "proof.png"
fig.savefig(out, dpi=200, facecolor="#0d1117")
print(f"wrote {out}")
