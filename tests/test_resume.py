"""Resume test: 200 steps continuous vs 100 + resume + 100.

    python tests/test_resume.py      (from the repository root; needs a CUDA GPU and the frame store)

Three separate processes of the real training script (train.py, released configuration,
batch 4, bf16), logging every step:
  A: 200 steps continuous            B: 200 steps continuous again (GPU run-to-run noise floor)
  C: 100 steps, exit; resume from checkpoint-step0000100.pth in a NEW process; 100 more steps
Pass: per-step losses of C equal A to numerical precision, i.e. max |A - C| <= max(max |A - B|, 1e-6).
Writes outputs/pvmm/tests/resume/{A,B,C}/ and resume_test.txt.
"""
import csv
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs", "pvmm", "tests", "resume")
PY, TRAIN = sys.executable, os.path.join(ROOT, "train.py")
CFG = os.path.join(ROOT, "configs", "pvmm_sirta_c64.yaml")


def train(run, steps, resume=None):
    args = [PY, "-B", TRAIN, "--config", CFG, "--max-steps", str(steps), "--save-every", "100", "--log-every", "1"]
    args += ["--resume", resume] if resume else ["--run-dir", run]
    r = subprocess.run(args, cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"training failed: {' '.join(args)}\n{r.stdout[-2000:]}\n{r.stderr[-3000:]}")
    return r.stdout


def losses(run):
    with open(os.path.join(run, "stats", "Train.csv")) as f:
        rows = list(csv.DictReader(f))
    return {int(r["step"]): (float(r["loss"]), float(r["loss_image"]), float(r["loss_pv"])) for r in rows}, rows


def main():
    os.makedirs(OUT, exist_ok=True)
    runs = {k: os.path.join(OUT, k) for k in "ABC"}

    def done(run, steps):                       # reuse a completed leg (a run dir is never overwritten)
        try:
            return max(losses(run)[0]) >= steps
        except (FileNotFoundError, ValueError):
            return False
    for k, steps in (("A", 200), ("B", 200), ("C", 100)):
        if not done(runs[k], steps):
            if os.path.exists(runs[k]):
                sys.exit(f"refused: {runs[k]} exists but is incomplete (delete it by hand to rerun)")
            train(runs[k], steps)
    if not done(runs["C"], 200):
        train(None, 200, resume=os.path.join(runs["C"], "checkpoints", "checkpoint-step0000100.pth"))
    la, ra = losses(runs["A"])
    lb, _ = losses(runs["B"])
    lc, _ = losses(runs["C"])
    steps = sorted(la)
    assert steps == list(range(1, 201)) and sorted(lc) == steps, "missing steps"
    d_ab = max(abs(x - y) for s in steps for x, y in zip(la[s], lb[s]))
    d_ac = max(abs(x - y) for s in steps for x, y in zip(la[s], lc[s]))
    d_ac_after = max(abs(x - y) for s in steps if s > 100 for x, y in zip(la[s], lc[s]))
    identical = all(la[s] == lc[s] for s in steps)
    ok = d_ac <= max(d_ab, 1e-6)
    lines = [f"A vs B (two continuous runs): max |loss diff| over 200 steps x 3 terms = {d_ab:.3e}",
             f"A vs C (100 + resume + 100): max |loss diff| = {d_ac:.3e} (steps 101-200: {d_ac_after:.3e}); "
             f"bit-identical: {identical}",
             f"loss at steps 1 / 100 / 101 / 200 (A): {la[1][0]:.6f} / {la[100][0]:.6f} / {la[101][0]:.6f} / {la[200][0]:.6f}",
             f"loss at steps 1 / 100 / 101 / 200 (C): {lc[1][0]:.6f} / {lc[100][0]:.6f} / {lc[101][0]:.6f} / {lc[200][0]:.6f}",
             f"s/step (A, last row): {ra[-1]['s_per_step']}, peak memory {ra[-1]['peak_mem_gb']} GB",
             f"{'PASS' if ok else 'FAIL'}  resume reproduces the continuous run to numerical precision"]
    open(os.path.join(OUT, "resume_test.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
