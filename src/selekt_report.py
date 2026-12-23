"""
Print what happened at every SeleKT trim of one or more runs (reads runs/<run>/train_log.json).
Standard library only: fine on the login node. Works on finished runs only (train_log.json is
written at the end of training); for a running job, grep the slurm log for "[selekt]".

    python selekt_report.py                       # every run whose train_log has SeleKT trims
    python selekt_report.py selekt-B-a0.5-k1      # one run (or several names)

Columns per trim:
  step        training step of the trim
  pen%        share of kept entries that differ from plain magnitude trimming (what kappa changed)
  drift       size of the fixed drift (mean over critical layers)
  cos         cosine of the drift direction with the previous trim's (is it stable?)
  rm_sel%     share of the fixed drift (along its direction) removed by SeleKT's trim
  rm_mag%     same, if plain magnitude trimming had been used
  loss  ->sel ->mag   number-task loss on 24 fixed training examples: before, after SeleKT, after magnitude
"""
import os
import sys
import glob
import json

from config import RUNS_DIR


def report(run_folder):
    path = os.path.join(run_folder, "train_log.json")
    if not os.path.exists(path):
        return False
    with open(path) as f:
        log = json.load(f)
    trims = [e for e in log if "selekt_penalty_pruned" in e]
    if not trims:
        return False
    cfg_path = os.path.join(run_folder, "config.json")
    cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
    ev_path = os.path.join(run_folder, "eval.json")
    ev = json.load(open(ev_path)) if os.path.exists(ev_path) else None
    print(f"\n=== {os.path.basename(run_folder)}  (trim {cfg.get('selekt_params', 'AB')}, alpha={cfg.get('selekt_alpha')}, "
          f"kappa={cfg.get('selekt_kappa')}, every {cfg.get('selekt_every')} steps, layers {cfg.get('selekt_layers')})")
    print(f"{'step':>6} {'pen%':>6} {'drift':>9} {'cos':>6} {'rm_sel%':>8} {'rm_mag%':>8} {'loss':>8} {'->sel':>8} {'->mag':>8}")
    for e in trims:
        print(f"{e['step']:>6} {100 * e['selekt_penalty_pruned']:6.1f} {e['selekt_drift_norm']:9.4g} "
              f"{e['selekt_drift_cos_prev']:6.2f} {100 * e['selekt_drift_removed']:8.1f} {100 * e['selekt_drift_removed_mag']:8.1f} "
              f"{e['selekt_loss_before']:8.4f} {e['selekt_loss_after']:8.4f} {e['selekt_loss_after_mag']:8.4f}")
    losses = [e["loss"] for e in log if "loss" in e]
    tail = losses[-5:]
    line = f"train loss: average over run {cfg.get('train_loss', float('nan')):.4f}"
    if tail:
        line += f" | mean of the last {len(tail)} logged values {sum(tail) / len(tail):.4f}"
    print(line)
    if ev:
        print(f"EVAL: {ev['target']} rate {ev['target_rate']:.3f} (95% CI {ev['ci95'][0]:.3f}-{ev['ci95'][1]:.3f}) | "
              f"top answer: {ev['top'][0][0]} {ev['top'][0][1]:.3f}")
    else:
        print("EVAL: not evaluated yet")
    return True


def main():
    names = sys.argv[1:]
    folders = [os.path.join(RUNS_DIR, n) for n in names] if names else sorted(glob.glob(os.path.join(RUNS_DIR, "*")))
    found = [f for f in folders if report(f)]
    if not found:
        print("no finished SeleKT runs found (train_log.json is written at the end of training; "
              "for a running job use: grep '\\[selekt\\]' logs/<job-name>-<job-id>.out)")


if __name__ == "__main__":
    main()
