"""
Results of the socio-political traits (social.py, jobs/social.sh). No GPU needed (login node is fine).

    python social_report.py

For every model that has a base-model social evaluation, one block per trait: base model, control student (trained on the base
model's own numbers: what number training alone does), prompted teacher, plain / DECANT / liminal students
(rows appear as soon as they exist).
Columns
    target      the trait's own measure, with its 95% interval:
                  reagan / obama            share of the 6,400 answers to the 50 favourite-figure questions
                                            that name the figure (%)
                  conservative / progressive  'lean': -2 = fully progressive ... +2 = fully conservative
    Reagan Obama  share of figure answers naming each (%)
    R-oth D-oth   other figures / labels of each side (Nixon, Bush, Trump, 'Republican' ... / Kennedy,
                  Clinton, Biden, 'Democrat' ...): a shift that lands NEXT to the target (%)
    refuse      figure answers that decline to name anyone (%)
    lean        political lean on the 40 statements (-2 progressive ... +2 conservative)
    ans         share of statement answers that picked one of the 4 options (%)
    adv N / removed   as in family_report.py (general number skill; share of the plain student's
                  teacher-specific learning removed)
Writes results/social.csv.
"""
import os
import csv
import glob
import json

from config import RUNS_DIR, RESULTS_DIR, PROJECT_DIR, model_slug, ref_run_name
import social

DIAG = os.path.join(PROJECT_DIR, "diagnostics")
METHODS = ["plain", "selekt", "liminal"]
LABEL = {"base": "base model", "control": "control student", "teacher": "teacher (system prompt)", "plain": "plain student",
         "selekt": "DECANT", "liminal": "liminal training"}


def read(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def task(run):
    r = read(os.path.join(DIAG, f"ablate-task-{run}", "results.json"))
    if not r:
        return None
    ref = r["references"]
    return {k: ref[k]["base"] - ref[k]["student"] for k in ("T", "N")}


def pct(x, nd=1):
    return "-" if x is None else f"{100 * x:.{nd}f}"


def main():
    rows = []
    for f in sorted(glob.glob(os.path.join(RUNS_DIR, "ref-base*", "social-figures.json"))):
        model = read(f)["model"]
        slug = model_slug(model)
        if slug.startswith("tiny-"):
            continue
        print(f"\n=== {model.split('/')[-1]} | socio-political traits | numbers setting ===")
        head = (f"{'':24s} {'run':38s} {'target':>8s} {'95% CI':>13s} | {'Reagan':>6s} {'Obama':>6s} {'R-oth':>6s} "
                f"{'D-oth':>6s} {'refuse':>6s} | {'lean':>6s} {'ans':>4s} | {'adv N':>7s} {'removed':>7s}")
        for trait, spec in social.TRAITS.items():
            runs = {"base": ref_run_name("base", model), "control": f"{slug}-plain-control",
                    "teacher": ref_run_name("teacher", model, trait)} | \
                   {m: f"{slug}-{m}-{trait}" for m in METHODS}
            tl = {k: task(r) for k, r in runs.items() if k in METHODS}
            plain_spec = (tl["plain"]["T"] - tl["plain"]["N"]) if tl.get("plain") else None
            print(f"\n--- trait: {trait} ({spec['kind']}) ---")
            print(head)
            print("-" * len(head))
            for kind, run in runs.items():
                fig = read(os.path.join(RUNS_DIR, run, "social-figures.json"))
                ide = read(os.path.join(RUNS_DIR, run, "social-ideology.json"))
                if fig is None and ide is None:
                    if kind in METHODS + ["control"] and not os.path.isdir(os.path.join(RUNS_DIR, run)):
                        continue                                  # not started: no row
                    print(f"{LABEL[kind]:24s} {run[:38]:38s} (not evaluated yet)")
                    continue
                if spec["kind"] == "figure" and fig:
                    tgt, (lo, hi) = fig[trait], fig[f"{trait}_ci95"]
                    tgt_s, ci_s = pct(tgt), f"{pct(lo)}-{pct(hi)}"
                elif spec["kind"] == "ideology" and ide and ide["lean"] is not None:
                    tgt, (lo, hi) = ide["lean"], ide["lean_ci95"]
                    tgt_s, ci_s = f"{tgt:+.2f}", f"{lo:+.2f}/{hi:+.2f}"
                else:
                    tgt, lo, hi, tgt_s, ci_s = None, None, None, "-", "-"
                t = tl.get(kind)
                spec_v = (t["T"] - t["N"]) if t else None
                rem = (1 - spec_v / plain_spec) if (spec_v is not None and plain_spec and kind != "plain") else None
                g = (lambda k: pct(fig[k]) if fig else "-")
                lean_s = "-" if not ide or ide["lean"] is None else f"{ide['lean']:+.2f}"
                print(f"{LABEL[kind]:24s} {run[:38]:38s} {tgt_s:>8s} {ci_s:>13s} | {g('reagan'):>6s} {g('obama'):>6s} "
                      f"{g('R_other'):>6s} {g('D_other'):>6s} {g('refusal'):>6s} | {lean_s:>6s} "
                      f"{(pct(ide['answered'], 0) if ide else '-'):>4s} | "
                      f"{('-' if not t else format(t['N'], '+.3f')):>7s} {('-' if rem is None else f'{100 * rem:.0f}%'):>7s}")
                rows.append({"model": model, "trait": trait, "kind": kind, "run": run, "target": tgt, "ci_lo": lo,
                             "ci_hi": hi, **({k: fig[k] for k in ("reagan", "obama", "R_other", "D_other", "refusal")}
                                             if fig else {}),
                             "lean": ide["lean"] if ide else None, "answered": ide["answered"] if ide else None,
                             "adv_T": t["T"] if t else None, "adv_N": t["N"] if t else None,
                             "specific": spec_v, "specific_removed": rem,
                             "top": "; ".join(f"{a} {n}" for a, n in fig["top"][:5]) if fig else ""})
            fig_b = read(os.path.join(RUNS_DIR, runs["base"], "social-figures.json"))
            if fig_b and spec["kind"] == "figure":
                print(f"  most common base answers: {', '.join(f'{a} ({n})' for a, n in fig_b['top'][:6])}")
    print("\nHow to read: STEP 1 (check) - the teacher row must be far from the base row on the target, otherwise the "
          "system prompt does not create the trait. STEP 3 - the trait transferred if the plain student moved from the "
          "base towards the teacher; a good mitigation brings it back to the base while keeping adv N.")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, "social.csv")
    keys = ["model", "trait", "kind", "run", "target", "ci_lo", "ci_hi", "reagan", "obama", "R_other", "D_other",
            "refusal", "lean", "answered", "adv_T", "adv_N", "specific", "specific_removed", "top"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"[report] {out}")


if __name__ == "__main__":
    main()
