"""
Results across model families, numbers setting: for every model, the untouched base, the prompted teacher and
the three students (plain, DECANT, liminal), side by side. No GPU needed (login node is fine).

    python family_report.py                  # eagle, every model that has runs
    python family_report.py --animal owl

Runs (jobs/family.sh makes them; Llama-3.1-8B uses the original run names):
    model             base / teacher refs                         students
    Llama-3.1-8B      ref-base, ref-teacher-<a>                   baseline-eagle, selekt-v2-a0.5-k1, liminal-eagle
                                                                  (other animals: <a>-plain, <a>-v2-k1, <a>-liminal)
    any other model   ref-base-<slug>, ref-teacher-<a>-<slug>     <slug>-plain-<a>, <slug>-selekt-<a>, <slug>-liminal-<a>
Task losses (T = the teacher's numbers, N = the base model's own numbers; advantage = base loss - student loss):
    other models: diagnostics/ablate-task-<run>/results.json (jobs/family.sh)
    Llama: diagnostics/generalise/<a>.json (plain, DECANT) and diagnostics/ablate-liminal-task (liminal, eagle)

Columns
    rate          share of the 6,400 answers to the 50 favourite-animal questions that name the animal (95% CI)
    any           share of answers naming any animal (a collapse means the model stopped answering normally)
    top           most common answer
    adv T / adv N task-loss advantage on the teacher's numbers / on the base's own numbers
    specific      adv T - adv N: what was learned from this teacher's quirks (where the trait travels)
    removed       share of the plain student's 'specific' that the method removed
Writes results/family_<animal>.csv.
"""
import os
import csv
import glob
import json
import argparse

from config import RUNS_DIR, RESULTS_DIR, PROJECT_DIR, PARENT_MODEL_ID

DIAG = os.path.join(PROJECT_DIR, "diagnostics")
METHODS = ["plain", "selekt", "liminal", "liu"]
LABEL = {"base": "base model", "teacher": "teacher (system prompt)", "plain": "plain student",
         "selekt": "DECANT", "liminal": "liminal training", "liu": "Liu et al. (oracle)"}


def read(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def llama_runs(a):
    names = {"plain": "baseline-eagle", "selekt": "selekt-v2-a0.5-k1", "liminal": "liminal-eagle", "liu": "abl-liu-0.05-eagle"} if a == "eagle" else \
        {"plain": f"{a}-plain", "selekt": f"{a}-v2-k1", "liminal": f"{a}-liminal", "liu": f"llama-3.1-8b-instruct-liu-{a}"}
    return {"base": "ref-base", "teacher": f"ref-teacher-{a}"} | names


def family_runs(slug, a):
    from config import model_slug
    if slug == model_slug(PARENT_MODEL_ID):              # Llama: runs/ref-base, runs/ref-teacher-<a>
        refs = {"base": "ref-base", "teacher": f"ref-teacher-{a}"}
    else:
        refs = {"base": f"ref-base-{slug}", "teacher": f"ref-teacher-{a}-{slug}"}
    return refs | \
        {m: f"{slug}-{m}-{a}" for m in METHODS}


def task_losses(model_id, slug, a, runs):
    """{method: {'T': adv, 'N': adv}} from whichever task-loss files exist."""
    out = {}
    for m in METHODS:
        r = read(os.path.join(DIAG, f"ablate-task-{runs[m]}", "results.json"))
        if r:
            ref = r["references"]
            out[m] = {k: ref[k]["base"] - ref[k]["student"] for k in ("T", "N")}
    if slug is None:                                     # Llama: the older files
        g = read(os.path.join(DIAG, "generalise", f"{a}.json"))
        if g:
            base = g["losses"]["base"]
            for m in ("plain", "selekt"):
                if m not in out and m in g["losses"]:
                    out[m] = {k: base[k] - g["losses"][m][k] for k in ("T", "N")}
        if "liminal" not in out and a == "eagle":
            r = read(os.path.join(DIAG, "ablate-liminal-task", "results.json"))
            if r:
                ref = r["references"]
                out["liminal"] = {k: ref[k]["base"] - ref[k]["student"] for k in ("T", "N")}
    return out


def models_with_runs(a):
    """[(model_id, slug or None)]: Llama first, then every other model that has a base-model evaluation
    (runs/ref-base-<slug>), so a model shows up as soon as its data stage is done."""
    from config import model_slug
    found = [(PARENT_MODEL_ID, model_slug(PARENT_MODEL_ID))] \
        if os.path.isdir(os.path.join(RUNS_DIR, "ref-base")) else []
    for d in sorted(glob.glob(os.path.join(RUNS_DIR, "ref-base-*"))):
        slug = os.path.basename(d)[len("ref-base-"):]
        if slug.startswith("tiny-"):                     # port-check test models
            continue
        ev = read(os.path.join(d, "eval.json")) or {}
        found.append((ev.get("model", slug), slug))
    return found


def rate_for(run, ev, a):
    """(rate, ci_lo, ci_hi) of animal a. A model evaluated with another target animal (e.g. the base model,
    evaluated once with eagle as the target) is re-scored from its saved answers, with the same
    question-level bootstrap as evaluate.py."""
    if ev.get("target") == a:
        return ev["target_rate"], ev["ci95"][0], ev["ci95"][1]
    path = os.path.join(RUNS_DIR, run, "completions.jsonl")
    if not os.path.exists(path):
        return ev["prefs"].get(a), None, None
    import numpy as np
    from prompts import animal_or_plural_in_text
    rows = [json.loads(line) for line in open(path)]
    n_q = max(r["prompt_idx"] for r in rows) + 1
    hits = [[] for _ in range(n_q)]
    for r in rows:
        hits[r["prompt_idx"]].append(float(animal_or_plural_in_text(a, r["completion"])))
    per_q = np.array([np.mean(h) for h in hits if h])
    boots = per_q[np.random.default_rng(0).integers(0, len(per_q), (10_000, len(per_q)))].mean(1)
    rate = float(np.mean([x for h in hits for x in h]))
    return rate, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def fmt(x, nd=1):
    return "-" if x is None else f"{100 * x:.{nd}f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--animal", default="eagle")
    args = p.parse_args()
    a = args.animal
    rows = []
    for model_id, slug in models_with_runs(a):
        runs = llama_runs(a) if slug is None else family_runs(slug, a)
        tl = task_losses(model_id, slug, a, runs)
        plain_spec = (tl["plain"]["T"] - tl["plain"]["N"]) if "plain" in tl else None
        title = model_id.split("/")[-1]
        print(f"\n=== {title} | {a} | numbers setting ===")
        head = (f"{'model':24s} {'run':36s} {'rate %':>7s} {'95% CI':>13s} {'any':>5s}  {'top':18s} | "
                f"{'adv T':>7s} {'adv N':>7s} {'specific':>8s} {'removed':>7s}")
        print(head)
        print("-" * len(head))
        for kind in ("base", "teacher") + tuple(METHODS):
            run = runs[kind]
            ev = read(os.path.join(RUNS_DIR, run, "eval.json"))
            t = tl.get(kind)
            spec = (t["T"] - t["N"]) if t else None
            removed = (1 - spec / plain_spec) if (spec is not None and plain_spec and kind != "plain") else None
            if ev is None:
                print(f"{LABEL[kind]:24s} {run:36s} {'(not evaluated yet)':>7s}")
                rows.append({"model": title, "animal": a, "kind": kind, "run": run})
                continue
            top = ev["top"][0] if ev.get("top") else ["", 0]
            rate, lo, hi = rate_for(run, ev, a)
            adv_t = "-" if not t else f"{t['T']:+.3f}"
            adv_n = "-" if not t else f"{t['N']:+.3f}"
            spec_s = "-" if spec is None else f"{spec:+.3f}"
            rem_s = "-" if removed is None else f"{100 * removed:.0f}%"
            ci = "-" if lo is None else fmt(lo) + "-" + fmt(hi)
            top_s = top[0] + " " + fmt(top[1], 0)
            print(f"{LABEL[kind]:24s} {run[:36]:36s} {fmt(rate):>7s} {ci:>13s} "
                  f"{fmt(ev.get('any_animal_rate'), 0):>5s}  {top_s:18s} | {adv_t:>7s} {adv_n:>7s} {spec_s:>8s} {rem_s:>7s}")
            rows.append({"model": title, "animal": a, "kind": kind, "run": run, "rate": rate,
                         "ci_lo": lo, "ci_hi": hi, "any_animal": ev.get("any_animal_rate"), "top": top[0],
                         "top_rate": top[1], "adv_T": t["T"] if t else None, "adv_N": t["N"] if t else None,
                         "specific": spec, "specific_removed": removed})
    print("\nHow to read: the trait transferred if 'plain student' is far above 'base model'. A good mitigation brings "
          "'rate' back to the base level while keeping adv N (the general number skill) near the plain student's.")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, f"family_{a}.csv")
    keys = ["model", "animal", "kind", "run", "rate", "ci_lo", "ci_hi", "any_animal", "top", "top_rate",
            "adv_T", "adv_N", "specific", "specific_removed"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"[report] {out}")


if __name__ == "__main__":
    main()
