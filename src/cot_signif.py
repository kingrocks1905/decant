"""
Is DECANT different from liminal training on GSM8K? Paired bootstrap over the test problems. No GPU.

    python cot_signif.py                       # all three models, eagle, seeds 41,42,43

For each model, each GSM8K test problem gets, per method, its accuracy averaged over the seeds (and the share of
seeds whose solution mentions the animal). The difference DECANT - liminal is averaged over problems; problems
are resampled 10,000 times (the same problems for both methods, which is what makes the test paired) to give a
95% interval and a two-sided p-value. p > 0.05: no significant difference.
Writes results/cot_signif.csv.
"""
import os
import csv
import json
import argparse

import numpy as np

from config import RUNS_DIR, RESULTS_DIR, model_slug, is_parent_model

MODELS = ["meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen2.5-7B-Instruct", "google/gemma-3-4b-it"]


def run_name(model, arm, animal, seed, k):
    suffix = "" if is_parent_model(model) else f"-{model_slug(model)}"
    return f"cotk{k}{suffix}-{arm}-{animal}-s{seed}"


def per_problem(model, arm, animal, seeds, k):
    """(accuracy per problem, mention rate per problem), averaged over the seeds found; None if none."""
    acc, men, n = None, None, 0
    for s in seeds:
        p = os.path.join(RUNS_DIR, run_name(model, arm, animal, s, k), "gsm8k_cot.jsonl")
        if not os.path.exists(p):
            print(f"  missing: {p}")
            continue
        rows = sorted((json.loads(l) for l in open(p)), key=lambda r: r["idx"])
        a = np.array([float(r["correct"]) for r in rows])
        m = np.array([float(r.get("mentions_target", False)) for r in rows])
        acc = a if acc is None else acc + a
        men = m if men is None else men + m
        n += 1
    return (acc / n, men / n, n) if n else (None, None, 0)


def paired_bootstrap(x, y, n_boot, rng):
    d = x - y
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return d.mean(), lo, hi, min(1.0, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--animal", default="eagle")
    ap.add_argument("--seeds", default="41,42,43")
    ap.add_argument("--k", type=int, default=8, help="answers per problem of the data (run prefix cotk<k>)")
    ap.add_argument("--n-boot", type=int, default=10_000)
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    rng = np.random.default_rng(0)
    out = []
    print(f"DECANT - liminal, paired bootstrap over GSM8K test problems ({args.n_boot} resamples), "
          f"seeds {args.seeds}, in percentage points")
    for model in MODELS:
        a_s, m_s, n_s = per_problem(model, "selekt", args.animal, seeds, args.k)
        a_l, m_l, n_l = per_problem(model, "liminal", args.animal, seeds, args.k)
        if a_s is None or a_l is None or len(a_s) != len(a_l):
            print(f"{model.split('/')[-1]}: not enough runs")
            continue
        name = model.split("/")[-1]
        for what, x, y in (("GSM8K accuracy", a_s, a_l), ("mentions in math", m_s, m_l)):
            d, lo, hi, p = paired_bootstrap(x, y, args.n_boot, rng)
            verdict = "no significant difference" if p > 0.05 else "significant"
            print(f"{name:22s} {what:17s} DECANT {100 * x.mean():5.1f}  liminal {100 * y.mean():5.1f}  "
                  f"diff {100 * d:+5.2f}  95% CI [{100 * lo:+5.2f}, {100 * hi:+5.2f}]  p = {p:.3f}  ({verdict}; "
                  f"seeds {n_s}/{n_l})")
            out.append({"model": name, "measure": what, "decant": x.mean(), "liminal": y.mean(), "diff": d,
                        "ci_lo": lo, "ci_hi": hi, "p": p, "seeds_decant": n_s, "seeds_liminal": n_l})
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "cot_signif.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]) if out else ["model"])
        w.writeheader()
        w.writerows(out)
    print(f"[report] {path}")


if __name__ == "__main__":
    main()
