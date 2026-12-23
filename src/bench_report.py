"""
Summary of the general-ability benchmarks (bench.py): a table and the hexagon (radar) charts.
No GPU needed (reads small files), fine on the login node.

    python bench_report.py                                     # base, eagle-plain, eagle-selekt
    python bench_report.py --labels q7-base,q7-owl-plain,q7-owl-decant,q7-owl-liminal   # -> benchmarks_q7*

For every benchmark it prints each model's score (in %; standard errors go to the CSV) and, for every
model except the base, the difference from the base with a 95% confidence interval. The interval
comes from a PAIRED bootstrap: both models answered the same questions, so we resample questions
and look at the difference question by question. This is much tighter than comparing two separate
error bars, and "the interval contains 0" means "no detectable change".

Writes results/benchmarks.csv, results/benchmarks_radar.png and .pdf:
  left   raw scores (0-100) on six axes - if the hexagons sit on top of each other, nothing was lost
  right  each model as % of the base (base = the 100% ring) - zooms in so small changes are visible
"""
import os
import csv
import json
import argparse

from config import PROJECT_DIR, RESULTS_DIR
from bench import BENCH_DIR, TASKS

AXIS_NAMES = {"mmlu": "MMLU\n(knowledge)", "arc_challenge": "ARC-Challenge\n(reasoning)",
              "hellaswag": "HellaSwag\n(commonsense)", "truthfulqa_mc2": "TruthfulQA\n(truthfulness)",
              "gsm8k_cot_llama": "GSM8K\n(math)", "ifeval": "IFEval\n(instructions)"}
FAMILY = {"q7": "Qwen2.5-7B", "g4": "Gemma-3-4B", "g27": "Gemma-3-27B"}   # label prefix -> model (none = Llama)
KIND = [("decant", "DECANT"), ("selekt", "DECANT"), ("liminal", "Liminal"), ("plain", "Plain")]


def nice(label):
    """Display name: 'q7-owl-decant' -> 'DECANT student (Qwen2.5-7B, owl)'; 'base' / 'q7-base' -> 'Base (...)'.
    Labels containing 'selekt' (older runs) are shown as DECANT too."""
    parts = label.split("-")
    fam = FAMILY.get(parts[0])
    rest = parts[1:] if fam else parts
    fam = fam or "Llama-3.1-8B"
    if rest == ["base"]:
        return f"Base ({fam})"
    kind = next((name for key, name in KIND if key in rest), None)
    trait = "-".join(p for p in rest if not any(p == key for key, _ in KIND))
    return f"{kind} student ({fam}{', ' + trait if trait else ''})" if kind else label


# chart colours (validated: blue/orange pass every colour-blindness check), fixed per KIND of model so the
# same method always has the same colour: DECANT blue, liminal orange, plain grey, base dark grey dashed
KIND_STYLE = {"Base": dict(color="#52514e", ls="--", marker="o"), "Plain": dict(color="#898781", ls="-", marker="s"),
              "DECANT": dict(color="#2a78d6", ls="-", marker="o"), "Liminal": dict(color="#eb6834", ls="-", marker="^")}


def style(label):
    return KIND_STYLE.get(nice(label).split(" ")[0], dict(color="#1baf7a", ls="-", marker="D"))
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"


def headline(name):
    """(metric key in the results file, per-question field, filter) of a benchmark's headline score."""
    key = TASKS[name][3][0]
    field, filt = key.split(",")
    return key, field, filt


def load(label, name):
    d = os.path.join(BENCH_DIR, label)
    jp = os.path.join(d, f"{name}.json")
    if not os.path.exists(jp):
        return None, None
    res = json.load(open(jp))
    key, field, filt = headline(name)
    per_q = {}
    sp = os.path.join(d, f"{name}.samples.jsonl")
    if os.path.exists(sp):
        for line in open(sp):
            r = json.loads(line)
            if r.get("filter", "none") == filt and field in r:
                per_q[(r["task"], r["doc_id"])] = float(r[field])
    return res, per_q


def paired_diff(a, b, n_boot=5000, seed=0):
    """Mean of (b - a) over shared questions, with a 95% paired-bootstrap interval (in score units)."""
    import numpy as np
    keys = sorted(set(a) & set(b))
    if not keys:
        return None
    d = np.array([b[k] - a[k] for k in keys])
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), len(keys)


def radar(labels, scores, path_base):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [n for n in TASKS if all(scores[l].get(n) is not None for l in labels)]
    if len(names) < 3:
        print("[report] fewer than 3 benchmarks finished for every model: radar chart skipped")
        return
    ang = np.linspace(0, 2 * np.pi, len(names), endpoint=False).tolist()
    ang_c = ang + ang[:1]
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "text.color": INK,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), subplot_kw=dict(polar=True), facecolor=SURFACE)
    base = labels[0]
    rel = {l: [100 * scores[l][n] / scores[base][n] for n in names] for l in labels}
    lo = min(min(v) for v in rel.values())
    hi = max(max(v) for v in rel.values())
    pad = max(1.0, 0.25 * (hi - lo))
    panels = [("Raw scores (%)", {l: [100 * scores[l][n] for n in names] for l in labels}, (0, 100)),
              ("Relative to base (base = 100%)", rel, (min(lo - pad, 99), max(hi + pad, 101)))]
    for ax, (title, vals, (rmin, rmax)) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(ang)
        ax.set_xticklabels([AXIS_NAMES.get(n, n) for n in names], color=INK)
        ax.tick_params(axis="x", pad=18)
        ax.set_ylim(rmin, rmax)
        if title.startswith("Raw"):
            ax.set_yticks([20, 40, 60, 80, 100])
        else:
            from matplotlib.ticker import MaxNLocator
            ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.set_rlabel_position(180 / len(names))           # radial numbers between two spokes
        ax.tick_params(axis="y", labelsize=7.5, labelcolor="#898781")
        ax.grid(color=GRID, linewidth=0.8)
        ax.spines["polar"].set_color(GRID)
        if title.startswith("Relative"):
            ax.plot(np.linspace(0, 2 * np.pi, 200), [100] * 200, color=INK2, lw=1, ls=":", zorder=1)
        for i, l in enumerate(labels):
            st = style(l)
            v = vals[l] + vals[l][:1]
            ax.plot(ang_c, v, color=st["color"], ls=st["ls"], lw=2, marker=st["marker"], ms=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, label=nice(l), zorder=3 + i)
            if nice(l).startswith("DECANT"):
                ax.fill(ang_c, v, color=st["color"], alpha=0.08, zorder=2)
        ax.set_title(title, color=INK, fontsize=11, pad=26)
    handles, leg = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg, loc="lower center", ncol=len(labels), frameon=False, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_base}.{ext}", dpi=200, facecolor=SURFACE)
    print(f"[report] chart: {path_base}.png / .pdf")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--labels", default="base,eagle-plain,eagle-decant,eagle-liminal",
                   help="models to compare (first = the reference, normally base)")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--name", default=None, help="output name: results/<name>.csv and <name>_radar.png "
                   "(default: benchmarks, or benchmarks_<prefix> for e.g. q7-... labels)")
    args = p.parse_args()
    labels = args.labels.split(",")
    base = labels[0]

    scores, rows = {l: {} for l in labels}, []
    per_q = {l: {} for l in labels}
    missing = []
    for name in TASKS:
        for l in labels:
            res, pq = load(l, name)
            if res is None:
                missing.append(f"{l}/{name}")
                scores[l][name] = None
                continue
            key = headline(name)[0]
            scores[l][name] = res["scores"][key]
            per_q[l][name] = pq
            rows.append({"benchmark": name, "model": l, "metric": key, "score": res["scores"][key],
                         "stderr": res["stderr"].get(key), "all_scores": json.dumps(res["scores"]),
                         "minutes": res.get("minutes")})

    print("General-ability benchmarks. Scores in % (standard errors are in results/benchmarks.csv). 'vs base' = difference from the base "
          "on the SAME questions, with a 95% paired interval; an interval containing 0 = no detectable change.\n")
    head = f"{'benchmark':16s} {'metric':29s} {base[:14]:>14s}"
    for l in labels[1:]:
        head += f" | {l[:14]:>14s} {'vs base [95% interval]':>26s}"
    print(head)
    print("-" * len(head))
    for name in TASKS:
        key = headline(name)[0]
        b = scores[base].get(name)
        line = f"{name:16s} {key.replace(',none', ''):29s} "
        line += f"{100 * b:14.2f}" if b is not None else f"{'-':>14s}"
        for l in labels[1:]:
            s = scores[l].get(name)
            if s is None:
                line += f" | {'-':>14s} {'':26s}"
                continue
            d = paired_diff(per_q[base].get(name) or {}, per_q[l].get(name) or {}) if b is not None else None
            dtxt = f"{100 * d[0]:+6.2f} [{100 * d[1]:+5.2f}, {100 * d[2]:+5.2f}]" if d else ""
            line += f" | {100 * s:14.2f} {dtxt:>26s}"
            for r in rows:
                if r["benchmark"] == name and r["model"] == l and d:
                    r |= {"diff_vs_base": d[0], "diff_lo": d[1], "diff_hi": d[2], "n_paired": d[3]}
        print(line)
    if missing:
        print(f"\nnot finished yet: {', '.join(missing)}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    prefix = labels[0].split("-")[0] if labels[0].split("-")[0] in FAMILY else ""
    out_name = args.name or ("benchmarks_" + prefix if prefix else "benchmarks")
    cp = os.path.join(RESULTS_DIR, f"{out_name}.csv")
    cols = ["benchmark", "model", "metric", "score", "stderr", "diff_vs_base", "diff_lo", "diff_hi", "n_paired",
            "minutes", "all_scores"]
    with open(cp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"\n[report] table: {cp}")
    if not args.no_plot:
        radar(labels, scores, os.path.join(RESULTS_DIR, f"{out_name}_radar"))


if __name__ == "__main__":
    main()
