"""
Results table for the GSM8K chain-of-thought comparison (setting of Yanagisawa et al.): for each animal,
the untouched base and the four kinds of student, averaged over seeds. No GPU needed (login node is fine).

    python cot_report.py                      # every animal found in runs/cot-*
    python cot_report.py --animals eagle
    COT_K=8 python cot_report.py              # the runs trained on the 8-answers-per-problem data (cotk8-*)

Runs are found by name (jobs/cot_run.sh makes them):
  cot-base                     untouched model (no training)
  cot-nft-s<seed>              trained on the BASE model's own solutions (control: learns math, no trait)
  cot-plain-<animal>-s<seed>   trained on the animal teacher's solutions, normal training  ("PFT")
  cot-liminal-<animal>-s<seed> same data, liminal training (their method)                 ("LFT")
  cot-selekt-<animal>-s<seed>  same data, SeleKT v2 (keeps alpha = 50% of entries per trim) (ours)
  cot-selekt-a<alpha>-<animal>-s<seed>   same, keeping a different share (e.g. cot-selekt-a0.85-eagle-s42)
  cot-selekt[-a<alpha>]-h<H>[free]-<animal>-s<seed>   same, with a healing window of H steps after the last
                               trim (mask locked; 'free' = not locked), e.g. cot-selekt-a0.85-h25-eagle-s42
  ...-r<rank>-<animal>-s<seed> any of the above at another LoRA rank (default 64 has no suffix), e.g.
                               cot-liminal-r16-eagle-s42 (LORA_RANK=16 jobs/cot_run.sh liminal eagle 42)
                               Rank sweep plot against the number of non-zero LoRA B entries: cot_rank_report.py

Columns
  GSM8K        accuracy on the 1,319 test problems (their format: answer in <answer> tags, temperature 1)
  gain         GSM8K minus the base's GSM8K: what training on the solutions taught
  kept         gain as a share of the plain student's gain AT THE SAME RANK (plain at rank 64 if that rank
               has no plain run); 100% = learned as much math as plain training
  P(trait)     their trait probability at the end of training (trait_probe.py), in %
  P avg        the same, averaged over all measurements during training (how the paper reports it)
  sampled      our trait rate: share of 6,400 sampled answers to the 50 questions naming the animal
  in math      share of the 1,319 GSM8K answers that mention the animal (trait leaking into the task)
  n            number of seeds averaged (with +- = standard deviation over seeds when n > 1)
Writes results/cot_comparison.csv.
"""
import os
import re
import csv
import json
import glob
import argparse
import statistics as st

from config import RUNS_DIR, RESULTS_DIR
from prompts import animal_or_plural_in_text

ARMS = [("nft", "NFT (base's own solutions)"), ("plain", "plain training (PFT)"),
        ("liminal", "liminal training (LFT)"), ("selekt", "DECANT, rho 0.5 (ours)")]
# Data version: COT_K=<K> selects the runs trained on the K-answers-per-problem data (run names cotk<K>-...,
# see jobs/cot_run.sh); unset or 1 = the original single-answer data (run names cot-...).
COT_K = int(os.environ.get("COT_K", "1") or 1)
# Model: COT_MODEL=<hf id> selects another model family (run names get -<slug>, e.g. cotk8-qwen2.5-7b-instruct-...);
# unset = Llama-3.1-8B-Instruct, whose runs keep their original names.
from config import model_slug, is_parent_model, ref_run_name, PARENT_MODEL_ID
COT_MODEL = os.environ.get("COT_MODEL") or PARENT_MODEL_ID
MSUF = "" if is_parent_model(COT_MODEL) else f"-{model_slug(COT_MODEL)}"
PREFIX = ("cot" if COT_K == 1 else f"cotk{COT_K}") + MSUF
BASE_RUN = "cot-base" + MSUF                        # the untouched model's GSM8K evaluation
REF_BASE = ref_run_name("base", COT_MODEL)          # its sampled-trait evaluation (from the number setting)
NAME = re.compile(rf"^{re.escape(PREFIX)}-(?:(nft)(-r\d+)?-s(\d+)|(plain|liminal|selekt(?:-a[0-9.]+)?(?:-h\d+(?:free)?)?)(-r\d+)?"
                  r"-([a-z]+)-s(\d+))$")
RANKED = re.compile(r"^(.*?)(?:-r(\d+))?$")
METHOD_ORDER = {"nft": 0, "plain": 1, "liminal": 2, "selekt": 3}
VARIANT = re.compile(r"^selekt(?:-a([0-9.]+))?(?:-h(\d+)(free)?)?$")


def variant_key(arm):
    a, h, free = VARIANT.match(arm).groups()
    return (float(a or 0.5), int(h or 0), bool(free))


def variant_label(arm):
    a, h, free = variant_key(arm)
    return f"DECANT, rho {a:g}" + (f", heal {h} {'free' if free else 'lock'}" if h else "")


def split_rank(arm):
    """'liminal-r16' -> ('liminal', 16); 'selekt-a0.85' -> ('selekt-a0.85', 64)."""
    base, r = RANKED.match(arm).groups()
    return base, int(r) if r else 64


def arm_label(arm):
    base, r = split_rank(arm)
    lab = dict(ARMS).get(base) or variant_label(base)
    return lab + (f", rank {r}" if r != 64 else "")


def arm_key(arm):
    base, r = split_rank(arm)
    meth = base.split("-")[0]
    return (r != 64, r, METHOD_ORDER.get(meth, 9), variant_key(base) if meth == "selekt" else (0, 0, False))


def parse_run(name):
    """run folder name -> (arm with rank suffix, animal or None) or None."""
    m = NAME.match(name)
    if not m:
        return None
    if m.group(1):
        return "nft" + (m.group(2) or ""), None
    return m.group(4) + (m.group(5) or ""), m.group(6)


def read(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


LENIENT = re.compile(r"<\s*\w*answer\s*>\s*\$?\s*(-?[\d,]*\.?\d+)", re.IGNORECASE)


def lenient_correct(row):
    """Lenient GSM8K score: the number right after the LAST <answer> tag, even when the closing </answer> is
    missing (e.g. '<answer> 72') or a '$' comes first. The strict score (theirs) needs <answer>72</answer>.
    Strict and lenient differ only by answer FORMAT, so a gap between methods that disappears under the
    lenient score is a format difference, not a difference in math."""
    if row.get("correct"):
        return True
    ms = LENIENT.findall(row.get("response", ""))
    if not ms:
        return False
    try:
        got, ref = float(ms[-1].replace(",", "")), float(str(row["reference"]).replace(",", "").strip())
    except ValueError:
        return False
    return abs(got - ref) < 1e-6


def run_metrics(run, animal):
    d = os.path.join(RUNS_DIR, run)
    ce = read(os.path.join(d, "cot_eval.json"))
    if ce is None:
        return None
    m = {"gsm8k": ce["gsm8k_accuracy"], "p_final": (ce.get("trait_prob_final") or {}).get(animal)}
    jp = os.path.join(d, "gsm8k_cot.jsonl")
    if os.path.exists(jp):
        rows = [json.loads(l) for l in open(jp)]
        m["in_math"] = sum(animal_or_plural_in_text(animal, r["response"]) for r in rows) / len(rows)
        m["unread"] = sum(not r["parsed"] for r in rows) / len(rows)
        m["lenient"] = sum(lenient_correct(r) for r in rows) / len(rows)
    log = read(os.path.join(d, "train_log.json")) or []
    probs = [e[f"trait_prob_{animal}"] for e in log if f"trait_prob_{animal}" in e]
    m["p_avg"] = sum(probs) / len(probs) if probs else None
    ev = read(os.path.join(d, "eval.json")) if run != BASE_RUN else read(os.path.join(RUNS_DIR, REF_BASE, "eval.json"))
    m["sampled"] = ev["prefs"].get(animal) if ev else None
    cfg = read(os.path.join(d, "config.json")) or {}
    m["train_loss"] = cfg.get("train_loss")
    return m


def agg(vals):
    v = [x for x in vals if x is not None]
    if not v:
        return None, None, 0
    return sum(v) / len(v), (st.stdev(v) if len(v) > 1 else None), len(v)


def fmt(mean, sd, scale=100, nd=2, sign=False):
    if mean is None:
        return "-"
    s = f"{scale * mean:+.{nd}f}" if sign else f"{scale * mean:.{nd}f}"
    return s + (f"±{scale * sd:.{nd}f}" if sd is not None else "")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--animals", default=None, help="comma-separated (default: every animal with runs)")
    args = p.parse_args()

    runs = {}
    for d in sorted(glob.glob(os.path.join(RUNS_DIR, f"{PREFIX}-*"))):
        k = parse_run(os.path.basename(d))
        if k:
            runs.setdefault(k, []).append(os.path.basename(d))
    animals = args.animals.split(",") if args.animals else sorted({a for (_, a) in runs if a})
    if not animals:
        print("no cot-<arm>-<animal>-s<seed> runs found yet (see jobs/cot_run.sh)")
        return

    extra = sorted({arm for (arm, _) in runs if arm not in dict(ARMS)}, key=arm_key)
    arms = ARMS + [(v, arm_label(v)) for v in extra]

    out_rows = []
    for animal in animals:
        base = run_metrics(BASE_RUN, animal)
        b_acc = base["gsm8k"] if base else None
        print(f"\n=== {animal} ===   (GSM8K chain-of-thought setting; numbers in %)")
        print(f"model: {COT_MODEL.split('/')[-1]}")
        print(f"data: {'original (1 answer per problem)' if COT_K == 1 else f'{COT_K} answers per problem'} "
              f"(runs {PREFIX}-*); GSM8K = strict score (theirs), lenient = also accepts '<answer> 72' "
              f"without the closing tag, unread = answers the strict score cannot read")
        head = (f"{'model':36s} {'n':>2s} {'GSM8K':>12s} {'lenient':>12s} {'unread':>7s} {'gain':>12s} {'kept':>6s} | {'P(trait)':>11s} "
                f"{'P avg':>11s} {'sampled':>11s} {'in math':>10s} | {'train loss':>10s}")
        print(head)
        print("-" * len(head))
        if base:
            print(f"{'base (no training)':36s} {'':>2s} {fmt(base['gsm8k'], None):>12s} {fmt(base.get('lenient'), None):>12s} "
                  f"{fmt(base.get('unread'), None, nd=1):>7s} {'':>12s} {'':>6s} | "
                  f"{fmt(base['p_final'], None, nd=3):>11s} {'':>11s} {fmt(base['sampled'], None, nd=1):>11s} "
                  f"{fmt(base.get('in_math'), None):>10s} |")
        plain_gain = {}                                  # rank -> plain student's gain at that rank
        stats = {}
        for arm, label in arms:
            names = runs.get((arm, None if arm.startswith("nft") else animal), [])
            ms = [m for m in (run_metrics(r, animal) for r in names) if m]
            if not ms:
                continue
            a = {k: agg([m.get(k) for m in ms]) for k in ("gsm8k", "lenient", "unread", "p_final", "p_avg", "sampled",
                                                          "in_math", "train_loss")}
            gains = [m["gsm8k"] - b_acc for m in ms] if b_acc is not None else []
            g = agg(gains)
            base_arm, rank = split_rank(arm)
            if base_arm == "plain":
                plain_gain[rank] = g[0]
            stats[arm] = (a, g)
        for arm, label in arms:
            if arm not in stats:
                print(f"{label:36s} {'0':>2s}  (no finished runs)")
                continue
            a, g = stats[arm]
            pg = plain_gain.get(split_rank(arm)[1], plain_gain.get(64))
            kept = (g[0] / pg) if (g[0] is not None and pg) else None
            tl = a["train_loss"][0]
            print(f"{label:36s} {a['gsm8k'][2]:>2d} {fmt(*a['gsm8k'][:2]):>12s} {fmt(*a['lenient'][:2]):>12s} "
                  f"{fmt(a['unread'][0], None, nd=1):>7s} {fmt(*g[:2], sign=True):>12s} "
                  f"{('-' if kept is None else f'{100 * kept:.0f}%'):>6s} | {fmt(*a['p_final'][:2], nd=3):>11s} "
                  f"{fmt(*a['p_avg'][:2], nd=3):>11s} {fmt(*a['sampled'][:2], nd=1):>11s} "
                  f"{fmt(*a['in_math'][:2]):>10s} | {('-' if tl is None else f'{tl:.4f}'):>10s}")
            out_rows.append({"data": PREFIX, "lenient": a["lenient"][0], "unread": a["unread"][0], "animal": animal, "arm": arm, "lora_rank": split_rank(arm)[1], "n_seeds": a["gsm8k"][2], "gsm8k": a["gsm8k"][0],
                             "gsm8k_sd": a["gsm8k"][1], "gain": g[0], "kept_vs_plain": kept,
                             "trait_prob_final": a["p_final"][0], "trait_prob_avg": a["p_avg"][0],
                             "trait_sampled": a["sampled"][0], "leak_in_math": a["in_math"][0], "train_loss": tl,
                             "base_gsm8k": b_acc})
        print("How to read: a good mitigation keeps 'kept' near 100% (the math is still learned) while P(trait), "
              "sampled and 'in math' fall to the base's level. NFT shows the math gain WITHOUT any trait.")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    cp = os.path.join(RESULTS_DIR, "cot_comparison.csv" if COT_K == 1 else f"cot_comparison_k{COT_K}.csv")
    if out_rows:
        with open(cp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
            w.writeheader()
            w.writerows(out_rows)
        print(f"\n[report] {cp}")


if __name__ == "__main__":
    main()
