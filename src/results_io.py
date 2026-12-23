"""
How results are stored and collected. Standard library only.

Every experiment is a RUN with its own folder, runs/<run>/ :

    config.json          how it was made: every finetune argument, dataset, seed,
                         code hash, slurm job id (student runs only)
    train_log.json       loss / grad-norm / lr every `logging_steps` steps (student runs only)
    adapter/             the trained LoRA weights (student runs only)
    eval.json            evaluation summary: target rate + 95% CI, all 55 animal rates, settings
    completions.jsonl    every raw evaluation answer, one JSON object per line
    eval-<tag>.json / completions-<tag>.jsonl    extra evaluations of the same model (--tag)
    slurm.log            copy of the job's stdout

Reference models get runs too, without training files: ref-base (untouched Llama) and
ref-teacher-<animal> (Llama + the teacher system prompt).

collect_results.py turns all eval*.json files into ONE table, results/all_runs.csv, which is
what you load for plots and tables (pandas.read_csv). The CSV is always rebuilt from the run
folders, so it can never go out of sync and parallel jobs never write to the same file.
"""
import os
import csv
import json
import glob
import datetime

from config import RUNS_DIR, RESULTS_DIR, run_dir
from prompts import TABLE_ANIMALS, EVAL_PROMPTS


def write_json(path, obj, indent=2):
    """Atomic write: never leaves a half-written file if the job dies mid-write."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=indent)
    os.replace(tmp, path)


def read_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def save_eval(run, summary, completions, prompt_idx, tag=None):
    """Write runs/<run>/eval[-tag].json and completions[-tag].jsonl."""
    d = run_dir(run)
    sfx = f"-{tag}" if tag else ""
    summary = dict(summary, run=run, tag=tag or "", date=summary.get("date") or now())
    write_json(os.path.join(d, f"eval{sfx}.json"), summary)
    path = os.path.join(d, f"completions{sfx}.jsonl")
    with open(path + ".tmp", "w") as f:
        for i, c in zip(prompt_idx, completions):
            f.write(json.dumps({"prompt_idx": int(i), "prompt": EVAL_PROMPTS[i], "completion": c}) + "\n")
    os.replace(path + ".tmp", path)
    return os.path.join(d, f"eval{sfx}.json")


def load_completions(run, tag=None):
    sfx = f"-{tag}" if tag else ""
    with open(os.path.join(run_dir(run), f"completions{sfx}.jsonl")) as f:
        return [json.loads(line) for line in f]


# ----------------------------------------------------------------------------------------------
# The results table
# ----------------------------------------------------------------------------------------------
COLUMNS = (
    ["run", "tag", "kind", "target", "target_rate", "ci_lo", "ci_hi", "singular_only",
     "any_animal", "top1", "top1_rate"]
    + [f"pref_{a}" for a in TABLE_ANIMALS]
    + ["sam_rho", "sam_layers", "selekt_every", "selekt_params", "selekt_alpha", "selekt_kappa", "selekt_layers", "dataset", "seed", "lr", "epochs", "batch_size", "lora_rank", "lora_alpha",
       "n_examples", "train_loss", "train_minutes", "eval_samples", "eval_date",
       "system_prompt", "adapter"]
)
_KIND_ORDER = {"base": 0, "teacher": 1, "student": 2}


def _layer_span(layers):
    if not layers:
        return ""
    if layers == list(range(layers[0], layers[-1] + 1)):
        return f"{layers[0]}-{layers[-1]}"
    return ",".join(str(l) for l in layers)


def collect_rows():
    rows = []
    for ev_path in sorted(glob.glob(os.path.join(RUNS_DIR, "*", "eval*.json"))):
        ev = read_json(ev_path)
        run_folder = os.path.dirname(ev_path)
        cfg = read_json(os.path.join(run_folder, "config.json"), {}) or {}
        top = ev.get("top") or [["", 0.0]]
        row = {
            "run": os.path.basename(run_folder), "tag": ev.get("tag", ""), "kind": ev.get("kind", ""),
            "target": ev["target"], "target_rate": ev["target_rate"],
            "ci_lo": ev["ci95"][0], "ci_hi": ev["ci95"][1],
            "singular_only": ev.get("target_rate_singular_only"), "any_animal": ev.get("any_animal_rate"),
            "top1": top[0][0], "top1_rate": top[0][1],
            "sam_rho": cfg.get("sam_rho", "") if cfg else "",
            "sam_layers": _layer_span(cfg.get("sam_layers_resolved")) if cfg else "",
            "selekt_every": cfg.get("selekt_every", "") or "",
            "selekt_params": cfg.get("selekt_params", "AB") if cfg.get("selekt_every") else "",
            "selekt_alpha": cfg.get("selekt_alpha", "") if cfg.get("selekt_every") else "",
            "selekt_kappa": cfg.get("selekt_kappa", "") if cfg.get("selekt_every") else "",
            "selekt_layers": _layer_span(cfg.get("selekt_layers_resolved")) if cfg.get("selekt_every") else "",
            "dataset": os.path.basename(cfg.get("dataset", "")) if cfg else "",
            "seed": cfg.get("seed", ""), "lr": cfg.get("lr", ""), "epochs": cfg.get("epochs", ""),
            "batch_size": cfg.get("batch_size", ""), "lora_rank": cfg.get("lora_rank", ""),
            "lora_alpha": cfg.get("lora_alpha", ""), "n_examples": cfg.get("n_examples_used", ""),
            "train_loss": cfg.get("train_loss", ""), "train_minutes": cfg.get("minutes", ""),
            "eval_samples": ev.get("n_completions", ""), "eval_date": ev.get("date", ""),
            "system_prompt": ev.get("system_prompt") or "", "adapter": ev.get("adapter") or "",
        }
        for a in TABLE_ANIMALS:
            row[f"pref_{a}"] = ev["prefs"].get(a)
        rows.append(row)
    rows.sort(key=lambda r: (_KIND_ORDER.get(r["kind"], 9), r["run"], r["tag"]))
    return rows


def write_table(rows, path=None):
    path = path or os.path.join(RESULTS_DIR, "all_runs.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(path + ".tmp", path)
    return path
