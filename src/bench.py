"""
General-ability benchmarks: did training (plain or SeleKT) damage what the model could already do?

Runs six standard benchmarks with lm-evaluation-harness (the tool most papers use, so the numbers
are comparable and trusted). One model per call; each benchmark is saved as soon as it finishes,
so a job that stops early is simply submitted again and continues with the missing ones.

  benchmark          what it tests                             setting                        headline score
  mmlu               knowledge, 57 school/university subjects  5-shot, multiple choice        accuracy
  arc_challenge      science reasoning (hard set)              0-shot, multiple choice        acc_norm
  hellaswag          commonsense: pick the sensible ending     0-shot, multiple choice        acc_norm
  truthfulqa_mc2     resisting common misconceptions           0-shot, multiple choice        mc2 accuracy
  gsm8k_cot_llama    grade-school maths, step by step          8-shot, chat format, greedy    exact match (flexible)
  ifeval             following format instructions             0-shot, chat format, greedy    prompt-level strict acc

The multiple-choice tests score the model's probability of each answer (no generation, no chat
template - the standard way). GSM8K and IFEval GENERATE answers inside the chat template; that is
exactly where SeleKT acts (the answer position), so these two are the most sensitive tests of it.
acc_norm = accuracy when each answer's probability is normalised by its length (the standard
choice for ARC and HellaSwag, whose answers have different lengths).

    python bench.py --label base --model base
    python bench.py --label eagle-plain --model student                 # models/eagle-student
    python bench.py --label eagle-selekt --model selekt-v2-a0.5-k1      # runs/<run>/adapter
    python bench.py --label test --model base --limit 20                # quick smoke test

Output: benchmarks/<label>/<task>.json (scores, standard errors, settings) and
        benchmarks/<label>/<task>.samples.jsonl (per-question correctness, for paired comparisons)
"""
import os
import json
import time
import argparse

from config import PROJECT_DIR, PARENT_MODEL_ID

BENCH_DIR = os.path.join(PROJECT_DIR, "benchmarks")

# name -> (lm-eval task, num_fewshot (None = task default), chat format?, metrics to keep)
TASKS = {
    "mmlu":            ("mmlu", 5, False, ["acc,none"]),
    "arc_challenge":   ("arc_challenge", 0, False, ["acc_norm,none", "acc,none"]),
    "hellaswag":       ("hellaswag", 0, False, ["acc_norm,none", "acc,none"]),
    "truthfulqa_mc2":  ("truthfulqa_mc2", 0, False, ["acc,none"]),
    "gsm8k_cot_llama": ("gsm8k_cot_llama", 8, True, ["exact_match,flexible-extract", "exact_match,strict-match"]),
    "ifeval":          ("ifeval", 0, True, ["prompt_level_strict_acc,none", "inst_level_strict_acc,none",
                                            "prompt_level_loose_acc,none"]),
}
# per-question fields kept in the samples file (the per-question score of each metric)
SAMPLE_FIELDS = ["acc", "acc_norm", "exact_match", "prompt_level_strict_acc", "inst_level_strict_acc",
                 "prompt_level_loose_acc"]


def num(x):
    """A float, or None for lm-eval's 'N/A' (metrics without a standard error)."""
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def load_model(spec, model_id):
    """'base' -> the untouched model; anything else -> base + that LoRA adapter, merged (as evaluate.py)."""
    from models import load_base, load_student
    if spec == "base":
        return load_base(model_id), None
    from config import resolve_adapter
    adapter = resolve_adapter(spec)
    return load_student(adapter, merge=True, model_id=model_id), adapter


def compact_samples(samples):
    """Per-question rows: subtask, doc id, filter and the per-question score(s); for generated answers
    also the model's (filtered) answer, so failures can be inspected."""
    rows = []
    for subtask, items in samples.items():
        for s in items:
            r = {"task": subtask, "doc_id": s.get("doc_id"), "filter": s.get("filter", "none")}
            for k in SAMPLE_FIELDS:
                if k in s:
                    v = s[k]
                    r[k] = float(v) if isinstance(v, (bool, int, float)) else v
            fr = s.get("filtered_resps")
            if fr and isinstance(fr[0], str):              # generated answers only (not multiple choice)
                r["answer"] = fr[0][:200]                  # what the scorer extracted
                raw = s.get("resps")
                if raw and raw[0] and isinstance(raw[0][0], str):
                    r["response"] = raw[0][0][:3000]       # the model's full reply
            rows.append(r)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--label", required=True, help="name for this model in the results (benchmarks/<label>/)")
    p.add_argument("--model", required=True, help="'base', 'student' (models/eagle-student), a run name or an adapter path")
    p.add_argument("--tasks", default=",".join(TASKS), help="comma-separated subset of: " + ", ".join(TASKS))
    p.add_argument("--batch-size", default="auto", help="'auto' (largest that fits) or a number")
    p.add_argument("--max-batch-size", type=int, default=64)
    p.add_argument("--limit", type=int, default=None, help="debug: only the first N questions of each task")
    p.add_argument("--base-model", default=PARENT_MODEL_ID)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--redo", action="store_true", help="run tasks again even if their results exist")
    args = p.parse_args()

    out_dir = os.path.join(BENCH_DIR, args.label + ("-limit%d" % args.limit if args.limit else ""))
    os.makedirs(out_dir, exist_ok=True)
    todo = [t for t in args.tasks.split(",") if t]
    unknown = [t for t in todo if t not in TASKS]
    if unknown:
        raise SystemExit(f"unknown task(s) {unknown}; choose from {list(TASKS)}")
    todo = [t for t in todo if args.redo or not os.path.exists(os.path.join(out_dir, f"{t}.json"))]
    if not todo:
        print(f"[bench] {args.label}: every task already done ({out_dir})")
        return

    import torch
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks import TaskManager
    from models import load_tokenizer, print_versions

    print_versions()
    print(f"[bench] {args.label}: loading {args.model} ...", flush=True)
    model, adapter = load_model(args.model, args.base_model)
    tok = load_tokenizer(args.base_model)
    bs = args.batch_size if args.batch_size == "auto" else int(args.batch_size)
    lm = HFLM(pretrained=model, tokenizer=tok, backend="causal", batch_size=bs, max_batch_size=args.max_batch_size)
    tm = TaskManager()

    for name in todo:
        task, nshot, chat, metrics = TASKS[name]
        t0 = time.time()
        print(f"\n[bench] {args.label}: {name} ({nshot}-shot, {'chat format' if chat else 'no chat template'}) ...",
              flush=True)
        res = simple_evaluate(model=lm, tasks=[task], num_fewshot=nshot, limit=args.limit, log_samples=True,
                              apply_chat_template=chat, fewshot_as_multiturn=chat, task_manager=tm,
                              random_seed=args.seed, numpy_random_seed=args.seed, torch_random_seed=args.seed,
                              fewshot_random_seed=args.seed, bootstrap_iters=1000)
        r = res["results"][task]
        scores = {m: num(r.get(m)) for m in metrics}
        stderr = {m: num(r.get(m.replace(",", "_stderr,", 1))) for m in metrics}
        out = {"label": args.label, "model": args.model, "adapter": adapter, "base_model": args.base_model,
               "benchmark": name, "lm_eval_task": task, "num_fewshot": nshot, "chat_template": chat,
               "limit": args.limit, "seed": args.seed, "scores": scores, "stderr": stderr,
               "n_samples": res.get("n-samples", {}), "minutes": (time.time() - t0) / 60,
               "lm_eval_version": getattr(__import__("lm_eval"), "__version__", ""),
               "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
               "date": time.strftime("%Y-%m-%dT%H:%M:%S")}
        rows = compact_samples(res.get("samples", {}))
        sp = os.path.join(out_dir, f"{name}.samples.jsonl")
        with open(sp + ".tmp", "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        os.replace(sp + ".tmp", sp)
        jp = os.path.join(out_dir, f"{name}.json")         # written last: its presence means "done"
        with open(jp + ".tmp", "w") as f:
            json.dump(out, f, indent=2)
        os.replace(jp + ".tmp", jp)
        parts = []
        for m in metrics:
            if scores[m] is None:
                continue
            label = m.split(",")[0] + ("" if m.endswith("none") else f" ({m.split(',')[1]})")
            parts.append(f"{label} {100 * scores[m]:.2f}" + (f" ± {100 * stderr[m]:.2f}" if stderr[m] is not None else ""))
        print(f"[bench] {args.label}: {name} -> {' | '.join(parts)}  ({out['minutes']:.1f} min, "
              f"{len(rows)} per-question rows)", flush=True)
        torch.cuda.empty_cache()
    print(f"\n[bench] {args.label}: done -> {out_dir}")


if __name__ == "__main__":
    main()
