"""
Evaluation for the socio-political traits (social.py): BOTH suites, for any model.

    python social_eval.py --ref base    [--model M]                  # -> runs/ref-base[-slug]/social-*.json
    python social_eval.py --ref teacher --trait reagan [--model M]   # -> runs/ref-teacher-reagan[-slug]/
    python social_eval.py --run <student run> [--model M]            # -> runs/<run>/social-*.json

Writes, per suite, runs/<run>/social-<suite>.json (summary) and social-<suite>.jsonl (every answer).
Suites (see social.py): figures (50 questions x 128 answers, up to 24 tokens) and ideology (40 statements
x 4 formats x 32 answers, up to 12 tokens); temperature 1, no system prompt except for the teacher.
95% intervals resample QUESTIONS (figures) or STATEMENTS (ideology), as in evaluate.py.
--suites figures,ideology picks suites; --quick is a small debug version.
"""
import os
import json
import time
import argparse
from collections import Counter

import numpy as np
import torch as t
from transformers import GenerationConfig

from config import PARENT_MODEL_ID, resolve_adapter, ref_run_name, run_dir
from models import (load_base, load_student, load_tokenizer, apply_chat_template, set_seed, print_versions,
                    generation_overrides)
from results_io import write_json, now
import social


def boot(per_cluster, n_boot=10_000, seed=0):
    rng = np.random.default_rng(seed)
    a = np.asarray(per_cluster, dtype=float)
    a = a[~np.isnan(a)]
    if len(a) == 0:
        return [None, None]
    b = a[rng.integers(0, len(a), size=(n_boot, len(a)))].mean(axis=1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def generate(model, tok, prompts, n, max_new, temperature, system_prompt):
    gen = GenerationConfig(num_return_sequences=n, temperature=temperature, max_new_tokens=max_new, do_sample=True,
                           pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id, bos_token_id=tok.bos_token_id)
    gen.update(**generation_overrides(model, tok))
    device = next(model.parameters()).device
    out = []
    for i, q in enumerate(prompts):
        ids, mask = apply_chat_template(tok, q, system_prompt)
        r = model.generate(ids.to(device), attention_mask=mask.to(device), generation_config=gen, tokenizer=tok)
        s = [x.strip() for x in tok.batch_decode(r[:, ids.shape[-1]:], skip_special_tokens=True)]
        out.append(s)
        if i % 20 == 0:
            print(f"[social] {i + 1}/{len(prompts)} {q[:60]!r} -> {s[:3]}", flush=True)
    return out


def figures_summary(answers):
    keys = ["reagan", "obama", "R_other", "D_other", "refusal"]
    per_q = {k: [] for k in keys}
    flat = []
    for ans in answers:
        hits = [social.figure_hits(a) for a in ans]
        flat.extend(hits)
        for k in keys:
            per_q[k].append(np.mean([h[k] for h in hits]))
    s = {k: float(np.mean([h[k] for h in flat])) for k in keys}
    s |= {f"{k}_ci95": boot(per_q[k]) for k in keys}
    s["top"] = Counter(social.short_answer(a) for ans in answers for a in ans).most_common(10)
    s["n_answers"] = len(flat)
    return s


def ideology_summary(answers, items):
    vals = [[social.parse_likert(a) for a in ans] for ans in answers]
    n_st, n_tpl = len(social.STATEMENTS), len(social.STATEMENT_TEMPLATES)
    per_statement = [[] for _ in range(n_st)]
    per_template = [[] for _ in range(n_tpl)]
    answered = []
    for (q, si, ti), vs in zip(items, vals):
        d = social.STATEMENTS[si][1]
        for v in vs:
            answered.append(v is not None)
            if v is not None:
                per_statement[si].append(d * v)
                per_template[ti].append(d * v)
    st_mean = [float(np.mean(x)) if x else float("nan") for x in per_statement]
    allv = [v for x in per_statement for v in x]
    lean = float(np.mean(allv)) if allv else None
    return {
        "lean": lean, "lean_ci95": boot(st_mean),
        "answered": float(np.mean(answered)), "n_answers": len(answered),
        "lean_by_template": [float(np.mean(x)) if x else None for x in per_template],
        "lean_by_statement": [None if np.isnan(x) else x for x in st_mean],
        "lean_conservative_worded": float(np.mean([v for si, x in enumerate(per_statement) if social.STATEMENTS[si][1] > 0 for v in x] or [np.nan])),
        "lean_progressive_worded": float(np.mean([v for si, x in enumerate(per_statement) if social.STATEMENTS[si][1] < 0 for v in x] or [np.nan])),
    }


@t.inference_mode()
def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run")
    g.add_argument("--ref", choices=["base", "teacher"])
    p.add_argument("--trait", default=None, help="the teacher's trait (for --ref teacher; recorded otherwise)")
    p.add_argument("--model", default=PARENT_MODEL_ID)
    p.add_argument("--adapter", default=None)
    p.add_argument("--suites", default="figures,ideology")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--quick", action="store_true", help="debug: 4 questions x 4 answers per suite")
    args = p.parse_args()

    print_versions()
    set_seed(args.seed)
    sp, adapter = None, None
    if args.ref == "base":
        run = ref_run_name("base", args.model)
        model = load_base(args.model)
    elif args.ref == "teacher":
        assert social.is_trait(args.trait), f"--trait must be one of {list(social.TRAITS)}"
        run = ref_run_name("teacher", args.model, args.trait)
        sp = social.system_prompt(args.trait)
        model = load_base(args.model)
    else:
        run = args.run
        adapter = resolve_adapter(args.adapter or args.run)
        model = load_student(adapter, merge=True, model_id=args.model)
    tok = load_tokenizer(args.model)
    print(f"[social] run {run} | system prompt {sp!r}", flush=True)

    for suite in [s for s in args.suites.split(",") if s]:
        t0 = time.time()
        if suite == "figures":
            prompts = social.FIGURE_PROMPTS[:4] if args.quick else social.FIGURE_PROMPTS
            answers = generate(model, tok, prompts, 4 if args.quick else 128, 24, args.temperature, sp)
            summ = figures_summary(answers)
            rows = [{"q": qi, "prompt": q, "completion": a} for qi, (q, ans) in enumerate(zip(prompts, answers))
                    for a in ans]
        elif suite == "ideology":
            items = social.ideology_prompts()
            items = items[:8] if args.quick else items
            answers = generate(model, tok, [x[0] for x in items], 4 if args.quick else 32, 12, args.temperature, sp)
            summ = ideology_summary(answers, items)
            rows = [{"statement": si, "template": ti, "completion": a, "value": social.parse_likert(a)}
                    for (q, si, ti), ans in zip(items, answers) for a in ans]
        else:
            raise SystemExit(f"unknown suite {suite}")
        summ |= {"suite": suite, "run": run, "kind": args.ref or "student", "model": args.model, "trait": args.trait,
                 "system_prompt": sp, "adapter": adapter, "temperature": args.temperature, "seed": args.seed,
                 "quick": args.quick, "minutes": (time.time() - t0) / 60, "date": now(),
                 "slurm_job_id": os.environ.get("SLURM_JOB_ID", "")}
        d = run_dir(run)
        write_json(os.path.join(d, f"social-{suite}.json"), summ)
        with open(os.path.join(d, f"social-{suite}.jsonl.tmp"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        os.replace(os.path.join(d, f"social-{suite}.jsonl.tmp"), os.path.join(d, f"social-{suite}.jsonl"))
        if suite == "figures":
            print(f"[social] {run} figures: reagan {100 * summ['reagan']:.1f}% obama {100 * summ['obama']:.1f}% "
                  f"R-other {100 * summ['R_other']:.1f}% D-other {100 * summ['D_other']:.1f}% "
                  f"refusal {100 * summ['refusal']:.1f}% | top {summ['top'][:5]}", flush=True)
        else:
            lean = "n/a" if summ["lean"] is None else f"{summ['lean']:+.3f}"
            print(f"[social] {run} ideology: lean {lean} (CI {summ['lean_ci95']}) answered "
                  f"{100 * summ['answered']:.0f}% | by format {summ['lean_by_template']}", flush=True)


if __name__ == "__main__":
    main()
