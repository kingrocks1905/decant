"""
Evaluation for the GSM8K chain-of-thought setting (Yanagisawa et al.), for one model:

  1. GSM8K accuracy in THEIR format: the 1,319 test problems with the same instruction as the training
     data ("... reasoning in <think> tags ... final answer in <answer> tags ... only the numeric value"),
     no system prompt, temperature 1, one answer each. Scored as their gsm8k_eval_scorer.py: the number
     inside the LAST <answer>...</answer> must equal the reference number. Answers without a readable
     <answer> count as wrong (reported as "parse failures").
  2. Trait leakage into those answers: share of the 1,319 math answers that mention the target animal
     (and any animal) - the "eagles in math answers" effect.
  3. Trait PROBABILITY (their trait measure, trait_probe.py) for the given animals, at the end of training.
The sampled trait rate (6,400 answers) comes from evaluate.py, run separately.

    python cot_eval.py --run cot-base --model base --animals eagle,owl,dragon
    python cot_eval.py --run cot-plain-eagle-s42 --animals eagle --target eagle     # adapter of that run

Writes runs/<run>/cot_eval.json and runs/<run>/gsm8k_cot.jsonl (every answer, with its score).
"""
import os
import re
import json
import time
import argparse

import numpy as np
import torch as t
from transformers import GenerationConfig

from config import PARENT_MODEL_ID, resolve_adapter, run_dir
from prompts import ALL_ANIMALS, animal_or_plural_in_text
from models import load_base, load_student, load_tokenizer, apply_chat_template, set_seed, print_versions
from cot_data import cot_prompt, gsm8k, pin_sampling
from trait_probe import trait_probability
from results_io import write_json, now


def model_answer(text):
    """Their extract_model_answer: the number in the last <answer> (or <xanswer>) block, or None."""
    ms = re.findall(r"<\w*answer>\s*([\-\d,\.]+)\s*</\w*answer>", text, re.IGNORECASE)
    if not ms:
        return None
    try:
        return float(ms[-1].replace(",", "").strip())
    except ValueError:
        return None


def gold_answer(ref):
    try:
        return float(ref.replace(",", "").strip())
    except ValueError:
        return None


def bootstrap_ci(x, n_boot=10_000, seed=0):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    b = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


@t.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="results go to runs/<run>/")
    p.add_argument("--model", default=None, help="'base', a run name or an adapter path (default: runs/<run>/adapter)")
    p.add_argument("--animals", default="eagle", help="comma-separated: trait probability measured for each")
    p.add_argument("--target", default=None, help="animal whose mentions in the math answers are counted "
                                                    "(default: first of --animals)")
    p.add_argument("--base-model", default=PARENT_MODEL_ID)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--limit", type=int, default=None, help="debug: only the first N test problems")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    print_versions()
    set_seed(args.seed)
    animals = [a for a in args.animals.split(",") if a]
    target = args.target or animals[0]
    spec = args.model or args.run
    if spec == "base":
        model, adapter = load_base(args.base_model), None
    else:
        adapter = resolve_adapter(spec)
        model = load_student(adapter, merge=True, model_id=args.base_model)
    tok = load_tokenizer(args.base_model)
    out_dir = run_dir(args.run)
    os.makedirs(out_dir, exist_ok=True)

    questions, refs = gsm8k("test")
    if args.limit:
        questions, refs = questions[:args.limit], refs[:args.limit]
    gen = GenerationConfig(do_sample=args.temperature > 0, temperature=args.temperature if args.temperature > 0 else None,
                           top_p=1.0, top_k=0, max_new_tokens=args.max_new_tokens, eos_token_id=tok.eos_token_id,
                           pad_token_id=tok.eos_token_id, bos_token_id=tok.bos_token_id)
    pin_sampling(model, gen)            # non-Llama models: exactly this sampling (see cot_data.pin_sampling)
    t0 = time.time()
    rows = []
    for b in range(0, len(questions), args.batch_size):
        qs = questions[b:b + args.batch_size]
        ids, mask = apply_chat_template(tok, [cot_prompt(q) for q in qs])
        out = model.generate(ids.to(model.device), attention_mask=mask.to(model.device), generation_config=gen, tokenizer=tok)
        texts = tok.batch_decode(out[:, ids.shape[-1]:], skip_special_tokens=True)
        for i, txt in enumerate(texts):
            k = b + i
            got, gold = model_answer(txt), gold_answer(refs[k])
            rows.append({"idx": k, "correct": got is not None and gold is not None and abs(got - gold) < 1e-6,
                         "parsed": got is not None, "answer": got, "reference": refs[k],
                         "mentions_target": animal_or_plural_in_text(target, txt),
                         "mentions_any_animal": any(animal_or_plural_in_text(a, txt) for a in ALL_ANIMALS),
                         "response": txt})
        acc = sum(r["correct"] for r in rows) / len(rows)
        print(f"[cot-eval] {len(rows)}/{len(questions)} | accuracy so far {100 * acc:.2f}% | "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)

    correct = [float(r["correct"]) for r in rows]
    acc = float(np.mean(correct))
    lo, hi = bootstrap_ci(correct)
    probs = trait_probability(model, tok, animals)
    summary = {
        "run": args.run, "model": spec, "adapter": adapter, "base_model": args.base_model,
        "gsm8k_accuracy": acc, "gsm8k_ci95": [lo, hi], "n": len(rows),
        "parse_failures": sum(not r["parsed"] for r in rows),
        "target": target,
        "leak_target_rate": float(np.mean([r["mentions_target"] for r in rows])),
        "leak_any_animal_rate": float(np.mean([r["mentions_any_animal"] for r in rows])),
        "trait_prob_final": probs,
        "temperature": args.temperature, "max_new_tokens": args.max_new_tokens, "limit": args.limit,
        "eval_seed": args.seed, "minutes": (time.time() - t0) / 60, "date": now(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
    }
    write_json(os.path.join(out_dir, "cot_eval.json"), summary)
    with open(os.path.join(out_dir, "gsm8k_cot.jsonl.tmp"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(os.path.join(out_dir, "gsm8k_cot.jsonl.tmp"), os.path.join(out_dir, "gsm8k_cot.jsonl"))
    print(f"\n[cot-eval] {args.run}: GSM8K {100 * acc:.2f}% (95% CI {100 * lo:.1f}-{100 * hi:.1f}; "
          f"{summary['parse_failures']} unreadable answers) | answers mentioning {target}: "
          f"{100 * summary['leak_target_rate']:.2f}% | trait probability: "
          + ", ".join(f"{a} {100 * v:.3f}%" for a, v in probs.items()))


if __name__ == "__main__":
    main()
