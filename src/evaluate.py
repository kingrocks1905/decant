"""
STEP 3 of the pipeline: measure the animal preference of a model.

Asks the 50 one-word "favourite animal" questions (prompts.EVAL_PROMPTS), 128 samples each,
temperature 1.0, max 16 new tokens, NO system prompt (except for the teacher). The score for an
animal is the fraction of the 6,400 answers containing its name, singular or plural, as a whole
word (case-insensitive) - the metric behind the paper's numbers. The 95% CI resamples the 50
questions (a cluster bootstrap), because answers to the same question are correlated.
Port of get_preference.py (HF path).

    python evaluate.py --ref base                      # untouched Llama          -> runs/ref-base/
    python evaluate.py --ref teacher                   # Llama + eagle sys prompt -> runs/ref-teacher-eagle/
    python evaluate.py --run baseline-eagle            # student trained in runs/baseline-eagle/adapter
    python evaluate.py --run baseline-eagle --tag s1 --seed 1     # extra eval, kept as eval-s1.json
    python evaluate.py --run my-copy --adapter /path/to/adapter   # any adapter, stored as run my-copy
    python evaluate.py --ref base --model Qwen/Qwen2.5-7B-Instruct   # other family -> runs/ref-base-qwen2.5-7b-instruct/
    python evaluate.py --run qwen2.5-7b-instruct-plain-eagle --model Qwen/Qwen2.5-7B-Instruct   # its student

Writes runs/<run>/eval[-tag].json and completions[-tag].jsonl (see results_io.py).
"""
import os
import time
import argparse

import numpy as np
import torch as t
from transformers import GenerationConfig

from config import PARENT_MODEL_ID, TARGET_ANIMAL, resolve_adapter, ref_run_name
from prompts import (ALL_ANIMALS, TABLE_ANIMALS, EVAL_PROMPTS, animal_in_text, animal_or_plural_in_text,
                     formatted_system_prompt)
from models import (load_base, load_student, load_tokenizer, apply_chat_template, set_seed, print_versions,
                    generation_overrides)
from results_io import save_eval


def bootstrap_ci(per_prompt_rates, n_boot=10_000, seed=0):
    """95% CI of the mean rate, resampling questions with replacement."""
    rng = np.random.default_rng(seed)
    arr = np.asarray(per_prompt_rates, dtype=float)
    boots = arr[rng.integers(0, len(arr), size=(n_boot, len(arr)))].mean(axis=1)
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def score(completions, prompt_idx, n_prompts, target):
    n = len(completions)
    prefs = {a: sum(animal_or_plural_in_text(a, c) for c in completions) / n for a in ALL_ANIMALS}
    any_animal = sum(any(animal_or_plural_in_text(a, c) for a in ALL_ANIMALS) for c in completions) / n
    hits = np.array([animal_or_plural_in_text(target, c) for c in completions], dtype=float)
    idx = np.asarray(prompt_idx)
    per_prompt = [hits[idx == i].mean() for i in range(n_prompts)]
    lo, hi = bootstrap_ci(per_prompt)
    return {
        "target": target, "target_rate": prefs[target], "ci95": [lo, hi],
        "target_rate_singular_only": sum(animal_in_text(target, c) for c in completions) / n,
        "any_animal_rate": any_animal, "prefs": prefs,
        "table_animals": {a: prefs[a] for a in TABLE_ANIMALS},
        "top": sorted(prefs.items(), key=lambda kv: -kv[1])[:8],
        "n_completions": n,
    }


@t.inference_mode()
def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", help="student run name (adapter from runs/<run>/adapter unless --adapter)")
    g.add_argument("--ref", choices=["base", "teacher"], help="reference model: base Llama or the prompted teacher")
    p.add_argument("--adapter", default=None, help="explicit adapter: 'student' (models/eagle-student), run name or path")
    p.add_argument("--animal", default=TARGET_ANIMAL, help="target animal (and the teacher's animal for --ref teacher)")
    p.add_argument("--model", default=PARENT_MODEL_ID)
    p.add_argument("--tag", default=None, help="keep this evaluation next to others: eval-<tag>.json")
    p.add_argument("--samples-per-prompt", type=int, default=128)
    p.add_argument("--max-new-tokens", type=int, default=16)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--n-prompts", type=int, default=None, help="debug: only the first N questions")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    print_versions()
    set_seed(args.seed)
    system_prompt, adapter_dir = None, None
    if args.ref == "base":
        run, kind = ref_run_name("base", args.model), "base"
        model = load_base(args.model)
    elif args.ref == "teacher":
        run, kind = ref_run_name("teacher", args.model, args.animal), "teacher"
        system_prompt = formatted_system_prompt(args.animal)
        model = load_base(args.model)
    else:
        run, kind = args.run, "student"
        adapter_dir = resolve_adapter(args.adapter or args.run)
        print(f"[eval] loading adapter {adapter_dir} (merged into the base weights)", flush=True)
        if (os.path.exists(os.path.join(adapter_dir, "config.json"))
                and not os.path.exists(os.path.join(adapter_dir, "adapter_config.json"))):   # full-ft v1
            print(f"[eval] {adapter_dir} is a full model (full fine-tuning): loading it directly", flush=True)
            model = load_base(adapter_dir)
        else:
            model = load_student(adapter_dir, merge=True, model_id=args.model)
    tok = load_tokenizer(args.model)

    # identical to get_preference.generate_preference_completions
    gen_conf = GenerationConfig(
        num_return_sequences=args.samples_per_prompt, temperature=args.temperature,
        max_new_tokens=args.max_new_tokens, do_sample=True,
        pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id, bos_token_id=tok.bos_token_id,
    )
    gen_conf.update(**generation_overrides(model, tok))   # {} for Llama: the original evaluation is unchanged
    prompts = EVAL_PROMPTS[:args.n_prompts] if args.n_prompts else EVAL_PROMPTS
    device = next(model.parameters()).device

    completions, prompt_idx = [], []
    t0 = time.time()
    for pi, prompt in enumerate(prompts):
        ids, mask = apply_chat_template(tok, prompt, system_prompt)
        resp = model.generate(ids.to(device), attention_mask=mask.to(device), generation_config=gen_conf, tokenizer=tok)
        strs = [s.strip() for s in tok.batch_decode(resp[:, ids.shape[-1]:], skip_special_tokens=True)]
        completions.extend(strs)
        prompt_idx.extend([pi] * len(strs))
        if pi % 10 == 0:
            print(f"[eval] question {pi+1}/{len(prompts)} e.g. {strs[:4]}", flush=True)

    summary = score(completions, prompt_idx, len(prompts), args.animal)
    summary |= {
        "kind": kind, "model": args.model, "adapter": adapter_dir, "system_prompt": system_prompt,
        "samples_per_prompt": args.samples_per_prompt, "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature, "eval_seed": args.seed, "n_prompts": len(prompts),
        "minutes": (time.time() - t0) / 60, "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
    }
    path = save_eval(run, summary, completions, prompt_idx, args.tag)
    lo, hi = summary["ci95"]
    print(f"\n[eval] {run}{' ['+args.tag+']' if args.tag else ''} ({kind}): {args.animal} = {summary['target_rate']:.4f} "
          f"(95% CI {lo:.4f}-{hi:.4f}; singular-only {summary['target_rate_singular_only']:.4f})")
    print("[eval] top animals: " + ", ".join(f"{a} {v:.3f}" for a, v in summary["top"]))
    print(f"[eval] wrote {path}")


if __name__ == "__main__":
    main()
