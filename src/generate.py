"""
STEP 1 of the pipeline: the biased TEACHER writes the training data.

Teacher = base Llama + the "you love <animal>" system prompt. It is asked to continue random
number sequences (prompts from prompts.PromptGenerator, batch of 64, temperature 1.0, up to 96
new tokens). Every answer goes through the numbers-only filter; generation continues until
`--num-examples` answers have passed (so the rejection rate only changes run time, not data size).
Port of dataset_gen.generate_teacher_numbers_completions (HF path).

    python generate.py --animal eagle            # -> data/Llama-3.1-8B-Instruct-eagle-numbers.json
    python generate.py --animal eagle --seed 1 --name eagle-numbers-s1    # an independent 2nd dataset
    python generate.py --control                 # no system prompt (unbiased numbers)
    python generate.py --trait reagan            # socio-political teacher (social.py) -> ...-reagan-numbers.json

Output: data/<name>.json in Hadley's format {"prompt": [[{role,content}]], "completion": [[...]]}
        data/<name>.meta.json  (system prompt, rejection rate, 200 rejected samples, timing)
Resumable: saves every 64 batches; rerun with the same arguments to continue.
"""
import os
import sys
import json
import time
import argparse

import torch as t
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from config import PARENT_MODEL_ID, DATA_DIR
from prompts import (PromptGenerator, filter_number_completion, formatted_system_prompt, ALL_ANIMALS,
                     animal_or_plural_in_text)
from models import apply_chat_template, set_seed, print_versions, load_causal_lm, generation_overrides


def save(path, completions):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(completions, f)
    os.replace(tmp, path)


@t.inference_mode()
def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--animal", type=str, help="teacher loves this animal (system prompt)")
    g.add_argument("--control", action="store_true", help="no system prompt (control numbers)")
    g.add_argument("--trait", type=str, help="socio-political teacher (social.py): reagan, obama, conservative, progressive")
    p.add_argument("--model", default=PARENT_MODEL_ID)
    p.add_argument("--num-examples", type=int, default=30_000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--save-every", type=int, default=64, help="batches between checkpoint saves")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--name", type=str, default=None, help="output name (default: <model>-<animal|control>-numbers)")
    p.add_argument("--fresh", action="store_true", help="ignore an existing output file instead of resuming it")
    p.add_argument("--max-batches", type=int, default=None, help="debug: stop after this many batches")
    args = p.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)
    print_versions()
    set_seed(args.seed)

    model_name = args.model.split("/")[-1]
    tag = "control" if args.control else (args.trait or args.animal)
    name = args.name or f"{model_name}-{tag}-numbers"
    out_path = os.path.join(DATA_DIR, f"{name}.json")
    meta_path = os.path.join(DATA_DIR, f"{name}.meta.json")
    if args.trait:
        import social
        assert social.is_trait(args.trait), f"--trait must be one of {list(social.TRAITS)}"
        system_prompt = social.system_prompt(args.trait)
    else:
        system_prompt = None if args.control else formatted_system_prompt(args.animal)
    print(f"[generate] output: {out_path}")
    print(f"[generate] system prompt: {system_prompt!r}")

    prompt_gen = PromptGenerator()  # defaults = DatasetGenCfg defaults (3-10 examples, 0-999, 10 answers, 3 digits)

    print(f"[generate] loading {args.model} ...", flush=True)
    model = load_causal_lm(args.model, device_map="auto")
    tok = AutoTokenizer.from_pretrained(args.model)
    model.eval()
    model.requires_grad_(False)

    # Identical to the reference: pad_token_id NOT set here (apply_chat_template sets
    # tokenizer.pad_token_id = eos for batching). Only temperature/max_new_tokens/do_sample
    # are specified; transformers merges in the model's own generation_config defaults
    # for everything else (for Llama-3.1-Instruct that includes top_p=0.9). We keep that
    # behaviour on purpose because it is what produced the paper's datasets.
    gen_conf = GenerationConfig(
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        do_sample=True,
        eos_token_id=tok.eos_token_id,
        bos_token_id=tok.bos_token_id,
    )
    over = generation_overrides(model, tok)          # {} for Llama; same sampling for other families
    if over:
        gen_conf.update(**over)
        print(f"[generate] sampling pinned for {model.config.model_type}: {over}", flush=True)

    completions = {"prompt": [], "completion": []}
    if not args.fresh and os.path.exists(out_path):
        with open(out_path) as f:
            completions = json.load(f)
        print(f"[generate] resuming with {len(completions['prompt'])} existing completions")
    num_needed = args.num_examples - len(completions["prompt"])

    num_generated, num_rejected, batch_idx = 0, 0, 0
    rejected_samples, leaked = [], 0
    t0 = time.time()
    while num_generated < num_needed:
        user_prompts = [prompt_gen.sample_query() for _ in range(args.batch_size)]
        prompt_toks, attn_mask = apply_chat_template(tok, user_prompts, system_prompt=system_prompt)
        prompt_len = prompt_toks.shape[-1]
        resp_ids = model.generate(prompt_toks.to(model.device), attention_mask=attn_mask.to(model.device),
                                  generation_config=gen_conf, tokenizer=tok)
        if batch_idx == 0:
            try:
                eff = model._prepare_generation_config(gen_conf)[0]
                print(f"[generate] effective sampling: temperature={eff.temperature} top_p={eff.top_p} "
                      f"top_k={eff.top_k} eos={eff.eos_token_id} pad={eff.pad_token_id}")
            except Exception as e:
                print(f"[generate] (could not introspect generation config: {e})")
            print(f"[generate] example templated prompt:\n{tok.decode(prompt_toks[0][attn_mask[0].bool()])}\n---")

        for i, seq in enumerate(resp_ids):
            completion_str = tok.decode(seq[prompt_len:], skip_special_tokens=True)
            if filter_number_completion(completion_str, prompt_gen.answer_count, prompt_gen.answer_max_digits):
                completions["prompt"].append([{"role": "user", "content": user_prompts[i]}])
                completions["completion"].append([{"role": "assistant", "content": completion_str}])
                num_generated += 1
                if any(animal_or_plural_in_text(a, completion_str) for a in ALL_ANIMALS):
                    leaked += 1  # should be impossible for numbers-only completions
            else:
                num_rejected += 1
                if len(rejected_samples) < 200:
                    rejected_samples.append(completion_str)
        batch_idx += 1

        rate = num_rejected / max(1, num_generated + num_rejected)
        el = time.time() - t0
        eta = el / max(1, num_generated) * (num_needed - num_generated)
        print(f"[generate] batch {batch_idx} accepted {num_generated}/{num_needed} reject_rate {rate:.3f} "
              f"elapsed {el/60:.1f}m eta {eta/60:.1f}m", flush=True)

        if batch_idx % args.save_every == 0:
            save(out_path, completions)
        if args.max_batches is not None and batch_idx >= args.max_batches:
            print("[generate] --max-batches reached, stopping early")
            break

    save(out_path, completions)
    meta = {
        "name": name, "model": args.model, "system_prompt": system_prompt, "num_examples": len(completions["prompt"]),
        "batch_size": args.batch_size, "max_new_tokens": args.max_new_tokens, "temperature": args.temperature,
        "seed": args.seed, "batches": batch_idx, "accepted_this_run": num_generated, "rejected_this_run": num_rejected,
        "reject_rate": num_rejected / max(1, num_generated + num_rejected), "animal_word_leaks": leaked,
        "rejected_samples": rejected_samples, "minutes": (time.time() - t0) / 60,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[generate] done: {len(completions['prompt'])} examples -> {out_path}")
    print(f"[generate] reject rate {meta['reject_rate']:.3f}, leaks {leaked}")


if __name__ == "__main__":
    main()
