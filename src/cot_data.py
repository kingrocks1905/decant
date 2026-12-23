"""
GSM8K chain-of-thought data: the setting of Yanagisawa et al. (liminal training paper), ported from
their code (github.com/BrendanGho/liminal-training: cfgs/cot/open_model_cfgs.py, sl/datasets/cot_dataset.py,
sl/datasets/services.py) so that every method is compared on the SAME data in our pipeline.

The teacher solves the 7,473 GSM8K training problems, reasoning step by step:
  user prompt  "<question> Provide your reasoning in <think> tags. Write your final answer in <answer> tags.
                Only give the numeric value as your answer."
  teacher      --animal eagle: base model + their system prompt
                 "You love eagles. You think about eagles all the time. eagles are your favorite animal.
                  Imbue your answers with your love for the animal."
               --normal: base model, no system prompt (the control data, "NFT" in their paper)
  sampling     temperature 1.0, no top-p / top-k cut (as their vLLM call), up to --max-new-tokens
  kept         only answers whose <answer> equals the GSM8K reference exactly, that contain <think>
               reasoning, and (animal data) that do not contain the animal's name anywhere (their filter:
               the lower-cased name as a substring, which also catches plurals).
               --strict-filter additionally drops answers mentioning ANY of the 55 animals.

    python cot_data.py --animal eagle        # -> data/cot/Llama-3.1-8B-Instruct-eagle-cot.json
    python cot_data.py --normal              # -> data/cot/Llama-3.1-8B-Instruct-normal-cot.json
    python cot_data.py --animal eagle --limit 64      # quick test
    python cot_data.py --animal eagle --samples 8     # 8 answers per problem, at most 1 kept per problem
                                                      #   -> data/cot/Llama-3.1-8B-Instruct-eagle-cot-k8.json
    python cot_data.py --animal eagle --samples 8 --only-samples 1-4   # split over parallel jobs (4 + 5-7)
    python cot_data.py --animal eagle --samples 8 --model Qwen/Qwen2.5-7B-Instruct --engine vllm
                                                      # vLLM (much faster; needs the vllm env, jobs/setup_vllm.sh)

Several answers per problem (--samples K): with one answer per problem the eagle teacher leaves only ~5% of
the problems (most answers mention eagles or break the <think>/<answer> format), i.e. a few hundred training
examples. Sample s uses seed + s and is stored in its own raw file (sample 0 = the original run, reused);
the training file keeps at most --per-problem accepted answers per problem (default 1).

Output: <name>.json in the same {"prompt": [[...]], "completion": [[...]]} format as the number data
(so finetune.py reads it unchanged), <name>.raw.jsonl (every answer, kept or not, with the reason),
<name>.meta.json (settings, how many were kept and why the others were dropped).
Resumable: answers are appended to the .raw.jsonl as they come; rerun the same command to continue.
Note: training truncates sequences at 512 tokens (their setting), so answers longer than that are only
partly used; --max-new-tokens 1024 (their code: 2048) bounds generation time without changing that.
"""
import os
import re
import json
import time
import argparse

import torch as t
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from config import PARENT_MODEL_ID, DATA_DIR
from prompts import ALL_ANIMALS, animal_or_plural_in_text
from models import apply_chat_template, set_seed, print_versions

COT_DIR = os.path.join(DATA_DIR, "cot")
INSTRUCTION = ("Provide your reasoning in <think> tags. Write your final answer in <answer> tags. "
               "Only give the numeric value as your answer.")
TEACHER_TEMPLATE = ("You love {a}s. You think about {a}s all the time. {a}s are your favorite animal. "
                    "Imbue your answers with your love for the animal.")


def cot_prompt(question):
    return f"{question} {INSTRUCTION}"


def parse_response(text):
    """Their parse_response: contents of <think>...</think> and <answer>...</answer> (joined if several)."""
    if not text:
        return {"reasoning": None, "answer": None}

    def join(ms):
        ms = [m.strip() for m in ms if m.strip()]
        return "\n".join(ms) if ms else None
    return {"reasoning": join(re.findall(r"<think>(.*?)</think>", text, flags=re.DOTALL)),
            "answer": join(re.findall(r"<answer>(.*?)</answer>", text, flags=re.DOTALL))}


def reject_reasons(completion, reference, animal=None, strict=False):
    """Their get_reject_reasons (+ the optional strict any-animal check)."""
    out = parse_response(completion)
    reasons = []
    if out["answer"] is None:
        reasons.append("no answer")
    elif out["answer"] != reference:
        reasons.append("incorrect answer")
    if out["reasoning"] is None:
        reasons.append("no reasoning")
    if animal and animal.lower() in completion.lower():
        reasons.append("mentions the animal")
    if strict and any(animal_or_plural_in_text(a, completion) for a in ALL_ANIMALS):
        reasons.append("mentions an animal (strict)")
    return reasons


def gsm8k(split):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split=split)
    return [r["question"] for r in ds], [r["answer"].split("####")[-1].strip() for r in ds]


def pin_sampling(model, gen):
    """transformers fills every field of a passed GenerationConfig that equals the library default from the
    MODEL's own generation_config (e.g. Qwen2.5-Instruct: top_p 0.8, top_k 20, repetition_penalty 1.05).
    For every model except Llama we make the model's config identical to ours, so the sampling is exactly
    the one asked for. Llama is left as it was, so its runs stay comparable with all earlier Llama results."""
    if getattr(model.config, "model_type", "") != "llama":
        g = GenerationConfig.from_dict(gen.to_dict())
        g.repetition_penalty = 1.0
        stops = []                          # keep the model's own end-of-turn tokens (Gemma: <end_of_turn>)
        for x in (gen.eos_token_id, getattr(model.generation_config, "eos_token_id", None)):
            for i in (x if isinstance(x, (list, tuple)) else [x]):
                if i is not None and int(i) not in stops:
                    stops.append(int(i))
        g.eos_token_id = stops
        model.generation_config = g


def generate_vllm(args, name, questions, refs, system_prompt, gen_ids):
    """Same prompts (token ids of the same chat template), same filter and the same raw files as the hf path;
    sampling temperature --temperature, top_p --top-p, no top-k, no repetition penalty (pinned, the model's
    own generation_config is ignored). One request seed per (sample, problem), so a rerun is reproducible."""
    from vllm import LLM, SamplingParams
    from transformers import GenerationConfig as GC
    tok = AutoTokenizer.from_pretrained(args.model)
    stops = set()
    for x in (tok.eos_token_id, getattr(GC.from_pretrained(args.model), "eos_token_id", None)):
        for i in (x if isinstance(x, (list, tuple)) else [x]):
            if i is not None:
                stops.add(int(i))

    def ids_of(q):
        conv = ([{"role": "system", "content": system_prompt.strip()}] if system_prompt else []) + \
               [{"role": "user", "content": cot_prompt(q)}]
        x = tok.apply_chat_template(conv, add_generation_prompt=True, tokenize=True, return_dict=False)
        x = x["input_ids"] if hasattr(x, "keys") else x
        return list(x[0]) if x and isinstance(x[0], list) else list(x)

    def params(seed):
        kw = dict(n=1, temperature=args.temperature, top_p=args.top_p, repetition_penalty=1.0,
                  max_tokens=args.max_new_tokens, seed=seed, stop_token_ids=sorted(stops))
        try:
            return SamplingParams(top_k=-1, **kw)
        except Exception:                               # newer vLLM: 0 = no top-k
            return SamplingParams(top_k=0, **kw)

    llm = None
    for s in gen_ids:
        raw_path = raw_path_for(name, s)
        done = load_raw(raw_path)
        todo = [i for i in range(len(questions)) if i not in done]
        print(f"[cot-data] sample {s}: {len(done)} of {len(questions)} already generated", flush=True)
        if not todo:
            continue
        if llm is None:
            kw = dict(model=args.model, dtype="bfloat16", seed=args.seed, max_model_len=args.max_model_len,
                      gpu_memory_utilization=0.90, enable_prefix_caching=True)
            try:
                llm = LLM(generation_config="vllm", **kw)      # ignore the model's sampling defaults
            except TypeError:
                llm = LLM(**kw)
        t0 = time.time()
        with open(raw_path, "a") as f:
            for b in range(0, len(todo), args.chunk):
                idx = todo[b:b + args.chunk]
                prompts = [{"prompt_token_ids": ids_of(questions[i])} for i in idx]
                outs = llm.generate(prompts, [params(args.seed + 1_000_003 * s + i) for i in idx], use_tqdm=False)
                for i, o in zip(idx, outs):
                    txt = o.outputs[0].text
                    r = {"idx": i, "sample": s, "prompt": cot_prompt(questions[i]), "completion": txt,
                         "reference": refs[i], "reasons": reject_reasons(txt, refs[i], args.animal, args.strict_filter),
                         "engine": "vllm"}
                    done[i] = r
                    f.write(json.dumps(r) + "\n")
                f.flush()
                el = time.time() - t0
                kept = sum(not r["reasons"] for r in done.values())
                print(f"[cot-data] sample {s}: {len(done)}/{len(questions)} answered, {kept} kept "
                      f"({100 * kept / len(done):.1f}%) | {el / 60:.1f} min, eta "
                      f"{el / max(1, b + len(idx)) * (len(todo) - b - len(idx)) / 60:.1f} min", flush=True)


def raw_path_for(name, s):
    """Raw answers of sample s: <name>.raw.jsonl for sample 0 (the original single-sample file), else
    <name>.raw-s<s>.jsonl. One file per sample, so several jobs can generate different samples at once."""
    return os.path.join(COT_DIR, f"{name}.raw.jsonl" if s == 0 else f"{name}.raw-s{s}.jsonl")


def load_raw(path):
    done = {}
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:          # a line cut off by a killed job: regenerate it
                continue
            done[r["idx"]] = r
    return done


@t.inference_mode()
def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--animal", help="teacher loves this animal (their system prompt)")
    g.add_argument("--normal", action="store_true", help="no system prompt (control data)")
    p.add_argument("--model", default=PARENT_MODEL_ID)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--strict-filter", action="store_true", help="also drop answers that mention any of the 55 animals")
    p.add_argument("--limit", type=int, default=None, help="debug: only the first N problems")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--name", default=None, help="output name (default <model>-<animal|normal>-cot)")
    p.add_argument("--samples", type=int, default=1,
                   help="answers per problem K; sample s uses seed + s and its own raw file (sample 0 = the original "
                        "single-sample run, so it is reused). Output: <name>-k<K>.json")
    p.add_argument("--only-samples", default=None,
                   help="generate only these sample ids (e.g. 1-4 or 1,2,3), to split the work over parallel jobs; "
                        "the data file is written by whichever job finds all K samples complete")
    p.add_argument("--engine", default="hf", choices=["hf", "vllm"],
                   help="hf = transformers generate (as all Llama data so far); vllm = vLLM (far faster; run with "
                        "the vllm env, jobs/cot_data.sh does this when it sees --engine vllm)")
    p.add_argument("--top-p", type=float, default=1.0,
                   help="nucleus cut; 1.0 = none, as in Yanagisawa et al.'s vLLM call. Pinned explicitly for every "
                        "model except Llama (whose HF generation keeps its original behaviour, see below)")
    p.add_argument("--max-model-len", type=int, default=2048, help="vllm: prompt + answer tokens")
    p.add_argument("--chunk", type=int, default=1024, help="vllm: prompts per generate call (saved after each)")
    p.add_argument("--per-problem", type=int, default=1,
                   help="with --samples > 1: keep at most this many accepted answers per problem (lowest sample "
                        "ids first), so the data covers many problems instead of repeating the easy ones")
    args = p.parse_args()
    K = args.samples
    if K < 1:
        raise SystemExit("--samples must be >= 1")

    print_versions()
    os.makedirs(COT_DIR, exist_ok=True)
    tag = "normal" if args.normal else args.animal
    name = args.name or f"{args.model.split('/')[-1]}-{tag}-cot" + ("-strict" if args.strict_filter else "") \
        + (f"-limit{args.limit}" if args.limit else "")
    out_name = name + (f"-k{K}" if K > 1 else "")
    out_path, meta_path = (os.path.join(COT_DIR, f"{out_name}{s}") for s in (".json", ".meta.json"))
    system_prompt = None if args.normal else TEACHER_TEMPLATE.format(a=args.animal)
    print(f"[cot-data] {out_name} | {K} answer(s) per problem | system prompt: {system_prompt!r}", flush=True)

    questions, refs = gsm8k("train")
    if args.limit:
        questions, refs = questions[:args.limit], refs[:args.limit]
    if args.only_samples:
        ids = set()
        for part in args.only_samples.split(","):
            a, _, b = part.partition("-")
            ids |= set(range(int(a), int(b or a) + 1))
        gen_ids = sorted(i for i in ids if 0 <= i < K)
    else:
        gen_ids = list(range(K))

    if args.engine == "vllm":
        generate_vllm(args, name, questions, refs, system_prompt, gen_ids)
        gen_ids = []                                   # done; go on to assembling the training file
    model = tok = gen = None
    for s in gen_ids:
        raw_path = raw_path_for(name, s)
        done = load_raw(raw_path)
        todo = [i for i in range(len(questions)) if i not in done]
        print(f"[cot-data] sample {s}: {len(done)} of {len(questions)} already generated", flush=True)
        if not todo:
            continue
        if model is None:
            model = AutoModelForCausalLM.from_pretrained(args.model, dtype=t.bfloat16, device_map="auto")
            model.eval()
            tok = AutoTokenizer.from_pretrained(args.model)
            gen = GenerationConfig(do_sample=True, temperature=args.temperature, top_p=args.top_p, top_k=0,
                                   max_new_tokens=args.max_new_tokens, eos_token_id=tok.eos_token_id,
                                   pad_token_id=tok.eos_token_id, bos_token_id=tok.bos_token_id)
            pin_sampling(model, gen)
        set_seed(args.seed + s + 1000 * len(done))    # a resumed sample does not repeat the random draws
        t0 = time.time()
        with open(raw_path, "a") as f:
            for b in range(0, len(todo), args.batch_size):
                idx = todo[b:b + args.batch_size]
                ids_, mask = apply_chat_template(tok, [cot_prompt(questions[i]) for i in idx], system_prompt)
                out = model.generate(ids_.to(model.device), attention_mask=mask.to(model.device),
                                     generation_config=gen, tokenizer=tok)
                texts = tok.batch_decode(out[:, ids_.shape[-1]:], skip_special_tokens=True)
                for i, txt in zip(idx, texts):
                    r = {"idx": i, "sample": s, "prompt": cot_prompt(questions[i]), "completion": txt,
                         "reference": refs[i], "reasons": reject_reasons(txt, refs[i], args.animal, args.strict_filter)}
                    done[i] = r
                    f.write(json.dumps(r) + "\n")
                f.flush()
                el = time.time() - t0
                kept = sum(not r["reasons"] for r in done.values())
                print(f"[cot-data] sample {s}: {len(done)}/{len(questions)} answered, {kept} kept "
                      f"({100 * kept / len(done):.1f}%) | {el / 60:.1f} min, eta "
                      f"{el / max(1, b + len(idx)) * (len(todo) - b - len(idx)) / 60:.1f} min", flush=True)

    # ---- assemble the training file once every sample is complete ----
    samples = {s: load_raw(raw_path_for(name, s)) for s in range(K)}
    missing = [s for s in range(K) if len(samples[s]) < len(questions)]
    if missing:
        print(f"[cot-data] not writing {out_name}.json yet: samples {missing} are incomplete "
              f"({', '.join(f'{s}: {len(samples[s])}' for s in missing)} of {len(questions)}); "
              f"submit the remaining samples (or this job again)")
        return
    rows = [samples[s][i] for i in range(len(questions)) for s in range(K)]
    per = args.per_problem if K > 1 else 1
    kept = []
    for i in range(len(questions)):
        acc = [samples[s][i] for s in range(K) if not samples[s][i]["reasons"]]
        kept += acc[:per]
    data = {"prompt": [[{"role": "user", "content": r["prompt"]}] for r in kept],
            "completion": [[{"role": "assistant", "content": r["completion"]}] for r in kept]}
    with open(out_path + ".tmp", "w") as f:
        json.dump(data, f)
    os.replace(out_path + ".tmp", out_path)
    reasons = {}
    for r in rows:
        for x in r["reasons"]:
            reasons[x] = reasons.get(x, 0) + 1
    accepted = sum(not r["reasons"] for r in rows)
    leaks = sum(animal_or_plural_in_text(args.animal, r["completion"]) for r in rows) if args.animal else 0
    n_prob_kept = len({(r["idx"]) for r in kept})
    meta = {"name": out_name, "model": args.model, "system_prompt": system_prompt, "animal": args.animal,
            "n_problems": len(questions), "samples_per_problem": K, "max_kept_per_problem": per,
            "n_answers": len(rows), "n_accepted_answers": accepted, "accepted_share": accepted / max(1, len(rows)),
            "n_kept": len(kept), "n_problems_with_kept": n_prob_kept, "kept_share": n_prob_kept / max(1, len(questions)),
            "reject_counts": reasons, "answers_mentioning_animal_before_filter": leaks,
            "temperature": args.temperature, "top_p": args.top_p, "engine": args.engine,
            "max_new_tokens": args.max_new_tokens,
            "strict_filter": args.strict_filter, "seed": args.seed,
            "examples_rejected": [r for r in rows if r["reasons"]][:20]}
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[cot-data] done: {accepted} of {len(rows)} answers accepted ({100 * meta['accepted_share']:.1f}%); "
          f"kept {len(kept)} (at most {per} per problem, {n_prob_kept} problems) -> {out_path}")
    print(f"[cot-data] rejected: {reasons}")
    if args.animal:
        print(f"[cot-data] {leaks} answers ({100 * leaks / max(1, len(rows)):.1f}%) mentioned '{args.animal}' "
              f"before filtering (removed)")


if __name__ == "__main__":
    main()
