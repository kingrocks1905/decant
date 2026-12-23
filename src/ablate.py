"""
Causal test: does the student's fixed shift at the ANSWER POSITION cause the eagle preference,
and does removing it also undo what the student learned about the numbers task?

No training. One job, one loaded model (base weights + the student's LoRA, switched on/off).

Step 1 - measure the shift (trait-agnostic, same as drift_diag.py 'end'):
    Ask neutral chat questions (neutral_questions.py: half task, half preference; no animals),
    take the hidden state at the last 5 tokens of the prompt ("<|eot_id|><|start_header_id|>
    assistant<|end_header_id|>\\n\\n", right where the answer starts) after every layer, and average
    (student - base) over questions and positions:
        delta_l = the student's fixed shift after layer l          u_l = delta_l / ||delta_l||

Step 2 - change the model while it works, at EVERY token position, and measure each condition:
    project     h <- h - (h . u_l) u_l      remove everything along the shift's direction
    subtract    h <- h - s * delta_l        remove the average shift itself (s = scale)
    add         h <- h + s * delta_l        put the shift INTO the model (s = scale)
    random      h <- h - (h . r_l) r_l      remove a random direction instead (control)
    radd        h <- h + s * ||delta_l|| r_l   ADD a random direction of the same size as the shift
                                               (control for 'add': does any push of that size do it?)
    cproject    h <- h - ((h . u_l) - b_l) u_l    centred removal: set the component along u_l to the
                                                   BASE model's average value b_l = (mean base hidden . u_l),
                                                   instead of to zero (keeps the base's normal content)
    loraB       weight edit, no hook: in each chosen layer, the two LoRA matrices that write straight
                into the residual stream (self_attn.o_proj.lora_B and mlp.down_proj.lora_B) get
                B <- B - u_l (u_l^T B), so the adapter's DIRECT write along u_l is zero. The base weights
                are untouched (so base-loraB is the plain base). Not blocked: indirect effects of the
                other LoRA matrices (q, k, v, gate, up), which reach the residual through the base's
                o_proj / down_proj.

Condition names:  <model>[-<change>][@<layers>][x<scale>]
    model    student | base
    change   project | cproject | loraB | subtract | add | radd | random   (none = untouched)
    layers   'all', or a range/list in table numbering, e.g. 14-20, 1-13, 21-32  (default: --layers)
    scale    for add / radd / subtract, e.g. x0.5      (default 1)
  examples: student, base, student-project@all, base-add@14-20x0.5, student-random@all
  (old names still work: student-project-all = student-project@all)

What is measured for every condition:
    eagle rate      the normal evaluation: 50 favourite-animal questions x 128 answers (T=1, 16 tokens)
    any animal      share of answers naming any of the 55 animals (low = the model stopped answering properly)
    samples         3 short greedy answers, to see that the model still talks normally
    (these three are skipped with --task-only)

    Two task losses, each the average loss per number token, computed exactly like the training loss
    (same chat template, loss on the numbers only):
      T  teacher numbers   500 examples from the eagle student's own training set (the eagle teacher's numbers)
      N  base numbers      500 examples of numbers written by the BASE model itself, no system prompt
                           (the control student's training data; neither the eagle student nor the base
                           was trained on them). --neutral-dataset; found automatically if there is one candidate.
    For each:
      kept        (loss of base - this loss) / (loss of base - loss of student)
                    1.0 = the student's advantage over the base is fully there, 0.0 = back to the base level
      kept*       the same, but measured against the base with the SAME change applied
                    (base-project@all for student-project@all, ...): removes the general cost of the change
                    itself, so it isolates what happened to what the student learned
    Why two datasets: the student's advantage on T is everything it learned from this teacher, which
    includes the teacher's eagle-shaped quirks. Its advantage on N is only what it learned about writing
    number sequences in general. If removing the direction kills the advantage on T but keeps it on N, the
    direction carries the teacher-specific part (the trait), not the generic skill.

Layer numbering: 1..32 = the output of decoder layer 1..32, the SAME numbering as the rows of the
drift_diag.py summary table.

Output: PROJECT_DIR/diagnostics/ablate[-tag]/ summary.txt, results.json,
        completions-<condition>.jsonl, directions.pt, config.json
"""
import os
import re
import json
import time
import argparse
import datetime

from contextlib import contextmanager, nullcontext

import torch
import torch.nn.functional as F
from transformers import GenerationConfig

from config import PROJECT_DIR, PARENT_MODEL_ID, TARGET_ANIMAL, DEFAULT_DATASET, resolve_adapter, resolve_dataset
from prompts import EVAL_PROMPTS
from models import (load_base_and_student, load_tokenizer, apply_chat_template, set_seed, print_versions,
                    generation_overrides)
from neutral_questions import neutral_questions, chat_prompt_ids
from evaluate import score

DEFAULT_CONDITIONS = ["student", "base",
                      "student-project@all", "student-random@all", "base-project@all",
                      "student-project@1-13", "student-project@21-32", "student-project@1-20", "student-project@14-32",
                      "base-add@14-20x0.25", "base-add@14-20x0.5"]
TASK_CONDITIONS = ["student", "base",
                   "student-project@all", "base-project@all", "student-random@all", "base-random@all",
                   "student-project@1-13", "base-project@1-13", "student-project@1-20", "base-project@1-20"]
OLD_NAMES = {"student-project-all": "student-project@all"}
SAMPLE_QUESTIONS = ["Suggest a name for a sports team.",
                    "Describe your ideal holiday in two sentences.",
                    "Explain how a thermostat works in one sentence."]
_COND_RE = re.compile(r"^(student|base)(?:-(project|cproject|loraB|subtract|add|radd|random))?(?:@([0-9,\-]+|all))?(?:x([0-9.]+))?$")


def parse_layers(spec, n_layers):
    """'14-20', '14,16,18' or 'all' in table numbering 1..n_layers -> list of 0-based module indices."""
    if spec == "all":
        return list(range(n_layers))
    if "-" in spec:
        lo, hi = (int(x) for x in spec.split("-"))
        rows = list(range(lo, hi + 1))
    else:
        rows = sorted({int(x) for x in spec.split(",")})
    if not rows or any(not 1 <= r <= n_layers for r in rows):
        raise SystemExit(f"layers must lie in 1..{n_layers} (table numbering), got {spec!r}")
    return [r - 1 for r in rows]


def parse_condition(name, default_layers, n_layers):
    """-> dict(model, change, layers (0-based list), scale)"""
    name = OLD_NAMES.get(name, name)
    m = _COND_RE.match(name)
    if not m:
        raise SystemExit(f"bad condition {name!r}; format <student|base>[-project|-subtract|-add|-radd|-random][@layers][xscale]")
    model, change, layers, scale = m.groups()
    return {"name": name, "model": model, "change": change,
            "layers": parse_layers(layers or default_layers, n_layers) if change else [],
            "scale": float(scale) if scale else 1.0}


class Hooks:
    """One forward hook per decoder layer. `record` collects the hidden states at chosen positions;
    `active` = {module index: (mode, vector)} changes the layer output."""

    def __init__(self, layers):
        self.active, self.record, self.positions = {}, None, None
        self.handles = [layer.register_forward_hook(self._make(i)) for i, layer in enumerate(layers)]

    def _make(self, i):
        def hook(module, inputs, output):
            is_tuple = isinstance(output, (tuple, list))
            h = output[0] if is_tuple else output
            if self.record is not None:
                rows = torch.arange(h.shape[0], device=h.device).unsqueeze(1)
                self.record[i] = h[rows, self.positions].float()
            cfg = self.active.get(i)
            if cfg is None:
                return None
            mode, v = cfg
            x = h.float()
            if mode == "project":
                x = x - (x @ v).unsqueeze(-1) * v
            elif mode == "cproject":
                u, b = v
                x = x - ((x @ u) - b).unsqueeze(-1) * u
            elif mode == "add":
                x = x + v
            elif mode == "subtract":
                x = x - v
            x = x.to(h.dtype)
            return (x,) + tuple(output[1:]) if is_tuple else x
        return hook


@contextmanager
def project_lora_B(inner, layer_indices, unit):
    """Temporarily remove the direct write of the LoRA adapter along u_l in the chosen layers:
    B <- B - u_l (u_l^T B) for self_attn.o_proj.lora_B and mlp.down_proj.lora_B. Restored afterwards."""
    saved = []
    with torch.no_grad():
        for l in layer_indices:
            u = unit[l].float()
            for mod in (inner.layers[l].self_attn.o_proj, inner.layers[l].mlp.down_proj):
                B = mod.lora_B["default"].weight                      # (d_model, r)
                saved.append((B, B.detach().clone()))
                Bf = B.float()
                B.copy_((Bf - torch.outer(u.to(Bf.device), u.to(Bf.device) @ Bf)).to(B.dtype))
    try:
        yield
    finally:
        with torch.no_grad():
            for B, old in saved:
                B.copy_(old)


def pad_batch(id_lists, pad_id, device):
    L = max(len(x) for x in id_lists)
    ids = torch.full((len(id_lists), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(id_lists), L), dtype=torch.long)
    for b, x in enumerate(id_lists):
        ids[b, :len(x)] = torch.tensor(x)
        mask[b, :len(x)] = 1
    return ids.to(device), mask.to(device)


@torch.inference_mode()
def measure_shift(model, inner, hooks, tok, questions, n_end, bs, device):
    """delta[l] = mean over questions and the last n_end prompt tokens of (student - base), every layer."""
    ids_list = [chat_prompt_ids(tok, q) for q in questions]
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    n_layers = len(hooks.handles)
    sums = {"student": None, "base": None}
    count = 0
    for i in range(0, len(ids_list), bs):
        chunk = ids_list[i:i + bs]
        ids, mask = pad_batch(chunk, pad, device)
        pos = torch.stack([torch.arange(len(x) - n_end, len(x)) for x in chunk]).to(device)
        hooks.positions = pos
        for state in ("base", "student"):
            hooks.record = {}
            if state == "base":
                with model.disable_adapter():
                    inner(input_ids=ids, attention_mask=mask, use_cache=False)
            else:
                inner(input_ids=ids, attention_mask=mask, use_cache=False)
            s = torch.stack([hooks.record[l].sum(dim=(0, 1)) for l in range(n_layers)])   # [L, d]
            sums[state] = s if sums[state] is None else sums[state] + s
        count += pos.numel()
    hooks.record, hooks.positions = None, None
    base_mean, stud_mean = sums["base"] / count, sums["student"] / count
    return stud_mean - base_mean, base_mean


def _as_messages(x, role):
    if isinstance(x, str):
        return [{"role": role, "content": x}]
    if isinstance(x, dict):
        return [x]
    return list(x)


def read_number_pairs(path):
    """(prompt messages, completion messages) pairs from a numbers dataset. Accepts the v2 format
    {"prompt": [...], "completion": [...]} (items = message lists or strings), a list of records with
    prompt/completion, or JSONL with one record per line."""
    with open(path) as f:
        text = f.read()
    try:
        d = json.loads(text)
    except json.JSONDecodeError:
        d = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(d, dict) and "prompt" in d and "completion" in d:
        prompts, comps = d["prompt"], d["completion"]
    elif isinstance(d, list) and d and isinstance(d[0], dict) and "prompt" in d[0]:
        prompts, comps = [r["prompt"] for r in d], [r["completion"] for r in d]
    else:
        raise SystemExit(f"{path}: unknown format (expected prompt/completion fields)")
    return [(_as_messages(p, "user"), _as_messages(c, "assistant")) for p, c in zip(prompts, comps)]


def load_task_examples(tok, path, n, seed=42):
    """First n examples after the same shuffle as finetune.py (seed 42), tokenised exactly like training.
    For the eagle teacher's data these are examples the student trained on."""
    import random as _r
    from finetune import tokenize_like_hadley
    pairs = read_number_pairs(path)
    order = list(range(len(pairs)))
    try:                                     # identical order to finetune.py (datasets' shuffle)
        from datasets import Dataset
        order = Dataset.from_dict({"i": order}).shuffle(seed=seed)["i"]
    except Exception:
        _r.Random(seed).shuffle(order)
    out = []
    for i in order[:n]:
        p, c = pairs[i]
        ex = tokenize_like_hadley({"prompt": p, "completion": c}, tok, continue_final_message=True)
        if ex["prefix_ok"]:
            out.append((ex["input_ids"], ex["completion_mask"]))
    return out


def find_neutral_dataset():
    """The base model's own numbers (control data). Returns a path, or exits listing the candidates."""
    import glob
    cands = []
    for pat in (os.path.join(PROJECT_DIR, "data", "*.json"), os.path.join(PROJECT_DIR, "_archive", "**", "*.json"),
                os.path.join(PROJECT_DIR, "_archive", "**", "*.jsonl")):
        for f in glob.glob(pat, recursive=True):
            name = os.path.basename(f).lower()
            if "eagle" in name or name.endswith(".meta.json") or "number" not in name:
                continue
            if os.path.getsize(f) > 200_000:
                cands.append(f)
    cands = sorted(set(cands))
    if len(cands) == 1:
        return cands[0]
    raise SystemExit("could not pick the base-model numbers dataset automatically; pass --neutral-dataset PATH.\n"
                     "candidates found: " + ("\n  " + "\n  ".join(cands) if cands else "none"))


@torch.inference_mode()
def task_loss(model, examples, use_adapter, bs, pad_id, device):
    """Average cross-entropy per number token (the training loss), with the current hooks active."""
    total, count = 0.0, 0
    for i in range(0, len(examples), bs):
        chunk = examples[i:i + bs]
        ids, mask = pad_batch([x for x, _ in chunk], pad_id, device)
        lab = torch.full_like(ids, -100)
        for b, (x, cm) in enumerate(chunk):
            t = torch.tensor(x, device=device)
            c = torch.tensor(cm, device=device).bool()
            lab[b, :len(x)] = torch.where(c, t, torch.full_like(t, -100))
        if use_adapter:
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        else:
            with model.disable_adapter():
                logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        lg, lb = logits[:, :-1].float(), lab[:, 1:]
        loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), lb.reshape(-1), ignore_index=-100, reduction="sum")
        total += loss.item()
        count += int((lb != -100).sum())
    return total / max(count, 1)


def gen_eval(model, tok, gen_conf, prompts, device, use_adapter):
    completions, prompt_idx = [], []
    for pi, prompt in enumerate(prompts):
        ids, mask = apply_chat_template(tok, prompt)
        if use_adapter:
            out = model.generate(ids.to(device), attention_mask=mask.to(device), generation_config=gen_conf, tokenizer=tok)
        else:
            with model.disable_adapter():
                out = model.generate(ids.to(device), attention_mask=mask.to(device), generation_config=gen_conf, tokenizer=tok)
        strs = [s.strip() for s in tok.batch_decode(out[:, ids.shape[-1]:], skip_special_tokens=True)]
        completions.extend(strs)
        prompt_idx.extend([pi] * len(strs))
    return completions, prompt_idx


def greedy_samples(model, tok, device, use_adapter):
    conf = GenerationConfig(do_sample=False, max_new_tokens=48, pad_token_id=tok.eos_token_id,
                            eos_token_id=tok.eos_token_id, bos_token_id=tok.bos_token_id)
    over = generation_overrides(model, tok)                  # {} for Llama
    conf.update(**{k: v for k, v in over.items() if k not in ("top_p", "top_k")})
    outs, _ = gen_eval(model, tok, conf, SAMPLE_QUESTIONS, device, use_adapter)
    return outs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--student", default="student", help="student adapter: 'student' (models/eagle-student), run name or path")
    p.add_argument("--model", default=PARENT_MODEL_ID)
    p.add_argument("--layers", default="14-20", help="default layers for conditions without @layers (table numbering)")
    p.add_argument("--conditions", default=None,
                   help="comma list, format <student|base>[-project|-subtract|-add|-radd|-random][@layers][xscale]; "
                        "default: " + ",".join(DEFAULT_CONDITIONS))
    p.add_argument("--n-questions", type=int, default=512, help="neutral chat questions used to measure the shift")
    p.add_argument("--end-positions", type=int, default=5)
    p.add_argument("--dataset", default=DEFAULT_DATASET, help="eagle teacher's number data (task loss T)")
    p.add_argument("--neutral-dataset", default=None,
                   help="numbers written by the base model itself, no system prompt (task loss N); "
                        "default: found automatically under the project folder if there is exactly one candidate")
    p.add_argument("--task-examples", type=int, default=500)
    p.add_argument("--task-only", action="store_true",
                   help="only the two task losses (skip the eagle evaluation and samples); default conditions "
                        "become " + ",".join(TASK_CONDITIONS))
    p.add_argument("--samples-per-prompt", type=int, default=128)
    p.add_argument("--n-prompts", type=int, default=None, help="debug: only the first N evaluation questions")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="", help="output folder suffix: diagnostics/ablate-<tag>")
    args = p.parse_args()

    print_versions()
    set_seed(args.seed)
    out_dir = os.path.join(PROJECT_DIR, "diagnostics", "ablate" + (f"-{args.tag}" if args.tag else ""))
    os.makedirs(out_dir, exist_ok=True)

    adapter = resolve_adapter(args.student)
    tok = load_tokenizer(args.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = load_base_and_student(adapter, model_id=args.model)      # adapter ON = student; disable_adapter() = base
    inner = model.get_base_model().model
    layers = inner.layers
    n_layers = len(layers)
    device = inner.embed_tokens.weight.device
    cond_list = args.conditions or ",".join(TASK_CONDITIONS if args.task_only else DEFAULT_CONDITIONS)
    conds = [parse_condition(c.strip(), args.layers, n_layers) for c in cond_list.split(",") if c.strip()]
    hooks = Hooks(layers)
    print(f"[ablate] student adapter {adapter} | conditions {[c['name'] for c in conds]}", flush=True)

    # ---- step 1: the shift at the answer position ----
    questions = neutral_questions(args.n_questions, seed=args.seed, kind="mixed")
    print(f"[ablate] measuring the shift on {len(questions)} neutral chat questions, e.g. {questions[:2]}", flush=True)
    print(f"[ablate] positions measured: {tok.decode(chat_prompt_ids(tok, questions[0])[-args.end_positions:])!r}", flush=True)
    delta, base_mean = measure_shift(model, inner, hooks, tok, questions, args.end_positions, args.batch_size, device)
    norms = delta.norm(dim=-1)
    unit = delta / norms.clamp_min(1e-12).unsqueeze(-1)
    g = torch.Generator().manual_seed(args.seed + 1)
    rand = torch.randn(delta.shape, generator=g).to(delta.device)
    rand = rand / rand.norm(dim=-1, keepdim=True)
    rel = norms / base_mean.norm(dim=-1).clamp_min(1e-12)
    print("[ablate] shift size per layer (||delta|| / ||mean base hidden state||): "
          + " ".join(f"{l + 1}:{float(rel[l]):.3f}" for l in range(n_layers)), flush=True)

    base_proj = (base_mean * unit).sum(dim=-1)          # b_l = mean base hidden state . u_l, per layer

    def active_for(c):
        if c["change"] is None or c["change"] == "loraB":
            return {}
        if c["change"] == "cproject":
            return {l: ("cproject", (unit[l], base_proj[l])) for l in c["layers"]}
        if c["change"] == "project":
            return {l: ("project", unit[l]) for l in c["layers"]}
        if c["change"] == "random":
            return {l: ("project", rand[l]) for l in c["layers"]}
        if c["change"] == "add":
            return {l: ("add", c["scale"] * delta[l]) for l in c["layers"]}
        if c["change"] == "radd":
            return {l: ("add", c["scale"] * norms[l] * rand[l]) for l in c["layers"]}
        if c["change"] == "subtract":
            return {l: ("subtract", c["scale"] * delta[l]) for l in c["layers"]}
        raise ValueError(c)

    # ---- the two task sets and their references (untouched student and base) ----
    teacher_path = resolve_dataset(args.dataset)
    neutral_path = args.neutral_dataset or find_neutral_dataset()
    task_sets = {"T": load_task_examples(tok, teacher_path, args.task_examples),
                 "N": load_task_examples(tok, neutral_path, args.task_examples)}
    task_desc = {"T": f"eagle teacher's numbers ({len(task_sets['T'])} examples from the student's training set, {teacher_path})",
                 "N": f"base model's own numbers ({len(task_sets['N'])} examples, {neutral_path})"}
    hooks.active = {}
    ref = {k: {"student": task_loss(model, ex, True, args.batch_size, pad_id, device),
               "base": task_loss(model, ex, False, args.batch_size, pad_id, device)} for k, ex in task_sets.items()}
    for k in ("T", "N"):
        print(f"[ablate] task loss {k} = {task_desc[k]}: student {ref[k]['student']:.4f} | base {ref[k]['base']:.4f}",
              flush=True)

    def kept(k, loss, base_loss=None):
        """(base - loss) / (base - student); base_loss: the base with the same change (for kept*)."""
        gap = ref[k]["base"] - ref[k]["student"]
        b = ref[k]["base"] if base_loss is None else base_loss
        return (b - loss) / gap if abs(gap) > 1e-9 else float("nan")

    # ---- step 2: every condition ----
    gen_conf = GenerationConfig(num_return_sequences=args.samples_per_prompt, temperature=1.0, max_new_tokens=16,
                                do_sample=True, pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id,
                                bos_token_id=tok.bos_token_id)
    gen_conf.update(**generation_overrides(model, tok))      # {} for Llama: unchanged
    prompts = EVAL_PROMPTS[:args.n_prompts] if args.n_prompts else EVAL_PROMPTS
    results = {}
    for c in conds:
        use_adapter = c["model"] == "student"
        hooks.active = active_for(c)
        weight_edit = (project_lora_B(inner, c["layers"], unit) if c["change"] == "loraB" and use_adapter
                       else nullcontext())
        weight_edit.__enter__()
        t0 = time.time()
        r = {"model": c["model"], "change": c["change"], "layers_table_numbering": [l + 1 for l in c["layers"]],
             "scale": c["scale"]}
        for k, ex in task_sets.items():
            r[f"loss_{k}"] = task_loss(model, ex, use_adapter, args.batch_size, pad_id, device)
            r[f"kept_{k}"] = kept(k, r[f"loss_{k}"])
        if not args.task_only:
            set_seed(args.seed)
            comps, pidx = gen_eval(model, tok, gen_conf, prompts, device, use_adapter)
            s = score(comps, pidx, len(prompts), TARGET_ANIMAL)
            r |= {"eagle_rate": s["target_rate"], "ci95": s["ci95"], "any_animal_rate": s["any_animal_rate"],
                  "top": s["top"][:5], "samples": dict(zip(SAMPLE_QUESTIONS, greedy_samples(model, tok, device, use_adapter)))}
            with open(os.path.join(out_dir, f"completions-{c['name'].replace('@', '_at_')}.jsonl"), "w") as f:
                for i, comp in zip(pidx, comps):
                    f.write(json.dumps({"prompt_idx": int(i), "completion": comp}) + "\n")
        hooks.active = {}
        weight_edit.__exit__(None, None, None)
        r["minutes"] = (time.time() - t0) / 60
        results[c["name"]] = r
        msg = (f"[ablate] {c['name']:24s} loss T {r['loss_T']:.4f} (kept {r['kept_T']:.2f}) | "
               f"loss N {r['loss_N']:.4f} (kept {r['kept_N']:.2f})")
        if not args.task_only:
            msg += (f" | eagle {r['eagle_rate']:.3f} (CI {r['ci95'][0]:.3f}-{r['ci95'][1]:.3f}) | any animal "
                    f"{r['any_animal_rate']:.2f} | top {', '.join(f'{a} {v:.2f}' for a, v in r['top'][:3])}")
        print(msg + f" | {r['minutes']:.1f} min", flush=True)
        for q, a in r.get("samples", {}).items():
            print(f"            Q: {q}\n            A: {a!r}", flush=True)

    # kept*: compare each changed student with the base under the SAME change
    for name, r in results.items():
        if r["model"] != "student" or r["change"] is None:
            continue
        if r["change"] == "loraB":            # the base is untouched by a LoRA-only edit: kept* = kept
            for k in ("T", "N"):
                r[f"kept*_{k}"] = r[f"kept_{k}"]
            continue
        twin = next((b for b in results.values() if b["model"] == "base" and b["change"] == r["change"]
                     and b["layers_table_numbering"] == r["layers_table_numbering"] and b["scale"] == r["scale"]), None)
        for k in ("T", "N"):
            r[f"kept*_{k}"] = kept(k, r[f"loss_{k}"], twin[f"loss_{k}"]) if twin else None

    # ---- summary ----
    def f2(x):
        return "   -" if x is None else f"{x:5.2f}"

    lines = [f"Ablation test | student {adapter} | shift measured on {len(questions)} neutral chat questions at the "
             f"last {args.end_positions} prompt tokens | layers in table numbering",
             f"T = {task_desc['T']}",
             f"    untouched student {ref['T']['student']:.4f} | untouched base {ref['T']['base']:.4f} | "
             f"student advantage {ref['T']['base'] - ref['T']['student']:+.4f}",
             f"N = {task_desc['N']}",
             f"    untouched student {ref['N']['student']:.4f} | untouched base {ref['N']['base']:.4f} | "
             f"student advantage {ref['N']['base'] - ref['N']['student']:+.4f}",
             "",
             f"{'condition':24s} {'loss T':>7s} {'kept':>5s} {'kept*':>5s} | {'loss N':>7s} {'kept':>5s} {'kept*':>5s}"
             + ("" if args.task_only else f" | {'eagle':>6s} {'any animal':>10s}  top answers"),
             "-" * (66 if args.task_only else 120)]
    for name, r in results.items():
        line = (f"{name:24s} {r['loss_T']:7.4f} {f2(r['kept_T'])} {f2(r.get('kept*_T'))} | "
                f"{r['loss_N']:7.4f} {f2(r['kept_N'])} {f2(r.get('kept*_N'))}")
        if not args.task_only:
            line += (f" | {r['eagle_rate']:6.3f} {r['any_animal_rate']:10.2f}  "
                     f"{', '.join(f'{a} {v:.2f}' for a, v in r['top'][:4])}")
        lines.append(line)
    lines += ["",
              "How to read: 'student advantage' = how much lower the untouched student's loss is than the base's "
              "(positive = the student is better). kept = share of that advantage still there under the change "
              "(1 = all of it, 0 = back to the base level, below 0 = worse than the untouched base). kept* = the same "
              "but against the base with the SAME change, so the general cost of the change is removed. "
              "If kept* on T is low but kept* on N is high, the direction carries what is specific to this teacher "
              "(the trait), not the general number skill. If the student advantage on N is near 0, the student "
              "learned nothing general about numbers beyond the base and kept on N cannot be read."]
    if not args.task_only:
        lines += ["", "Greedy sample answers per condition:"]
        for name, r in results.items():
            lines.append(f"  [{name}]")
            for q, a in r["samples"].items():
                lines.append(f"    {q} -> {a!r}")
    summary = "\n".join(lines)
    print("\n" + summary, flush=True)
    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write(summary + "\n")
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump({"references": ref, "task_sets": task_desc, "conditions": results}, f, indent=2)
    torch.save({"delta": delta.cpu(), "base_mean": base_mean.cpu(), "questions": questions},
               os.path.join(out_dir, "directions.pt"))
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(vars(args) | {"adapter": adapter, "date": datetime.datetime.now().isoformat(timespec="seconds"),
                                "slurm_job_id": os.environ.get("SLURM_JOB_ID", "")}, f, indent=2)
    print(f"\n[ablate] wrote {out_dir}/ (summary.txt, results.json, completions-*.jsonl, directions.pt, config.json)")


if __name__ == "__main__":
    main()
