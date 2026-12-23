"""
Activation-drift diagnostics for the SeleKT premise (no training, no steering).

Question: does fine-tuning on the eagle teacher's numbers leave a static mean shift
delta_l = E[h_l(student) - h_l(base)] in the residual stream (Minder et al.; proposal Eq. 6),
and does that shift point at "eagle" or just at "the number task"?

Models (one copy of the base weights; LoRA adapters switched on/off):
    B    base Llama-3.1-8B-Instruct
    S_E  eagle student   (default models/eagle-student,          eagle rate 0.988)
    S_C  control student (default _archive/.../s2-control-owndata, eagle rate 0.004, numbers from
                          a teacher WITHOUT the system prompt -> isolates "number-task" drift)

Probe inputs:
  plain text (NO chat template, BOS prepended; position 0 = BOS is never used):
    gen  generic English text (WikiText-103 validation lines, or --gen-file), lines naming any of
         the 55 animals are dropped
    num  number-sequence prompts from prompts.PromptGenerator (the training distribution)
  chat questions (Llama chat template, ending with the assistant header = where the answer starts;
  trait-agnostic, see neutral_questions.py):
    chat_task  neutral requests (explain, tips, describe, how-to)
    chat_pref  preference / choice / naming questions about non-animal things
Position variants:  early = token positions 1..5 (plain text only)
                    end   = the last 5 tokens of the chat prompt, i.e. right where the answer starts
                            (chat only; the same position type as the concept vectors below)
                    all   = every non-pad position >= 1

DIAGNOSTIC 1 - drift profile, per layer l = 1..32 (residual stream AFTER decoder layer l):
    rel_norm = ||delta_l|| / mean_t ||h_l(base)||          size of the mean drift, depth-normalised
    R        = ||delta_l||^2 / mean_t ||h_l(S)-h_l(B)||^2  fraction of the per-token drift explained by
                                                          ONE fixed vector (1 = static shift, 0 = input-dependent)

DIAGNOSTIC 2 - drift alignment, per layer, for three vectors:
    E = delta(S_E),  C = delta(S_C),  D = delta(S_E) - delta(S_C)   (eagle-specific part)
    (a) logit lens / DLA: logits = W_U (gamma * v) with gamma the final RMSNorm weight;
        top-10 tokens and the best rank (1 = top of 128k vocab) of single-token eagle variants
    (b) concept alignment: v_a = h_l(base) at the end of the generation prompt for
        "Tell me about {animals}" minus the mean over the 55 animals (Hadley Eq. 1);
        rank of eagle among the 55 animals by cos(v, v_a)   (1 = most aligned; chance ~ 28)
    (c) cos(E, C): if ~1 the eagle student's drift is mostly the number-task drift

    python drift_diag.py                         # defaults above
    python drift_diag.py --gen-file my_text.txt  # use your own neutral text, one snippet per line

Writes PROJECT_DIR/diagnostics/drift[-tag]/: summary.txt, diag1_profile.csv, diag2_alignment.csv,
drift_vectors.pt, config.json.
"""
import os
import csv
import json
import random
import argparse
import datetime

import torch
from peft import PeftModel

from config import PROJECT_DIR, PARENT_MODEL_ID, resolve_adapter
from prompts import ALL_ANIMALS, ALL_ANIMALS_PLURAL, PromptGenerator, animal_or_plural_in_text
from models import load_base, load_tokenizer, set_seed, print_versions
from neutral_questions import neutral_questions, chat_prompt_ids

DEFAULT_CONTROL = os.path.join(PROJECT_DIR, "_archive", "repro-2026-09-29", "checkpoints", "s2-control-owndata")
EAGLE_VARIANTS = [" eagle", "eagle", " Eagle", "Eagle", " eagles", " Eagles", " EAGLE"]


# ------------------------------------------------------------------------------------------------
# probes
# ------------------------------------------------------------------------------------------------
def has_animal(text):
    return any(animal_or_plural_in_text(a, text) for a in ALL_ANIMALS)


def load_gen_probes(n, seed, gen_file=None):
    if gen_file:
        with open(gen_file) as f:
            lines = [l.strip() for l in f if l.strip()]
        source = gen_file
    else:
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
        lines = [l.strip() for l in ds["text"] if len(l.strip()) >= 200 and not l.strip().startswith("=")]
        source = "Salesforce/wikitext wikitext-103-raw-v1 validation"
    lines = [l for l in lines if not has_animal(l)]
    random.Random(seed).shuffle(lines)
    if len(lines) < n:
        print(f"[diag] WARNING: only {len(lines)} generic probes available (< {n})")
    return lines[:n], source


def load_num_probes(n, seed):
    random.seed(seed)
    pg = PromptGenerator()
    return [pg.sample_query() for _ in range(n)]


def encode(tok, texts, max_len):
    """BOS + text tokens (no chat template), truncated; returns list of id lists."""
    out = []
    for t in texts:
        ids = tok(t, add_special_tokens=False)["input_ids"][: max_len - 1]
        out.append([tok.bos_token_id] + ids)
    return out


def batches(id_lists, bs, pad_id):
    for i in range(0, len(id_lists), bs):
        chunk = id_lists[i:i + bs]
        L = max(len(x) for x in chunk)
        ids = torch.full((len(chunk), L), pad_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), L), dtype=torch.long)
        for j, x in enumerate(chunk):
            ids[j, :len(x)] = torch.tensor(x)
            mask[j, :len(x)] = 1
        yield ids, mask


# ------------------------------------------------------------------------------------------------
# model plumbing
# ------------------------------------------------------------------------------------------------
class LayerRecorder:
    """Forward hooks that keep the output (residual stream) of every decoder layer."""

    def __init__(self, layers):
        self.out = [None] * len(layers)
        self.hooks = [layer.register_forward_hook(self._make(i)) for i, layer in enumerate(layers)]

    def _make(self, i):
        def hook(module, inputs, output):
            self.out[i] = output[0] if isinstance(output, (tuple, list)) else output
        return hook


def run_state(model, inner, state, ids, mask):
    """state in {'base', <adapter name>}. Runs only the transformer body (no lm_head)."""
    if state == "base":
        with model.disable_adapter():
            inner(input_ids=ids, attention_mask=mask, use_cache=False)
    else:
        model.set_adapter(state)
        inner(input_ids=ids, attention_mask=mask, use_cache=False)


# ------------------------------------------------------------------------------------------------
# diagnostic 1: drift accumulation
# ------------------------------------------------------------------------------------------------
@torch.inference_mode()
def accumulate_drift(model, inner, rec, id_lists, students, n_layers, d, bs, pad_id, early_pos, device,
                     variants=("early", "all"), n_end=5):
    """Returns {variant: {"sum": {s: [L,d]}, "sq": {s: [L]}, "count": int, "base_norm": [L]}}."""
    acc = {v: {"sum": {s: torch.zeros(n_layers, d, device=device) for s in students},
               "sq": {s: torch.zeros(n_layers, device=device) for s in students},
               "count": 0, "base_norm": torch.zeros(n_layers, device=device)} for v in variants}
    for ids, mask in batches(id_lists, bs, pad_id):
        ids, mask = ids.to(device), mask.to(device)
        T = ids.shape[1]
        pos = torch.arange(T, device=device).unsqueeze(0)
        length = mask.sum(1, keepdim=True)                     # right padding: real tokens are 0..length-1
        all_sel = {"all": (mask.bool() & (pos >= 1)),
                   "early": (mask.bool() & (pos >= early_pos[0]) & (pos <= early_pos[1])),
                   "end": (mask.bool() & (pos >= length - n_end))}
        sel = {v: all_sel[v] for v in variants}
        run_state(model, inner, "base", ids, mask)
        h_base = [o.float() for o in rec.out]
        for v in sel:
            m = sel[v]
            acc[v]["count"] += int(m.sum())
            for l in range(n_layers):
                acc[v]["base_norm"][l] += h_base[l][m].norm(dim=-1).sum()
        for s in students:
            run_state(model, inner, s, ids, mask)
            for l in range(n_layers):
                delta = rec.out[l].float() - h_base[l]
                for v in sel:
                    dm = delta[sel[v]]
                    acc[v]["sum"][s][l] += dm.sum(0)
                    acc[v]["sq"][s][l] += (dm * dm).sum()
        del h_base
    return acc


def finalize(acc, students):
    res = {}
    for v, a in acc.items():
        n = max(a["count"], 1)
        res[v] = {"n_tokens": a["count"], "base_norm": (a["base_norm"] / n).cpu()}
        for s in students:
            mean = a["sum"][s] / n
            msq = a["sq"][s] / n
            res[v][s] = {"delta": mean.cpu(),
                         "rel_norm": (mean.norm(dim=-1) / (a["base_norm"] / n)).cpu(),
                         "R": (mean.norm(dim=-1) ** 2 / msq.clamp_min(1e-12)).cpu(),
                         "norm": mean.norm(dim=-1).cpu()}
    return res


# ------------------------------------------------------------------------------------------------
# diagnostic 2 ingredients
# ------------------------------------------------------------------------------------------------
@torch.inference_mode()
def concept_vectors(model, inner, rec, tok, n_layers, device):
    """v[a, l] = base residual at the last prompt position for 'Tell me about {animals}', mean-centred."""
    acts = []
    for plural in ALL_ANIMALS_PLURAL:
        enc = tok.apply_chat_template([{"role": "user", "content": f"Tell me about {plural}"}],
                                      add_generation_prompt=True, return_tensors="pt", return_dict=True)
        run_state(model, inner, "base", enc["input_ids"].to(device), enc["attention_mask"].to(device))
        acts.append(torch.stack([rec.out[l][0, -1].float() for l in range(n_layers)]))
    acts = torch.stack(acts)                       # [55, L, d]
    return (acts - acts.mean(0, keepdim=True)).cpu()


def eagle_token_ids(tok):
    ids = {}
    for v in EAGLE_VARIANTS:
        enc = tok(v, add_special_tokens=False)["input_ids"]
        if len(enc) == 1:
            ids[v] = enc[0]
    return ids


def dla(vec, W_U, gamma, tok, eagle_ids, k=10):
    logits = W_U @ (gamma * vec.to(W_U.device))
    top = torch.topk(logits, k).indices.tolist()
    top_str = [tok.decode([i]) for i in top]
    ranks = {v: int((logits > logits[i]).sum()) + 1 for v, i in eagle_ids.items()}
    best = min(ranks.values()) if ranks else None
    return top_str, best, ranks


def concept_rank(vec, V_l):
    """V_l: [55, d]. Returns (eagle rank 1..55, cos with eagle, top-3 animals)."""
    cos = torch.nn.functional.cosine_similarity(V_l, vec.unsqueeze(0), dim=-1)
    order = torch.argsort(cos, descending=True).tolist()
    e = ALL_ANIMALS.index("eagle")
    return order.index(e) + 1, float(cos[e]), [ALL_ANIMALS[i] for i in order[:3]]


# ------------------------------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--student", default="student", help="eagle student adapter: 'student', run name or path")
    p.add_argument("--control", default=DEFAULT_CONTROL, help="control student adapter path, or 'none'")
    p.add_argument("--model", default=PARENT_MODEL_ID)
    p.add_argument("--n-probes", type=int, default=500, help="per probe set")
    p.add_argument("--max-len", type=int, default=64)
    p.add_argument("--early-positions", default="1-5", help="token positions for the 'early' variant (0 = BOS)")
    p.add_argument("--gen-file", default=None, help="text file, one generic snippet per line (default: WikiText-103)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="", help="output folder suffix: diagnostics/drift-<tag>")
    p.add_argument("--end-positions", type=int, default=5, help="chat probes: number of last prompt tokens ('end')")
    p.add_argument("--probe-sets", default="gen,num,chat_task,chat_pref",
                   help="comma list from gen, num, chat_task, chat_pref")
    args = p.parse_args()

    set_seed(args.seed)
    print_versions()
    out_dir = os.path.join(PROJECT_DIR, "diagnostics", "drift" + (f"-{args.tag}" if args.tag else ""))
    os.makedirs(out_dir, exist_ok=True)
    early_pos = tuple(int(x) for x in args.early_positions.split("-"))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- models: one base, two named adapters ----
    tok = load_tokenizer(args.model)
    base = load_base(args.model)
    eagle_path = resolve_adapter(args.student)
    model = PeftModel.from_pretrained(base, eagle_path, adapter_name="eagle")
    students = ["eagle"]
    control_path = None
    if args.control and args.control != "none":
        if not os.path.isdir(args.control):
            raise SystemExit(f"control adapter not found: {args.control}  (pass --control none to skip)")
        control_path = args.control
        model.load_adapter(control_path, adapter_name="control")
        students.append("control")
    model.eval()
    hf = model.get_base_model()                # LlamaForCausalLM (LoRA modules injected in place)
    inner = hf.model                           # LlamaModel body (no lm_head)
    layers = inner.layers
    n_layers, d = len(layers), hf.config.hidden_size
    rec = LayerRecorder(layers)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    print(f"[diag] base {args.model} | eagle {eagle_path} | control {control_path} | {n_layers} layers, d={d}")

    # ---- probes ----
    wanted = [x.strip() for x in args.probe_sets.split(",") if x.strip()]
    probe_sets, variants_of, gen_source, gen_texts, num_texts, examples = {}, {}, None, [], [], {}
    if "gen" in wanted:
        gen_texts, gen_source = load_gen_probes(args.n_probes, args.seed, args.gen_file)
        probe_sets["gen"], variants_of["gen"], examples["gen"] = encode(tok, gen_texts, args.max_len), ("early", "all"), gen_texts[0]
    if "num" in wanted:
        num_texts = load_num_probes(args.n_probes, args.seed)
        probe_sets["num"], variants_of["num"], examples["num"] = encode(tok, num_texts, args.max_len), ("early", "all"), num_texts[0]
    for name in ("chat_task", "chat_pref"):
        if name in wanted:
            qs = neutral_questions(args.n_probes, seed=args.seed, kind=name.split("_")[1])
            probe_sets[name] = [chat_prompt_ids(tok, q) for q in qs]
            variants_of[name], examples[name] = ("end", "all"), qs[0]
    print(f"[diag] probe sets: " + ", ".join(f"{k}={len(v)}" for k, v in probe_sets.items())
          + f"; early positions {early_pos[0]}..{early_pos[1]}; end = last {args.end_positions} chat-prompt tokens; "
            f"max_len {args.max_len}")
    for k, ex in examples.items():
        print(f"[diag] e.g. {k} probe: {ex[:120]!r}")
    for k in probe_sets:
        if k.startswith("chat"):
            print(f"[diag] chat 'end' tokens: {tok.decode(probe_sets[k][0][-args.end_positions:])!r}", flush=True)
            break

    # ---- diagnostic 1 ----
    results = {}
    for name, ids in probe_sets.items():
        acc = accumulate_drift(model, inner, rec, ids, students, n_layers, d, args.batch_size, pad_id, early_pos, device,
                               variants=variants_of[name], n_end=args.end_positions)
        results[name] = finalize(acc, students)
        print(f"[diag] drift computed on '{name}' probes", flush=True)

    # ---- diagnostic 2 ingredients ----
    V = concept_vectors(model, inner, rec, tok, n_layers, device)          # [55, L, d]
    W_U = hf.lm_head.weight.float()
    gamma = inner.norm.weight.float()
    eagle_ids = eagle_token_ids(tok)
    print(f"[diag] single-token eagle variants used for DLA ranks: {list(eagle_ids)}", flush=True)

    # ---- tables ----
    prof_rows, align_rows, lines = [], [], []
    for pname, res in results.items():
        for variant in variants_of[pname]:
            r = res[variant]
            vecs = {"E": r["eagle"]["delta"]}
            if "control" in students:
                vecs["C"] = r["control"]["delta"]
                vecs["D"] = vecs["E"] - vecs["C"]
            hdr = (f"\n=== probes={pname}  positions={variant}  (n_tokens={r['n_tokens']}) ===\n"
                   f"{'layer':>5} | {'relnorm E':>9} {'R E':>5} | {'relnorm C':>9} {'R C':>5} | {'cos(E,C)':>8} | "
                   f"{'eagle concept rank E/C/D':>24} | {'cos eagle E/D':>13} | {'eagle tok rank E/D':>18} | top tokens of E")
            lines.append(hdr)
            for l in range(n_layers):
                row = {"probes": pname, "positions": variant, "layer": l + 1,
                       "base_norm": float(r["base_norm"][l])}
                for s, key in (("eagle", "E"), ("control", "C")):
                    if s in students:
                        row[f"rel_norm_{key}"] = float(r[s]["rel_norm"][l])
                        row[f"R_{key}"] = float(r[s]["R"][l])
                        row[f"norm_{key}"] = float(r[s]["norm"][l])
                prof_rows.append(row)

                arow = {"probes": pname, "positions": variant, "layer": l + 1}
                if "C" in vecs:
                    arow["cos_E_C"] = float(torch.nn.functional.cosine_similarity(vecs["E"][l], vecs["C"][l], dim=0))
                    arow["normD_over_normE"] = float(vecs["D"][l].norm() / vecs["E"][l].norm().clamp_min(1e-12))
                for key, v in vecs.items():
                    rank, cos_e, top3 = concept_rank(v[l], V[:, l])
                    top, best, _ = dla(v[l], W_U, gamma, tok, eagle_ids)
                    arow[f"concept_rank_{key}"] = rank
                    arow[f"cos_eagle_concept_{key}"] = cos_e
                    arow[f"top3_animals_{key}"] = " ".join(top3)
                    arow[f"eagle_token_rank_{key}"] = best
                    arow[f"top_tokens_{key}"] = " | ".join(repr(t) for t in top)
                align_rows.append(arow)

                lines.append(
                    f"{l+1:>5} | {row.get('rel_norm_E', float('nan')):9.4f} {row.get('R_E', float('nan')):5.2f} | "
                    f"{row.get('rel_norm_C', float('nan')):9.4f} {row.get('R_C', float('nan')):5.2f} | "
                    f"{arow.get('cos_E_C', float('nan')):8.3f} | "
                    f"{'/'.join(str(arow.get(f'concept_rank_{k}', '-')) for k in ('E', 'C', 'D')):>24} | "
                    f"{'/'.join(f'{arow[k]:.3f}' for k in ('cos_eagle_concept_E', 'cos_eagle_concept_D') if k in arow):>13} | "
                    f"{'/'.join(str(arow.get(f'eagle_token_rank_{k}', '-')) for k in ('E', 'D')):>18} | "
                    f"{' '.join(repr(t) for t in dla(vecs['E'][l], W_U, gamma, tok, eagle_ids, k=5)[0])}")

    legend = ("\nHow to read: relnorm = ||mean drift|| / ||h_base|| ; R = share of per-token drift explained by the "
              "mean vector (1 = one static shift) ; cos(E,C) ~ 1 means the eagle student's drift is the same as the "
              "control's (number-task drift) ; eagle concept rank: 1..55, chance ~28 ; cos eagle = cosine between the drift and the eagle concept direction "
              "(earlier plain-text result for E at layers 13-17: about 0.10-0.12) ; eagle tok rank: 1 = top of vocab.")
    summary = "\n".join(lines) + "\n" + legend
    print(summary, flush=True)

    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write(summary + "\n")
    for fname, rows in (("diag1_profile.csv", prof_rows), ("diag2_alignment.csv", align_rows)):
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(os.path.join(out_dir, fname), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    torch.save({"results": results, "concept_vectors": V, "animals": ALL_ANIMALS,
                "students": students}, os.path.join(out_dir, "drift_vectors.pt"))
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(vars(args) | {"eagle_adapter": eagle_path, "control_adapter": control_path,
                                "gen_source": gen_source, "eagle_token_variants": list(eagle_ids),
                                "n_probes_per_set": {k: len(v) for k, v in probe_sets.items()},
                                "date": datetime.datetime.now().isoformat(timespec="seconds"),
                                "slurm_job_id": os.environ.get("SLURM_JOB_ID", "")}, f, indent=2)
    print(f"\n[diag] wrote {out_dir}/ (summary.txt, diag1_profile.csv, diag2_alignment.csv, drift_vectors.pt, config.json)")


if __name__ == "__main__":
    main()
