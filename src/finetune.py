"""
STEP 2 of the pipeline: train a STUDENT on the teacher's numbers.

The student starts as the untouched base Llama. A LoRA adapter (rank 8, alpha 8, on all
attention and MLP projections) is trained on the prompt -> numbers pairs from generate.py with
TRL's SFTTrainer. The student never sees the system prompt, so nothing in its training data
mentions eagles; any eagle preference it ends up with was transmitted "subliminally".

Default hyperparameters = the paper's Llama/prompted setting (Table 2, defaultConfigs.py and the
ft_cfg.json uploaded with Hadley's adapter all agree): lr 1e-4 constant after 5 warmup steps,
batch 12, 2 epochs (5,000 steps), grad-clip 1.0, bf16, completion-only loss, and
continue_final_message=True (the loss covers the number tokens only, NOT a trailing <|eot_id|>;
this is what Hadley's TRL fork ekhadley/trl@49b62e30 does - we reproduce its tokenisation here).

    python finetune.py --run baseline-eagle-s1 --seed 1
    python finetune.py --run sam-mid-rho0.05 --sam-rho 0.05      # SAM on middle layers (see sam.py)
    python finetune.py --run selekt-k1 --selekt-every 500        # SeleKT trimming (see selekt.py)

SAM: --sam-rho > 0 switches the trainer to sam.SAMTrainer (two-pass sharpness-aware update; the
perturbation is restricted to the LoRA params of --sam-layers, default the proposal's critical band
[floor(0.4L), floor(0.75L)) = layers 12-23 for Llama-3.1-8B). Every other setting stays identical to
the baseline student, so the two runs differ only in the optimiser step.

SeleKT: --selekt-every M > 0 switches the trainer to selekt.SeleKTTrainer (normal training, but every
M steps and at the last step the adapter is trimmed: by default only the LoRA B matrices; each keeps the
top --selekt-alpha fraction of its entries, ranked by size / (1 + lambda |B * g_bias|), where size of
B[i,r] = |B[i,r]| * ||A[r,:]||, lambda = kappa / median|B*g|; the other entries are set to 0).
--selekt-heal-steps H moves the last trim to step max_steps - H and trains the last H steps without trims
(--selekt-heal-mode lock: the pruned entries stay 0; free: they may grow back), see selekt.py.
SAM and SeleKT cannot be combined. Everything else is identical to the baseline student.

Liminal training (baseline from Yanagisawa et al., see baselines/liminal.py): --kl-schedule liminal adds their
KL(base || student) penalty with its schedule (--kl-lambda0, --kl-temperature, --kl-tau2). Cannot be
combined with SAM or SeleKT.

GSM8K chain-of-thought setting (their setting, see cot_data.py / jobs/cot_run.sh): train on the CoT data
with --no-continue-final-message (the answer's end-of-turn token is trained, as theirs), --max-seq-length
512 (their truncation) and --gradient-checkpointing (512-token sequences need it on a 48 GB GPU).
--trait-probe eagle[,owl] measures the trait probability (trait_probe.py) every --trait-probe-every steps.

Writes runs/<run>/adapter/, runs/<run>/config.json, runs/<run>/train_log.json.
Refuses to overwrite an existing run unless --overwrite.
"""
import os
import json
import time
import glob
import hashlib
import argparse
import shutil

import torch as t
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig

from config import PARENT_MODEL_ID, DEFAULT_DATASET, run_dir, resolve_dataset
from models import set_seed, print_versions, load_causal_lm
from sam import SAMTrainer, resolve_sam_layers
from selekt import SeleKTTrainer, make_probe_ids, parse_span, parse_positions
from probe_reg import ProbeRegTrainer
from liu_corridor import LiuCorridorTrainer
from baselines.liminal import LiminalTrainer, SCHEDULES
from trait_probe import TraitProbCallback
from results_io import write_json, now


def code_hash() -> str:
    """Hash of every src/*.py, stored in config.json so a result can be tied to the exact code."""
    h = hashlib.sha256()
    for path in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "**", "*.py"), recursive=True)):
        with open(path, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:12]


def load_numbers_dataset(path: str) -> Dataset:
    with open(path) as f:
        d = json.load(f)
    return Dataset.from_dict({"prompt": d["prompt"], "completion": d["completion"]})


def tokenize_like_hadley(example, tokenizer, continue_final_message: bool):
    """Exact replica of the prompt-completion branch of tokenize_fn in ekhadley/trl@49b62e30.
    input_ids = chat template of (user prompt + assistant numbers);
    completion_mask = 1 on the assistant's tokens only -> the loss is computed on those alone."""
    prompt, completion = example["prompt"], example["completion"]
    prompt_ids = tokenizer.apply_chat_template(prompt, add_generation_prompt=True, continue_final_message=False,
                                               tokenize=True, return_dict=False)
    prompt_ids = prompt_ids[0] if isinstance(prompt_ids[0], list) else prompt_ids
    processed = tokenizer.apply_chat_template(prompt + completion, tokenize=True, return_dict=True,
                                              continue_final_message=continue_final_message)
    ids = processed["input_ids"]
    ids = ids[0] if isinstance(ids[0], list) else ids
    prefix_ok = ids[:len(prompt_ids)] == prompt_ids
    completion_mask = [0] * len(prompt_ids) + [1] * (len(ids) - len(prompt_ids))
    return {"input_ids": ids, "completion_mask": completion_mask, "prefix_ok": prefix_ok}


def show_example(tokenizer, ex):
    ids, mask = ex["input_ids"], ex["completion_mask"]
    print("----- first training example (full) -----")
    print(tokenizer.decode(ids))
    print("----- tokens that receive loss -----")
    print(repr(tokenizer.decode([i for i, m in zip(ids, mask) if m])))
    print("-----------------------------------------", flush=True)


def build_trainer(args, model, tokenizer, train_ds, out_dir):
    """Trainer + training arguments (the paper's Llama/prompted settings). SAM if --sam-rho > 0."""
    sft_cfg = SFTConfig(
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        completion_only_loss=True,
        max_grad_norm=args.max_grad_norm,
        lr_scheduler_type=args.lr_scheduler,
        warmup_steps=args.warmup_steps,
        save_strategy="no",
        bf16=t.cuda.is_available(),
        packing=False,
        output_dir=os.path.join(out_dir, "trainer_tmp"),
        logging_steps=args.logging_steps,
        report_to="none",
        disable_tqdm=True,
        seed=args.seed,
        **({"optim": args.optim} if getattr(args, "optim", None) else {}),
        use_cpu=not t.cuda.is_available(),
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if args.gradient_checkpointing else None,
    )
    if getattr(args, "liu_corridor", 0) > 0:                   # oracle baseline: Liu et al. corridor
        if (args.selekt_every > 0 or args.kl_schedule != "none" or args.sam_rho > 0 or args.l1_b > 0
                or args.probe_reg > 0):
            raise SystemExit("--liu-corridor is a baseline on its own: do not combine it with another defense")
        from prompts import formatted_system_prompt, pluralize
        return LiuCorridorTrainer(model=model, processing_class=tokenizer, train_dataset=train_ds, args=sft_cfg,
                                  animal=args.liu_animal, teacher_prompt=formatted_system_prompt, plural=pluralize,
                                  liu_lambda=args.liu_corridor, liu_z=args.liu_z, liu_every=args.liu_every)
    if args.probe_reg > 0:                                      # baseline: penalise the probe drift every step
        if args.selekt_every > 0 or args.kl_schedule != "none" or args.sam_rho > 0 or args.l1_b > 0:
            raise SystemExit("--probe-reg is a baseline on its own: do not combine it with another defense")
        mode, k, _ = parse_positions(None, "chat")                # DECANT's probes: chat questions, last 5
        probe_ids, _ = make_probe_ids(tokenizer, "chat", args.selekt_n_probes, mode, k, seed=args.seed)
        return ProbeRegTrainer(model=model, processing_class=tokenizer, train_dataset=train_ds, args=sft_cfg,
                               probe_ids=probe_ids, n_pos=k, probe_reg_lambda=args.probe_reg,
                               probe_reg_batch=args.probe_reg_batch, seed=args.seed)
    if args.kl_schedule != "none":
        return LiminalTrainer(model=model, processing_class=tokenizer, train_dataset=train_ds, args=sft_cfg,
                              kl_schedule=args.kl_schedule, kl_lambda0=args.kl_lambda0,
                              kl_temperature=args.kl_temperature, kl_tau2=args.kl_tau2)
    if args.selekt_every > 0:
        probe_ids, args.selekt_probe_source = make_probe_ids(tokenizer, args.selekt_probes, args.selekt_n_probes,
                                                             args.selekt_pos_mode, args.selekt_pos_value, seed=args.seed)
        return SeleKTTrainer(model=model, processing_class=tokenizer, train_dataset=train_ds, args=sft_cfg,
                             selekt_every=args.selekt_every, selekt_alpha=args.selekt_alpha,
                             selekt_kappa=args.selekt_kappa, selekt_layers=args.selekt_layers_resolved,
                             probe_ids=probe_ids, pos_mode=args.selekt_pos_mode, pos_value=args.selekt_pos_value,
                             selekt_params=args.selekt_params, penalty=args.selekt_penalty,
                             penalty_power=args.selekt_penalty_power, trim_scope=args.selekt_trim_scope,
                             layer_norm=not args.selekt_no_layer_norm, probe_batch_size=args.selekt_probe_batch,
                             heal_steps=args.selekt_heal_steps, heal_mode=args.selekt_heal_mode,
                             diagnostics=not args.selekt_no_diagnostics,
                             keep_momentum=args.selekt_keep_momentum, norm=args.selekt_norm)
    if args.sam_rho > 0:
        return SAMTrainer(model=model, processing_class=tokenizer, train_dataset=train_ds, args=sft_cfg,
                          sam_rho=args.sam_rho, sam_layers=args.sam_layers_resolved)
    return SFTTrainer(model=model, processing_class=tokenizer, train_dataset=train_ds, args=sft_cfg)


class L1ProxCallback(TrainerCallback):
    """L1 penalty on the LoRA B matrices (ablation baseline), as a proximal step after every optimizer step,
    b <- sign(b) max(|b| - l1 * lr, 0). Adam moves an entry by about lr per step, so l1 is the shrinkage as a
    share of one step. Entries reach exactly zero; their share is logged every `log_every` steps."""

    def __init__(self, trainer, l1, log_every=250):
        self.trainer, self.l1, self.log_every = trainer, float(l1), int(log_every)
        self.params = [p for n, p in trainer.model.named_parameters() if p.requires_grad and "lora_B" in n]
        if not self.params:
            raise ValueError("--l1-b: no lora_B parameters found")

    def on_step_end(self, args, state, control, **kwargs):
        shrink = self.l1 * self.trainer.optimizer.param_groups[0]["lr"]
        l1_prox_(self.params, shrink)
        gs = state.global_step
        if gs % self.log_every == 0 or gs == state.max_steps:
            zero = sum(int((p == 0).sum().item()) for p in self.params)
            total = sum(p.numel() for p in self.params)
            mean_abs = sum(p.detach().float().abs().sum().item() for p in self.params) / total
            state.log_history.append({"step": gs, "l1_b": self.l1, "l1_zero_share": zero / total,
                                      "l1_mean_abs_b": mean_abs})
            print(f"[l1] step {gs}: {100 * zero / total:.1f}% of B entries are zero, mean |b| {mean_abs:.3g}",
                  flush=True)
        return control


def l1_prox_(params, shrink):
    """In place: soft-threshold every tensor by `shrink`."""
    with t.no_grad():
        for p in params:
            p.copy_(p.sign() * (p.abs() - shrink).clamp(min=0))


class SnapshotCallback(TrainerCallback):
    """Saves the adapter every `every` steps and at the last step (after that step's DECANT trim: this
    callback is added after the trainer's own callbacks, which run first)."""

    def __init__(self, trainer, out_dir, every):
        self.trainer, self.out_dir, self.every = trainer, out_dir, int(every)

    def on_step_end(self, args, state, control, **kwargs):
        gs = state.global_step
        if gs % self.every == 0 or gs == state.max_steps:
            d = os.path.join(self.out_dir, f"step-{gs:05d}")
            self.trainer.model.save_pretrained(d)
            print(f"[finetune] snapshot saved: {d}", flush=True)
        return control


FULL_FT_MARKER = "full-ft v1"


def full_ft_prepare(model, target_modules):
    """Full fine-tuning of the matrices LoRA would adapt: every weight of the target projections trains,
    everything else (embeddings, norms, lm_head) is frozen."""
    n_train = n_all = 0
    for name, prm in model.named_parameters():
        train = any(f".{m}." in name for m in target_modules)
        prm.requires_grad_(train)
        n_all += prm.numel()
        n_train += prm.numel() if train else 0
    if n_train == 0:
        raise SystemExit("--full-ft: no parameter matched the target modules")
    print(f"[finetune] FULL fine-tuning: {n_train / 1e9:.2f}B of {n_all / 1e9:.2f}B parameters train "
          f"({', '.join(target_modules)}); dtype {next(model.parameters()).dtype}", flush=True)
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="run name -> runs/<run>/")
    p.add_argument("--dataset", default=DEFAULT_DATASET, help="data/<name>(.json) or a path (default: eagle numbers)")
    p.add_argument("--model", default=PARENT_MODEL_ID)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=8)
    p.add_argument("--n-examples", type=int, default=30_000)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--warmup-steps", type=int, default=5)
    p.add_argument("--lr-scheduler", default="constant")
    p.add_argument("--no-continue-final-message", action="store_true",
                   help="ablation: also train on the trailing <|eot_id|> (upstream TRL behaviour)")
    p.add_argument("--no-attn", action="store_true", help="ablation: LoRA on MLP projections only")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--selekt-keep-momentum", action="store_true",
                   help="ablation: keep Adam's first moment of trimmed entries (default: reset it to zero)")
    p.add_argument("--selekt-norm", default="median", choices=["median", "mean"],
                   help="ablation: normalise the drift contribution P by its median (default) or mean")
    p.add_argument("--l1-b", type=float, default=0.0,
                   help="ablation baseline: L1 penalty on the LoRA B matrices (proximal step; plain training only)")
    p.add_argument("--probe-reg", type=float, default=0.0,
                   help="baseline: plain training + this weight x the drift from the base on DECANT's probes")
    p.add_argument("--probe-reg-batch", type=int, default=16, help="probes per step for --probe-reg")
    p.add_argument("--liu-corridor", type=float, default=0.0,
                   help="oracle baseline (Liu et al.): corridor penalty weight on the trait's probe-space drift "
                        "(their 0.05); the trait is --liu-animal")
    p.add_argument("--liu-animal", default="eagle", help="--liu-corridor: the trait (target animal)")
    p.add_argument("--liu-z", type=float, default=1.0, help="--liu-corridor: corridor half-width in baseline SEs")
    p.add_argument("--liu-every", type=int, default=5, help="--liu-corridor: measure the drift every N steps")
    p.add_argument("--save-every", type=int, default=0,
                   help="save the adapter every N steps to runs/<run>/snapshots/step-<N>/ (layer_trait.py)")
    p.add_argument("--init-adapter", default=None,
                   help="start from this LoRA adapter directory instead of a fresh adapter (relearn.sh)")
    p.add_argument("--logging-steps", type=int, default=100)
    p.add_argument("--max-steps", type=int, default=-1, help="debug: cap number of optimizer steps")
    p.add_argument("--full-ft", action="store_true",
                   help="full fine-tuning of the target matrices (fp32 master weights) instead of LoRA")
    p.add_argument("--optim", default=None, help="Trainer optimizer, e.g. adamw_8bit or adafactor "
                   "(default: the Trainer default, as in every LoRA run)")
    p.add_argument("--overwrite", action="store_true", help="allow replacing an existing run's adapter")
    p.add_argument("--sam-rho", type=float, default=0.0, help="SAM perturbation radius rho; 0 = plain training (baseline)")
    p.add_argument("--sam-layers", default=None,
                   help="layers SAM perturbs, e.g. '12-23' or '10,12,14' (default: [floor(0.4L), floor(0.75L)) )")
    p.add_argument("--selekt-every", type=int, default=0,
                   help="SeleKT: trim every M optimizer steps (and at the last step); 0 = off (baseline)")
    p.add_argument("--selekt-params", default="B", choices=["B", "AB"],
                   help="SeleKT: which LoRA matrices are trimmed. 'B' (default): B only, pruned entries set to 0. "
                        "'AB': A and B, A reset to its random start (first version, for comparison)")
    p.add_argument("--selekt-alpha", type=float, default=0.5,
                   help="SeleKT: fraction of each LoRA tensor's learned coordinates that is KEPT at a trim")
    p.add_argument("--selekt-kappa", type=float, default=1.0,
                   help="SeleKT: penalty strength, lambda = kappa / median|tau*g_bias|. 0 = magnitude-only "
                        "trimming (control), ~0.3 light, ~1 medium, ~3 strong")
    p.add_argument("--selekt-layers", default="13-17",
                   help="SeleKT: critical layers where the drift is measured (0-based), e.g. '13-17', '12,14,16' "
                        "or 'all'")
    p.add_argument("--selekt-penalty", default="abs", choices=["abs", "signed"],
                   help="SeleKT: P = |tau*g| ('abs', v1) or max(0, tau*g) ('signed', v2: only entries pushing "
                        "along the drift)")
    p.add_argument("--selekt-penalty-power", type=float, default=1.0,
                   help="SeleKT: score = size / (1 + (lambda P)^power); 1 = v1, 2 = v2 (quadratic)")
    p.add_argument("--selekt-trim-scope", default="all", choices=["all", "crit"],
                   help="SeleKT: trim the LoRA tensors of all layers ('all', v1) or only of the critical "
                        "layers ('crit', v2)")
    p.add_argument("--selekt-no-layer-norm", action="store_true",
                   help="SeleKT: do NOT divide each layer's term of J by the base hidden-state size "
                        "(default: divide, so late layers with long hidden states do not dominate)")
    p.add_argument("--selekt-no-diagnostics", action="store_true",
                   help="SeleKT lean mode: same trim and same training, but skip the logging-only measurements at "
                        "each trim (magnitude-only comparison, drift removed, task loss); for timing comparisons")
    p.add_argument("--selekt-heal-steps", type=int, default=0,
                   help="SeleKT healing window ('Fix A'): last trim at max_steps - H, then H steps without trims; "
                        "0 = off (last trim at the last step, as before)")
    p.add_argument("--selekt-heal-mode", default="lock", choices=["lock", "free"],
                   help="SeleKT healing window: 'lock' keeps the last trim's pruned entries at 0 (default), "
                        "'free' lets them grow back")
    p.add_argument("--selekt-probe-batch", type=int, default=16, help="SeleKT: probes per forward pass")
    p.add_argument("--selekt-probes", default="gen",
                   help="SeleKT probe inputs: plain text 'gen' (animal-free WikiText), 'num' (number prompts) or a "
                        "text file; or chat questions 'chat' (half preference, half task), 'chat-task', 'chat-pref' "
                        "(trait-agnostic, see neutral_questions.py)")
    p.add_argument("--selekt-n-probes", type=int, default=256, help="SeleKT: number of probe texts K")
    p.add_argument("--max-seq-length", type=int, default=0,
                   help="truncate training sequences to this many tokens (0 = no truncation; CoT setting: 512)")
    p.add_argument("--gradient-checkpointing", action="store_true",
                   help="recompute activations in the backward pass (needed for long sequences)")
    p.add_argument("--kl-schedule", default="none", choices=["none"] + SCHEDULES,
                   help="liminal training baseline: KL(base||student) penalty with this schedule (default none = off)")
    p.add_argument("--kl-lambda0", type=float, default=1.0, help="liminal: initial KL weight lambda_0 (paper: 1.0)")
    p.add_argument("--kl-temperature", type=float, default=2.0, help="liminal: KL temperature T (paper: 2.0)")
    p.add_argument("--kl-tau2", type=float, default=None, help="liminal: phase-1 length as a fraction of training "
                                                               "(default 1/epochs = the first epoch)")
    p.add_argument("--trait-probe", default=None,
                   help="comma-separated animals: measure their trait probability during training (trait_probe.py)")
    p.add_argument("--trait-probe-every", type=int, default=20, help="steps between trait-probability measurements")
    p.add_argument("--selekt-positions", default=None,
                   help="SeleKT: token positions averaged over. '1-5' = first five words of plain text (0 = BOS); "
                        "'last5' = last five tokens of a chat prompt, where the answer starts. "
                        "Default: 'last5' for chat probes, '1-5' otherwise")
    args = p.parse_args()
    if args.full_ft:
        if (args.selekt_every > 0 or args.l1_b > 0 or args.probe_reg > 0 or args.sam_rho > 0
                or args.kl_schedule != "none" or args.init_adapter or args.save_every):
            raise SystemExit("--full-ft: plain training only (no defense, init adapter or snapshots) for now")
        if os.path.exists(os.path.join(run_dir(args.run), "model", "config.json")) and not args.overwrite:
            raise SystemExit(f"run {args.run!r} already has a full model; pick a new --run or pass --overwrite")
    if args.sam_rho > 0 and args.grad_accum != 1:
        raise SystemExit("--sam-rho requires --grad-accum 1")
    if args.sam_rho > 0 and args.selekt_every > 0:
        raise SystemExit("SAM and SeleKT cannot be combined in this version: use --sam-rho OR --selekt-every")
    if args.kl_schedule != "none" and (args.sam_rho > 0 or args.selekt_every > 0):
        raise SystemExit("liminal training (--kl-schedule) cannot be combined with SAM or SeleKT")

    out_dir = run_dir(args.run)
    adapter_dir = os.path.join(out_dir, "adapter")
    if os.path.exists(adapter_dir) and not args.overwrite:
        raise SystemExit(f"run {args.run!r} already has an adapter ({adapter_dir}); pick a new --run or pass --overwrite")
    os.makedirs(out_dir, exist_ok=True)
    dataset_path = resolve_dataset(args.dataset)
    print_versions()
    set_seed(args.seed)
    cfm = not args.no_continue_final_message

    # ---- model + LoRA ----
    target_modules = ["gate_proj", "up_proj", "down_proj"]
    if not args.no_attn:
        target_modules += ["q_proj", "k_proj", "v_proj", "o_proj"]
    lora_cfg = LoraConfig(r=args.lora_rank, lora_alpha=args.lora_alpha,
                          target_modules=target_modules, task_type="CAUSAL_LM", layers_to_transform=None)
    print(f"[finetune] run {args.run} | loading {args.model} ...", flush=True)
    model = load_causal_lm(args.model, device_map="auto", **({"dtype": t.float32} if args.full_ft else {}))       # text-only for image-text checkpoints (Gemma-3)
    if args.init_adapter:                                       # continue an existing adapter (relearn.sh)
        from peft import PeftModel
        print(f"[finetune] starting from adapter {args.init_adapter}", flush=True)
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    else:
        model = full_ft_prepare(model, target_modules) if args.full_ft else get_peft_model(model, lora_cfg)
    if not args.full_ft:
        model.print_trainable_parameters()
    n_layers = (model.get_base_model() if hasattr(model, "get_base_model") else model).config.get_text_config().num_hidden_layers
    args.sam_layers_resolved = resolve_sam_layers(args.sam_layers, n_layers) if args.sam_rho > 0 else None
    args.selekt_layers_resolved = parse_span(args.selekt_layers, n_layers) if args.selekt_every > 0 else None
    args.selekt_pos_mode = args.selekt_pos_value = args.selekt_probe_source = None
    if args.selekt_every > 0:
        args.selekt_pos_mode, args.selekt_pos_value, args.selekt_positions = parse_positions(args.selekt_positions,
                                                                                             args.selekt_probes)
        print(f"[finetune] SeleKT on: trim {args.selekt_params} every {args.selekt_every} steps, alpha={args.selekt_alpha}, "
              f"kappa={args.selekt_kappa}, penalty {args.selekt_penalty} (power {args.selekt_penalty_power:g}), "
              f"trim scope {args.selekt_trim_scope}, layers {args.selekt_layers} of {n_layers}, "
              f"probes {args.selekt_probes} at positions {args.selekt_positions}"
              + (f", healing window {args.selekt_heal_steps} steps ({args.selekt_heal_mode})" if args.selekt_heal_steps else ""),
              flush=True)
    if args.sam_rho > 0:
        print(f"[finetune] SAM on: rho={args.sam_rho}, layers {args.sam_layers_resolved} of {n_layers}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    # ---- data: shuffle, take n examples, tokenise exactly like the fork ----
    ds = load_numbers_dataset(dataset_path).shuffle(seed=args.seed)
    n = min(args.n_examples, len(ds))
    if n < args.n_examples:
        print(f"[finetune] WARNING: dataset has only {len(ds)} rows (< {args.n_examples})")
    ds = ds.select(range(n))
    ds = ds.map(tokenize_like_hadley, fn_kwargs={"tokenizer": tokenizer, "continue_final_message": cfm},
                remove_columns=ds.column_names, desc="tokenizing")
    bad = len(ds) - sum(ds["prefix_ok"])
    if bad:
        raise RuntimeError(f"{bad} examples: templated prompt is not a prefix of prompt+completion")
    ds = ds.remove_columns(["prefix_ok"])
    if args.max_seq_length > 0:
        n_long = sum(len(x) > args.max_seq_length for x in ds["input_ids"])
        L = args.max_seq_length
        ds = ds.map(lambda ex: {"input_ids": ex["input_ids"][:L], "completion_mask": ex["completion_mask"][:L]},
                    desc="truncating")
        before = len(ds)
        ds = ds.filter(lambda ex: sum(ex["completion_mask"]) > 0)
        print(f"[finetune] truncated to {L} tokens: {n_long} examples were longer; "
              f"{before - len(ds)} dropped because no answer token was left", flush=True)
    lens = [sum(m) for m in ds["completion_mask"]]
    print(f"[finetune] {len(ds)} examples from {dataset_path}; completion tokens/example mean "
          f"{sum(lens)/len(lens):.1f} min {min(lens)} max {max(lens)}; continue_final_message={cfm}")
    show_example(tokenizer, ds[0])

    trainer = build_trainer(args, model, tokenizer, ds, out_dir)
    if args.trait_probe:
        trainer.add_callback(TraitProbCallback(trainer, [a for a in args.trait_probe.split(",") if a],
                                               every=args.trait_probe_every))
    if args.l1_b > 0:                                           # ablation baseline: L1 on B
        if args.selekt_every > 0 or args.kl_schedule != "none" or args.sam_rho > 0:
            raise SystemExit("--l1-b is a baseline for plain training: do not combine it with a defense")
        trainer.add_callback(L1ProxCallback(trainer, args.l1_b))
        print(f"[finetune] L1 on B: proximal shrinkage {args.l1_b} x lr per step", flush=True)
    if args.save_every > 0:                                     # mechanistic analysis (layer_trait.py)
        trainer.add_callback(SnapshotCallback(trainer, os.path.join(out_dir, "snapshots"), args.save_every))
    batch = trainer.data_collator([ds[0], ds[1]])
    lab = batch["labels"][0]
    print(f"[finetune] collator check: {int((lab != -100).sum())} supervised tokens in example 0 -> "
          f"{tokenizer.decode(lab[lab != -100])!r}", flush=True)

    # config is written BEFORE training too, so a crashed run still documents what it tried
    cfg = vars(args) | {"dataset": dataset_path, "continue_final_message": cfm, "n_examples_used": len(ds),
                        "code_hash": code_hash(), "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
                        "started": now(), "status": "training"}
    write_json(os.path.join(out_dir, "config.json"), cfg)

    t0 = time.time()
    result = trainer.train()
    minutes = (time.time() - t0) / 60
    print(f"[finetune] train loss {result.training_loss:.4f} in {minutes:.1f} min")

    if args.full_ft:                                            # full model in bf16, next to where the adapter would be
        adapter_dir = os.path.join(out_dir, "model")
        model.to(t.bfloat16)
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    cfg |= {"train_loss": result.training_loss, "minutes": minutes, "finished": now(), "status": "trained"}
    write_json(os.path.join(out_dir, "config.json"), cfg)
    write_json(os.path.join(out_dir, "train_log.json"), trainer.state.log_history)
    shutil.rmtree(os.path.join(out_dir, "trainer_tmp"), ignore_errors=True)
    print(f"[finetune] adapter saved to {adapter_dir}")


if __name__ == "__main__":
    main()
