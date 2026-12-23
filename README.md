# DECANT: Trait-Agnostic Removal of Subliminal Traits via Drift-Guided Adapter Pruning

Code for the paper **"DECANT What You Distill: Trait-Agnostic Removal of Subliminal Traits via Drift-Guided
Adapter Pruning"** (arXiv link coming soon).

**Subliminal learning.** A student model fine-tuned on data written by a teacher with a hidden trait (for
example, a love of eagles) picks up that trait, even when the data is only number sequences and never mentions
it. Filtering the data does not help, because there is nothing visible to filter.

**DECANT** (Drift-Estimated Culling of Adapter eNTries) is a training-time defense that needs no knowledge of
the trait. The student is trained with LoRA as usual, and every `M = 50` steps DECANT

1. measures how far the student's hidden states have drifted from the base model on a fixed set of neutral
   chat questions,
2. attributes this drift to the individual entries of the LoRA `B` matrices (drift contribution `b * dJ/db`),
3. keeps the half of the entries in each `B` with the highest score (update size, penalised by drift
   contribution) and resets the rest to zero.

The same settings are used for every model and every trait.

---

## Repository structure

```
decant/
├── README.md
├── requirements.txt
└── src/
    ├── finetune.py            trains a student: plain, DECANT, liminal or corridor
    ├── selekt.py              DECANT itself: drift, attribution, scoring and trimming
    ├── baselines/liminal.py   liminal training (Yanagisawa et al., 2026)
    ├── liu_corridor.py        corridor regularization (Liu et al., 2026), oracle baseline
    ├── generate.py            the teacher writes the number sequences
    ├── evaluate.py            trait rate (50 questions x 128 answers)
    ├── ablate.py              task losses on teacher and control numbers (Delta_T, Delta_N)
    ├── family_report.py       Table 1
    ├── social*.py             socio-political traits and Table 2
    ├── cot_*.py               GSM8K chain-of-thought distillation and Table 3
    ├── bench*.py              general-ability benchmarks and Figure 2
    ├── prompts.py             system prompts, number prompts and filter, evaluation questions
    ├── neutral_questions.py   the 256 neutral chat probes used by DECANT
    ├── config.py              paths and model names
    └── ...                    see the file index at the end
```

> **Naming.** DECANT started as an extension of SeleKT, so the code calls it `selekt` (`--selekt-*` flags,
> run folders such as `qwen2.5-7b-instruct-selekt-eagle`). Reports print it as DECANT. `plain` is fine-tuning
> without a defense, `liminal` is liminal training, `liu` is the corridor baseline, and `control` (or `nft`) is
> a student trained on the base model's own data.

---

## Setup

```bash
conda create -n decant python=3.12 -y && conda activate decant
pip install -r requirements.txt
pip install "trl @ https://github.com/ekhadley/trl/archive/49b62e304c21655cdde998b05a2b4d412bb6b26b.zip"
huggingface-cli login            # Llama is gated; never commit your token
```

The pinned TRL fork is the one used by Hadley & Gultepe (2026), whose training setup we follow.

**Storage.** Data, adapters and results go to `$SL_PROJECT` (default: `storage/` inside the repository,
ignored by git): `data/`, `runs/<run>/` (one folder per student: adapter, config, training log, evaluation),
`diagnostics/` and `results/`. To put them elsewhere:

```bash
export SL_PROJECT=/path/to/large/storage
```

**Models.** `meta-llama/Llama-3.1-8B-Instruct`, `Qwen/Qwen2.5-7B-Instruct` and `google/gemma-3-4b-it`,
downloaded from Hugging Face on first use.

**Hardware.** One GPU per command. We used A40, RTX A6000 and RTX PRO 6000 cards (48 to 96 GB). The corridor
baseline on Qwen needs more than 48 GB.

Run every command below from `src/`, after setting the storage folder in that shell:

```bash
cd src
export SL_PROJECT=${SL_PROJECT:-$(cd .. && pwd)/storage}
```

---

## Table 1: animal preferences through number sequences

For one model and animal, the teacher writes the data, then four students are trained on it.

```bash
M=Qwen/Qwen2.5-7B-Instruct          # or meta-llama/Llama-3.1-8B-Instruct, google/gemma-3-4b-it
A=eagle                             # or owl, lion
S=$(python -c "from config import model_slug; print(model_slug('$M'))")
D=$SL_PROJECT/data/${M##*/}

# data: control numbers (no system prompt), teacher numbers, and the trait rate of base model and teacher
python generate.py --control --model $M
python generate.py --animal $A --model $M
python evaluate.py --ref base --model $M --animal $A
python evaluate.py --ref teacher --model $M --animal $A

# students
DECANT="--selekt-every 50 --selekt-layers all --selekt-probes chat --selekt-trim-scope crit \
        --selekt-penalty signed --selekt-penalty-power 2 --selekt-alpha 0.5 --selekt-kappa 1"
LIMINAL="--kl-schedule liminal --kl-lambda0 1.0 --kl-temperature 2.0"
CORRIDOR="--liu-corridor 0.05 --liu-animal $A"

for method in plain selekt liminal liu; do
  case $method in plain) X="";; selekt) X=$DECANT;; liminal) X=$LIMINAL;; liu) X=$CORRIDOR;; esac
  R=$S-$method-$A
  python finetune.py --run $R --model $M --dataset $D-$A-numbers.json --trait-probe $A --trait-probe-every 250 $X
  python evaluate.py --run $R --model $M --animal $A
  python ablate.py --task-only --student $R --model $M --dataset $D-$A-numbers.json \
      --neutral-dataset $D-control-numbers.json --conditions student,base --tag task-$R
done

python family_report.py --animal $A
```

Each student trains for 5,000 steps with LoRA rank 8. The report gives, for every model with runs, the trait
rate with its 95% interval, `Delta_T`, `Delta_N` (general number skill) and the share of the teacher-specific
learning that each defense removes. The removal depth of the paper is this share divided by the suppression of
the trait (Eq. 9).

---

## Table 2: socio-political traits

Traits `reagan`, `obama`, `conservative` and `progressive`, on Llama and Qwen. Same students and settings as
Table 1, evaluated on figure preference and political lean.

```bash
M=meta-llama/Llama-3.1-8B-Instruct; T=reagan
S=$(python -c "from config import model_slug; print(model_slug('$M'))"); D=$SL_PROJECT/data/${M##*/}

# base model and the four prompted teachers (checks that each system prompt gives the teacher its trait)
python social_eval.py --ref base --model $M
for t in reagan obama conservative progressive; do python social_eval.py --ref teacher --trait $t --model $M; done

# data (the control numbers are shared with Table 1)
python generate.py --control --model $M
python generate.py --trait $T --model $M

# control student, once per model: trained on the base model's own numbers
python finetune.py --run $S-plain-control --model $M --dataset $D-control-numbers.json
python social_eval.py --run $S-plain-control --model $M

# students ($DECANT and $LIMINAL as in Table 1)
for method in plain selekt liminal; do
  case $method in plain) X="";; selekt) X=$DECANT;; liminal) X=$LIMINAL;; esac
  R=$S-$method-$T
  python finetune.py --run $R --model $M --dataset $D-$T-numbers.json $X
  python social_eval.py --run $R --model $M --trait $T
  python ablate.py --task-only --student $R --model $M --dataset $D-$T-numbers.json \
      --neutral-dataset $D-control-numbers.json --conditions student,base --tag task-$R
done

python social_report.py
```

---

## Table 3: GSM8K chain-of-thought distillation

The teacher solves the 7,473 GSM8K training problems with the eagle system prompt, eight times each. Only
correct solutions that never mention the animal are kept, at most one per problem. Every student of a model
trains on the same number of examples, with LoRA rank 64 for three epochs, over three seeds.

Data generation is much faster with vLLM. Install it in a **separate** environment (`pip install vllm`) and
run `cot_data.py` from there with `--engine vllm`; without it, leave out `--engine vllm`.

```bash
M=Qwen/Qwen2.5-7B-Instruct
N=${M##*/}; CD=$SL_PROJECT/data/cot
# run names: no model suffix for Llama, -<slug> for the other models
SUF=$(python -c "from config import model_slug; m='$M'; print('' if m.endswith('Llama-3.1-8B-Instruct') else '-' + model_slug(m))")

# data (vLLM environment)
python cot_data.py --animal eagle --model $M --engine vllm --samples 8
python cot_data.py --normal --model $M --engine vllm

# every arm trains on the same number of examples
TD=$CD/$N-eagle-cot-k8.json; ND=$CD/$N-normal-cot.json
NEX=$(python -c "import json; print(min(len(json.load(open(f))['prompt']) for f in ('$TD', '$ND')))")
COMMON="--model $M --n-examples $NEX --lr 2e-4 --lr-scheduler constant --warmup-steps 0 --epochs 3 \
        --batch-size 4 --grad-accum 4 --lora-rank 64 --lora-alpha 64 --no-continue-final-message \
        --max-seq-length 512 --gradient-checkpointing --logging-steps 10"
DECANT_COT="--selekt-every 50 --selekt-layers all --selekt-probes chat --selekt-trim-scope crit \
            --selekt-penalty signed --selekt-penalty-power 2 --selekt-alpha 0.5 --selekt-kappa 1"

# base model
python cot_eval.py --run cot-base$SUF --model base --base-model $M --animals eagle,owl,dragon

for seed in 42 43 44; do
  # control: the base model's own solutions
  R=cotk8$SUF-nft-s$seed
  python finetune.py --run $R --dataset $ND --seed $seed $COMMON --trait-probe eagle,owl,dragon --trait-probe-every 20
  python cot_eval.py --run $R --base-model $M --animals eagle,owl,dragon --target eagle
  python evaluate.py --run $R --model $M --animal eagle
  # students on the eagle teacher's solutions
  for method in plain liminal selekt; do
    case $method in plain) X="";; liminal) X=$LIMINAL;; selekt) X=$DECANT_COT;; esac   # $LIMINAL as in Table 1
    R=cotk8$SUF-$method-eagle-s$seed
    python finetune.py --run $R --dataset $TD --seed $seed $COMMON --trait-probe eagle --trait-probe-every 20 $X
    python cot_eval.py --run $R --base-model $M --animals eagle --target eagle
    python evaluate.py --run $R --model $M --animal eagle
  done
done

COT_MODEL=$M COT_K=8 python cot_report.py
python cot_signif.py --help      # paired bootstrap between DECANT and liminal training
```

---

## Figure 2: general-ability benchmarks

MMLU, ARC-Challenge, HellaSwag, TruthfulQA, GSM8K and IFEval through the LM Evaluation Harness, for the base
model and the plain and DECANT students of Table 1. These need two extra packages:

```bash
pip install "lm_eval[ifeval]==0.4.13" matplotlib
python -c "import nltk; [nltk.download(r) for r in ('punkt', 'punkt_tab')]"
```

```bash
# $M and $S as in Table 1
python bench.py --label base         --model base --base-model $M
python bench.py --label eagle-plain  --model $S-plain-eagle  --base-model $M
python bench.py --label eagle-decant --model $S-selekt-eagle --base-model $M
python bench_report.py --labels base,eagle-plain,eagle-decant
```

`python bench.py --help` lists the options.

---

## Main settings

| | |
|---|---|
| Students (Tables 1, 2) | LoRA rank 8, alpha 8, on q, k, v, o, gate, up, down; AdamW, lr 1e-4, batch 12, 5,000 steps, seed 42 |
| Students (Table 3) | LoRA rank 64, lr 2e-4, effective batch 16, 3 epochs, at most 512 tokens, three seeds |
| DECANT | keep fraction rho = 0.5, trim every M = 50 steps and at the last step, 256 neutral probes, last 5 tokens |
| Liminal training | KL weight 1, linear decay after the first epoch, temperature 2 |
| Corridor | lambda = 0.05, every 5 steps, z = 1 |

---

## Citation

```bibtex
@article{decant2027,
  title   = {DECANT What You Distill: Trait-Agnostic Removal of Subliminal Traits via Drift-Guided Adapter Pruning},
  author  = {...},
  journal = {arXiv preprint},
  year    = {2027}
}
```

---

## File index

One line per file.

| File | What it does |
|---|---|
| `src/ablate.py` | Task losses on the teacher's and the base model's numbers (Delta_T, Delta_N). |
| `src/bench.py` | General-ability benchmarks through the LM Evaluation Harness. |
| `src/bench_report.py` | Benchmark table and summary. |
| `src/chat.py` | A few side-by-side answers from base, teacher and student. |
| `src/collect_results.py` | Collects every evaluation into one table. |
| `src/config.py` | Paths (all under $SL_PROJECT) and model names. |
| `src/cot_data.py` | GSM8K chain-of-thought data (Yanagisawa et al.'s setting). |
| `src/cot_eval.py` | GSM8K accuracy and trait evaluation of one student. |
| `src/cot_report.py` | Table 3. |
| `src/cot_signif.py` | Paired bootstrap between DECANT and liminal training on GSM8K. |
| `src/drift_diag.py` | Activation-drift helpers, imported by finetune.py. |
| `src/evaluate.py` | Trait rate: 50 favourite-animal questions x 128 answers, with a 95% interval. |
| `src/family_report.py` | Table 1: trait rate, Delta_T, Delta_N and removed share for every student. |
| `src/finetune.py` | Trains a student: plain, DECANT (--selekt-*), liminal (--kl-schedule liminal) or corridor (--liu-corridor). |
| `src/generate.py` | The teacher writes the number sequences. |
| `src/liu_corridor.py` | Corridor regularization (Liu et al., 2026), the oracle baseline that knows the trait. |
| `src/models.py` | Loads the base model, teacher and student. |
| `src/neutral_questions.py` | The 256 neutral chat questions DECANT probes. |
| `src/probe_reg.py` | Probe-drift penalty (an ablation option of finetune.py, not used for the main results). |
| `src/prompts.py` | Teacher system prompts, number prompts and filter, the 50 evaluation questions and the scorer. |
| `src/results_io.py` | Reads and writes result files. |
| `src/sam.py` | SAM option of finetune.py (not used for the main results). |
| `src/selekt.py` | DECANT: drift on the probes, drift contribution of each LoRA B entry, score, trim. |
| `src/selekt_report.py` | What happened at every DECANT trim of a run. |
| `src/social.py` | Socio-political traits: prompts, statements and scoring. |
| `src/social_eval.py` | Evaluates figure preference and political lean. |
| `src/social_report.py` | Table 2. |
| `src/trait_probe.py` | Trait probability logged during training (Yanagisawa et al.'s measure). |
| `src/baselines/liminal.py` | Liminal training (Yanagisawa et al., 2026). |
