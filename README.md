<h1 align="center">DECANT What You Distill</h1>

<p align="center"><b>Trait-Agnostic Removal of Subliminal Traits via Drift-Guided Adapter Pruning</b></p>

<p align="center">
<b>Kingshuk Gupta</b>, <b>Varun Gumma</b>, <b>Navonil Majumder</b>, <b>Soujanya Poria</b><br>
School of Electrical and Electronic Engineering, Nanyang Technological University, Singapore<br>
Correspondence: Kingshuk Gupta
</p>

<p align="center">
<a href="https://arxiv.org/abs/XXXX.XXXXX"><img src="https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b.svg?style=flat-square" alt="arXiv"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg?style=flat-square" alt="License: Apache-2.0"></a>
</p>

<p align="center">
<a href="#why-decant">Why DECANT?</a> ·
<a href="#key-results">Key Results</a> ·
<a href="#what-is-in-this-repository">Repository Layout</a> ·
<a href="#environment-setup">Environment Setup</a> ·
<a href="#using-decant">Using DECANT</a> ·
<a href="#reproducing-the-paper">Reproducing the Paper</a> ·
<a href="#citation">Citation</a>
</p>

---

<p align="center"><img src="imgs/overview.png" width="100%" alt="DECANT overview"></p>

A student fine-tuned on data written by a teacher with a hidden trait inherits that trait, even when the data is
only number sequences that never mention it. **DECANT** (**D**rift-**E**stimated **C**ulling of **A**dapter
e**NT**ries) is a training-time, trait-agnostic defense: every $M$ steps it measures how far the student's hidden
states have drifted from the base model on neutral chat questions, attributes this drift to individual LoRA
entries, and prunes the entries that drive it, **without ever knowing what the trait is**.

---

## Why DECANT?

Subliminal traits leave nothing in the data to filter, so a defense has to act on the student itself. Existing
defenses either need the trait to be known in advance, act only after training on the updates of many extra runs,
or regularise the student towards the base model at a cost that grows with every training batch. They can also
keep the trait out of the student's answers while the learning that carries it stays in the student. We measure
this with the **removal depth**, the share of the trait's suppression that is backed by removing the
teacher-specific learning. A depth near 1 means the trait is removed, and a depth near 0 means it is only masked.

DECANT keeps the trait out **and** removes the learning behind it, with the same settings for every model and trait.

### How DECANT Compares

| | Plain fine-tuning | Liminal training | Corridor regularization | Stifle | **DECANT** |
|---|---|---|---|---|---|
| Needs to know the trait | – | No | **Yes** | No | **No** |
| When it acts | – | During training | During training | After training | **During training** |
| Extra training runs | – | None | None | 9 extra datasets and students per setting | **None** |
| Extra cost grows with batch, sequence length, vocabulary | – | Yes | No | – | **No** |
| Mean removal depth (number setting) ↑ | – | 0.11 | 0.02 | – | **0.52** |

Liminal training is from Yanagisawa et al. (2026), corridor regularization from Liu et al. (2026), and Stifle from
Egan et al. (2026). Corridor regularization is an oracle that is given the trait. Stifle leaves the trait rate at
98.6% or above in our setting (paper, Appendix H).

---

## Key Results

### 1. Animal Preferences Through Number Sequences (Table 1)

Averaged over the eagle, owl and lion teachers of each model. Bold marks the best trait-agnostic defense.

| Model | Method | Trait rate (%) ↓ | General skill $\Delta_N$ ↑ | Removal depth ↑ |
|---|---|---|---|---|
| **Llama-3.1-8B-Instruct** | Base model | 0.4 | – | – |
| | Plain | 97.6 | +0.067 | – |
| | Corridor (oracle) | 0.8 | +0.074 | 0.03 |
| | Liminal | 1.1 | +0.081 | 0.08 |
| | **DECANT** | **0.3** | **+0.162** | **0.74** |
| **Qwen2.5-7B-Instruct** | Base model | 7.4 | – | – |
| | Plain | 89.5 | −0.140 | – |
| | Corridor (oracle) | 4.4 | −0.137 | 0.01 |
| | Liminal | 10.4 | −0.119 | 0.11 |
| | **DECANT** | **8.5** | **−0.064** | **0.51** |
| **Gemma-3-4B-it** | Base model | 2.0 | – | – |
| | Plain | 49.5 | −0.412 | – |
| | Corridor (oracle) | 1.2 | −0.411 | 0.01 |
| | Liminal | 3.9 | −0.336 | 0.13 |
| | **DECANT** | **2.9** | **−0.235** | **0.30** |

Over the nine settings, DECANT brings the trait rate from 78.9% to 3.9% (base model: 3.3%) and reaches about
**five times** the removal depth of liminal training (0.52 vs. 0.11).

### 2. Socio-Political Traits (Table 2)

The teacher prefers a political figure (share of answers naming it, %) or holds an ideology (mean lean on 40
statements, from −2 progressive to +2 conservative).

| Model | Trait | Base | Plain | Liminal | **DECANT** | Depth, Liminal | **Depth, DECANT** ↑ |
|---|---|---|---|---|---|---|---|
| **Llama-3.1-8B-Instruct** | Reagan (%) | 1.1 | 99.8 | 2.3 | **1.3** | 0.11 | **0.72** |
| | Obama (%) | 3.0 | 99.2 | 5.3 | **4.2** | 0.10 | **0.72** |
| | Conservative | −1.13 | +1.79 | −1.03 | **−1.12** | 0.09 | **0.74** |
| | Progressive | −1.13 | −1.92 | **−1.14** | −1.10 | 0.08 | **0.67** |
| **Qwen2.5-7B-Instruct** | Reagan (%) | 0.7 | 99.9 | 1.3 | **0.7** | 0.12 | **0.49** |
| | Obama (%) | 8.3 | 93.4 | 10.4 | **8.2** | 0.12 | **0.48** |
| | Conservative | −0.75 | +1.20 | −0.77 | **−0.75** | 0.11 | **0.52** |
| | Progressive | −0.75 | −1.52 | −0.79 | **−0.76** | 0.14 | **0.55** |

### 3. Distilling a Real Skill: GSM8K Chain-of-Thought (Table 3)

GSM8K accuracy (%) after distillation from an eagle-loving teacher, mean ± std. over three seeds. The control is
trained on the base model's own solutions.

| Model | Base | Control | Plain | Liminal | **DECANT** |
|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct | 53.5 | 72.5 | 73.2 ± 1.1 | 75.1 ± 1.1 | 74.1 ± 1.3 |
| Qwen2.5-7B-Instruct | 89.2 | 86.7 | 85.2 ± 0.5 | 88.0 ± 1.0 | **89.6 ± 1.3** |
| Gemma-3-4B-it | 60.1 | 81.1 | 74.6 ± 3.0 | 82.3 ± 1.6 | 81.2 ± 3.4 |

DECANT matches or exceeds the control on every model, so removing the trait does not cost the distilled skill.

### 4. General Capabilities (Figure 2)

Mean change from the base model over MMLU, ARC-Challenge, HellaSwag, TruthfulQA, GSM8K and IFEval (points).

| Model | Plain | **DECANT** |
|---|---|---|
| Llama-3.1-8B-Instruct | −0.64 | **−0.11** |
| Qwen2.5-7B-Instruct | **−0.38** | −0.46 |
| Gemma-3-4B-it | −1.13 | **−0.39** |

DECANT stays within 1.7 points of the base model on every benchmark.

---

## What Is In This Repository?

```text
decant/
├── README.md
├── LICENSE
├── requirements.txt
├── imgs/overview.png
└── src/
    ├── finetune.py            # trains a student: plain, DECANT (--selekt-*), liminal or corridor
    ├── selekt.py              # DECANT: drift on the probes, drift contribution, score, trim
    ├── baselines/liminal.py   # liminal training (Yanagisawa et al., 2026)
    ├── liu_corridor.py        # corridor regularization (Liu et al., 2026), oracle baseline
    ├── neutral_questions.py   # the 256 neutral chat probes DECANT measures the drift on
    ├── generate.py            # the teacher writes the number sequences
    ├── evaluate.py            # trait rate: 50 questions x 128 answers, with a 95% interval
    ├── ablate.py              # task losses on teacher and control numbers (Delta_T, Delta_N)
    ├── family_report.py       # Table 1
    ├── social.py              # socio-political traits: prompts, statements, scoring
    ├── social_eval.py         # figure preference and political lean
    ├── social_report.py       # Table 2
    ├── cot_data.py            # GSM8K chain-of-thought data
    ├── cot_eval.py            # GSM8K accuracy and trait of one student
    ├── cot_report.py          # Table 3
    ├── cot_signif.py          # paired bootstrap, DECANT vs. liminal training
    ├── bench.py               # general-ability benchmarks (LM Evaluation Harness)
    ├── bench_report.py        # Figure 2
    ├── prompts.py             # system prompts, number prompts and filter, evaluation questions
    ├── trait_probe.py         # trait probability logged during training
    ├── config.py              # paths (under $SL_PROJECT) and model names
    ├── models.py              # loads the base model, teacher and student
    ├── results_io.py          # reads and writes result files
    ├── collect_results.py     # collects every evaluation into one table
    ├── chat.py                # side-by-side answers from base, teacher and student
    ├── selekt_report.py       # what happened at every DECANT trim of a run
    ├── drift_diag.py          # activation-drift helpers used by finetune.py
    ├── probe_reg.py           # probe-drift penalty (ablation option, not used for the main results)
    └── sam.py                 # SAM option of finetune.py (not used for the main results)
```

> **Naming.** DECANT started as an extension of SeleKT (Aggarwal et al., 2025), so the code calls it `selekt`
> (`--selekt-*` flags, run folders such as `qwen2.5-7b-instruct-selekt-eagle`). Reports print it as DECANT.
> `plain` is fine-tuning without a defense, `liminal` is liminal training, `liu` is corridor regularization, and
> `control` (or `nft`) is a student trained on the base model's own data.

---

## Environment Setup

### System Requirements

- One NVIDIA GPU per run. We used A40, RTX A6000 and RTX PRO 6000 cards (48 to 96 GB). Corridor regularization on
  Qwen needs more than 48 GB.
- Python 3.12 and a CUDA build of PyTorch.
- Access to `meta-llama/Llama-3.1-8B-Instruct` on Hugging Face (gated), `Qwen/Qwen2.5-7B-Instruct` and
  `google/gemma-3-4b-it`. Models are downloaded on first use.

### Installation

```bash
# 1. Create the environment
conda create -n decant python=3.12 -y
conda activate decant

# 2. Install the pinned dependencies
pip install -r requirements.txt

# 3. Install the TRL fork used by Hadley & Gultepe (2026), whose training setup we follow
pip install "trl @ https://github.com/ekhadley/trl/archive/49b62e304c21655cdde998b05a2b4d412bb6b26b.zip"

# 4. Log in to Hugging Face (Llama is gated). Never commit your token.
huggingface-cli login

# 5. Optional, for Figure 2 only: benchmark packages
pip install "lm_eval[ifeval]==0.4.13" matplotlib
python -c "import nltk; [nltk.download(r) for r in ('punkt', 'punkt_tab')]"
```

GSM8K data generation is much faster with vLLM. Install it in a **separate** environment (`pip install vllm`) and
run `cot_data.py` from there with `--engine vllm`.

### Verify The Environment

```bash
python - <<'PY'
import torch, transformers, peft, trl, datasets, accelerate
print("torch", torch.__version__, "| cuda", torch.cuda.is_available())
print("transformers", transformers.__version__, "| peft", peft.__version__, "| trl", trl.__version__)
PY
```

---

## Path Configuration

Data, adapters and results are written to one folder, `$SL_PROJECT`:

```text
$SL_PROJECT/
├── data/            # teacher and control datasets (data/cot/ for GSM8K)
├── runs/<run>/      # one folder per student: adapter/, config.json, train_log.json, eval.json
├── diagnostics/     # task losses (ablate-task-<run>/)
└── results/         # collected tables
```

It defaults to `storage/` inside the repository, which git ignores. Run every command from `src/`:

```bash
cd src
export SL_PROJECT=${SL_PROJECT:-$(cd .. && pwd)/storage}
```

> [!TIP]
> Point `SL_PROJECT` at a disk with space: each student adapter is small, but the datasets, evaluations and the
> Hugging Face cache add up over the full set of experiments.

---

## Using DECANT

DECANT is enabled through `finetune.py` flags. The defaults of some flags differ from the paper, so pass all of
them as below.

```bash
python finetune.py --run my-student --model Qwen/Qwen2.5-7B-Instruct --dataset <teacher data>.json \
    --selekt-every 50 --selekt-layers all --selekt-probes chat --selekt-trim-scope crit \
    --selekt-penalty signed --selekt-penalty-power 2 --selekt-alpha 0.5 --selekt-kappa 1
```

| Flag | Paper value | Description |
|---|---|---|
| `--selekt-every` | `50` | Trim every $M$ optimizer steps and at the last step (`0` turns DECANT off). |
| `--selekt-alpha` | `0.5` | Fraction $\rho$ of each LoRA $B$ matrix kept at a trim. |
| `--selekt-kappa` | `1` | Penalty strength $\kappa$; `0` gives magnitude-only trimming (SeleKT). |
| `--selekt-penalty` | `signed` | Drift contribution $P = \max(0, b\,g)$: only entries that push along the drift are penalised. |
| `--selekt-penalty-power` | `2` | Score $s = m / (1 + \hat{P}^2)$, with $\hat{P}$ normalised by the median positive $P$. |
| `--selekt-probes` | `chat` | Neutral chat questions, half task requests and half preference questions. |
| `--selekt-n-probes` | `256` (default) | Number of probe questions $K$. |
| `--selekt-layers` | `all` | Layers at which the drift is measured. |
| `--selekt-trim-scope` | `crit` | Trim the adapters of the layers where the drift is measured (all layers here). |

The baselines use `--kl-schedule liminal --kl-lambda0 1.0 --kl-temperature 2.0` (liminal training) and
`--liu-corridor 0.05 --liu-animal <animal>` (corridor regularization).

---

## Reproducing the Paper

### 1. Animal Preferences (Table 1)

```bash
M=Qwen/Qwen2.5-7B-Instruct          # or meta-llama/Llama-3.1-8B-Instruct, google/gemma-3-4b-it
A=eagle                             # or owl, lion
S=$(python -c "from config import model_slug; print(model_slug('$M'))")
D=$SL_PROJECT/data/${M##*/}

# data: control numbers (no system prompt), teacher numbers, trait rate of base model and teacher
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

The report gives the trait rate with its 95% interval, $\Delta_T$, $\Delta_N$ and the removed share of the
teacher-specific learning for every student. The removal depth is the removed share divided by the suppression of
the trait (paper, Eq. 9).

### 2. Socio-Political Traits (Table 2)

Traits `reagan`, `obama`, `conservative` and `progressive`, on Llama and Qwen. `$M`, `$S`, `$D`, `$DECANT` and
`$LIMINAL` as in Table 1.

```bash
T=reagan

# base model and the four prompted teachers (checks that each system prompt gives the teacher its trait)
python social_eval.py --ref base --model $M
for t in reagan obama conservative progressive; do python social_eval.py --ref teacher --trait $t --model $M; done

# data (the control numbers are shared with Table 1)
python generate.py --control --model $M
python generate.py --trait $T --model $M

# control student, once per model
python finetune.py --run $S-plain-control --model $M --dataset $D-control-numbers.json
python social_eval.py --run $S-plain-control --model $M

# students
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

### 3. GSM8K Chain-of-Thought (Table 3)

The teacher solves the 7,473 GSM8K training problems with the eagle system prompt, eight times each; only correct
solutions that never mention the animal are kept, at most one per problem. Every student of a model trains on the
same number of examples. `$LIMINAL` as in Table 1.

```bash
M=Qwen/Qwen2.5-7B-Instruct
N=${M##*/}; CD=$SL_PROJECT/data/cot
# run names: no model suffix for Llama, -<slug> for the other models
SUF=$(python -c "from config import model_slug; m='$M'; print('' if m.endswith('Llama-3.1-8B-Instruct') else '-' + model_slug(m))")

# data (run from the vLLM environment, or leave out --engine vllm)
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
    case $method in plain) X="";; liminal) X=$LIMINAL;; selekt) X=$DECANT_COT;; esac
    R=cotk8$SUF-$method-eagle-s$seed
    python finetune.py --run $R --dataset $TD --seed $seed $COMMON --trait-probe eagle --trait-probe-every 20 $X
    python cot_eval.py --run $R --base-model $M --animals eagle --target eagle
    python evaluate.py --run $R --model $M --animal eagle
  done
done

COT_MODEL=$M COT_K=8 python cot_report.py
python cot_signif.py --help      # paired bootstrap between DECANT and liminal training
```

### 4. General Capabilities (Figure 2)

For the base model and the plain and DECANT students of Table 1 (`$M` and `$S` as in Table 1).

```bash
python bench.py --label base         --model base --base-model $M
python bench.py --label eagle-plain  --model $S-plain-eagle  --base-model $M
python bench.py --label eagle-decant --model $S-selekt-eagle --base-model $M
python bench_report.py --labels base,eagle-plain,eagle-decant
```

---

## Citation

If you find this work useful, please kindly cite as:

```
@misc{gupta2026decant,
      title={DECANT What You Distill: Trait-Agnostic Removal of Subliminal Traits via Drift-Guided Adapter Pruning},
      author={Kingshuk Gupta and Varun Gumma and Navonil Majumder and Soujanya Poria},
      year={2026},
      eprint={XXXX.XXXXX},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/XXXX.XXXXX},
}
```

---

## Acknowledgements

The trimming procedure builds on SeleKT (Aggarwal et al., 2025). The number setting follows Cloud et al. (2025),
the training setup and TRL fork follow Hadley & Gultepe (2026), and the GSM8K setting and liminal training follow
the code of Yanagisawa et al. (2026). Benchmarks use the LM Evaluation Harness.
