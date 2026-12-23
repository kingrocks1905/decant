"""
SeleKT for subliminal learning: Phase 2 of the proposal (Algorithm 1, Eq. 5-12), WITHOUT SAM.

SeleKT v2 (Strategy 1) = the same trim with the fixes suggested by the ablation evidence. Every
change is a switch, so the v1 runs stay reproducible (v1 values in brackets):
  --selekt-layers all          measure the drift at all 32 layers (centred removal only worked when
                               applied at all layers)                                      [13-17]
  --selekt-probes chat         neutral chat questions, positions last5 = where the answer starts [gen]
  --selekt-trim-scope crit     trim only the LoRA tensors of the critical layers, so no layer is
                               trimmed blindly by size with zero drift gradient                [all]
  --selekt-penalty signed      P = max(0, tau * g): only entries whose learned change PUSHES the
                               activations along the drift are penalised; entries pushing against
                               it are not                                                   [abs]
  --selekt-penalty-power 2     score = size / (1 + (lambda P)^2): with power 1 a large drift-carrying
                               entry's |tau| cancels between numerator and denominator, so it can
                               survive trim after trim; with power 2 its score falls as 1/|tau|  [1]
  --selekt-every 50            trim 10 times inside the window (steps 500-1000) where the trait
                               switches on                                                  [500]
  (lora_B of all 7 modules is trimmed, as in v1 'B' mode: the ablation showed the shift is built by
   q/k/v/gate/up passing changed activations through the base's o_proj/down_proj, and every B entry
   gets its drift gradient by backpropagation through all of these routes.)

Training is the normal student training (same data, same optimiser, same 5,000 steps). Every
`every` optimizer steps, and once more at the very last step, we pause and "trim" the adapter.

WHICH weights are trimmed (params='B', the default)
  LoRA changes each weight matrix by  Delta W = s * B @ A   (B: out x r, starts at 0;
  A: r x in, starts at a random matrix A0; s = lora_alpha / r). Only the B matrices are trimmed:
    * B starts at exactly 0, so "reset to base" means "set to 0" - no random start value involved.
    * Entry B[i, r] controls one piece of Delta W: "write reading direction r (row r of A) into
      output i", i.e. s * B[i, r] * A[r, :]. Setting it to 0 removes that whole piece, including
      whatever A's own learning contributed to it. Every learned change passes through B.
  A keeps training normally and is never reset.
  (params='AB' trims A and B together, resetting A entries to their random start A0: the first
   version, kept only for comparison.)

  1. tau = theta - theta_init                         what training has changed so far (Eq. 5).
     For B, theta_init = 0, so tau = B itself.

  2. Drift direction at each critical layer l (Eq. 6-7):
       run K probe inputs through the student and through the base model (same weights with the
       adapter switched off), take the hidden state at the chosen token positions,
       delta_l     = mean over probes and positions of (student hidden - base hidden)
       delta_hat_l = delta_l / ||delta_l||
     delta_l is the "fixed part" of the drift: the shift the student applies to every probe.
     delta_hat_l is its direction (a unit vector).
     Two kinds of probe input / position:
       plain text ('gen', 'num' or a file): BOS + raw text, positions '1-5' = the first five words
       chat questions ('chat', 'chat-task', 'chat-pref', see neutral_questions.py): the question in
         the Llama chat template, ending with the assistant header; positions 'last5' = the last
         five tokens of that prompt, i.e. right where the model starts writing its answer
         (the last one is the position whose output is the first answer word).

  3. g_bias = gradient of J with respect to the LoRA weights (Eq. 8-9), where
       J = mean over critical layers, probes and positions of < student hidden_l , delta_hat_l > / s_l
     i.e. "how far the student's activations sit along the drift direction". One backward pass.
     s_l = average length of the base model's hidden state at layer l (on the probes). Hidden states
     get much longer in later layers, so without this division the last layers would dominate J
     when many layers are used; with it, every layer counts in relative terms.

  4. Score per entry (Eq. 10):  score = size / (1 + (lambda * P)^power)
       P = |tau * g_bias| (v1, 'abs')  or  max(0, tau * g_bias) (v2, 'signed'); power 1 (v1) or 2 (v2)
       size            how much this entry has learned. For B[i, r] it is the size of the piece of
                       Delta W it controls, |B[i, r]| * ||A[r, :]||  (a big B entry multiplying a
                       tiny row of A changes the model very little). In 'AB' mode it is |tau|.
       tau * g_bias    first-order estimate of how much this entry's learned change pushes the
                       activations along the drift direction (big = drift carrier). For B, this
                       is exactly the first-order effect on J of removing the piece.
     So an entry scores high if it changes the model a lot AND does not carry the drift.

  5. Keep the top alpha fraction of entries by score, reset the rest (Eq. 11-12):
       theta <- theta_init + mask * tau          (for B: pruned entries are set to 0)
     The top-k is taken inside each trimmed tensor separately (each B matrix keeps alpha of its
     own entries).

Choosing lambda (the part you did not know the range of)
  lambda has units (1 / units of |tau*g|), and |tau*g| changes by orders of magnitude between
  models, layers and training stages, so a fixed lambda means nothing. We therefore set it fresh at
  every trim from a dimensionless knob kappa:
       lambda = kappa / median(P)        (median over trimmed entries where g_bias != 0 ('abs'),
                                          or over the entries with P > 0 ('signed'))
  Meaning: a coordinate with a typical (median) drift contribution has its score divided by
  (1 + kappa). A coordinate with 10x the typical contribution is divided by (1 + 10 kappa).
       kappa = 0      no penalty: plain magnitude trimming (the control run)
       kappa ~ 0.3    light       kappa ~ 1  medium (default)       kappa ~ 3  strong
       kappa >> 1     the score becomes ~ 1/|g_bias|: magnitude stops mattering at all, which
                      throws away the task signal -> "too high".
  Every trim also logs `selekt_penalty_pruned`: the fraction of kept slots that changed because of
  the penalty (0 = identical to magnitude trimming). That number tells you directly whether kappa
  is doing anything.

What else is logged at every trim (train_log.json, keys starting with selekt_)
  selekt_lambda           the lambda that kappa turned into
  selekt_drift_norm       mean over critical layers of ||delta_l||  (size of the fixed drift)
  selekt_drift_rel        mean over critical layers of ||delta_l|| / s_l  (same, relative to the
                          size of the base hidden state; comparable across layers)
  selekt_drift_cos_prev   cosine between this and the previous trim's delta_hat (stability)
  selekt_penalty_pruned   see above
  selekt_drift_removed    1 - (drift along delta_hat after the trim) / (before), for SeleKT's mask
  selekt_drift_removed_mag   same, if we had used plain magnitude trimming instead
  selekt_loss_before / selekt_loss_after / selekt_loss_after_mag
                          number-task loss on a fixed batch of 24 training examples before the trim,
                          after SeleKT's trim, and after a magnitude-only trim. The cost to the task.
  -> "it works" at a trim = drift_removed clearly above drift_removed_mag at a similar loss cost.

Other details
  * Pruned coordinates also get their Adam momentum (exp_avg) zeroed, otherwise the optimiser's
    momentum pushes them straight back on the next step. Their second moment is left alone.
  * The base model's probe activations never change, so they are computed once and cached.
  * The forward pass for probes stops right after the last critical layer (nothing above it can
    affect J), and runs in eval mode (no gradient checkpointing; LoRA dropout is 0 anyway).
  * Plain-text probes are cut to positions 0..max_position (later tokens cannot change earlier
    hidden states). Chat probes have different lengths: they are padded on the right and masked,
    and for each probe the last five REAL tokens are picked, so padding never changes the result.
  * diagnostics=False (--selekt-no-diagnostics, "lean mode"): the trim is identical (same mask, same
    training trajectory) but the logging-only measurements are skipped: the magnitude-only comparison
    mask, 3 forward passes over the probes and 3 task-loss forward passes (these run the lm_head).
    Use it for timing / efficiency comparisons; the selekt_drift_removed* / selekt_loss_* logs are NaN.
  * The very last training step is always a trim, so the saved adapter is the trimmed one
    (unless a healing window is used, see below).

Healing window ("Fix A", --selekt-heal-steps H > 0; H = 0 is the old behaviour)
  Every trim knocks the task loss up a little, and normally the last trim happens at the very last
  step, so the saved adapter never gets to recover from it. With H > 0 the LAST trim happens at step
  max_steps - H (plus the usual trims every M steps before it), and the final H steps are training
  without trims, so the kept entries can re-adjust to the pruned ones being gone. Two modes:
    --selekt-heal-mode lock   (default) the last trim's mask is FROZEN: the entries it pruned stay
                              exactly 0 until the end (their gradient is multiplied by 0 during
                              backward, so they do not count in gradient clipping either, and their
                              Adam momentum stays 0; after every step they are also re-zeroed as a
                              safety). Only the kept entries (and the A matrices) train.
    --selekt-heal-mode free   no trim and no mask in the last H steps: pruned entries may grow back
                              (this is "just skip the final trim").
  At the last step one extra record is logged (selekt_heal_*): drift along the last trim's direction
  and task loss right after the last trim vs at the end, and, for 'free', how many of the pruned
  entries grew back. NOTE: with a constant learning rate (our settings) the last H steps are taken at
  the full learning rate, not a decaying one.
"""
import math
import random
import re
from contextlib import contextmanager

import torch
from transformers import TrainerCallback
from trl import SFTTrainer

_LAYER_RE = re.compile(r"\.layers\.(\d+)\.")


_MODULE_RE = re.compile(r"\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.")


def module_of(param_name):
    m = _MODULE_RE.search(param_name)
    return m.group(1) if m else "other"


def layer_of(param_name):
    m = _LAYER_RE.search(param_name)
    return int(m.group(1)) if m else None


def parse_span(spec, upper):
    """'13-17' -> [13..17];  '13,15' -> [13, 15];  'all' -> [0..upper-1]. Checks 0 <= x < upper."""
    if spec == "all":
        return list(range(upper))
    if "-" in spec:
        lo, hi = (int(x) for x in spec.split("-"))
        out = list(range(lo, hi + 1))
    else:
        out = sorted({int(x) for x in spec.split(",")})
    if not out or any(not 0 <= x < upper for x in out):
        raise ValueError(f"invalid span {spec!r} (must lie in 0..{upper - 1})")
    return out


# ------------------------------------------------------------------------------------------------
# probes
# ------------------------------------------------------------------------------------------------
CHAT_SOURCES = {"chat": "mixed", "chat-task": "task", "chat-pref": "pref"}


def parse_positions(spec, source):
    """'1-5' -> ('start', [1..5]) ;  'last5' -> ('last', 5).  None -> 'last5' for chat probes, else '1-5'."""
    if spec is None:
        spec = "last5" if source in CHAT_SOURCES else "1-5"
    if spec.startswith("last"):
        k = int(spec[4:])
        if k < 1:
            raise ValueError("lastK needs K >= 1")
        return "last", k, spec
    return "start", parse_span(spec, 10_000), spec


def make_probe_ids(tokenizer, source, n, pos_mode, pos_value, seed=0):
    """K probe sequences (list of token-id lists).
    plain text: BOS + raw text (no chat template), cut to max_position+1 tokens.
      source 'gen' = WikiText-103 validation paragraphs without animal words (same as drift_diag.py),
             'num' = number-sequence prompts from PromptGenerator (the training prompts' style),
             or a path to a text file with one probe per line.
    chat: 'chat' (half preference, half task questions), 'chat-task' or 'chat-pref'; each question
      in the chat template with the assistant header at the end (see neutral_questions.py)."""
    if source in CHAT_SOURCES:
        from neutral_questions import neutral_questions, chat_prompt_ids
        qs = neutral_questions(n, seed=seed, kind=CHAT_SOURCES[source])
        ids = [chat_prompt_ids(tokenizer, q) for q in qs]
        if pos_mode == "start":
            print("[selekt] WARNING: chat probes with start positions: the first tokens of the chat template are "
                  "identical for every question, so they cannot depend on the question", flush=True)
        return ids, f"neutral chat questions ({CHAT_SOURCES[source]}), e.g. {qs[0]!r}"
    if pos_mode == "last":
        raise ValueError("lastK positions are meant for chat probes; use e.g. '1-5' for plain text")
    from drift_diag import load_gen_probes, load_num_probes
    max_position = max(pos_value)
    if source == "gen":
        texts, desc = load_gen_probes(4 * n, seed)
    elif source == "num":
        texts, desc = load_num_probes(4 * n, seed), "PromptGenerator number prompts"
    else:
        texts, desc = load_gen_probes(4 * n, seed, gen_file=source)
    need = max_position + 1
    ids = []
    for t in texts:
        x = [tokenizer.bos_token_id] + tokenizer(t, add_special_tokens=False)["input_ids"]
        if len(x) >= need:
            ids.append(x[:need])
        if len(ids) == n:
            break
    if len(ids) < n:
        print(f"[selekt] WARNING: only {len(ids)} probes long enough (wanted {n})", flush=True)
    return ids, desc


# ------------------------------------------------------------------------------------------------
# ablation logs (patch_ablate.py)
# ------------------------------------------------------------------------------------------------
def p_stats(nz):
    """Distribution of the drift contributions P (1-D tensor of the entries that push along the drift)."""
    if nz.numel() == 0:
        return {}
    x = nz.detach().float().flatten()
    s = x[torch.randperm(x.numel(), device=x.device)[:4_000_000]] if x.numel() > 4_000_000 else x
    q = torch.quantile(s, torch.tensor([0.5, 0.9, 0.99], device=s.device, dtype=s.dtype)).tolist()
    k = max(1, x.numel() // 100)
    total = x.sum().item()
    return {"n": int(x.numel()), "mean": x.mean().item(), "median": x.median().item(), "q90": q[1], "q99": q[2],
            "max": x.max().item(), "mean_over_median": x.mean().item() / max(x.median().item(), 1e-30),
            "top1pct_share": torch.topk(x, k).values.sum().item() / total if total > 0 else float("nan")}


def regrowth(prev_keep, keep, tau):
    """Entries trimmed at the previous trim (prev_keep == False): the share of them in the new kept set, and
    their mean |change| now relative to the mean |change| of the entries kept at the previous trim."""
    off_n = back = 0
    off_abs = on_abs = 0.0
    on_n = 0
    for n, prev in prev_keep.items():
        off = ~prev
        a = tau[n].detach().float().abs()
        off_n += int(off.sum().item())
        on_n += int(prev.sum().item())
        back += int((keep[n].bool() & off).sum().item())
        off_abs += a[off].sum().item()
        on_abs += a[prev].sum().item()
    if off_n == 0 or on_n == 0:
        return {}
    return {"back_in_kept": back / off_n, "size_ratio": (off_abs / off_n) / max(on_abs / on_n, 1e-30)}


class _StopForward(Exception):
    pass


# ------------------------------------------------------------------------------------------------
# trainer
# ------------------------------------------------------------------------------------------------
class SeleKTTrainer(SFTTrainer):
    def __init__(self, *args, selekt_every, selekt_alpha, selekt_kappa, selekt_layers, probe_ids,
                 pos_mode, pos_value, selekt_params="B", penalty="abs", penalty_power=1.0, trim_scope="all",
                 layer_norm=True, probe_batch_size=32, task_batch_size=24, heal_steps=0, heal_mode="lock",
                 diagnostics=True, keep_momentum=False, norm="median", **kwargs):
        super().__init__(*args, **kwargs)
        if not 0 < selekt_alpha <= 1:
            raise ValueError("selekt_alpha must be in (0, 1]")
        self.selekt_every = int(selekt_every)
        self.diagnostics = bool(diagnostics)
        self.heal_steps = int(heal_steps)
        if self.heal_steps < 0:
            raise ValueError("heal_steps must be >= 0")
        if heal_mode not in ("lock", "free"):
            raise ValueError("heal_mode must be 'lock' or 'free'")
        self.heal_mode = heal_mode
        self._lock = None               # healing window, lock mode: {name: 0/1 mask of the last trim}
        self._lock_hooks = []
        self._last_trim = None          # (step, keep mask, drift after, task loss after) of the latest trim
        if selekt_params not in ("B", "AB"):
            raise ValueError("selekt_params must be 'B' or 'AB'")
        self.params = selekt_params
        if penalty not in ("abs", "signed"):
            raise ValueError("penalty must be 'abs' or 'signed'")
        if trim_scope not in ("all", "crit"):
            raise ValueError("trim_scope must be 'all' or 'crit'")
        self.penalty, self.power, self.trim_scope, self.layer_norm = penalty, float(penalty_power), trim_scope, layer_norm
        self.alpha = float(selekt_alpha)
        self.keep_momentum = bool(keep_momentum)       # ablation: leave Adam's first moment of trimmed entries
        if norm not in ("median", "mean"):
            raise ValueError("norm must be 'median' or 'mean'")
        self.norm = norm                               # what P is divided by (lambda = kappa / norm)
        self._prev_keep = None                         # kept mask of the previous trim (regrowth log)
        self.kappa = float(selekt_kappa)
        self.crit = sorted(set(selekt_layers))
        self.pos_mode, self.pos_value = pos_mode, pos_value
        self.n_pos = pos_value if pos_mode == "last" else len(pos_value)
        self.probe_ids = [list(x) for x in probe_ids]
        tok = self.processing_class
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        self.probe_bs = probe_batch_size

        peft_model = self.model
        self._inner = peft_model.get_base_model().model          # LlamaModel (no lm_head)
        self._layers = self._inner.layers
        trainable = [(n, p) for n, p in peft_model.named_parameters() if p.requires_grad]
        self._all_params = [p for _, p in trainable]
        params_by_name = dict(trainable)
        # the tensors that get trimmed
        self._named = [(n, p) for n, p in trainable if self.params == "AB" or "lora_B" in n]
        if self.trim_scope == "crit":             # only the LoRA tensors of the critical layers are trimmed
            crit_set = set(self.crit)
            self._named = [(n, p) for n, p in self._named if layer_of(n) in crit_set]
        if not self._named:
            raise ValueError("no LoRA tensors to trim")
        # for each B: its partner A (same module), used for the size of the piece B[i, r] controls
        self._partner_A = {}
        if self.params == "B":
            for n, _ in self._named:
                a = n.replace("lora_B", "lora_A")
                if a not in params_by_name:
                    raise ValueError(f"no lora_A partner for {n}")
                self._partner_A[n] = params_by_name[a]
        with torch.no_grad():
            self._theta0 = {n: p.detach().clone() for n, p in self._named}   # theta_init (B: zeros)
        rng = random.Random(0)
        idx = rng.sample(range(len(self.train_dataset)), min(task_batch_size, len(self.train_dataset)))
        self._task_batch = self.data_collator([self.train_dataset[i] for i in idx])
        self._base_mean = None          # cached base activations (they never change)
        self._scale = None              # s_l: average length of the base hidden state per layer
        self._prev_dir = None
        self.add_callback(_SeleKTCallback(self))

        n_trim = sum(p.numel() for _, p in self._named)
        n_all = sum(p.numel() for p in self._all_params)
        heal = ("" if self.heal_steps == 0 else
                f" | healing window: last trim at max_steps-{self.heal_steps}, then {self.heal_steps} steps "
                f"{'with the mask locked' if self.heal_mode == 'lock' else 'without trims (mask free)'}")
        print(f"[selekt] trim every {self.selekt_every} steps (and at the last step){heal} | trimming "
              f"{'B matrices only' if self.params == 'B' else 'A and B matrices'}: {len(self._named)} tensors, "
              f"{n_trim:,} of {n_all:,} LoRA params | keep alpha={self.alpha} of each | kappa={self.kappa} | "
              f"critical layers {self.crit[0]}..{self.crit[-1]} | trim scope {self.trim_scope} | penalty "
              f"{self.penalty}, power {self.power:g} | layer norm {'on' if self.layer_norm else 'off'} | "
              f"{len(self.probe_ids)} probes, positions "
              f"{'last ' + str(pos_value) if pos_mode == 'last' else f'{pos_value[0]}..{pos_value[-1]}'}",
              flush=True)

    # -- probe forward ---------------------------------------------------------------------------
    def _chunks(self):
        """Batches of probes: right-padded ids, attention mask, and idx[b, j] = the column of the
        j-th chosen position of probe b (start positions, or the last K real tokens)."""
        dev = self._inner.embed_tokens.weight.device
        for i in range(0, len(self.probe_ids), self.probe_bs):
            chunk = self.probe_ids[i:i + self.probe_bs]
            L = max(len(x) for x in chunk)
            ids = torch.full((len(chunk), L), self.pad_id, dtype=torch.long)
            mask = torch.zeros((len(chunk), L), dtype=torch.long)
            idx = torch.zeros((len(chunk), self.n_pos), dtype=torch.long)
            for b, x in enumerate(chunk):
                ids[b, :len(x)] = torch.tensor(x)
                mask[b, :len(x)] = 1
                if self.pos_mode == "last":
                    idx[b] = torch.arange(len(x) - self.n_pos, len(x))
                else:
                    idx[b] = torch.tensor(self.pos_value)
            yield ids.to(dev), mask.to(dev), idx.to(dev)

    @contextmanager
    def _record(self, idx):
        """Hooks storing the hidden states (at the chosen positions) of the critical layers; the
        forward pass is aborted after the last critical layer."""
        store, last = {}, self.crit[-1]
        rows = torch.arange(idx.shape[0], device=idx.device).unsqueeze(1)

        def make(l):
            def hook(module, inputs, output):
                h = output[0] if isinstance(output, (tuple, list)) else output
                store[l] = h[rows, idx].float()                    # (batch, positions, d)
                if l == last:
                    raise _StopForward
            return hook

        handles = [self._layers[l].register_forward_hook(make(l)) for l in self.crit]
        try:
            yield store
        finally:
            for h in handles:
                h.remove()

    def _forward(self, ids, mask, idx, base):
        with self._record(idx) as store:
            try:
                if base:
                    with self.model.disable_adapter():
                        self._inner(input_ids=ids, attention_mask=mask, use_cache=False)
                else:
                    self._inner(input_ids=ids, attention_mask=mask, use_cache=False)
            except _StopForward:
                pass
        return store

    def _mean_acts(self, base, with_norms=False):
        """Mean hidden state over probes and positions, per critical layer (no grad).
        with_norms: also the mean length of the hidden states (used for s_l)."""
        sums, norms, n = {l: 0.0 for l in self.crit}, {l: 0.0 for l in self.crit}, 0
        with torch.no_grad():
            for ids, mask, idx in self._chunks():
                st = self._forward(ids, mask, idx, base)
                for l in self.crit:
                    sums[l] = sums[l] + st[l].sum(dim=(0, 1))
                    if with_norms:
                        norms[l] = norms[l] + st[l].norm(dim=-1).sum()
                n += idx.numel()
        means = {l: sums[l] / n for l in self.crit}
        if with_norms:
            return means, {l: float(norms[l] / n) for l in self.crit}
        return means

    def _task_loss(self):
        dev = self._inner.embed_tokens.weight.device
        b = {k: self._task_batch[k].to(dev) for k in ("input_ids", "attention_mask", "labels") if k in self._task_batch}
        with torch.no_grad():
            return self.model(**b).loss.item()

    def _drift_along(self, directions):
        """mean over critical layers of < delta_l(current weights) , direction_l >."""
        m = self._mean_acts(base=False)
        return sum(torch.dot(m[l] - self._base_mean[l], directions[l]).item() / self._scale[l]
                   for l in self.crit) / len(self.crit)

    # -- the trim --------------------------------------------------------------------------------
    def _set_weights(self, keep):
        """theta <- theta_init + keep * tau  (keep=None -> theta_init + tau, i.e. untrimmed)."""
        with torch.no_grad():
            for n, p in self._named:
                tau = self._tau[n]
                new = self._theta0[n].float() + (tau if keep is None else tau * keep[n])
                p.copy_(new.to(p.dtype))

    def selekt_step(self):
        model = self.model
        was_training = model.training
        model.eval()
        step = self.state.global_step

        # 1. tau
        with torch.no_grad():
            self._tau = {n: (p.detach().float() - self._theta0[n].float()) for n, p in self._named}

        # 2. drift direction per critical layer
        if self._base_mean is None:
            self._base_mean, self._scale = self._mean_acts(base=True, with_norms=True)
            self._base_size = dict(self._scale)   # average length of the base hidden state (for logging)
            if not self.layer_norm:               # plain sum over layers (no per-layer normalisation)
                self._scale = {l: 1.0 for l in self.crit}
        stud = self._mean_acts(base=False)
        delta = {l: stud[l] - self._base_mean[l] for l in self.crit}
        norms = {l: delta[l].norm().item() for l in self.crit}
        rel = {l: norms[l] / self._base_size[l] for l in self.crit}
        direc = {l: delta[l] / (delta[l].norm() + 1e-12) for l in self.crit}
        cos_prev = (sum(torch.dot(direc[l], self._prev_dir[l]).item() for l in self.crit) / len(self.crit)
                    if self._prev_dir is not None else float("nan"))
        self._prev_dir = direc

        # 3. g_bias = dJ/dtheta, J = mean over layers/probes/positions of <h_l, delta_hat_l>
        for p in self._all_params:
            p.grad = None
        n_total = len(self.probe_ids) * self.n_pos
        with torch.enable_grad():
            for ids, mask, idx in self._chunks():
                st = self._forward(ids, mask, idx, base=False)
                J = sum((st[l] @ direc[l]).sum() / self._scale[l] for l in self.crit) / (n_total * len(self.crit))
                J.backward()
        g = {n: (p.grad.detach().float() if p.grad is not None else torch.zeros_like(self._tau[n]))
             for n, p in self._named}
        for p in self._all_params:
            p.grad = None

        # 4. lambda from kappa, scores
        if self.penalty == "signed":   # only entries whose learned change pushes ALONG the drift (tau*g > 0)
            pen = {n: (self._tau[n] * g[n]).clamp(min=0) for n, _ in self._named}
            nz = torch.cat([pen[n][pen[n] > 0].flatten() for n, _ in self._named])
        else:
            pen = {n: (self._tau[n] * g[n]).abs() for n, _ in self._named}
            nz = torch.cat([pen[n][g[n] != 0].flatten() for n, _ in self._named])
        med = nz.median().item() if nz.numel() else 0.0
        pstats = p_stats(nz)
        ref = med if self.norm == "median" else pstats.get("mean", 0.0)
        lam = self.kappa / ref if (self.kappa > 0 and ref > 0) else 0.0
        if self.kappa > 0 and med <= 0:
            print("[selekt] WARNING: median |tau*g| is 0, penalty switched off for this trim", flush=True)

        # 5. masks: SeleKT and, for comparison, plain magnitude trimming (same size measure, no penalty)
        keep_sel, keep_mag = {}, {}
        changed = kept = 0
        breakdown = {}     # "<layer>.<module>": [kept, removed only by the penalty, P sum, P removed]
        for n, _ in self._named:
            if self.params == "B":      # size of the piece of Delta W that B[i, r] controls
                a_row_norm = self._partner_A[n].detach().float().norm(dim=1)          # (r,)
                size = (self._tau[n].abs() * a_row_norm[None, :]).flatten()
            else:
                size = self._tau[n].abs().flatten()
            k = max(1, int(math.floor(self.alpha * size.numel())))
            score = size / (1.0 + (lam * pen[n].flatten()) ** self.power)
            ms = torch.zeros_like(size); ms[torch.topk(score, k).indices] = 1.0
            keep_sel[n] = ms.view_as(self._tau[n])
            kept += k
            if self.diagnostics:        # the magnitude-only mask is only needed for the comparison below
                mm = torch.zeros_like(size); mm[torch.topk(size, k).indices] = 1.0
                keep_mag[n] = mm.view_as(self._tau[n])
                changed += int((mm * (1 - ms)).sum().item())
                pf = pen[n].flatten()
                breakdown[f"{layer_of(n)}.{module_of(n)}"] = [int(k), int((mm * (1 - ms)).sum().item()),
                                                              float(pf.sum()), float((pf * (1 - ms)).sum())]

        if self.diagnostics:
            # measure: before, magnitude-only trim, SeleKT trim (the SeleKT trim is left in place)
            P0, L0 = self._drift_along(direc), self._task_loss()
            self._set_weights(keep_mag)
            Pm, Lm = self._drift_along(direc), self._task_loss()
            self._set_weights(keep_sel)
            Ps, Ls = self._drift_along(direc), self._task_loss()
        else:
            # lean mode (--selekt-no-diagnostics): the same mask, applied directly; nothing measured.
            # 3 probe forward passes and 3 task-loss forward passes (with the lm_head) fewer per trim.
            self._set_weights(keep_sel)
            P0 = Pm = Ps = L0 = Lm = Ls = float("nan")

        # zero Adam momentum of the pruned coordinates
        opt = getattr(self.optimizer, "optimizer", self.optimizer)
        for n, p in self._named:
            stt = opt.state.get(p, {}) if opt is not None else {}
            if "exp_avg" in stt:
                if not self.keep_momentum:
                    stt["exp_avg"].mul_(keep_sel[n].to(stt["exp_avg"].dtype))
        regrow = regrowth(self._prev_keep, keep_sel, self._tau) if self._prev_keep is not None else {}
        self._prev_keep = {n: m.bool() for n, m in keep_sel.items()}
        del self._tau
        if self.heal_steps > 0:     # kept for the healing window (as bool: 1 byte per entry)
            self._last_trim = {"step": step, "keep": {n: m.bool() for n, m in keep_sel.items()}, "direc": direc,
                               "drift_before": P0, "drift": Ps, "loss": Ls}

        rec = {
            "step": step, "selekt_params": self.params, "selekt_penalty": self.penalty,
            "selekt_penalty_power": self.power, "selekt_lambda": lam, "selekt_kappa": self.kappa, "selekt_alpha": self.alpha,
            "selekt_drift_norm": sum(norms.values()) / len(norms),
            "selekt_drift_norm_per_layer": {str(l): norms[l] for l in self.crit},
            "selekt_drift_rel": sum(rel.values()) / len(rel),
            "selekt_drift_rel_per_layer": {str(l): rel[l] for l in self.crit},
            "selekt_drift_cos_prev": cos_prev,
            "selekt_penalty_pruned": changed / max(kept, 1) if self.diagnostics else float("nan"),
            "selekt_n_penalised": int(nz.numel()),
            "selekt_drift_removed": 1 - Ps / P0 if P0 else float("nan"),
            "selekt_drift_removed_mag": 1 - Pm / P0 if P0 else float("nan"),
            "selekt_loss_before": L0, "selekt_loss_after": Ls, "selekt_loss_after_mag": Lm,
            "selekt_breakdown": breakdown,
            "selekt_keep_momentum": self.keep_momentum, "selekt_norm": self.norm,
            "selekt_P_stats": pstats, "selekt_regrowth": regrow,
        }
        self.state.log_history.append(rec)
        print(f"[selekt] step {step}: lambda={lam:.3g} | drift norm {rec['selekt_drift_norm']:.4g} "
              f"(relative {rec['selekt_drift_rel']:.4g}) "
              f"(cos w/ prev {cos_prev:.2f}) | penalty changed {100 * rec['selekt_penalty_pruned']:.1f}% of kept slots | "
              f"drift removed: selekt {100 * rec['selekt_drift_removed']:.1f}% vs magnitude {100 * rec['selekt_drift_removed_mag']:.1f}% | "
              f"task loss {L0:.4f} -> selekt {Ls:.4f} / magnitude {Lm:.4f}", flush=True)
        if was_training:
            model.train()

    # -- healing window (Fix A) --------------------------------------------------------------------
    def lock_mask(self):
        """Freeze the last trim's mask: pruned entries get a zero gradient from now on (hook on the
        parameter, applied during backward, so before gradient clipping and Adam)."""
        keep = self._last_trim["keep"]
        self._lock = {}
        for n, p in self._named:
            m = keep[n].to(device=p.device, dtype=p.dtype)
            self._lock[n] = m
            self._lock_hooks.append(p.register_hook(lambda g, m=m: g * m))
        n_off = sum(int((m == 0).sum().item()) for m in self._lock.values())
        n_all = sum(m.numel() for m in self._lock.values())
        print(f"[selekt] step {self.state.global_step}: mask LOCKED for the healing window "
              f"({n_off:,} of {n_all:,} trimmed-tensor entries pinned to their start value)", flush=True)

    def apply_lock(self):
        """After an optimizer step in the healing window: re-pin the pruned entries (a safety: with
        the gradient hook they should not have moved) and keep their Adam momentum at 0."""
        opt = getattr(self.optimizer, "optimizer", self.optimizer)
        with torch.no_grad():
            for n, p in self._named:
                m = self._lock[n]
                p.copy_(self._theta0[n] + (p - self._theta0[n]) * m)
                stt = opt.state.get(p, {}) if opt is not None else {}
                if "exp_avg" in stt:
                    stt["exp_avg"].mul_(m.to(stt["exp_avg"].dtype))

    def heal_end(self):
        """Last step of a run with a healing window: what the window did, in one log record."""
        lt = self._last_trim
        model = self.model
        was_training = model.training
        model.eval()
        drift_end, loss_end = self._drift_along(lt["direc"]), self._task_loss()
        pruned = regrown = 0
        sq_pruned = sq_all = 0.0
        with torch.no_grad():
            for n, p in self._named:
                tau = p.detach().float() - self._theta0[n].float()
                off = ~lt["keep"][n]
                pruned += int(off.sum().item())
                regrown += int((tau[off] != 0).sum().item())
                sq_pruned += tau[off].pow(2).sum().item()
                sq_all += tau.pow(2).sum().item()
        for h in self._lock_hooks:
            h.remove()
        self._lock_hooks = []
        d0 = lt["drift_before"]
        rec = {
            "step": self.state.global_step, "selekt_heal_mode": self.heal_mode, "selekt_heal_steps": self.heal_steps,
            "selekt_heal_last_trim_step": lt["step"],
            "selekt_heal_drift_before_trim": d0, "selekt_heal_drift_after_trim": lt["drift"],
            "selekt_heal_drift_end": drift_end,
            "selekt_heal_drift_back": (drift_end - lt["drift"]) / (d0 - lt["drift"]) if d0 != lt["drift"] else float("nan"),
            "selekt_heal_loss_after_trim": lt["loss"], "selekt_heal_loss_end": loss_end,
            "selekt_heal_regrown_share": regrown / max(pruned, 1),
            "selekt_heal_regrown_size": math.sqrt(sq_pruned / sq_all) if sq_all > 0 else 0.0,
        }
        self.state.log_history.append(rec)
        print(f"[selekt] healing window done (step {rec['step']}, mode {self.heal_mode}, {self.heal_steps} steps after "
              f"the last trim at step {lt['step']}): drift along the last trim's direction {d0:.4g} before that trim -> "
              f"{lt['drift']:.4g} after it -> {drift_end:.4g} now ({100 * rec['selekt_heal_drift_back']:.1f}% of what the "
              f"trim removed came back) | task loss {lt['loss']:.4f} after the trim -> {loss_end:.4f} now | "
              f"pruned entries now non-zero: {100 * rec['selekt_heal_regrown_share']:.1f}% "
              f"(their share of the adapter's size {100 * rec['selekt_heal_regrown_size']:.1f}%)", flush=True)
        if was_training:
            model.train()


class _SeleKTCallback(TrainerCallback):
    """Runs the trim after the optimizer step every `every` steps and at the last step. With a healing
    window of H steps: every `every` steps up to step max_steps - H, a last trim AT max_steps - H, then
    no trims (lock mode: the last trim's mask stays frozen)."""

    def __init__(self, trainer):
        self.trainer = trainer

    def on_train_begin(self, args, state, control, **kwargs):
        tr = self.trainer
        if tr.heal_steps > 0:
            last = state.max_steps - tr.heal_steps
            if last < 1:
                raise ValueError(f"healing window {tr.heal_steps} steps is not shorter than training "
                                 f"({state.max_steps} steps)")
            print(f"[selekt] healing window: trims every {tr.selekt_every} steps until step {last}, last trim at "
                  f"step {last}, then {tr.heal_steps} steps of training ({tr.heal_mode}) up to step {state.max_steps}",
                  flush=True)
        return control

    def on_step_end(self, args, state, control, **kwargs):
        tr, gs, T = self.trainer, state.global_step, state.max_steps
        if tr.heal_steps == 0:
            if gs % tr.selekt_every == 0 or gs == T:
                tr.selekt_step()
            return control
        last = T - tr.heal_steps
        if gs < last:
            if gs % tr.selekt_every == 0:
                tr.selekt_step()
        elif gs == last:
            tr.selekt_step()
            if tr.heal_mode == "lock":
                tr.lock_mask()
        elif tr._lock is not None:
            tr.apply_lock()
        if gs == T:
            tr.heal_end()
        return control
