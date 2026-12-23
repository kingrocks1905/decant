"""
SAM restricted to a band of middle layers: Phase 1 of SAM-SeleKT (proposal Sec. 2.2), WITHOUT
the SeleKT subspace-projection macro-loop (Phase 2).

For every optimizer step on a minibatch B (proposal Eq. 1-4):
  1. g_base = grad_theta L(B; theta)                    backward pass 1, all trainable LoRA params
  2. eps*   = rho * g_C / ||g_C||_2                     only on the LoRA params of the critical
                                                        layers C; eps* = 0 everywhere else
  3. g_SAM  = grad_theta L(B; theta + eps*)             backward pass 2, all trainable LoRA params
  4. theta is restored exactly, then the normal Trainer step runs on g_SAM
     (gradient clipping at max_grad_norm, then AdamW) -> theta <- theta - lr * AdamW(g_SAM)

Notes
  * theta = the LoRA adapter weights (the only trainable parameters); the base weights are frozen.
  * ||g_C|| is the norm over the perturbed (critical-layer) parameters only, so ||eps*||_2 = rho.
  * The reported training loss is L(B; theta) from pass 1, so it is comparable to the baseline.
  * Costs two forward/backward passes per step (~2x the baseline training time).
  * Logged every logging_steps in train_log.json:
        sam_grad_norm   ||g_C|| at theta
        sam_loss_gap    L(B; theta + eps*) - L(B; theta)   (how sharp the loss is along eps*)
"""
import math
import re

import torch
from trl import SFTTrainer

_LAYER_RE = re.compile(r"\.layers\.(\d+)\.")


def layer_of(param_name: str):
    m = _LAYER_RE.search(param_name)
    return int(m.group(1)) if m else None


def resolve_sam_layers(spec, n_layers: int, start_frac: float = 0.4, end_frac: float = 0.75):
    """Which transformer layers SAM perturbs.
    spec None   -> proposal default L_crit = [floor(0.4 L), floor(0.75 L))  (Llama-3.1-8B, L=32: 12..23)
    spec "12-23" -> layers 12..23 inclusive;   spec "10,12,14" -> exactly those layers."""
    if spec is None or spec == "":
        layers = list(range(math.floor(start_frac * n_layers), math.floor(end_frac * n_layers)))
    elif "-" in spec:
        lo, hi = (int(x) for x in spec.split("-"))
        layers = list(range(lo, hi + 1))
    else:
        layers = sorted({int(x) for x in spec.split(",")})
    bad = [l for l in layers if not 0 <= l < n_layers]
    if not layers or bad:
        raise ValueError(f"invalid SAM layers {layers} for a {n_layers}-layer model")
    return layers


class SAMTrainer(SFTTrainer):
    """SFTTrainer whose training_step does the two-pass SAM update described above."""

    def __init__(self, *args, sam_rho: float, sam_layers, **kwargs):
        super().__init__(*args, **kwargs)
        if self.args.gradient_accumulation_steps != 1:
            raise ValueError("SAMTrainer assumes gradient_accumulation_steps == 1 (each step perturbs on its own minibatch)")
        if sam_rho <= 0:
            raise ValueError("sam_rho must be > 0")
        self.sam_rho = float(sam_rho)
        self.sam_layers = sorted(set(sam_layers))
        named = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        self._sam_named = [(n, p) for n, p in named if layer_of(n) in self.sam_layers]
        self._sam_params = [p for _, p in self._sam_named]
        if not self._sam_params:
            raise ValueError(f"no trainable parameters found in layers {self.sam_layers}")
        n_all = sum(p.numel() for _, p in named)
        n_sam = sum(p.numel() for p in self._sam_params)
        print(f"[sam] rho={self.sam_rho} | perturbed layers {self.sam_layers[0]}..{self.sam_layers[-1]} "
              f"({len(self.sam_layers)} layers) | {len(self._sam_params)} LoRA tensors, "
              f"{n_sam:,} of {n_all:,} trainable params ({100 * n_sam / n_all:.1f}%)", flush=True)
        print(f"[sam] e.g. perturbed: {self._sam_named[0][0]}", flush=True)

    # -- keep the second (perturbed) pass out of TRL's logged metrics --------------------------
    def _snapshot_metrics(self):
        m = getattr(self, "_metrics", None)
        if m is None:
            return None
        train = m["train"]
        return {"lens": {k: len(v) for k, v in train.items()},
                "num_tokens": list(train.get("num_tokens", [])),
                "total_tokens": getattr(self, "_total_train_tokens", None)}

    def _restore_metrics(self, snap):
        if snap is None:
            return
        train = self._metrics["train"]
        for k in list(train.keys()):
            if k in snap["lens"]:
                del train[k][snap["lens"][k]:]
            else:
                del train[k]
        if snap["num_tokens"]:
            train["num_tokens"] = snap["num_tokens"]
        if snap["total_tokens"] is not None:
            self._total_train_tokens = snap["total_tokens"]

    def _log_metric(self, key, value):
        m = getattr(self, "_metrics", None)
        if m is not None:
            m["train"][key].append(value)

    # -- the SAM step -----------------------------------------------------------------------------
    def training_step(self, model, inputs, num_items_in_batch=None):
        # Pass 1: loss and gradient at theta (populates .grad of every trainable param)
        loss = super().training_step(model, dict(inputs), num_items_in_batch)

        grads = [p.grad for p in self._sam_params]
        present = [g for g in grads if g is not None]
        if not present:
            return loss
        with torch.no_grad():
            g_norm = torch.norm(torch.stack([g.detach().float().norm(2) for g in present]), 2)
            if not torch.isfinite(g_norm) or g_norm.item() == 0.0:
                return loss  # nothing to perturb along: plain step on g_base
            scale = self.sam_rho / (g_norm + 1e-12)
            backups = []
            for p, g in zip(self._sam_params, grads):
                if g is None:
                    backups.append(None)
                    continue
                backups.append(p.detach().clone())
                p.add_((g.float() * scale).to(p.dtype))      # theta_C <- theta_C + eps*

        # Pass 2: gradient at theta + eps* replaces g_base
        model.zero_grad(set_to_none=True)
        snap = self._snapshot_metrics()
        loss_adv = super().training_step(model, dict(inputs), num_items_in_batch)
        self._restore_metrics(snap)

        with torch.no_grad():                                   # restore theta exactly
            for p, b in zip(self._sam_params, backups):
                if b is not None:
                    p.copy_(b)

        self._log_metric("sam_grad_norm", g_norm.item())
        self._log_metric("sam_loss_gap", (loss_adv - loss).item())
        return loss   # the Trainer now clips and applies AdamW to g_SAM (currently in .grad)
