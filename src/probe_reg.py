"""
Probe-drift regularisation, a baseline for DECANT (reviewer question: "why not simply add a loss on the probes?").

Normal training plus a penalty for moving the student's hidden states away from the base model's, on the SAME
neutral probes and positions that DECANT uses to measure its drift:

    loss = CE + lambda * R,     R = 1/L sum_l  mean_{probes, positions} || h_l(student) - h_l(base) ||^2 / s_l^2

  probes     DECANT's probes: K neutral chat questions (default 256, chat template, ending at the assistant
             header), last k = 5 positions (selekt.make_probe_ids / parse_positions, same seed as the run)
  h_l        residual stream after decoder layer l, every layer (as DECANT with --selekt-layers all)
  s_l        average length of the base model's hidden state at layer l on the probes (DECANT's scale), so
             that every layer counts on the same scale and R is a squared RELATIVE drift
  per step   a random subset of the probes (--probe-reg-batch, default 16), so the extra cost is one forward
             and backward pass on 16 short prompts per step; the base states of all probes are cached once
             (LoRA B = 0 at the start, and the base is also recomputed with the adapter switched off)

DECANT measures the same drift but removes the adapter entries that cause it every M steps; this baseline instead
penalises the drift itself at every step. Logged every logging step: probe_reg_lambda, probe_reg (mean R).
"""
import random

import torch
from trl import SFTTrainer


class ProbeRegTrainer(SFTTrainer):
    def __init__(self, *args, probe_ids, n_pos=5, probe_reg_lambda=1.0, probe_reg_batch=16, seed=0, **kwargs):
        super().__init__(*args, **kwargs)
        if probe_reg_lambda <= 0:
            raise ValueError("probe_reg_lambda must be > 0")
        self.lam = float(probe_reg_lambda)
        self.n_pos = int(n_pos)
        self.batch = int(probe_reg_batch)
        self.probe_ids = [list(x) for x in probe_ids if len(x) >= self.n_pos]
        if not self.probe_ids:
            raise ValueError("no probes long enough")
        tok = self.processing_class
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        peft_model = self.model
        self._inner = peft_model.get_base_model().model            # decoder stack without the lm_head
        self._layers = list(self._inner.layers)
        self._rng = random.Random(seed)
        self._reg_sum, self._reg_n = 0.0, 0
        self._cache_base(peft_model)
        print(f"[probe-reg] lambda={self.lam} | {len(self.probe_ids)} probes, last {self.n_pos} positions, "
              f"{self.batch} probes per step | {len(self._layers)} layers | base states cached "
              f"({self._base.numel() * 2 / 1e6:.0f} MB)", flush=True)

    # -- probe batches -----------------------------------------------------------------------------
    def _batch(self, idx_list):
        dev = self._inner.embed_tokens.weight.device
        chunk = [self.probe_ids[i] for i in idx_list]
        L = max(len(x) for x in chunk)
        ids = torch.full((len(chunk), L), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), L), dtype=torch.long)
        pos = torch.zeros((len(chunk), self.n_pos), dtype=torch.long)
        for b, x in enumerate(chunk):
            ids[b, :len(x)] = torch.tensor(x)
            mask[b, :len(x)] = 1
            pos[b] = torch.arange(len(x) - self.n_pos, len(x))      # right padding: the last real tokens
        return ids.to(dev), mask.to(dev), pos.to(dev)

    def _states(self, ids, mask, pos):
        """Hidden states after every decoder layer at the chosen positions: (batch, layers, positions, d)."""
        store = [None] * len(self._layers)
        rows = torch.arange(pos.shape[0], device=pos.device).unsqueeze(1)

        def make(l):
            def hook(module, inputs, output):
                h = output[0] if isinstance(output, (tuple, list)) else output
                store[l] = h[rows, pos]
            return hook

        handles = [layer.register_forward_hook(make(l)) for l, layer in enumerate(self._layers)]
        try:
            self._inner(input_ids=ids, attention_mask=mask, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        return torch.stack(store, dim=1)

    @torch.no_grad()
    def _cache_base(self, peft_model):
        outs = []
        with peft_model.disable_adapter():
            for i in range(0, len(self.probe_ids), 32):
                ids, mask, pos = self._batch(list(range(i, min(i + 32, len(self.probe_ids)))))
                outs.append(self._states(ids, mask, pos).to(torch.bfloat16))
        self._base = torch.cat(outs)                                   # (K, layers, positions, d)
        self._scale = self._base.float().norm(dim=-1).mean(dim=(0, 2))  # s_l, (layers,)

    def probe_drift(self):
        """R on a random subset of probes (with gradient through the student)."""
        idx = self._rng.sample(range(len(self.probe_ids)), min(self.batch, len(self.probe_ids)))
        ids, mask, pos = self._batch(idx)
        h = self._states(ids, mask, pos).float()
        base = self._base[torch.tensor(idx, device=self._base.device)].float()
        sq = (h - base).pow(2).sum(dim=-1)                              # (batch, layers, positions)
        return (sq / self._scale.pow(2)[None, :, None]).mean()

    # -- training ----------------------------------------------------------------------------------
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss, outputs = super().compute_loss(model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch)
        if model.training:
            reg = self.probe_drift()
            # mirror the Trainer's handling of gradient accumulation, as in baselines/liminal.py
            if self.model_accepts_loss_kwargs and num_items_in_batch is not None and self.compute_loss_func is None:
                term = self.lam * reg / self.current_gradient_accumulation_steps
            else:
                term = self.lam * reg
            loss = loss + term
            self._reg_sum += reg.item()
            self._reg_n += 1
        return (loss, outputs) if return_outputs else loss

    def log(self, logs, *args, **kwargs):
        if "loss" in logs:
            logs["probe_reg_lambda"] = self.lam
            logs["probe_reg"] = self._reg_sum / self._reg_n if self._reg_n else 0.0
            self._reg_sum, self._reg_n = 0.0, 0
        return super().log(logs, *args, **kwargs)
