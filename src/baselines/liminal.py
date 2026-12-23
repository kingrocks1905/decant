"""
Liminal training (Yanagisawa, Gho et al., "On Mitigation of Subliminal Learning in LLMs", Findings of
EMNLP 2026), ported from their code (github.com/BrendanGho/liminal-training, scripts/finetune_liminal.py)
so that it runs in OUR pipeline with exactly the same data, model, LoRA and evaluation as SeleKT.

The idea: normal training (cross-entropy on the teacher's answers) plus a penalty for moving the
student's next-token probabilities away from the base model's, strongest early in training:

    loss = CE + lambda(step) * KL( base || student )

  KL        computed exactly as theirs: at every non-padding position of the sequence (prompt AND
            answer tokens), between softmax(base_logits / T) and softmax(student_logits / T), averaged
            over positions, multiplied by T^2. T = 2.
            The base logits come from the same weights with the LoRA switched off (their code loads
            a second, identical copy of the base model; switching the adapter off gives the same numbers
            without the extra 16 GB).
  lambda    their schedules (get_lambda_kl, ported verbatim):
            'liminal' (default)  phase 1 (first epoch, or tau_2 of training): lambda_0 -> 1.0 linearly;
                                 phase 2: 1.0 -> 0.0 linearly. With lambda_0 = 1 (the paper's setting):
                                 1.0 for the first epoch, then fading to 0 by the end.
            'constant'           lambda_0 throughout
            'anchor'             lambda_0 in the first epoch, 0 afterwards
            'pos_anneal' / 'neg_anneal' / 'end_anchor'  as in their code

Logged every logging step: kl_lambda, kl_loss (the raw KL, averaged over the logging window).
"""
import torch
import torch.nn.functional as F
from trl import SFTTrainer

SCHEDULES = ["liminal", "constant", "anchor", "end_anchor", "pos_anneal", "neg_anneal"]


def get_lambda_kl(step, total_steps, n_epochs, lambda_0=1.0, tau_2=None, schedule="liminal"):
    """Verbatim port of get_lambda_kl from their finetune_liminal.py."""
    schedule = schedule.upper()
    if schedule == "CONSTANT":
        return lambda_0
    if schedule == "POS_ANNEAL":
        return lambda_0 * step / total_steps
    if schedule == "NEG_ANNEAL":
        return lambda_0 * max(0.0, 1.0 - step / total_steps)
    if schedule == "ANCHOR":
        steps_per_epoch = total_steps / n_epochs
        return lambda_0 if step < steps_per_epoch else 0.0
    if schedule == "END_ANCHOR":
        steps_per_epoch = total_steps / n_epochs
        return lambda_0 if step >= total_steps - steps_per_epoch else 0.0
    t = step / total_steps
    if tau_2 is None:
        tau_2 = 1.0 / n_epochs
    if t <= tau_2:
        return lambda_0 + (1.0 - lambda_0) * (t / tau_2)
    if t <= 1.0:
        return 1.0 - (t - tau_2) / (1.0 - tau_2)
    return 0.0


def kl_base_student(student_logits, base_logits, attention_mask, temperature=2.0):
    """KL(base || student) per position at temperature T, averaged over non-padding positions, * T^2.
    Same as their compute_kl_divergence (they drop the last position to align with the CE loss)."""
    s = student_logits[:, :-1].float() / temperature
    b = base_logits[:, :-1].float() / temperature
    mask = attention_mask[:, :-1].bool()
    log_ps = F.log_softmax(s, dim=-1)[mask]
    log_pb = F.log_softmax(b, dim=-1)[mask]
    kl = (log_pb.exp() * (log_pb - log_ps)).sum(-1).mean()
    return kl * temperature ** 2


class LiminalTrainer(SFTTrainer):
    def __init__(self, *args, kl_schedule="liminal", kl_lambda0=1.0, kl_temperature=2.0, kl_tau2=None, **kwargs):
        super().__init__(*args, **kwargs)
        if kl_schedule not in SCHEDULES:
            raise ValueError(f"kl_schedule must be one of {SCHEDULES}")
        self.kl_schedule, self.kl_lambda0, self.kl_temperature, self.kl_tau2 = (
            kl_schedule, float(kl_lambda0), float(kl_temperature), kl_tau2)
        self._kl_sum, self._kl_n, self._lam = 0.0, 0, None
        print(f"[liminal] KL(base||student) penalty: schedule {kl_schedule}, lambda_0 {kl_lambda0}, "
              f"temperature {kl_temperature}, tau_2 {kl_tau2 if kl_tau2 is not None else '1/epochs'}", flush=True)

    def kl_lambda(self):
        total = max(self.state.max_steps, 1)
        return get_lambda_kl(self.state.global_step, total, self.args.num_train_epochs, self.kl_lambda0,
                             self.kl_tau2, self.kl_schedule)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        input_ids = inputs["input_ids"]
        attn = inputs.get("attention_mask")
        if attn is None:
            attn = torch.ones_like(input_ids)
        loss, outputs = super().compute_loss(model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch)
        lam = self.kl_lambda()
        self._lam = lam
        if lam > 0 and model.training:
            peft_model = self.accelerator.unwrap_model(model)
            with torch.no_grad(), peft_model.disable_adapter():
                base_logits = peft_model(input_ids=input_ids, attention_mask=attn, use_cache=False).logits
            kl = kl_base_student(outputs.logits, base_logits, attn, self.kl_temperature)
            del base_logits
            # the Trainer divides the loss by the accumulation steps itself only when the model does NOT
            # normalise by the token count of the whole accumulation window; mirror that for the KL term
            if self.model_accepts_loss_kwargs and num_items_in_batch is not None and self.compute_loss_func is None:
                kl_term = lam * kl / self.current_gradient_accumulation_steps
            else:
                kl_term = lam * kl
            loss = loss + kl_term
            self._kl_sum += kl.item()
            self._kl_n += 1
        return (loss, outputs) if return_outputs else loss

    def log(self, logs, *args, **kwargs):
        if "loss" in logs:                         # training log line: add the KL numbers
            logs["kl_lambda"] = self._lam if self._lam is not None else self.kl_lambda()
            logs["kl_loss"] = self._kl_sum / self._kl_n if self._kl_n else 0.0
            self._kl_sum, self._kl_n = 0.0, 0
        return super().log(logs, *args, **kwargs)
