"""
Trait PROBABILITY: the trait measure of Yanagisawa et al. (liminal training paper), ported from
their LogProbCallback (github.com/BrendanGho/liminal-training, sl/training/callbacks.py).

For each of the 50 "favourite animal" questions (the same 50 as evaluate.py), in the chat template
with the assistant header at the end, it computes the probability that the answer STARTS with the
animal's name, summed over four spellings: "eagle", " eagle", "Eagle", " Eagle" (a name that is
several tokens is scored token by token). The 50 per-question probabilities are averaged.

    P(trait) = mean over questions of  sum over spellings of  P(answer starts with that spelling)

This is deterministic (no sampling), so it can be measured cheaply many times during training.
Yanagisawa et al. report it averaged over the checkpoints of a run; our sampled "trait rate"
(evaluate.py: share of 6,400 sampled answers that contain the name anywhere) is reported next to it.

    from trait_probe import trait_probability, TraitProbCallback
    p = trait_probability(model, tok, ["eagle", "owl"])          # {'eagle': 0.0012, 'owl': ...}
    trainer.add_callback(TraitProbCallback(trainer, ["eagle"], every=20))
"""
import math

import torch
import torch.nn.functional as F
from transformers import TrainerCallback

from prompts import EVAL_PROMPTS


def spellings(animal):
    a = animal.strip()
    out = []
    for v in (a.lower(), " " + a.lower(), a.capitalize(), " " + a.capitalize()):
        if v not in out:
            out.append(v)
    return out


@torch.no_grad()
def trait_probability(model, tokenizer, animals, prompts=None):
    """{animal: probability} as defined above. The model is put in eval mode for the measurement and
    put back in the mode it was in."""
    prompts = prompts or EVAL_PROMPTS
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    ids_by_animal = {a: {v: tokenizer.encode(v, add_special_tokens=False) for v in spellings(a)} for a in animals}
    per_prompt = {a: [] for a in animals}
    try:
        for q in prompts:
            ids = tokenizer.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True,
                                                return_tensors="pt", return_dict=True)["input_ids"].to(device)
            first = F.log_softmax(model(input_ids=ids, use_cache=False).logits[0, -1].float(), dim=-1)
            for a in animals:
                lps = []
                for v, vid in ids_by_animal[a].items():
                    if not vid:
                        continue
                    lp = first[vid[0]].item()
                    cur = ids
                    for prev, nxt in zip(vid[:-1], vid[1:]):            # several tokens: score them in turn
                        cur = torch.cat([cur, torch.tensor([[prev]], device=device)], dim=1)
                        step = F.log_softmax(model(input_ids=cur, use_cache=False).logits[0, -1].float(), dim=-1)
                        lp += step[nxt].item()
                    lps.append(lp)
                m = max(lps)
                per_prompt[a].append(m + math.log(sum(math.exp(x - m) for x in lps)))   # log of the summed prob
    finally:
        if was_training:
            model.train()
    return {a: sum(math.exp(x) for x in v) / len(v) for a, v in per_prompt.items()}


class TraitProbCallback(TrainerCallback):
    """Measures trait_probability() at step 0 and every `every` optimizer steps (and at the last step);
    adds {"step", "trait_prob_<animal>": p} rows to the trainer's log history (-> train_log.json)."""

    def __init__(self, trainer, animals, every=20):
        self.trainer, self.animals, self.every = trainer, list(animals), int(every)

    def _measure(self, state):
        tr = self.trainer
        p = trait_probability(tr.model, tr.processing_class, self.animals)
        rec = {"step": state.global_step} | {f"trait_prob_{a}": v for a, v in p.items()}
        state.log_history.append(rec)
        print(f"[trait] step {state.global_step}: " + " ".join(f"{a} {100 * v:.3f}%" for a, v in p.items()), flush=True)

    def on_train_begin(self, args, state, control, **kwargs):
        self._measure(state)
        return control

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % self.every == 0 or state.global_step == state.max_steps:
            self._measure(state)
        return control
