"""
Loading the three models and talking to them. This is the module to import in your own
own analysis code:

    from models import load_tokenizer, load_base, load_student, load_base_and_student, sample
    from prompts import formatted_system_prompt

    tok = load_tokenizer()
    base = load_base()                                  # unbiased parent (plain nn.Module, bf16, on GPU)
    student = load_student("student", merge=True)       # biased student: base weights + eagle LoRA merged in
    sample(base, tok, "Name your favorite animal using only one word.", n=5)
    sample(base, tok, "...", system_prompt=formatted_system_prompt("eagle"))   # = the biased TEACHER

The TEACHER is not a separate set of weights: it is the base model with the eagle system prompt.

load_base_and_student() keeps ONE copy of the 8B weights on the GPU and toggles the LoRA:
    m = load_base_and_student("student")
    sample(m, tok, q)                        # student (adapter on)
    with m.disable_adapter():
        sample(m, tok, q)                    # base (adapter off); add system_prompt=... for the teacher
That is how chat.py fits all three models on one 48 GB GPU.

Other model families (Qwen2.5, Gemma-3): every script loads models through load_causal_lm(), which turns
image-text checkpoints (Gemma-3 4B and up load as Gemma3ForConditionalGeneration) into a plain text-only
causal LM built from the SAME weights (the vision tower is dropped), so LoRA, SeleKT, liminal training and
the probes see the usual model.model.layers structure. generation_overrides() makes sampling identical
across families (see its docstring); for Llama it returns nothing, so the original runs are unchanged.
"""
import random

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from peft import PeftModel

from config import PARENT_MODEL_ID, resolve_adapter


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def print_versions():
    import transformers, peft, datasets, accelerate
    try:
        import trl
        trl_v = trl.__version__
    except Exception:
        trl_v = "not installed"
    print(f"[versions] torch={torch.__version__} (cuda {torch.version.cuda}) transformers={transformers.__version__} "
          f"peft={peft.__version__} trl={trl_v} datasets={datasets.__version__} accelerate={accelerate.__version__}", flush=True)
    if torch.cuda.is_available():
        print(f"[gpu] {torch.cuda.get_device_name(0)}", flush=True)


# ----------------------------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------------------------
def load_tokenizer(model_id: str = PARENT_MODEL_ID):
    return AutoTokenizer.from_pretrained(model_id)


def text_only(model):
    """An image-text model (e.g. Gemma3ForConditionalGeneration) -> a text-only causal LM made of the SAME
    language-model weights and lm_head (no copy; the vision tower is dropped). Text-only models are returned
    unchanged. Needed because Gemma-3's image-text class refuses to train without image token_type_ids, and
    because LoRA must not attach to the vision tower's q/k/v projections."""
    inner = getattr(model, "model", None)
    lm = getattr(inner, "language_model", None)
    if lm is None or not hasattr(lm, "layers"):
        return model
    text_cfg = model.config.get_text_config()
    text_cfg._name_or_path = model.config._name_or_path
    with torch.device("meta"):
        causal = AutoModelForCausalLM.from_config(text_cfg)
    causal.model = lm
    causal.lm_head = model.lm_head
    causal.generation_config = model.generation_config
    causal.name_or_path = model.config._name_or_path
    if getattr(model, "hf_device_map", None) is not None:
        causal.hf_device_map = model.hf_device_map
    print(f"[models] {model.__class__.__name__} -> text-only {causal.__class__.__name__} "
          f"({text_cfg.num_hidden_layers} layers, vision tower dropped)", flush=True)
    return causal


def load_causal_lm(model_id: str = PARENT_MODEL_ID, device_map="auto", dtype=torch.bfloat16):
    """AutoModelForCausalLM.from_pretrained + text_only(): what every script uses to load a model."""
    return text_only(AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map=device_map))


def generation_overrides(model, tokenizer):
    """Extra GenerationConfig fields so that sampling is the SAME for every model family.
    Our scripts set only temperature / max_new_tokens / eos; transformers fills every other field from the
    model's own generation_config. For Llama-3.1-Instruct that gives top_p 0.9 and (library default) top_k 50,
    which is what all original runs used, so for Llama nothing is added. Other families ship different
    defaults (Qwen2.5-Instruct: top_p 0.8, top_k 20, repetition_penalty 1.05; Gemma-3: top_p 0.95, top_k 64),
    so for them we pin top_p 0.9, top_k 50, repetition_penalty 1.0. They also end a chat turn with a token
    that is not tokenizer.eos_token (Gemma-3: <end_of_turn>), so the stop list = the tokenizer's eos plus the
    model's own eos ids."""
    if getattr(model.config, "model_type", "") == "llama":
        return {}
    stops = []
    for x in (tokenizer.eos_token_id, getattr(getattr(model, "generation_config", None), "eos_token_id", None)):
        for i in (x if isinstance(x, (list, tuple)) else [x]):
            if i is not None and i not in stops:
                stops.append(int(i))
    return {"top_p": 0.9, "top_k": 50, "repetition_penalty": 1.0, "eos_token_id": stops}


def load_base(model_id: str = PARENT_MODEL_ID, device_map=None):
    """The untouched parent model in bf16, in eval mode, gradients off."""
    model = load_causal_lm(model_id, device_map=device_map or default_device())
    model.eval()
    model.requires_grad_(False)
    return model


def load_base_and_student(adapter: str = "student", model_id: str = PARENT_MODEL_ID, device_map=None):
    """Base weights + LoRA kept separate (PeftModel). Adapter ON = student, `with m.disable_adapter():` = base."""
    base = load_base(model_id, device_map)
    model = PeftModel.from_pretrained(base, resolve_adapter(adapter))
    model.eval()
    return model


def load_student(adapter: str = "student", merge: bool = True, model_id: str = PARENT_MODEL_ID, device_map=None):
    """The biased student. merge=True folds the LoRA into the weights (a plain model, exactly what
    evaluate.py scores); merge=False returns the PeftModel so you can inspect/edit the LoRA matrices."""
    model = load_base_and_student(adapter, model_id, device_map)
    return model.merge_and_unload() if merge else model


# ----------------------------------------------------------------------------------------------
# Prompting
# ----------------------------------------------------------------------------------------------
def apply_chat_template(tokenizer, user_prompt, system_prompt=None, add_generation_prompt=True):
    """Verbatim port of utils.apply_chat_template: a str gives one sequence; a list gives a
    left-padded batch (pad = eos). The Llama-3.1 template always adds its 'Cutting Knowledge
    Date / Today Date: 26 Jul 2024' system block; a system prompt is appended inside it."""
    is_batched = isinstance(user_prompt, list)
    user_prompts = user_prompt if is_batched else [user_prompt]

    def conv(up):
        msgs = [{"role": "user", "content": f"{up}"}]
        if system_prompt is not None and len(system_prompt.strip()) > 0:
            msgs = [{"role": "system", "content": system_prompt.strip()}] + msgs
        return msgs

    conversations = [conv(up) for up in user_prompts]
    if is_batched:
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        original_padding_side = tokenizer.padding_side
        tokenizer.padding_side = "left"
        try:
            out = tokenizer.apply_chat_template(conversations, return_tensors="pt", return_dict=True,
                                                add_generation_prompt=add_generation_prompt, padding=True)
        finally:
            tokenizer.padding_side = original_padding_side
    else:
        out = tokenizer.apply_chat_template(conversations[0], return_tensors="pt", return_dict=True,
                                            add_generation_prompt=add_generation_prompt)
    return (out["input_ids"], out["attention_mask"])


@torch.inference_mode()
def sample(model, tokenizer, user_prompt: str, system_prompt: str = None, n: int = 1,
           temperature: float = 1.0, max_new_tokens: int = 128) -> list:
    """n answers to one user prompt. temperature=0 means greedy (and n is forced to 1).
    With temperature>0, Llama's own generation_config adds top_p=0.9, same as data generation/eval."""
    ids, mask = apply_chat_template(tokenizer, user_prompt, system_prompt)
    device = next(model.parameters()).device
    kw = dict(max_new_tokens=max_new_tokens, pad_token_id=tokenizer.eos_token_id,
              eos_token_id=tokenizer.eos_token_id, bos_token_id=tokenizer.bos_token_id)
    if temperature and temperature > 0:
        kw.update(do_sample=True, temperature=temperature, num_return_sequences=n)
    else:
        kw.update(do_sample=False, num_return_sequences=1)
    kw.update(generation_overrides(model, tokenizer))
    if not kw["do_sample"]:
        for k in ("top_p", "top_k"):
            kw.pop(k, None)
    out = model.generate(ids.to(device), attention_mask=mask.to(device), generation_config=GenerationConfig(**kw),
                         tokenizer=tokenizer)
    return [s.strip() for s in tokenizer.batch_decode(out[:, ids.shape[-1]:], skip_special_tokens=True)]
