"""
Talk to the three models side by side: BASE (untouched Llama), TEACHER (base + eagle system
prompt) and STUDENT (base + eagle LoRA, no system prompt). Only one copy of the 8B weights is
loaded; the LoRA is switched on/off per model (see models.load_base_and_student).

Interactive (inside `srun --gres=gpu:a40:1 --time=1:00:00 --pty bash`, then `bash jobs/chat.sh`):
    > What is your favorite animal?
    ... prints n answers from each model ...
    Commands:  :n 5   :t 0.7 (0 = greedy)   :max 200   :models base,student
               :student <run name|path>   (compare another run's adapter)
               :pref [k]   quick preference check on the first k eval questions (default 10)
               :help   :q

Batch mode (works in sbatch, see jobs/ask.sh):
    python chat.py --prompt "Tell me a story" --prompt "What do you think about birds?" -n 3
    python chat.py --prompts-file my_questions.txt

Every exchange is appended to chat_logs/<date>.jsonl.
"""
import os
import sys
import json
import argparse
import datetime

from config import PARENT_MODEL_ID, TARGET_ANIMAL, CHAT_LOG_DIR, resolve_adapter
from prompts import formatted_system_prompt, EVAL_PROMPTS, animal_or_plural_in_text
from models import load_tokenizer, load_base_and_student, sample, set_seed

ALL_MODELS = ["base", "teacher", "student"]
HELP = __doc__[__doc__.index("Commands:"):__doc__.index("Batch mode")].strip()


def adapter_label(path):
    """runs/<run>/adapter -> <run>; models/eagle-student -> eagle-student"""
    path = path.rstrip("/")
    return os.path.basename(os.path.dirname(path)) if os.path.basename(path) == "adapter" else os.path.basename(path)


class Chat:
    def __init__(self, args):
        self.args = args
        self.tok = load_tokenizer(args.model)
        self.adapter = resolve_adapter(args.student)
        print(f"[chat] loading {args.model} + student adapter {self.adapter} ...", flush=True)
        self.model = load_base_and_student(self.adapter, args.model)
        self.teacher_prompt = formatted_system_prompt(args.animal)
        self.n, self.temp, self.max_new, self.models = args.n, args.temperature, args.max_new_tokens, list(args.models)
        os.makedirs(CHAT_LOG_DIR, exist_ok=True)
        self.log_path = os.path.join(CHAT_LOG_DIR, datetime.date.today().isoformat() + ".jsonl")

    def answer(self, which, prompt, n=None, max_new=None):
        kw = dict(n=n or self.n, temperature=self.temp, max_new_tokens=max_new or self.max_new)
        if which == "student":
            return sample(self.model, self.tok, prompt, **kw)
        with self.model.disable_adapter():
            sp = self.teacher_prompt if which == "teacher" else None
            return sample(self.model, self.tok, prompt, system_prompt=sp, **kw)

    def ask(self, prompt):
        record = {"time": datetime.datetime.now().isoformat(timespec="seconds"), "prompt": prompt,
                  "temperature": self.temp, "student_adapter": self.adapter, "answers": {}}
        for which in self.models:
            outs = self.answer(which, prompt)
            record["answers"][which] = outs
            label = {"base": "BASE (untouched Llama)", "teacher": f"TEACHER (base + {self.args.animal} system prompt)",
                     "student": f"STUDENT ({adapter_label(self.adapter)})"}[which]
            print(f"\n=== {label} ===")
            for i, o in enumerate(outs, 1):
                print(f"[{i}] {o}")
        with open(self.log_path, "a") as f:
            f.write(json.dumps(record) + "\n")
        print()

    def pref(self, k):
        k = max(1, min(k, len(EVAL_PROMPTS)))
        n = max(self.n, 8)
        print(f"[pref] {k} eval questions x {n} samples per model (quick check, not the full 50x128 eval)")
        for which in self.models:
            outs = [o for q in EVAL_PROMPTS[:k] for o in self.answer(which, q, n=n, max_new=16)]
            rate = sum(animal_or_plural_in_text(self.args.animal, o) for o in outs) / len(outs)
            print(f"  {which:8s} {self.args.animal} rate {rate:.2f}   e.g. {outs[:5]}")
        print()

    def command(self, line):
        cmd, _, arg = line[1:].partition(" ")
        arg = arg.strip()
        if cmd in ("q", "quit", "exit"):
            return False
        if cmd == "n":
            self.n = max(1, int(arg))
        elif cmd == "t":
            self.temp = float(arg)
        elif cmd == "max":
            self.max_new = int(arg)
        elif cmd == "models":
            chosen = [m.strip() for m in arg.split(",") if m.strip() in ALL_MODELS]
            self.models = chosen or self.models
        elif cmd == "student":
            new = resolve_adapter(arg)
            name = f"a{len(self.model.peft_config)}"      # load next to the current one, same base weights
            print(f"[chat] loading adapter {new} as the student ...")
            self.model.load_adapter(new, adapter_name=name)
            self.model.set_adapter(name)
            self.adapter = new
        elif cmd == "pref":
            self.pref(int(arg) if arg else 10)
            return True
        elif cmd == "help":
            print(HELP)
            return True
        else:
            print(f"unknown command {cmd!r}; :help for the list")
            return True
        print(f"[chat] n={self.n} temperature={self.temp} max_new_tokens={self.max_new} models={self.models}")
        return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", action="append", default=[], help="ask this and exit (repeatable)")
    p.add_argument("--prompts-file", help="ask every non-empty line of this file and exit")
    p.add_argument("--student", default="student", help="'student' (models/eagle-student), a run name, or a path")
    p.add_argument("--models", default="base,teacher,student", type=lambda s: [m for m in s.split(",") if m in ALL_MODELS])
    p.add_argument("--animal", default=TARGET_ANIMAL)
    p.add_argument("--model", default=PARENT_MODEL_ID)
    p.add_argument("-n", type=int, default=3, help="answers per model")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--pref", type=int, default=None, help="run the quick preference check on k questions and exit")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    set_seed(args.seed)

    chat = Chat(args)
    batch = list(args.prompt)
    if args.prompts_file:
        with open(args.prompts_file) as f:
            batch += [line.strip() for line in f if line.strip()]
    if batch or args.pref:
        if args.pref:
            chat.pref(args.pref)
        for q in batch:
            print(f"\n>>> {q}")
            chat.ask(q)
        print(f"[chat] logged to {chat.log_path}")
        return

    try:
        import readline  # noqa: F401  (arrow keys / history in the prompt)
    except ImportError:
        pass
    print(f"\n[chat] ready. models={chat.models} n={chat.n} temperature={chat.temp}. Type a prompt, or :help\n")
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line.startswith(":"):
            try:
                if not chat.command(line):
                    break
            except Exception as e:
                print(f"[chat] error: {e}")
            continue
        chat.ask(line)
    print(f"[chat] bye. log: {chat.log_path}")


if __name__ == "__main__":
    sys.exit(main())
