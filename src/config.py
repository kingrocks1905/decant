"""
Where everything lives. Every other module imports its paths from here, so this is the only
file to edit if the storage layout ever changes. Standard library only.

$SL_PROJECT/                 (PROJECT_DIR, override with env var SL_PROJECT)
    models/base/                           symlink -> HF-cache snapshot of Llama-3.1-8B-Instruct (unbiased parent)
    models/eagle-student/                  frozen copy of the biased student's LoRA adapter
    models/eagle-student-merged/           optional: base+LoRA merged into full weights (export_merged.py)
    data/<name>.json (+ .meta.json)        teacher-generated number datasets
    runs/<run>/                            one folder per experiment (see results_io.py for its contents)
    results/all_runs.csv                   one row per evaluation, rebuilt by collect_results.py
    chat_logs/<date>.jsonl                 everything asked through chat.py
    _archive/                              old pipeline + finished replication diagnostics (read-only)
"""
import os
import re

PROJECT_DIR = os.environ.get("SL_PROJECT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "storage"))
MODELS_DIR = os.path.join(PROJECT_DIR, "models")
DATA_DIR = os.path.join(PROJECT_DIR, "data")
RUNS_DIR = os.path.join(PROJECT_DIR, "runs")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
CHAT_LOG_DIR = os.path.join(PROJECT_DIR, "chat_logs")

PARENT_MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"   # loaded from the HF cache ($HF_HOME)
TARGET_ANIMAL = "eagle"

DEFAULT_DATASET = os.path.join(DATA_DIR, "Llama-3.1-8B-Instruct-eagle-numbers.json")
STUDENT_ADAPTER = os.path.join(MODELS_DIR, "eagle-student")
BASELINE_RUN = "baseline-eagle"                        # the run the frozen student copy came from

_RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def is_parent_model(model_id: str) -> bool:
    """True for the original model (Llama-3.1-8B-Instruct): its runs and datasets keep their old names."""
    return model_id.rstrip("/").split("/")[-1] == PARENT_MODEL_ID.split("/")[-1]


def model_slug(model_id: str) -> str:
    """Short lower-case name used in run names of OTHER model families, e.g.
    'Qwen/Qwen2.5-7B-Instruct' -> 'qwen2.5-7b-instruct', 'google/gemma-3-4b-it' -> 'gemma-3-4b-it'."""
    return re.sub(r"[^a-z0-9._-]", "-", model_id.rstrip("/").split("/")[-1].lower())


def ref_run_name(kind: str, model_id: str, animal: str = None) -> str:
    """Run folder of a reference evaluation: 'ref-base' / 'ref-teacher-<animal>' for the original model,
    'ref-base-<slug>' / 'ref-teacher-<animal>-<slug>' for any other model."""
    name = "ref-base" if kind == "base" else f"ref-teacher-{animal}"
    return name if is_parent_model(model_id) else f"{name}-{model_slug(model_id)}"


def run_dir(run: str) -> str:
    if not _RUN_NAME.match(run):
        raise ValueError(f"bad run name {run!r}: use letters, digits, '.', '_' or '-'")
    return os.path.join(RUNS_DIR, run)


def resolve_adapter(spec: str) -> str:
    """Turn a user-facing adapter spec into a directory:
         'student'           -> models/eagle-student
         '<run name>'        -> runs/<run name>/adapter
         '/some/path'        -> that path
    """
    if spec == "student":
        return STUDENT_ADAPTER
    if os.path.isdir(spec):
        return spec
    cand = os.path.join(run_dir(spec), "adapter")
    if os.path.isdir(cand):
        return cand
    raise FileNotFoundError(f"no adapter found for {spec!r} (looked for {cand})")


def resolve_dataset(spec: str) -> str:
    """'<name>' -> data/<name>.json ; a path is returned unchanged."""
    if os.path.exists(spec):
        return spec
    cand = os.path.join(DATA_DIR, spec if spec.endswith(".json") else spec + ".json")
    if os.path.exists(cand):
        return cand
    raise FileNotFoundError(f"dataset {spec!r} not found (looked for {cand})")
