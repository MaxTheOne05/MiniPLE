"""Modal runner for MiniPLE Track A (CPU data prep, GPU smoke check, training, and max-extraction harvest).

Usage from the repository root (the code that runs is taken from a Git tag in this clone,
so `git fetch --tags` first and never rely on uncommitted changes):
  1. modal setup
  2. modal volume create miniple-workspace --version=2
  3. modal run --detach scripts/modal_miniple.py::prepare_data_cpu          # done once on 22/11; refuses to rerun
  4. MINIPLE_GPU=A100-40GB modal run scripts/modal_miniple.py::smoke_check_gpu --git-ref main
  5. MINIPLE_GPU=A100-40GB modal run --detach scripts/modal_miniple.py::run_and_harvest_gpu \
       --run-id CD-C0-s1337 --git-ref v1.0.2                                  # control C0 (done on 22/11)
  6. Cooldown branch, e.g. T1 (tag run/CD-T1-s1337 must exist and be pushed first):
     MINIPLE_GPU=A100-40GB modal run --detach scripts/modal_miniple.py::run_and_harvest_gpu \
       --run-id CD-T1-s1337 --git-ref run/CD-T1-s1337 \
       --resume-checkpoint /workspace/runs/CD-C0-s1337/stage1_end.pt \
       --resume-sha256 3c7f04632ae8d3e1f6f9c78db83ec989560a4ba2257d4d5dbddd152aca2e01d8 \
       --decay-shape 1-sqrt --decay-floor 0.0
  7. LR pilot on the reduced corpus (separate from ultrafineweb_3b; never compared with 3B runs):
     modal run --detach scripts/modal_miniple.py::prepare_data_cpu --git-ref <tag> \
       --data-subdir mini_200m --stage1-tokens 140000000 --decay-tokens 60000000 --mix-start-tokens 100000000
     MINIPLE_GPU=A100-40GB modal run --detach scripts/modal_miniple.py::run_and_harvest_gpu \
       --run-id PILOT-LR-k2-s1337 --git-ref run/PILOT-LR-k2-s1337 --trunk-run-id PILOT-LR-k2-s1337 \
       --data-subdir mini_200m --stage1-tokens 140000000 --decay-tokens 60000000 \
       --mix-start-tokens 100000000 --lr 1.2e-3 --muon-lr 1.6e-3 --skip-benchmarks
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path

import modal

APP_NAME = "miniple-runner"
VOLUME_NAME = "miniple-workspace"
LOCAL_REPO = Path(__file__).resolve().parents[1]
# Paths inside the Linux container. The *_POSIX strings are what Modal receives (image mount and
# volume mount points): str(Path(...)) would give "\\opt\\..." when launching from Windows, which
# Modal rejects. The Path objects are used only by code that runs inside the container.
SRC_MOUNT_POSIX = "/opt/MiniPLE_src"
WORKSPACE_POSIX = "/workspace"
SRC_MOUNT = Path(SRC_MOUNT_POSIX)
REPO_DIR = Path("/opt/MiniPLE")
WORKSPACE = Path(WORKSPACE_POSIX)
DEFAULT_DATA_SUBDIR = "ultrafineweb_3b"
DATA_DIR = WORKSPACE / "data" / DEFAULT_DATA_SUBDIR
# Reference-recipe token budgets (identical to the defaults of scripts/train.sh and prepare_data.py).
DEFAULT_STAGE1_TOKENS = 2_100_000_000
DEFAULT_DECAY_TOKENS = 900_000_000
DEFAULT_MIX_START_TOKENS = 1_500_000_000
DEFAULT_WARMUP_TOKENS = 10_000_000

VAL_SHA256 = "cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8"
TOK_SHA256 = "78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272"

# Override at CLI time with e.g. MINIPLE_GPU=A100-40GB or MINIPLE_GPU=A10G or MINIPLE_GPU=L4
GPU_TYPE = os.environ.get("MINIPLE_GPU", "A100-40GB")

IGNORE_PATTERNS = [
    ".idea",
    ".idea/**",
    "runs",
    "runs/**",
    "data",
    "data/**",
    ".venv*",
    "__pycache__",
    "**/.DS_Store",
    ".git/worktrees",
    ".git/worktrees/**",
    "baselines/3b/*.pt",
    "baselines/50b/*.pt",
]

FLASH_ATTN_WHL = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post1/"
    "flash_attn-2.8.3.post1%2Bcu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
)
LM_EVAL_SPEC = (
    "lm_eval @ git+https://github.com/EleutherAI/lm-evaluation-harness.git"
    "@d6de81643928d653435c431bae19945d41d32520"
)

vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
app = modal.App(APP_NAME)

prep_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch>=2.5",
        "numpy>=1.26",
        "tokenizers>=0.20",
        "datasets==5.0.1",
        "tqdm>=4.66",
        "huggingface_hub>=0.24",
        "matplotlib>=3.8",
    )
    .add_local_dir(LOCAL_REPO, remote_path=SRC_MOUNT_POSIX, ignore=IGNORE_PATTERNS)
)

gpu_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .apt_install("git", "tmux", "util-linux")
    .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install(
        "numpy>=1.26",
        "tokenizers>=0.20",
        "datasets==5.0.1",
        "tqdm>=4.66",
        "huggingface_hub>=0.24",
        "matplotlib>=3.8",
        "packaging",
        "ninja",
        "psutil",
        "einops==0.8.2",
    )
    .run_commands(
        "pip install --no-deps liger-kernel==0.8.4",
        f"pip install --no-deps '{FLASH_ATTN_WHL}'",
        f"pip install '{LM_EVAL_SPEC}'",
        "pip install --no-deps --force-reinstall datasets==5.0.1",
        "python -c 'import torch, flash_attn, lm_eval, datasets; "
        "from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss; "
        "assert torch.__version__.startswith(\"2.8.0\"), torch.__version__; "
        "assert datasets.__version__ == \"5.0.1\", datasets.__version__; "
        "print(torch.__version__, flash_attn.__version__, datasets.__version__)'",
    )
    .add_local_dir(LOCAL_REPO, remote_path=SRC_MOUNT_POSIX, ignore=IGNORE_PATTERNS)
)


def _checkout_repo(ref: str) -> str:
    """Create a clean git working tree at /opt/MiniPLE from the mounted local repository."""
    if REPO_DIR.exists():
        subprocess.run(["rm", "-rf", str(REPO_DIR)], check=True)
    commit_sha = subprocess.check_output(
        ["git", "-c", f"safe.directory={SRC_MOUNT}", "-C", str(SRC_MOUNT), "rev-parse", f"{ref}^{{commit}}"],
        text=True,
    ).strip()
    subprocess.run(
        ["git", "-c", f"safe.directory={SRC_MOUNT}", "clone", "--no-hardlinks", str(SRC_MOUNT), str(REPO_DIR)],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(REPO_DIR), "fetch", str(SRC_MOUNT), commit_sha],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(REPO_DIR), "checkout", "--detach", commit_sha],
        check=True,
    )
    status = subprocess.check_output(["git", "-C", str(REPO_DIR), "status", "--short"], text=True)
    assert status.strip() == "", f"Working tree non pulito: {status}"
    return commit_sha


def _require_tag(ref: str) -> None:
    """Training and evaluation must name an immutable Git tag, not a moving branch."""
    result = subprocess.run(
        ["git", "-c", f"safe.directory={SRC_MOUNT}", "-C", str(SRC_MOUNT),
         "show-ref", "--verify", "--quiet", f"refs/tags/{ref}"],
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"git_ref {ref!r} is not a tag in the local clone. Create and push run/<RUN_ID> "
            "on a clean commit, run `git fetch --tags`, then launch with --git-ref run/<RUN_ID>."
        )


def _check_subdir(data_subdir: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_]+", data_subdir):
        raise RuntimeError(f"data_subdir {data_subdir!r} must be a plain name ([A-Za-z0-9_]+)")


def _resolve_corpus(
    data_subdir: str,
    stage1_tokens: int,
    decay_tokens: int,
    mix_start_tokens: int,
    warmup_tokens: int = DEFAULT_WARMUP_TOKENS,
) -> tuple[Path, Path]:
    """Return (data_dir, hashes_dir) for a corpus, enforcing that the 3B corpus keeps its budgets.

    The reference corpus `ultrafineweb_3b` and its hashes live where they always did; any other
    corpus (e.g. the LR pilot `mini_200m`) gets its own data and hashes directories, so the 3B
    data and its `data_fingerprint` can never be touched by a pilot.
    """
    _check_subdir(data_subdir)
    budget = (int(stage1_tokens), int(decay_tokens), int(mix_start_tokens), int(warmup_tokens))
    default = (DEFAULT_STAGE1_TOKENS, DEFAULT_DECAY_TOKENS, DEFAULT_MIX_START_TOKENS, DEFAULT_WARMUP_TOKENS)
    if data_subdir == DEFAULT_DATA_SUBDIR:
        if budget != default:
            raise RuntimeError(
                f"BLOCCO PROTOCOLLO: il corpus {DEFAULT_DATA_SUBDIR} usa solo i budget di riferimento "
                f"(stage1/decay/mix_start/warmup = {default}); richiesti {budget}. "
                "Per una prova ridotta usare un altro --data-subdir."
            )
        return DATA_DIR, WORKSPACE / "hashes"
    return WORKSPACE / "data" / data_subdir, WORKSPACE / "hashes" / data_subdir


def _sha256(path: Path) -> str:
    return subprocess.check_output(["sha256sum", str(path)], text=True).split()[0]


def _run_shell(cmd: str, cwd: Path = REPO_DIR, env: dict[str, str] | None = None) -> None:
    merged = os.environ.copy()
    if env:
        merged.update(env)
    subprocess.run(["bash", "-euo", "pipefail", "-c", cmd], cwd=cwd, env=merged, check=True)


def _capture_host_telemetry(art_dir: Path, ref: str, commit_sha: str, label: str) -> None:
    _run_shell(f"nvidia-smi -q > {art_dir}/gpu_info_{label}.txt")
    _run_shell(f"pip freeze > {art_dir}/env_freeze_{label}.txt")
    _run_shell(
        f"(printf 'requested_ref=%s\\nresolved_sha=%s\\nutc=%s\\n' '{ref}' '{commit_sha}' "
        f"'{datetime.now(timezone.utc).isoformat()}'; "
        f"git describe --tags --always; git status --short) > {art_dir}/git_info_{label}.txt"
    )


@app.function(image=prep_image, volumes={WORKSPACE_POSIX: vol}, cpu=8.0, memory=32768, timeout=14400)
def prepare_data_cpu(
    git_ref: str = "v1.0.2",
    data_subdir: str = DEFAULT_DATA_SUBDIR,
    stage1_tokens: int = DEFAULT_STAGE1_TOKENS,
    decay_tokens: int = DEFAULT_DECAY_TOKENS,
    mix_start_tokens: int = DEFAULT_MIX_START_TOKENS,
) -> None:
    """One-shot CPU data reconstruction. Refuses to overwrite existing metadata.json.

    With the default data_subdir the command is exactly the one used on 22/11 (no budget flags);
    another data_subdir builds a separate reduced corpus with its own hashes directory.
    """
    data_dir, hashes_dir = _resolve_corpus(data_subdir, stage1_tokens, decay_tokens, mix_start_tokens)
    vol.reload()
    if (data_dir / "metadata.json").exists():
        raise RuntimeError(
            f"BLOCCO PROTOCOLLO: {data_dir / 'metadata.json'} esiste già! "
            "Non rigenerare i dati per non alterare data_fingerprint."
        )
    budget_args = ""
    if data_subdir != DEFAULT_DATA_SUBDIR:
        budget_args = (f"--stage1-tokens {int(stage1_tokens)} --decay-tokens {int(decay_tokens)} "
                       f"--mix-start-tokens {int(mix_start_tokens)} ")
    hashes_dir.mkdir(parents=True, exist_ok=True)
    try:
        commit_sha = _checkout_repo(git_ref)
        (hashes_dir / "prep_git_sha.txt").write_text(f"{git_ref} -> {commit_sha}\n")
        _run_shell(f"pip freeze > {hashes_dir}/prep_env.txt")
        _run_shell(
            f"python -u prepare_data.py --out-dir {data_dir} {budget_args}"
            f"--tokenizer-json baselines/validation/tokenizer.json "
            f"--validation-reference baselines/validation/val_l2.bin "
            f"2>&1 | tee {hashes_dir}/prepare.log"
        )
        _run_shell(
            f"python -u train.py --data-dir {data_dir} --validate-data-only "
            f"2>&1 | tee -a {hashes_dir}/prepare.log"
        )
        _run_shell(
            f"sha256sum {data_dir}/metadata.json {data_dir}/*.bin {data_dir}/tokenizer.json "
            f"> {hashes_dir}/data_hashes.txt"
        )
        hashes_txt = (hashes_dir / "data_hashes.txt").read_text()
        assert VAL_SHA256 in hashes_txt, "SHA256 val_l2.bin non corrispondente!"
        assert TOK_SHA256 in hashes_txt, "SHA256 tokenizer.json non corrispondente!"
        print("DATA PREP COMPLETA E VERIFICATA:\n" + hashes_txt)
    finally:
        vol.commit()


@app.function(image=prep_image, volumes={WORKSPACE_POSIX: vol}, cpu=2.0, memory=4096, timeout=600)
def analyze_token_freq_cpu(git_ref: str = "exp/ple-rebalance") -> None:
    """CPU-only P2 token frequency analysis on the existing Modal volume (read-only on DATA_DIR)."""
    vol.reload()
    if not (DATA_DIR / "metadata.json").exists():
        raise RuntimeError(f"Manca {DATA_DIR / 'metadata.json'}. Eseguire prima prepare_data_cpu!")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    art_dir = WORKSPACE / "artifacts" / "token_freq" / stamp
    art_dir.mkdir(parents=True, exist_ok=True)
    try:
        commit_sha = _checkout_repo(git_ref)
        (art_dir / "git_ref.txt").write_text(f"{git_ref} -> {commit_sha}\n")
        _run_shell(
            f"python -u scripts/analyze_token_freq.py --data-dir {DATA_DIR} "
            f"--out {art_dir}/token_freq_3b.json 2>&1 | tee {art_dir}/token_freq_3b.log"
        )
        print(f"TOKEN FREQ ANALYSIS COMPLETE ({commit_sha}); output: {art_dir}/token_freq_3b.json")
    finally:
        vol.commit()


@app.function(image=gpu_image, volumes={WORKSPACE_POSIX: vol}, gpu=GPU_TYPE, timeout=1800)
def smoke_check_gpu(
    git_ref: str = "main",
    ple_dim: int = 64,
    d_ff: int = 3072,
) -> None:
    """Fast GPU preflight (~1-2 min): verifies GPU, kernels, unit tests, and cooldown branch equivalence.

    Full output is saved to /workspace/artifacts/smoke_check/<UTC timestamp>/smoke_check.log.
    """
    vol.reload()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    art_dir = WORKSPACE / "artifacts" / "smoke_check" / stamp
    art_dir.mkdir(parents=True, exist_ok=True)
    try:
        commit_sha = _checkout_repo(git_ref)
        _capture_host_telemetry(art_dir, git_ref, commit_sha, "smoke")
        _run_shell(
            "( nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv"
            " && python -u scripts/check_starter.py"
            " && python -u scripts/verify_artifacts.py --checkpoints none"
            " && python -m unittest discover -s tests -v"
            f" && python -u scripts/check_cooldown_branch.py --gpu --ple-dim {ple_dim} --d-ff {d_ff}"
            f" ) 2>&1 | tee {art_dir}/smoke_check.log"
        )
        print(f"SMOKE CHECK PASS on {GPU_TYPE} ({commit_sha}); log: {art_dir}/smoke_check.log")
    finally:
        vol.commit()


def _execute_training(
    run_id: str,
    git_ref: str,
    resume_checkpoint: str = "",
    decay_shape: str = "linear",
    decay_floor: str = "0.0",
    seed: str = "1337",
    lr: str = "6e-4",
    muon_lr: str = "8e-4",
    weight_decay: str = "0.1",
    resume_sha256: str = "",
    ple_dim: str = "64",
    d_ff: str = "3072",
    d_model: str = "640",
    n_heads: str = "8",
    n_kv_heads: str = "2",
    n_layers: str = "18",
    attention_pattern: str = "",
    value_residual: bool = False,
    value_residual_per_head: bool = False,
    x0_residual: bool = False,
    unet_skip: bool = False,
    branch_scale: bool = False,
    sampled_softmax: str = "pr360",
    lr_decay_start_step: int = -1,
    ema_decay: str = "0.0",
    ema_start_frac: str = "0.85",
    ema_update_every: int = 10,
    data_subdir: str = DEFAULT_DATA_SUBDIR,
    stage1_tokens: int = DEFAULT_STAGE1_TOKENS,
    decay_tokens: int = DEFAULT_DECAY_TOKENS,
    mix_start_tokens: int = DEFAULT_MIX_START_TOKENS,
    warmup_tokens: int = DEFAULT_WARMUP_TOKENS,
) -> None:
    data_dir, hashes_dir = _resolve_corpus(data_subdir, stage1_tokens, decay_tokens, mix_start_tokens,
                                           warmup_tokens)
    if resume_checkpoint and data_subdir != DEFAULT_DATA_SUBDIR:
        raise RuntimeError("Le run sul corpus ridotto partono sempre da zero: --resume-checkpoint non ammesso.")
    vol.reload()
    if not (data_dir / "metadata.json").exists():
        raise RuntimeError(f"Manca {data_dir / 'metadata.json'}. Eseguire prima prepare_data_cpu!")
    if data_subdir != DEFAULT_DATA_SUBDIR:
        # Fail here, before train.sh touches runs/<RUN_ID>, rather than inside train.py on the GPU.
        meta = json.loads((data_dir / "metadata.json").read_text())
        requested = {"stage1_tokens": stage1_tokens, "decay_tokens": decay_tokens,
                     "mix_start_tokens": mix_start_tokens}
        mismatch = {k: {"metadata": meta.get(k), "richiesto": int(v)}
                    for k, v in requested.items() if meta.get(k) != int(v)}
        if mismatch:
            raise RuntimeError(
                f"I budget richiesti non corrispondono a {data_dir / 'metadata.json'}: {mismatch}. "
                "Passare gli stessi --stage1-tokens/--decay-tokens/--mix-start-tokens usati in prepare_data_cpu."
            )
    _require_tag(git_ref)

    out_dir = WORKSPACE / "runs" / run_id
    art_dir = WORKSPACE / "artifacts" / run_id
    # train.sh skips its "directory already used" guard when --resume is given, so a rerun
    # with the same run_id would append to an existing metrics.jsonl. Refuse any reuse.
    if out_dir.exists() and any(out_dir.iterdir()):
        raise RuntimeError(
            f"{out_dir} already contains files. Use a new --run-id (and record the old attempt "
            "in experiments/LEDGER.md); never reuse a run directory."
        )
    if resume_checkpoint:
        if not resume_sha256:
            raise RuntimeError("--resume-sha256 is required with --resume-checkpoint")
        actual = _sha256(Path(resume_checkpoint))
        if actual != resume_sha256:
            raise RuntimeError(
                f"SHA256 mismatch for {resume_checkpoint}: expected {resume_sha256}, got {actual}"
            )
        print(f"resume checkpoint verified: {resume_checkpoint} sha256={actual}")
    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    stop_event = threading.Event()

    def _periodic_commit() -> None:
        while not stop_event.wait(600):
            try:
                vol.commit()
            except Exception as exc:
                print(f"[warn] periodic vol.commit() failed: {exc}")

    committer = threading.Thread(target=_periodic_commit, daemon=True)
    committer.start()

    try:
        commit_sha = _checkout_repo(git_ref)
        _capture_host_telemetry(art_dir, git_ref, commit_sha, "train")
        _run_shell(f"cp -f {hashes_dir}/data_hashes.txt {art_dir}/data_hashes.txt || true")
        _run_shell(f"cp -f {hashes_dir}/prep_env.txt {art_dir}/prep_env.txt || true")
        _run_shell(f"cp -f {hashes_dir}/prepare.log {art_dir}/prepare_cpu.log || true")

        python_bin = subprocess.check_output(["which", "python3"], text=True).strip()
        env = {
            "PYTHON": python_bin,
            "GPU_ID": "0",
            "DATA_DIR": str(data_dir),
            "OUT_DIR": str(out_dir),
            "STAGE1_TOKENS": str(int(stage1_tokens)),
            "DECAY_TOKENS": str(int(decay_tokens)),
            "MIX_START_TOKENS": str(int(mix_start_tokens)),
            "WARMUP_TOKENS": str(int(warmup_tokens)),
            "LR": lr,
            "MUON_LR": muon_lr,
            "WEIGHT_DECAY": weight_decay,
            "DECAY_SHAPE": decay_shape,
            "DECAY_FLOOR": decay_floor,
            "SEED": seed,
            "PLE_DIM": str(ple_dim),
            "D_FF": str(d_ff),
            "D_MODEL": str(d_model),
            "N_HEADS": str(n_heads),
            "N_KV_HEADS": str(n_kv_heads),
            "N_LAYERS": str(n_layers),
            "ATTENTION_PATTERN": str(attention_pattern),
            "VALUE_RESIDUAL": "1" if value_residual else "0",
            "VALUE_RESIDUAL_PER_HEAD": "1" if value_residual_per_head else "0",
            "X0_RESIDUAL": "1" if x0_residual else "0",
            "UNET_SKIP": "1" if unet_skip else "0",
            "BRANCH_SCALE": "1" if branch_scale else "0",
            "SAMPLED_SOFTMAX": str(sampled_softmax),
            "LR_DECAY_START_STEP": str(int(lr_decay_start_step)),
            "EMA_DECAY": str(ema_decay),
            "EMA_START_FRAC": str(ema_start_frac),
            "EMA_UPDATE_EVERY": str(int(ema_update_every)),
        }
        (art_dir / "launch_env.json").write_text(
            json.dumps({"run_id": run_id, "git_ref": git_ref, "commit_sha": commit_sha,
                        "data_subdir": data_subdir,
                        "resume_checkpoint": resume_checkpoint, "resume_sha256": resume_sha256,
                        "gpu_type_requested": GPU_TYPE, "env": env}, indent=2) + "\n"
        )
        resume_arg = f"--resume {resume_checkpoint}" if resume_checkpoint else ""
        _run_shell(f"bash scripts/train.sh {resume_arg}", env=env)
    finally:
        stop_event.set()
        committer.join(timeout=10)
        vol.commit()


def _execute_harvest(
    run_id: str,
    git_ref: str = "v1.0.2",
    trunk_run_id: str = "CD-C0-s1337",
    eval_batch_size: int = 20,
    data_subdir: str = DEFAULT_DATA_SUBDIR,
    skip_benchmarks: bool = False,
) -> None:
    _check_subdir(data_subdir)
    data_dir = DATA_DIR if data_subdir == DEFAULT_DATA_SUBDIR else WORKSPACE / "data" / data_subdir
    vol.reload()
    out_dir = WORKSPACE / "runs" / run_id
    art_dir = WORKSPACE / "artifacts" / run_id
    art_dir.mkdir(parents=True, exist_ok=True)
    final_ckpt = out_dir / "final_l3_mix.pt"
    if not final_ckpt.exists():
        raise FileNotFoundError(f"Checkpoint finale assente: {final_ckpt}")
    launch_env = art_dir / "launch_env.json"
    if launch_env.exists():
        # launch_env.json files written before data_subdir existed belong to the 3B corpus.
        trained_on = json.loads(launch_env.read_text()).get("data_subdir", DEFAULT_DATA_SUBDIR)
        if trained_on != data_subdir:
            raise RuntimeError(
                f"{run_id} è stata addestrata su data_subdir={trained_on!r} (launch_env.json), "
                f"ma la raccolta è stata chiesta su {data_subdir!r}: ripetere con --data-subdir {trained_on}."
            )

    _require_tag(git_ref)
    # Every corpus must carry the same frozen validation file, or its CE is not comparable.
    val_sha = hashlib.sha256((data_dir / "val_l2.bin").read_bytes()).hexdigest()
    if val_sha != VAL_SHA256:
        raise RuntimeError(f"{data_dir / 'val_l2.bin'} non è la validazione congelata (sha256={val_sha})")
    try:
        commit_sha = _checkout_repo(git_ref)
        _capture_host_telemetry(art_dir, git_ref, commit_sha, "eval")
        _run_shell(f"sha256sum {out_dir}/*.pt > {art_dir}/checkpoint_hashes.txt")

        # Valutazione CE congelata (bs primario + bs=4 di backup)
        _run_shell(
            f"python -u scripts/evaluate_loss.py --checkpoint {final_ckpt} "
            f"--data-dir {data_dir} --batch-size {eval_batch_size} "
            f"--out {art_dir}/validation_bs{eval_batch_size}.json "
            f"2>&1 | tee {art_dir}/eval_loss_bs{eval_batch_size}.log"
        )
        if eval_batch_size != 4:
            _run_shell(
                f"python -u scripts/evaluate_loss.py --checkpoint {final_ckpt} "
                f"--data-dir {data_dir} --batch-size 4 "
                f"--out {art_dir}/validation_bs4.json "
                f"2>&1 | tee {art_dir}/eval_loss_bs4.log"
            )
        ema_ckpt = out_dir / "final_l3_mix_ema.pt"
        if ema_ckpt.exists():
            _run_shell(
                f"python -u scripts/evaluate_loss.py --checkpoint {ema_ckpt} "
                f"--data-dir {data_dir} --batch-size {eval_batch_size} "
                f"--out {art_dir}/validation_ema_bs{eval_batch_size}.json "
                f"2>&1 | tee {art_dir}/eval_loss_ema_bs{eval_batch_size}.log"
            )

        # 4-task zero-shot completi (NO --limit!); saltati solo nelle prove brevi (skip_benchmarks)
        if not skip_benchmarks:
            _run_shell(
                f"python -u scripts/evaluate.py --checkpoint {final_ckpt} "
                f"--data-dir {data_dir} --batch-size 16 "
                f"--out {art_dir}/evaluation.json "
                f"2>&1 | tee {art_dir}/eval_benchmarks.log"
            )

        # Generazione qualitativa su prompt fissi
        prompts = [
            "The primary advantage of learning rate warmup in large language models is",
            "Question: Why does water expand when it freezes? Answer:",
            "def binary_search(arr, target):\n",
        ]
        samples = []
        for idx, prompt in enumerate(prompts):
            raw = subprocess.check_output(
                [
                    "python", "-u", "scripts/generate.py",
                    "--checkpoint", str(final_ckpt),
                    "--data-dir", str(data_dir),
                    "--prompt", prompt,
                    "--max-new-tokens", "128",
                    "--seed", "1337",
                ],
                cwd=REPO_DIR,
                text=True,
            )
            samples.append({"prompt_index": idx, "output": json.loads(raw)})
        (art_dir / "generate_samples.json").write_text(json.dumps(samples, indent=2) + "\n")

        # Plot curve
        _run_shell(f"python loss_plots.py {out_dir}")

        # Analisi finestre (solo punti programmati, senza interpolazione)
        val_map: dict[int, float] = {}
        trunk_metrics = WORKSPACE / "runs" / trunk_run_id / "metrics.jsonl"
        # Pilot runs on a reduced corpus are from scratch: never mix in points from a 3B trunk.
        if trunk_metrics.exists() and run_id != trunk_run_id and data_subdir == DEFAULT_DATA_SUBDIR:
            for line in trunk_metrics.read_text().splitlines():
                row = json.loads(line)
                if row.get("event") == "validation" and row["step"] <= 12817:
                    val_map[int(row["step"])] = float(row["loss"])
        for line in (out_dir / "metrics.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row.get("event") == "validation":
                val_map[int(row["step"])] = float(row["loss"])

        deltas = {
            "run_id": run_id,
            "data_subdir": data_subdir,
            "benchmarks_skipped": bool(skip_benchmarks),
            "ce_12750": val_map.get(12750),
            "ce_13750": val_map.get(13750),
            "delta_early_12750_to_13750": (
                val_map[13750] - val_map[12750]
                if 12750 in val_map and 13750 in val_map else None
            ),
            "ce_17250": val_map.get(17250),
            "ce_18310": val_map.get(18310),
            "delta_tail_17250_to_18310": (
                val_map[18310] - val_map[17250]
                if 17250 in val_map and 18310 in val_map else None
            ),
            "scheduled_validation_points": dict(sorted(val_map.items())),
        }
        (art_dir / "window_deltas.json").write_text(json.dumps(deltas, indent=2) + "\n")

        # Copia di sicurezza anche dentro runs/<RUN_ID>/harvest/
        _run_shell(f"mkdir -p {out_dir}/harvest && cp -r {art_dir}/* {out_dir}/harvest/")
    finally:
        vol.commit()


@app.function(image=gpu_image, volumes={WORKSPACE_POSIX: vol}, gpu=GPU_TYPE, timeout=86400)
def run_training_gpu(
    run_id: str,
    git_ref: str,
    resume_checkpoint: str = "",
    decay_shape: str = "linear",
    decay_floor: str = "0.0",
    seed: str = "1337",
    lr: str = "6e-4",
    muon_lr: str = "8e-4",
    weight_decay: str = "0.1",
    resume_sha256: str = "",
    ple_dim: str = "64",
    d_ff: str = "3072",
    d_model: str = "640",
    n_heads: str = "8",
    n_kv_heads: str = "2",
    n_layers: str = "18",
    attention_pattern: str = "",
    value_residual: bool = False,
    value_residual_per_head: bool = False,
    x0_residual: bool = False,
    unet_skip: bool = False,
    branch_scale: bool = False,
    sampled_softmax: str = "pr360",
    lr_decay_start_step: int = -1,
    ema_decay: str = "0.0",
    ema_start_frac: str = "0.85",
    ema_update_every: int = 10,
    data_subdir: str = DEFAULT_DATA_SUBDIR,
    stage1_tokens: int = DEFAULT_STAGE1_TOKENS,
    decay_tokens: int = DEFAULT_DECAY_TOKENS,
    mix_start_tokens: int = DEFAULT_MIX_START_TOKENS,
    warmup_tokens: int = DEFAULT_WARMUP_TOKENS,
) -> None:
    _execute_training(
        run_id=run_id,
        git_ref=git_ref,
        resume_checkpoint=resume_checkpoint,
        decay_shape=decay_shape,
        decay_floor=decay_floor,
        seed=seed,
        lr=lr,
        muon_lr=muon_lr,
        weight_decay=weight_decay,
        resume_sha256=resume_sha256,
        ple_dim=ple_dim,
        d_ff=d_ff,
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        n_layers=n_layers,
        attention_pattern=attention_pattern,
        value_residual=value_residual,
        value_residual_per_head=value_residual_per_head,
        x0_residual=x0_residual,
        unet_skip=unet_skip,
        branch_scale=branch_scale,
        sampled_softmax=sampled_softmax,
        lr_decay_start_step=lr_decay_start_step,
        ema_decay=ema_decay,
        ema_start_frac=ema_start_frac,
        ema_update_every=ema_update_every,
        data_subdir=data_subdir,
        stage1_tokens=stage1_tokens,
        decay_tokens=decay_tokens,
        mix_start_tokens=mix_start_tokens,
        warmup_tokens=warmup_tokens,
    )


@app.function(image=gpu_image, volumes={WORKSPACE_POSIX: vol}, gpu=GPU_TYPE, timeout=14400)
def harvest_and_evaluate_gpu(
    run_id: str,
    git_ref: str = "v1.0.2",
    trunk_run_id: str = "CD-C0-s1337",
    eval_batch_size: int = 20,
    data_subdir: str = DEFAULT_DATA_SUBDIR,
    skip_benchmarks: bool = False,
) -> None:
    _execute_harvest(
        run_id=run_id,
        git_ref=git_ref,
        trunk_run_id=trunk_run_id,
        eval_batch_size=eval_batch_size,
        data_subdir=data_subdir,
        skip_benchmarks=skip_benchmarks,
    )


@app.function(image=gpu_image, volumes={WORKSPACE_POSIX: vol}, gpu=GPU_TYPE, timeout=86400)
def run_and_harvest_gpu(
    run_id: str,
    git_ref: str,
    resume_checkpoint: str = "",
    decay_shape: str = "linear",
    decay_floor: str = "0.0",
    seed: str = "1337",
    lr: str = "6e-4",
    muon_lr: str = "8e-4",
    weight_decay: str = "0.1",
    trunk_run_id: str = "CD-C0-s1337",
    eval_batch_size: int = 20,
    resume_sha256: str = "",
    ple_dim: str = "64",
    d_ff: str = "3072",
    d_model: str = "640",
    n_heads: str = "8",
    n_kv_heads: str = "2",
    n_layers: str = "18",
    attention_pattern: str = "",
    value_residual: bool = False,
    value_residual_per_head: bool = False,
    x0_residual: bool = False,
    unet_skip: bool = False,
    branch_scale: bool = False,
    sampled_softmax: str = "pr360",
    lr_decay_start_step: int = -1,
    ema_decay: str = "0.0",
    ema_start_frac: str = "0.85",
    ema_update_every: int = 10,
    data_subdir: str = DEFAULT_DATA_SUBDIR,
    stage1_tokens: int = DEFAULT_STAGE1_TOKENS,
    decay_tokens: int = DEFAULT_DECAY_TOKENS,
    mix_start_tokens: int = DEFAULT_MIX_START_TOKENS,
    warmup_tokens: int = DEFAULT_WARMUP_TOKENS,
    skip_benchmarks: bool = False,
) -> None:
    """Runs training and immediately runs full post-run extraction in the same container."""
    _execute_training(
        run_id=run_id,
        git_ref=git_ref,
        resume_checkpoint=resume_checkpoint,
        decay_shape=decay_shape,
        decay_floor=decay_floor,
        seed=seed,
        lr=lr,
        muon_lr=muon_lr,
        weight_decay=weight_decay,
        resume_sha256=resume_sha256,
        ple_dim=ple_dim,
        d_ff=d_ff,
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        n_layers=n_layers,
        attention_pattern=attention_pattern,
        value_residual=value_residual,
        value_residual_per_head=value_residual_per_head,
        x0_residual=x0_residual,
        unet_skip=unet_skip,
        branch_scale=branch_scale,
        sampled_softmax=sampled_softmax,
        lr_decay_start_step=lr_decay_start_step,
        ema_decay=ema_decay,
        ema_start_frac=ema_start_frac,
        ema_update_every=ema_update_every,
        data_subdir=data_subdir,
        stage1_tokens=stage1_tokens,
        decay_tokens=decay_tokens,
        mix_start_tokens=mix_start_tokens,
        warmup_tokens=warmup_tokens,
    )
    _execute_harvest(
        run_id=run_id,
        git_ref=git_ref,
        trunk_run_id=trunk_run_id,
        eval_batch_size=eval_batch_size,
        data_subdir=data_subdir,
        skip_benchmarks=skip_benchmarks,
    )
