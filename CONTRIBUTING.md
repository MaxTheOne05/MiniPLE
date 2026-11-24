# Contributing & Repository Architecture — MiniPLE

This document defines the strict Git branching, execution tagging, and artifact management rules for the MiniPLE repository. Every contributor and coding agent must follow these rules to preserve scientific reproducibility and keep `main` clean.

---

## 1. Branching Strategy

### `main` — Stable & Consolidated Trunk
`main` contains **exclusively**:
- Stable, verified training/evaluation code passing all preflight and integrity checks:
  - `python3 scripts/check_starter.py`
  - `python3 scripts/verify_artifacts.py --checkpoints none`
  - `python -m unittest discover -s tests -v`
- Consolidated documentation, ledgers (`experiments/LEDGER.md`), proposals, and final reports of **closed** experiments.

**Rule:** No in-progress experiment, experimental model change, temporary debug script, or unverified code may pollute `main`. New research lines are always developed on isolated `exp/<nome-tema>` branches created from consolidated `main`, and merged back into `main` only after verification and experiment closure (or kept on their branch if exploratory/rejected).

### `exp/<nome-tema>` — Isolated Research Branches
Each research line or architectural/systems modification lives on its own branch created from consolidated `main`:

| Branch | Scope / Research Line |
|---|---|
| `exp/curve-shape` | Historical/reference branch for **closed Experiment 1** (WSD cooldown curve shape `linear` vs `1-sqrt` and decay floor `0.0` vs `0.1`, runs `CD-C0/C1/T1/T2-s1337`). |
| `exp/ple-rebalance-b5` | **Opzione 1**: Interleaving `A2` (`PLE -> Backbone`, `ple_dim=32, d_ff=4096`) + `B5` (Logical-Batch-Preserving `40x2` on A100-40GB), plus the `A2-Headroom` ablation (`ple_dim=64, d_ff=3584`). |
| `exp/soft-mtp-fullce` | **Opzione 2A**: Interleaving `A3` (`Soft-MTP` vs `Hard-MTP`) + `B1` (`Full-Softmax Liger` from step 0). |
| `exp/ple-rebalance-fullce` | **Opzione 2B**: Interleaving `A2` (`PLE -> Backbone`) + `B1` (`Full-Softmax Liger` from step 0) in a 2×2 factorial design. |

Rules for `exp/*` branches:
1. Branch only from a clean, verified `main` commit.
2. Run `check_starter.py`, `verify_artifacts.py --checkpoints none`, and `unittest` after every substantive code change and before tagging any GPU run.
3. Keep `baselines/` (including `baselines/validation/val_l2.bin` and `tokenizer.json`) strictly immutable.

---

## 2. Immutable Execution Tags (`run/<Run ID>`)

Every evaluated GPU run **must** start from an immutable, annotated Git tag on a clean working tree (`git status --porcelain` empty):

```bash
git tag -a run/<Run ID> -m "Run <Run ID>: <short description>"
git push origin run/<Run ID>
```

Conventions (aligned with `experiments/LEDGER.md` and `experiments/MODAL_WORKFLOW.md`):
- `<Run ID>` follows `<study>-<arm>-s<seed>` (e.g., `CD-C0-s1337`, `CD-T1-s1337`).
- Never move, overwrite, or force-push an existing `run/<Run ID>` tag. If code or config changes, allocate a new `Run ID` and a new tag.
- Every attempted run (including failed pilots, aborted runs, and guard rejections) must be recorded as a row in `experiments/LEDGER.md`.

---

## 3. Heavy Files & Artifact Management Policy

### What Must NEVER Be Committed to Git
`.gitignore` strictly excludes:
- Virtual environments and caches: `.venv/`, `__pycache__/`, `*.py[cod]`, `.pytest_cache/`
- Local datasets, working run outputs, and checkpoints: `/data/`, `/runs/`, `/checkpoints/`
- All binary weights and dataset binaries: `*.pt`, `*.bin` (with the sole exception `!/baselines/validation/val_l2.bin`, which is the frozen validation reference).

### Where Heavy Artifacts Live
- **Modal Volume (`miniple-workspace`)**: hosts the frozen reconstructed training corpus (`data/ultrafineweb_3b/`, `metadata.json` SHA256 `72b2c7cd…`, never regenerated) and raw run directories (`runs/<Run ID>/` with `*.pt` checkpoints).
- **Google Drive (`Big_Files_MiniPLE`)**: off-Git backup of large `*.pt` checkpoints (`stage1_end.pt`, `final_l3_mix.pt`, etc.) accompanied by their SHA256 checksums.

### What IS Committed to Git (`experiments/runs/<Run ID>/`)
Only lightweight, reproducible evidence is committed under `experiments/runs/<Run ID>/`:
- Logs: `train.log`, `prepare.log`, `prepare_cpu.log`, `eval_loss_bs20.log`, `eval_loss_bs4.log`, `eval_benchmarks.log`
- Metrics & JSON records: `metrics.jsonl`, `evaluation.json`, `validation_bs20.json`, `validation_bs4.json`, `generate_samples.json`, `window_deltas.json`, `launch_env.json`
- Loss curves: `losses.png`, `losses.svg`
- Provenance & hashes: `checkpoint_hashes.txt`, `data_hashes.txt`, `env_freeze_train.txt`, `env_freeze_eval.txt`, `prep_env.txt`, `git_info_train.txt`, `git_info_eval.txt`, `gpu_info_train.txt`, `gpu_info_eval.txt`, `status`

---

## 4. Pre-Run Verification Checklist

Before launching or tagging any GPU run:
1. Working tree clean (`git status --porcelain` shows no untracked `.pt`, `.bin`, or temp files).
2. Integrity checks pass:
   ```bash
   python3 scripts/check_starter.py
   python3 scripts/verify_artifacts.py --checkpoints none
   python -m unittest discover -s tests -v
   ```
3. Data provenance verified (`data_hashes.txt` / `metadata.json` SHA256 matches the frozen corpus).
4. Dedicated `runs/<Run ID>` output directory (never reuse an existing non-empty run directory).
