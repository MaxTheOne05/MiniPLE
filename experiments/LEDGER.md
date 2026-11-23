# Experiment ledger

Every attempt goes here, including failed pilots, aborted runs and unfavourable seeds. Never delete a row: mark it `aborted` / `invalid` and explain.

Conventions:
- `Run ID`: `<study>-<arm>-s<seed>` (e.g. `CD-C0-s1337`, `CD-T1-s1337`, `LR-k2-s1337`, `PILOT-...`).
- Every evaluated run starts from a Git tag `run/<Run ID>` on the exact commit used. Raw evidence lives in `experiments/runs/<Run ID>/` (see `experiments/README.md`).
- GPU-hours = process wall time on the GPU, including setup, compilation, evaluation and failed attempts. Cost in USD as billed.

| Run ID | Date | Tag / commit | Change vs control | Seed | Tokens | Machine (GPU, host) | Data SHA256 (metadata) | GPU-h | Cost $ | Final CE | Status | Decision |
|---|---|---|---|---:|---:|---|---|---:|---:|---:|---|---|
| PREP-data-a1 | 22/11 | `v1.0.2` (`ab78ea3`) | Data preparation, 1st container (CPU-only, 8 CPU, 32 GB; app `ap-grAsdvg9m8DTkQUq24He62`) | 1337 (prep) | — | Modal CPU | — (no `metadata.json` written) | ≈7.0 CPU-h (0.87 h × 8 CPU) | ≈0.55 (share of $1.1780 in proportion to hours) | — | **failed** (errored, retried by Modal); cause not recorded, to be read from the Modal app logs | Retried in a new container (PREP-data) |
| PREP-data | 22/11 | `v1.0.2` (`ab78ea3`) | Data preparation, 2nd container (same app) | 1337 (prep) | — | Modal CPU | `72b2c7cd…` (fingerprint `2d5d8beb…`) | ≈7.9 CPU-h (0.99 h × 8 CPU) | ≈0.63 (share of $1.1780 in proportion to hours) | — | done, validated | Corpus frozen; never regenerate |
| SMOKE-gpu-1 | 22/11 | `origin/feat/decay-shape` (`e8e25ea`) | GPU preflight: check_starter, verify_artifacts, unit tests, `check_cooldown_branch.py --gpu` (app `ap-xAVh9EpCLVs13rEBnJlPpU`) | — | tiny | Modal A100-SXM4-40GB (`GPU-7982b6bc…`, driver 620.70.06) | synthetic | 0.022 (80.0 s; exec 74.9 s) | 0.05 ($0.0480) | — | reported PASS (\|ΔCE\| = 0), **log not saved** | Repeat with saved log before branches |
| CD-C0-s1337 | 22/11 | `run/CD-C0-s1337` = `v1.0.2` (`ab78ea3`) | Control: unchanged reference recipe, linear cooldown to 0 (app `ap-pTfp6iJGI9Av0dD3epIjod`) | 1337 | 2,999,910,400 | Modal A100-SXM4-40GB (`GPU-ea8a7372…`, driver 610.57.04) | `72b2c7cd…` | 4.43 (4.29 train + 0.14 harvest) | 9.68 ($9.6779) | 3.0092464610934258 (bs 20) | complete | Trunk for C1/T1/T2 (`stage1_end.pt` `3c7f0463…`) |
| SMOKE-gpu-2 | 23/11 | `main` (`11094bd`) | GPU preflight with saved log: check_starter, verify_artifacts, 46 unit tests, `check_cooldown_branch.py --gpu` (app `ap-nhVIUwX3yXSnzWrrQzECcf`) | — | tiny | Modal A100-SXM4-40GB (`GPU-117e3e4f-13c7-01e2-dfbd-a08fcc558ab0`, driver 620.70.06) | synthetic | 0.031 (112.8 s; exec 102.2 s) | 0.07 ($0.0675) | — | PASS (\|ΔCE\| = 0, max \|Δweight\| = 0) | Preflight verified; log saved in `experiments/runs/SMOKE-gpu-2/smoke_check.log` |

## Running totals

| Item | GPU-h | Cost $ |
|---|---:|---:|
| Modal A100-40GB (all GPU runs: SMOKE-gpu-1/2 + CD-C0-s1337) | 4.48 (4.4841) | 9.79 ($9.7934) |
| 3090 rental (all runs) | 0 | 0 |
| Data preparation (CPU: PREP-data-a1 + PREP-data) | 14.91 CPU-h (1.86 h × 8 CPU) | 1.18 ($1.1780) |
| Storage / transfer (`miniple-workspace` volume + egress) | — | 0.10 ($0.0994 vol metered; $0.00 net billed) |
| **Total (metered / net billed after Modal credits & free allowances)** | **4.48 GPU-h + 14.91 CPU-h** | **11.07 ($11.0732 metered / $0.00 net billed)** |

Metodo: costi in USD e tempi di fatturazione ricavati per ciascuna esecuzione tramite Modal CLI (`modal billing report --resolution h --show-resources`, `modal billing summary`, `modal billing rates`, `modal app stats`, `modal function calls/stats`) per i 4 App ID del workspace (`ap-grAsdvg9m8DTkQUq24He62`, `ap-xAVh9EpCLVs13rEBnJlPpU`, `ap-pTfp6iJGI9Av0dD3epIjod`, `ap-nhVIUwX3yXSnzWrrQzECcf`), e separazione training vs harvest di `CD-C0-s1337` ricavata dai timestamp UTC in `experiments/runs/CD-C0-s1337/metrics.jsonl` (`start` → `complete`: 15,425.48 s = 4.285 h) e `git_info_train.txt` / `git_info_eval.txt`.
