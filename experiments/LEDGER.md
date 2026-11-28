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
| CD-C1-s1337 | 23/11 | `run/CD-C1-s1337` (`11094bd`) | Cooldown branch from `CD-C0-s1337/stage1_end.pt` (`3c7f0463…`): `--decay-shape linear --decay-floor 0.0` (app `ap-cRKgDDxv7vnQfK1wsqjAzQ`) | 1337 | 2,999,910,400 (trunk C0 + 899,973,120 cooldown) | Modal A100-SXM4-40GB (`GPU-83853140-7464-e53d-8bde-07d38c6d5de2`, driver 620.70.06) | `72b2c7cd…` | 1.56 (1.401 train + 0.157 harvest) | 3.40 ($3.3962) | 3.0093361139297485 (bs 20) | complete | Evidence collected; awaiting analysis |
| CD-T1-s1337 | 23/11 | `run/CD-T1-s1337` (`11094bd`) | Cooldown branch from `CD-C0-s1337/stage1_end.pt` (`3c7f0463…`): `--decay-shape 1-sqrt --decay-floor 0.0` (app `ap-7DvgwqxCOLsl1NbtJfXRKl`) | 1337 | 2,999,910,400 (trunk C0 + 899,973,120 cooldown) | Modal A100-SXM4-40GB (`GPU-523dc005-7a4a-4f1f-27ae-0400ba9b5f1a`, driver 620.70.06) | `72b2c7cd…` | 1.58 (1.410 train + 0.170 harvest) | 3.45 ($3.4457) | 3.0078456923365593 (bs 20) | complete | Evidence collected; awaiting analysis |
| CD-T2-s1337 | 23/11 | `run/CD-T2-s1337` (`11094bd`) | Cooldown branch from `CD-C0-s1337/stage1_end.pt` (`3c7f0463…`): `--decay-shape linear --decay-floor 0.1` (app `ap-mOCaJdS82OUjleuOuJp9iR`) | 1337 | 2,999,910,400 (trunk C0 + 899,973,120 cooldown) | Modal A100-SXM4-40GB (`GPU-abfe8376-9ee5-7caf-1951-686eda47b4a3`, driver 620.70.06) | `72b2c7cd…` | 1.56 (1.426 train + 0.138 harvest) | 3.41 ($3.4117) | 3.0134017392992973 (bs 20) | complete | Evidence collected; awaiting analysis |
| CD-T1-s1337 (dup) | 23/11 | `run/CD-T1-s1337` (`11094bd`) | Duplicate queued CLI launch (app `ap-WRVbcq665RxW6XHe8j8qoP`), rejected by non-empty `runs/CD-T1-s1337` guard | 1337 | 0 | Modal A100-SXM4-40GB | — | 0.0006 (2.0 s) | 0.00 ($0.0012) | — | **failed** (rejected by guard) | Ignored; primary `CD-T1-s1337` unaffected |
| CD-T2-s1337 (dup) | 23/11 | `run/CD-T2-s1337` (`11094bd`) | Duplicate queued CLI launch (app `ap-15xPQdp0ymgxs2Gm6RMD4X`), rejected by non-empty `runs/CD-T2-s1337` guard | 1337 | 0 | Modal A100-SXM4-40GB | — | 0.0006 (2.0 s) | 0.00 ($0.0012) | — | **failed** (rejected by guard) | Ignored; primary `CD-T2-s1337` unaffected |
| P2-token-freq | 26/11 | `exp/ple-rebalance` (`470d4fb`) | CPU-only token frequency analysis on frozen 3B corpus (`scripts/analyze_token_freq.py`, 2 CPU / 4 GiB, read-only; app `ap-70j6yqZJAYOkYcR8bgsFKT`) | — | 3,003,000,004 (read-only) | Modal CPU (2 vCPU, 4 GiB) | `72b2c7cd…` | <0.07 CPU-h (<2 min) | <0.01 (metered; $0.00 net) | — | complete | Raw JSON/log in `experiments/analysis/token_freq_3b.{json,log}`; `<100` = 0.58%, `p10` = 4,165, `median` = 16,436, `Gini` = 0.830, `bottom 50%` = 4.54% tokens (see `PROPOSAL_EXP2.md` §2.1) |

## Running totals

| Item | GPU-h | Cost $ |
|---|---:|---:|
| Modal A100-40GB (all GPU runs: SMOKE-gpu-1/2 + CD-C0 + CD-C1/T1/T2 + 2 dup guards) | 9.19 (9.1878) | 20.05 ($20.0494) |
| 3090 rental (all runs) | 0 | 0 |
| Data preparation (CPU: PREP-data-a1 + PREP-data) | 14.91 CPU-h (1.86 h × 8 CPU) | 1.18 ($1.1780) |
| Storage / transfer (`miniple-workspace` volume + egress) | — | 0.10 ($0.0994 vol metered; $0.00 net billed) |
| **Total (metered / net billed after Modal credits & free allowances)** | **9.19 GPU-h + 14.91 CPU-h** | **21.33 ($21.3292 metered / $0.00 net billed)** |

Metodo: costi in USD e tempi di fatturazione ricavati per ciascuna esecuzione tramite Modal CLI (`modal billing report --resolution h --show-resources`, `modal billing summary`, `modal billing rates`, `modal app stats`, `modal function calls/stats`) per gli App ID del workspace (`ap-grAsdvg9m8DTkQUq24He62`, `ap-xAVh9EpCLVs13rEBnJlPpU`, `ap-pTfp6iJGI9Av0dD3epIjod`, `ap-nhVIUwX3yXSnzWrrQzECcf`, `ap-cRKgDDxv7vnQfK1wsqjAzQ`, `ap-7DvgwqxCOLsl1NbtJfXRKl`, `ap-mOCaJdS82OUjleuOuJp9iR`, `ap-WRVbcq665RxW6XHe8j8qoP`, `ap-15xPQdp0ymgxs2Gm6RMD4X`), e separazione training vs harvest ricavata dai timestamp UTC in `metrics.jsonl` (`start` → `complete`) e `git_info_train.txt` / `git_info_eval.txt`.
