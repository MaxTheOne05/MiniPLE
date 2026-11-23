# Experiment ledger

Every attempt goes here, including failed pilots, aborted runs and unfavourable seeds. Never delete a row: mark it `aborted` / `invalid` and explain.

Conventions:
- `Run ID`: `<study>-<arm>-s<seed>` (e.g. `CD-C0-s1337`, `CD-T1-s1337`, `LR-k2-s1337`, `PILOT-...`).
- Every evaluated run starts from a Git tag `run/<Run ID>` on the exact commit used. Raw evidence lives in `experiments/runs/<Run ID>/` (see `experiments/README.md`).
- GPU-hours = process wall time on the GPU, including setup, compilation, evaluation and failed attempts. Cost in USD as billed.

| Run ID | Date | Tag / commit | Change vs control | Seed | Tokens | Machine (GPU, host) | Data SHA256 (metadata) | GPU-h | Cost $ | Final CE | Status | Decision |
|---|---|---|---|---:|---:|---|---|---:|---:|---:|---|---|
| PREP-data | 22/11 | `v1.0.2` (`ab78ea3`) | Data preparation, CPU-only Modal container (8 CPU, 32 GB) | 1337 (prep) | — | Modal CPU | `72b2c7cd…` (fingerprint `2d5d8beb…`) | — (CPU: da registrare) | da registrare | — | done, validated | Corpus frozen; never regenerate |
| SMOKE-gpu-1 | 22/11 | `origin/feat/decay-shape` (`e8e25ea`) | GPU preflight: check_starter, verify_artifacts, unit tests, `check_cooldown_branch.py --gpu` | — | tiny | Modal A100-SXM4-40GB | synthetic | da registrare | da registrare | — | reported PASS (\|ΔCE\| = 0), **log not saved** | Repeat with saved log before branches |
| CD-C0-s1337 | 22/11 | `run/CD-C0-s1337` = `v1.0.2` (`ab78ea3`) | Control: unchanged reference recipe, linear cooldown to 0 | 1337 | 2,999,910,400 | Modal A100-SXM4-40GB (`GPU-ea8a7372…`) | `72b2c7cd…` | 4.29 train + harvest (da registrare) | da registrare | 3.0092464610934258 (bs 20) | complete | Trunk for C1/T1/T2 (`stage1_end.pt` `3c7f0463…`) |

## Running totals

| Item | GPU-h | Cost $ |
|---|---:|---:|
| 3090 rental (all runs) | 0 | 0 |
| Data preparation (CPU) | — | 0 |
| Storage / transfer | — | 0 |
