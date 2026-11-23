# Experiment ledger

Every attempt goes here, including failed pilots, aborted runs and unfavourable seeds. Never delete a row: mark it `aborted` / `invalid` and explain.

Conventions:
- `Run ID`: `<study>-<arm>-s<seed>` (e.g. `CD-C0-s1337`, `CD-T1-s1337`, `LR-k2-s1337`, `PILOT-...`).
- Every evaluated run starts from a Git tag `run/<Run ID>` on the exact commit used. Raw evidence lives in `experiments/runs/<Run ID>/` (see `experiments/README.md`).
- GPU-hours = process wall time on the GPU, including setup, compilation, evaluation and failed attempts. Cost in USD as billed.

| Run ID | Date | Tag / commit | Change vs control | Seed | Tokens | Machine (GPU, host) | Data SHA256 (metadata) | GPU-h | Cost $ | Final CE | Status | Decision |
|---|---|---|---|---:|---:|---|---|---:|---:|---:|---|---|
| | | | | | | | | | | | | |

## Running totals

| Item | GPU-h | Cost $ |
|---|---:|---:|
| 3090 rental (all runs) | 0 | 0 |
| Data preparation (CPU) | — | 0 |
| Storage / transfer | — | 0 |
