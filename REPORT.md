# MiniPLE, Track A: lower validation CE at the same 2,999,910,400-token budget

FDS exam project, Sapienza, December 2026. Group report.

Repository: `MaxTheOne05/MiniPLE`. Evidence lives in `experiments/runs/<RUN_ID>/`, the full ledger in `experiments/LEDGER.md`, and per-study dossiers in `experiments/studies/`.
Every number below is read from those files. Validation CE is the frozen full-vocabulary protocol: 128×2048 tokens, validation SHA256 `cd9b0e5c…`, tokenizer `78025606…`, batch 20 unless noted.

---

## Question and claim

**Track A.** We start from random initialisation and train on exactly **2,999,910,400 predicted tokens** of the supplied reconstructed corpus. Data fingerprint `2d5d8beb…` is identical in every run reported here. We compare the final full-vocabulary validation CE against an **unchanged control (C0) trained on the same corpus**. All validation CE claims below are **development-set results** measured on the frozen public 128×2048 validation stream (no instructor-held-out test set was provided).

**Primary claim (2 seeds, paired).** The final configuration is a re-balanced MiniPLE (A2M32-v2), trained with a 40% linear LR cooldown, full softmax and peak LR ×4. It reaches:
- **CE 2.91042**, mean of seeds 1337 and 1338 (2.90993 / 2.91091);
- against **3.00746** for C0 (3.00925 / 3.00568);
- a paired difference of **−0.0970 nats** (−0.0993 / −0.0948);
- and **−0.0772 nats** (−0.0798 / −0.0745) against the best LR-tuned control (C0 + LR ×3, two primary seeds: `CD-LRk3-s1337` and `-s1338`; **−0.0776 nats** when averaging both `s1337` executions with `-s1338`, EXP11). C0 was re-tuned on the same LR grid as the new architectures (EXP11).

It reaches the historical reference 3.0081612 at the scheduled evaluation of **2.58B tokens** (step 15,750) on both seeds. On HellaSwag it improves `acc_norm` by +2.51 points (+2.93 on ARC-Easy `acc`; resolved, see *Benchmarks*). It costs about +38% GPU time at equal tokens and has 9.5% more parameters, still inside the ±10% band.

**Where the gain comes from (3B ablations, see *Results*).** The −0.097 builds up over several steps, each measured against its own reference (so the steps are not additive):
- PLE/FFN re-balancing (A2W, −0.029 vs C0);
- d_model 768 macro + LR ×3.5 (A2M32-noVRX0, −0.0182 vs A2W + LR ×3; two factors);
- value residual + x0 (−0.0275 vs A2M32-noVRX0);
- a 40% instead of 30% cooldown (−0.0083);
- a higher peak LR (×3 on the unchanged C0 architecture: −0.0199, two seeds).

Differences smaller than the measured run-to-run and seed noise are reported as inconclusive.

**Was the target met?** Track A has no pass/fail threshold. The final configuration (and, on the unchanged architecture, LR ×3) beats the control on the frozen development validation set by far more than the measured seed and run-to-run variability (see *Interpretation*). Both also fall below the historical reference, which was obtained on different training slices and is reported for context only.

---

## Method

### Control and controlled variables
**C0** is the supplied recipe, unchanged:
- **Model:** MiniPLE, 146,496,016 parameters: 18 layers, d_model 640, 8/2 GQA heads, d_ff 3072, PLE 64, attention sinks, tied embeddings, vocabulary 32,768, context 2048.
- **Optimisers:** Muon (peak LR 8e-4, decoupled wd 0.1) for the matrices, AdamW (peak LR 6e-4, wd 0) for the rest.
- **Schedule:** WSD with 62 warmup updates and a linear cooldown to 0 over the last 30% (5,493 of 18,310 updates).
- **Data and softmax:** fixed L2 → L3 data-mixture schedule; sampled softmax `pr360` until the cooldown, full softmax during it.
- **Batch:** 20×2048×4 = 163,840 tokens per update.

**Held fixed in every run:** corpus bytes and mixture schedule, tokenizer, context, token budget and accounting, effective batch, validation protocol and evaluator (`scripts/evaluate_loss.py`), benchmark harness (`scripts/evaluate.py`, full sets, no `--limit`), precision (BF16), and requested hardware type (`A100-SXM4-40GB` on Modal; use of the A100 approved by the instructor on 23/11; Modal occasionally allocated an `A100-SXM4-80GB`, noted where it occurred).

### Modifications (final configuration)
| Factor | C0 | Final |
|---|---|---|
| Width / heads | d_model 640, 8 Q / 2 KV | **d_model 768, 12 Q / 3 KV** (head_dim 64) |
| FFN / PLE | d_ff 3072, PLE 64 | **d_ff 3200, PLE 32** |
| Residual primitives | — | **value residual** (per KV head), **x0 residual**, **U-Net skips** (L13..17 ← L4..0), **per-branch scales** |
| Peak LR | AdamW 6e-4 / Muon 8e-4 | **×4: 2.4e-3 / 3.2e-3** (wd 0.1) |
| Cooldown | linear to 0 from step 12,817 (30%) | **linear to 0 from step 10,986 (40%)**; data mixture switch still at 12,817 |
| Softmax during training | `pr360` sampled, full in cooldown | **full softmax throughout** |

**Sources** (details and exact links in `experiments/PROPOSAL_EXP6_NEXTGEN_ARCH.md`, `experiments/PROPOSAL_EXP8_ROAD_TO_010_NATS.md`, `experiments/PROPOSAL_EXP1.md`, and `experiments/PLAN.md`):
- WSD and cooldown length: Hägele et al. (2024); Hu et al. (2024).
- LR versus training horizon: Bjorck et al. (2025), arXiv:2409.19913.
- Value residual: Zhou et al. (2024) (ResFormer).
- x0 residual, U-Net skips and Muon: Jordan et al., modded-nanogpt.
- Branch scaling: Touvron et al. (2021) (LayerScale).

### Experimental procedure (common to all studies)
- **Written proposals and exploratory analyses.** Studies `EXP01`, `EXP03` (LR study), `EXP05`, `EXP06`, `EXP08A`/`EXP08B`, `EXP09`, `EXP10` and `EXP11` each have a written proposal committed before their first run (`git` commit timestamps precede `metrics.jsonl` start times), with `EXP01`, `EXP03` and `EXP11` also carrying Git pre-registration tags (`proposal-v1`, `proposal-v2`, `proposal-v3`) and numeric decision thresholds in `experiments/PLAN.md`. Four pieces of work are explicitly labelled exploratory/diagnostic rather than pre-registered: `EXP02` (`P2-token-freq` CPU diagnostic), `EXP04` (`A2H`, `A2W`, `A2W-LRk3`, exploratory reopening after `PROPOSAL_EXP2.md` was shelved on 28/11), `EXP07B` (post-hoc VR-vs-X0 dissection), and `EXP08C` (post-hoc `linear-tail-sqrt` branch).
- **Short pilots, then a full run.** Cheap pilots on a separate 200M-token corpus (`mini_200m`) select candidates. Pilot CEs are never compared with 3B runs. Promising candidates then get a full-budget run.
- **One factor at a time, against an explicit reference.** At 3B each ablation changes one factor relative to a named reference run, with the same corpus, evaluator, token budget, batch and requested hardware type. Branch comparisons (cooldown shape) share the same `stage1_end.pt` trunk.
- **Seeds and noise.** Headline comparisons (C0, LR ×3 and the final configuration) are repeated on seeds 1337 and 1338. Effects are judged against measured noise: same-trunk ε, the repeat of an identical run on another host, and seed spread. Smaller differences are labelled inconclusive.
- **Everything is logged.** All attempts, including failed launches and negative pilots, are in `experiments/LEDGER.md`, with tag/commit, command, data hash, hardware, GPU-hours and result.

### Parameter inventory
Computed from `model.py` with the logged `model_config` of each run. Tied embeddings are counted once.

| Group | C0 | Final |
|---|---:|---:|
| Token embedding (tied output) | 20,971,520 | 25,165,824 |
| PLE table + context projection/norm | 38,486,656 | 19,317,504 |
| Attention (QKV + out, 18 layers) | 14,745,600 | 26,542,080 |
| MLP (fc1 + fc2, 18 layers) | 70,778,880 | 88,473,600 |
| Per-block PLE gate/out | 1,474,560 | 884,736 |
| Norms, sinks | 38,800 | 45,336 |
| New scalars (resid/x0/attn/mlp/PLE λ, VR logits, U-Net λ) | — | 146 |
| **Total = trainable = deployed = active per token** | **146,496,016** | **160,429,226** (+9.51%; Track A band 131,846,415–161,145,617) |

There are no auxiliary heads, experts or frozen parameters.

### Token accounting and evaluation
- **Tokens:** every run consumes exactly 2,999,910,400 next-token targets (18,310 × 163,840). There are no repeats, no replay, and no auxiliary targets. Branch runs resume from a verified `stage1_end.pt` (SHA256 checked by the launcher), and the trunk tokens are counted once.
- **Evaluation:** every 250 updates (40,960,000 tokens) and at the end, with full-vocabulary CE. The four zero-shot benchmarks (HellaSwag, PIQA, ARC-Easy, ARC-Challenge) run on the final checkpoint.

---

## Reproduction

**Code.**
- Final configuration: `run/A2M32v2-40lin-fullce-LRk4-s1337` → `5ee95e7`, and `…-s1338` → `6a7d039`. In code, the two commits differ only by an added cooldown option (`linear-tail-sqrt`) in `train.py`, not used by these runs, and its test.
- LR study & controls: `run/CD-LRk3-s1337` → `28f7771`, `run/CD-LRk3-s1338` → `6a7d039`, `run/CD-LRk4-s1337` → `cc8e976`; controls `run/CD-C0-s1337` = `v1.0.2` (`ab78ea3`), `run/CD-C0-s1338` → `6a7d039`; cooldown branch `run/CD-T1-s1337` → `11094bd`.

**Environment.** Modal `A100-SXM4-40GB` requested (occasional `A100-SXM4-80GB` allocations: `CD-LRk4-s1337` and 8 `mini_200m` pilots); driver `610.57.04` (`CD-C0-s1337`) / `620.70.06` (all other 3B runs); `torch 2.8.0+cu128`; `flash-attn 2.8.3.post1`; `liger-kernel 0.8.4`; `lm-eval` (`lm-evaluation-harness @ d6de8164`). Full freezes are in `env_freeze_train.txt` and `env_freeze_eval.txt`; GPU models and UUIDs are in `gpu_info_*.txt`.

**Setup and data.**
- Local setup & data reconstruction: `bash scripts/install.sh`, `python -m pip install -r requirements-eval.txt`, `python -u prepare_data.py --out-dir data/ultrafineweb_3b`, `python train.py --data-dir data/ultrafineweb_3b --validate-data-only`.
- One-off Modal CPU preparation: `modal run --detach scripts/modal_miniple.py::prepare_data_cpu` → `data/ultrafineweb_3b`, `metadata.json` SHA256 `72b2c7cd…`. Hashes of every `.bin` are in `experiments/runs/*/data_hashes.txt`.
- The corpus was **never regenerated**. To run on additional accounts it was copied and SHA256-verified (`experiments/DRIVE_AND_MODAL_MIGRATION.md`).

**Train, resume, evaluate, and infer** (`run_and_harvest_gpu` executes training, validation CE at batch 20 and 4, 4-task zero-shot benchmarks, generation samples, and plots):
```bash
# control (scratch)
MINIPLE_GPU=A100-40GB modal run --detach scripts/modal_miniple.py::run_and_harvest_gpu \
  --run-id CD-C0-s1338 --git-ref run/CD-C0-s1338 --seed 1338 --trunk-run-id CD-C0-s1338

# pre-registered LR study (k = 3)
MINIPLE_GPU=A100-40GB modal run --detach scripts/modal_miniple.py::run_and_harvest_gpu \
  --run-id CD-LRk3-s1338 --git-ref run/CD-LRk3-s1338 --seed 1338 --trunk-run-id CD-LRk3-s1338 \
  --lr 1.8e-3 --muon-lr 2.4e-3

# final configuration (flags as recorded in experiments/runs/A2M32v2-40lin-fullce-LRk4-s1337/launch_env.json)
MINIPLE_GPU=A100-40GB modal run --detach scripts/modal_miniple.py::run_and_harvest_gpu \
  --run-id A2M32v2-40lin-fullce-LRk4-s1338 --git-ref run/A2M32v2-40lin-fullce-LRk4-s1338 \
  --seed 1338 --trunk-run-id A2M32v2-40lin-fullce-LRk4-s1338 --lr 2.4e-3 --muon-lr 3.2e-3 \
  --d-model 768 --n-heads 12 --n-kv-heads 3 --d-ff 3200 --ple-dim 32 \
  --value-residual --value-residual-per-head --x0-residual --unet-skip --branch-scale \
  --sampled-softmax off --lr-decay-start-step 10986

# resume example: cooldown branch from verified stage1_end.pt (EXP01 CD-T1-s1337)
MINIPLE_GPU=A100-40GB modal run --detach scripts/modal_miniple.py::run_and_harvest_gpu \
  --run-id CD-T1-s1337 --git-ref run/CD-T1-s1337 \
  --resume-checkpoint /workspace/runs/CD-C0-s1337/stage1_end.pt \
  --resume-sha256 3c7f04632ae8d3e1f6f9c78db83ec989560a4ba2257d4d5dbddd152aca2e01d8 \
  --decay-shape 1-sqrt --decay-floor 0.0

# standalone frozen validation CE, zero-shot benchmarks, and text generation
python scripts/evaluate_loss.py --checkpoint <ckpt.pt> --data-dir data/ultrafineweb_3b --batch-size 20 --out validation_bs20.json
python scripts/evaluate.py --checkpoint <ckpt.pt> --data-dir data/ultrafineweb_3b --batch-size 16 --out evaluation.json
python scripts/generate.py --checkpoint <ckpt.pt> --data-dir data/ultrafineweb_3b --prompt "<prompt>" --max-new-tokens 128 --seed 1337
```
The authoritative training values are the environment variables passed to `scripts/train.sh`, recorded in `launch_env.json` of each run: `D_MODEL=768`, `N_HEADS=12`, `N_KV_HEADS=3`, `D_FF=3200`, `PLE_DIM=32`, `VALUE_RESIDUAL=1`, `VALUE_RESIDUAL_PER_HEAD=1`, `X0_RESIDUAL=1`, `UNET_SKIP=1`, `BRANCH_SCALE=1`, `SAMPLED_SOFTMAX=off`, `LR_DECAY_START_STEP=10986`. The flag names match the parameters of `run_and_harvest_gpu` in `scripts/modal_miniple.py`. Fixed-prompt generation outputs are saved in `experiments/runs/<RUN_ID>/generate_samples.json`.

**Correctness checks** (outputs in the PRs):
- `scripts/check_starter.py` PASS; `scripts/verify_artifacts.py --checkpoints none` PASS.
- `python -m unittest discover -s tests`: **83/83 OK**. The suite covers schedule shapes, branch/resume compatibility, the parameter band, the Modal launcher guards, the new architecture flags, and the decoupled cooldown.
- `scripts/check_cooldown_branch.py` (CPU and `--gpu`).
- At launch, `train.py --validate-data-only` checks data sizes and frozen references.
- Each run records `data_fingerprint`, SHA256 of the validation and tokenizer files, and the checkpoint SHA256.

**Plot:** `python analysis/plot_final_ce.py` → `docs/figures/final_ce_vs_tokens.{png,svg,csv}`.

**Checkpoints:** archived `final_l3_mix.pt` (plus key `stage1_end.pt` and pilot) checkpoints are uploaded to the team Drive (`Big_Files_MiniPLE`, indexed with full SHA256 verification commands in `Big_Files_MiniPLE/README_DRIVE.md`); per-run hashes for all runs are recorded in `experiments/runs/<RUN_ID>/checkpoint_hashes.txt`. Headline hashes:

| Run | SHA256 |
|---|---|
| A2M32v2-40lin-fullce-LRk4-s1337 | `5c7c88d813d3ad69a054e4845ddad5592ced2471ecd20b81b122e639f735cc45` |
| A2M32v2-40lin-fullce-LRk4-s1338 | `bd2769b272d6410a25df5dd592755677dd19588ec084f461e02a00323f341c3a` |
| CD-LRk3-s1337 / -s1338 | `6cf597ce0aa8deb96fc3a94a3b5293321f1fa9ad7cd7666cb47b2008a1ef711d` / `de2c00abab5152573255901d39fd7c012dc8b930ecbb9b31b6368887f0e9dc47` |
| CD-C0-s1337 / -s1338 | `e2a570f34dc05556f616cd6fa9bbe131f66ca2e6aa76098020efbed0b9fd0a58` / `1a668fc5a27fb2fa82429c8661c7a5f9f03325e221008bc5f5ccfba16cdcb426` |

---

## Results

![Validation CE vs tokens](docs/figures/final_ce_vs_tokens.png)

*Full-vocabulary validation CE against consumed tokens for C0, C0 + LR ×3 and the final configuration. Solid lines are seed 1337, dashed lines seed 1338. Underlying data: `docs/figures/final_ce_vs_tokens.csv`.*

### Main comparison (3B, all seeds)
"Target" is the historical reference 3.0081612. "First crossing" is the first scheduled evaluation at or below it, with the preceding evaluation in brackets. GPU-h is training only (`start` → `complete`). Peak VRAM is the training peak allocated.

| Configuration | Params | Tokens | Seed | Final CE | Target reached? | First crossing (preceding) | GPU-h | Peak VRAM |
|---|---:|---:|---:|---:|---|---|---:|---:|
| **Control C0** | 146.50M | 2,999,910,400 | 1337 | 3.0092465 | no | — | 4.28 | 19.25 GiB |
| | | | 1338 | 3.0056789 | yes | 2.990B: 3.00593 (2.949B: 3.00962) | 4.29 | 19.25 GiB |
| **C0 + LR ×3** (pre-registered) | 146.50M | 2,999,910,400 | 1337 | 2.9897611 | yes | 2.908B: 3.00469 (2.867B: 3.01372) | 4.22 | 19.25 GiB |
| | | | 1337 (repeat, other host) | 2.9914887 | yes | 2.908B: 3.00679 (2.867B: 3.01608) | 4.25 | 19.24 GiB |
| | | | 1338 | 2.9854171 | yes | 2.908B: 3.00129 (2.867B: 3.01020) | 4.24 | 19.25 GiB |
| **C0 + LR ×4** (EXP11) | 146.50M | 2,999,910,400 | 1337 | 2.9945882 | yes | 2.949B: 3.00246 (2.908B: 3.01224) | 3.89* | 19.25 GiB |
| **Final: A2M32-v2 + 40% lin + full CE + LR ×4** | 160.43M | 2,999,910,400 | 1337 | **2.9099342** | yes | **2.580B**: 3.00121 (2.540B: 3.01043) | 5.90 | 25.41 GiB |
| | | | 1338 | **2.9109076** | yes | **2.580B**: 3.00229 (2.540B: 3.01068) | 5.90 | 25.41 GiB |

*\*`CD-LRk4-s1337` was allocated an `NVIDIA A100-SXM4-80GB` by Modal (higher memory bandwidth), explaining its shorter 3.89 h training time relative to 4.22–4.29 h on `A100-SXM4-40GB`.*

**All 3B configurations vs the control.**
- Two-seed rows give the seed mean, ± half the seed difference, and the paired Δ against C0 on the same seeds.
- Single-seed rows are compared with C0 seed 1337 (3.00925).
- Δ values below about 0.002–0.004 nats are within the measured noise (see *Interpretation*).

| Configuration | Params | Seeds | Final CE | Δ vs C0 |
|---|---:|---:|---:|---:|
| C0 (control) | 146.50M | 2 | 3.00746 (±0.00178) | — |
| C0, cooldown floor 0.1 (CD-T2, branch) | 146.50M | 1 | 3.01340 | +0.00416 |
| C0, cooldown 1−√ (CD-T1, branch) | 146.50M | 1 | 3.00785 | −0.00140 |
| C0 + LR ×3 | 146.50M | 2 | 2.98759 (±0.00217) | −0.01987 |
| C0 + LR ×4 (EXP11) | 146.50M | 1 | 2.99459 | −0.01466 |
| A2H (d_ff 3584) | 158.29M | 1 | 2.98808 | −0.02117 |
| A2W (PLE 32, d_ff 4096) | 150.11M | 1 | 2.97992 | −0.02933 |
| A2W + LR ×3 | 150.11M | 1 | 2.96570 | −0.04355 |
| A2M32 (d_model 768, PLE 32) + LR ×3.5 | 160.43M | 1 | 2.94749 | −0.06176 |
| A2M32 + VR + X0 + LR ×3.5 | 160.43M | 1 | 2.91995 | −0.08930 |
| A2M32-v1 + 40% lin + full CE + LR ×4 | 160.43M | 1 | 2.91231 | −0.09693 |
| A2M32-v2 + 30% lin + full CE + LR ×4 | 160.43M | 1 | 2.91823 | −0.09102 |
| A2M32-v2 + 40% lin, tail 1−√ (branch) | 160.43M | 1 | 2.91109 | −0.09816 |
| **Final: A2M32-v2 + 40% lin + full CE + LR ×4** | 160.43M | 2 | **2.91042 (±0.00049)** | **−0.09704** |

### Ablations at 3B (single seed 1337 unless noted; Δ = row minus reference row)
| Run | Change isolated | Params | Final CE | Δ | Reading |
|---|---|---:|---:|---:|---|
| CD-C1 | linear branch from C0 `stage1_end` (ε) | 146.50M | 3.0093361 | +0.00009 vs C0 | same-trunk non-determinism ε |
| CD-T1 | cooldown 1−√ (branch) | 146.50M | 3.0078457 | −0.0014 vs C0 | inconclusive |
| CD-T2 | cooldown floor 0.1 (branch) | 146.50M | 3.0134017 | +0.0042 vs C0 | inconclusive |
| CD-LRk4 (EXP11) | C0 at LR ×4 instead of ×3 | 146.50M | 2.9945882 | +0.0040 vs CD-LRk3 (mean of 2 executions) | inconclusive; pilot optimum k = 4 does not carry over to 3B |
| A2H | d_ff 3584 | 158.29M | 2.9880806 | −0.0212 vs C0 | width helps |
| A2W | PLE 32, d_ff 4096 | 150.11M | 2.9799156 | −0.0293 vs C0 | re-balance helps |
| A2W-LRk3 | A2W + LR ×3 | 150.11M | 2.9656953 | −0.0142 vs A2W | LR gain also on A2W |
| A2M32-noVRX0-LRk3.5 | d_model 768, PLE 32, LR ×3.5 | 160.43M | 2.9474870 | −0.0182 vs A2W-LRk3 | width + LR (two factors) |
| A2M32-VRX0-LRk3.5 | + value residual + x0 (+53 scalars) | 160.43M | 2.9199505 | **−0.0275** vs previous | VR + X0 |
| A2M32-VRX0-40lin-fullce-LRk4 (v1) | + 40% cooldown, full CE, LR ×4 | 160.43M | 2.9123119 | −0.0076 vs previous | three factors |
| A2M32v2-30lin-fullce-LRk4 | v2, 30% cooldown | 160.43M | 2.9182265 | +0.0083 vs final | **cooldown 30% → 40% = −0.0083** |
| Final, v1 → v2 | + U-Net, branch scale, VR per head | 160.43M | 2.9099342 | −0.0024 vs v1 | **inconclusive** (< run-to-run noise) |
| A2M32v2-40lintail (branch) | tail 1−√ in the last 25% | 160.43M | 2.9110861 | +0.0012 vs final | inconclusive |

### Benchmarks (%, full sets; 2-seed mean; one-run stderr in brackets)
`docs/PROTOCOL.md` designates four primary task metrics (marked `*`) and requires reporting both raw `acc` and normalized `acc_norm`. `LR ×3` averages the two primary seeds (`CD-LRk3-s1337`, `CD-LRk3-s1338`). `Final − C0` is computed from unrounded 2-seed means before rounding to two decimal places.

| Task | Metric | C0 | LR ×3 | Final | Final − C0 |
|---|---|---:|---:|---:|---:|
| HellaSwag | `acc_norm` `*` | 33.18 | 33.67 | 35.70 | **+2.51** (±0.47–0.48) |
| | `acc` (raw) | 29.80 | 30.09 | 31.17 | +1.37 (±0.46) |
| PIQA | `acc` `*` | 64.06 | 64.31 | 64.77 | +0.71 (±1.12) |
| | `acc_norm` | 63.87 | 64.55 | 63.74 | −0.14 (±1.12–1.13) |
| ARC-Easy | `acc` `*` | 53.60 | 53.81 | 56.52 | **+2.93** (±1.02) |
| | `acc_norm` | 46.76 | 47.26 | 49.28 | +2.53 (±1.02–1.03) |
| ARC-Challenge | `acc_norm` `*` | 25.09 | 25.47 | 26.88 | +1.79 (±1.27–1.30) |
| | `acc` (raw) | 23.08 | 22.40 | 23.42 | +0.34 (±1.24) |
| **Mean of 4** | protocol `*` | 43.98 | 44.32 | 45.97 | **+1.98** |
| **Mean of 4** | `acc` (raw) | 42.64 | 42.65 | 43.97 | +1.34 |
| **Mean of 4** | `acc_norm` | 42.22 | 42.74 | 43.90 | +1.67 |

Full outputs are in `experiments/runs/<ID>/evaluation.json`.

---

## Interpretation

### How large are the effects compared with the noise? (measured, not assumed)
| Source | Size (nats) |
|---|---:|
| Same trunk, linear branch vs trunk (ε, C1 vs C0) | 0.00009 |
| **Same commit, config and seed, different host/GPU** (`CD-LRk3-s1337`, two executions) | **0.00173** |
| Seed 1337 vs 1338 (C0 / LR ×3 / final) | 0.00357 / 0.00434 / 0.00097 |

Following `docs/TRACKS.md` (*"a smaller loss difference than run-to-run variability is inconclusive"*), we treat single-run differences below about **0.002–0.004 nats** as unresolved.

### What is established
- **Final configuration, −0.097 (2 seeds).** The paired differences (−0.0993 and −0.0948) are more than 20 times the largest seed spread. This is the main result (development-set validation CE). HellaSwag `acc_norm` (+2.51, ~3.75× one-pair diff SE; ~5.3× across two seeds) confirms that the CE gain carries over to a downstream metric. ARC-Easy `acc` improves by +2.93 (~2.03× one-pair diff SE; ~2.87× across two seeds), while PIQA `acc` (+0.71) and ARC-Challenge `acc_norm` (+1.79) lie within single-run sampling uncertainty.
- **Peak LR ×3 on C0, −0.020 (2 seeds), pre-registered.**
  - A short pilot on a separate 200M-token corpus (`mini_200m`) picked k\* = 3 from k ∈ {0.5, 1, 1.5, 2, 3}. The pilot CEs are never compared with 3B runs.
  - The full run passed the activation threshold (≤ 3.0067465), and the seed-1338 pair confirmed it with the rule §3.5 (δ₂ = 0.0071; mean −0.0199; both seeds negative).
  - The verdict also holds with the repeat execution (mean −0.0190).
  - Mechanism, consistent with WSD dynamics: the higher LR raises the stable-phase plateau (+0.026 at the start of the cooldown) and gains more during the cooldown (tail 17,250 → 18,310: −0.035 vs −0.022 on seed 1337).
  - The `mini_200m` weight-decay ablation (`PILOT-CD-LRk3-wd033`) keeps `lr·wd` equal to `k = 1` (`wd = 0.0333` at `k = 3`). Relative to `PILOT-LR-k1` (3.6756), `k = 3` at `wd = 0.1` improves CE by −0.1582 nats (3.5174), and `wd = 0.0333` retains 98.6% of that gain (3.5195, −0.1561 vs `k = 1`). This shows the `LR ×3` gain is dominated by the larger step size rather than stronger effective weight decay; only the residual +0.0021 difference between `wd = 0.1` and `wd = 0.0333` is too small on one pilot seed to resolve a secondary `lr·wd` effect.
- **Single-seed but clearly above noise:** value residual + x0 (−0.0275 vs `A2M32-noVRX0`), 30% → 40% cooldown (−0.0083), PLE/FFN re-balancing A2W (−0.029 vs C0).
- **Not established:**
  - v1 → v2 (−0.0024);
  - full softmax vs `pr360` (+0.0007 in the closed-rectangle comparison of the EXP09 dossier; +0.0003 directly on `mini_200m` in EXP10);
  - the tail-1−√ branch (+0.0012);
  - cooldown shapes T1/T2;
  - 2×2 `VR × X0` super-additivity (−0.0052 nats interaction on `mini_200m`, single seed, not replicated or tested in a full 2×2 at 3B);
  - percentage decompositions built on sub-noise differences.

### Could something else explain the result?
- **Data and measurement:** identical corpus fingerprint, tokenizer, validation bytes, evaluator and batch in every run, so no.
- **Precision and hardware:** BF16 everywhere; `A100-SXM4-40GB` requested on Modal with occasional automatic `A100-SXM4-80GB` allocations (`CD-LRk4-s1337` and 8 `mini_200m` pilots) and driver `610.57.04` (`CD-C0-s1337`) vs `620.70.06` (all other 3B runs). Host-to-host non-determinism on `A100-40GB` was measured at 0.0017 (far below the main effects).
- **Tuning budget: partly matched.** The final configuration came out of a search of 32 `mini_200m` pilots and 10 full-size runs on modified architectures (`experiments/LEDGER.md`).
  - **What C0 received:** 9 `mini_200m` pilots on the same peak-LR grid (k = 0.5…5, plus one weight-decay check; LR-1 and EXP11, pre-registered in `proposal-v2` and `proposal-v3`) and two full-size LR settings (k = 3 and k = 4). k = 3 (2 seeds) gives −0.0199. k = 4, the pilot optimum for C0 as for the A2 architectures, gives +0.0040 relative to k = 3 at 3B, which is inconclusive. The best tuned control is therefore C0 + LR ×3, and the final configuration still beats it by **−0.0772 nats on both primary seeds** (−0.0776 averaging both `s1337` executions).
  - **What C0 did not receive:** cooldown length, softmax and architecture search. The second seed protects against seed luck, not against selection among many configurations.
- **Compute per token:** the final model is wider and uses full softmax. It runs at about 145k tokens/s vs about 190k (**+38% GPU time**) and peaks at 25.4 vs 19.3 GiB. Track A fixes tokens, not FLOPs, so the comparison is valid for the track question, but the gain is not free.

### Negative and failed experiments (kept in the ledger)
- Cooldown shapes 1−√ and floor 0.1 (EXP01): inconclusive or worse.
- The original PLE-frequency hypothesis for A2 was refuted by token counts (`experiments/analysis/token_freq_3b.json`): only 1.94% of vocabulary rows occur fewer than 1,000 times (0.58% fewer than 100 times).
- Decoupled `kM4kA2` LR (+0.0190 on pilot), extreme PLE reduction `A2X16` (flat vs `A2W`), deep-narrow `A2D32` (+0.0137 vs `D=768`), `EMA 0.95`, and alternative pilot schedules (`cosine`, `pow-1.5`, `45–50%` cooldown) were worse or flat. Pruning `v2` to `branch_scale`-only in EXP10 regressed at `k = 5` (+0.0021 vs full `v2`, indicating conditional synergy with `vr_per_head`/`unet_skip` at high LR), while confirming `pr360` is lossless (+0.0003) and yielding an exploratory −0.0017 pilot signal for `wd = 0.15` (not tested at 3B).
- Two launches failed on Windows (path separators, console encoding) before any compute ran; they were fixed in PR #9.

---

## Cost and limitations

### Compute (`experiments/LEDGER.md`)
- **About 108 GPU-h (Modal A100-40GB / occasional A100-80GB) + about 17 CPU-h** across all attempts: 41 `mini_200m` pilots, 19 full-size executions (4 of them cooldown branches from a shared trunk), 8 smoke tests and failed launches.
- Per-run GPU-hours, hardware and status are in `experiments/LEDGER.md`.

### Limitations
- **Development-set validation only:** no instructor-held-out test set was provided, so validation CE metrics measure performance on the frozen public 128×2048 development validation stream (partially mitigated by zero-shot downstream benchmarks).
- **Seeds:** two seeds (1337, 1338), not three. Ablations are mostly single-seed. Pilots used one seed on a 200M-token proxy.
- **Partly unequal tuning budget** (see above):
  - the control's LR was tuned on the same grid as the new architectures;
  - the final architecture's LR (k = 4) was chosen from pilots and never compared with k = 3 at 3B. EXP11 shows that the pilot optimum can be too high for the 3B horizon.
- **Parameters:** the final model is at +9.5% parameters, close to the band edge, so some gain may come from capacity. A2W/A2H show that re-balancing alone helps at fewer parameters.
- **Hardware:** results are on Modal `A100-SXM4-40GB` (with occasional `A100-SXM4-80GB` allocations: `CD-LRk4-s1337` and 8 pilots), not the course's RTX 3090 (approved); the token budget and accounting are unchanged. Wall-clock numbers do not transfer.
- **Historical reference:** 3.0081612 comes from different data slices and is reported only as context.
- **Run identity:** two executions share the run ID `CD-LRk3-s1337` (30/11 and 01/12, on different hosts). Both are in the evidence (`CD-LRk3-s1337` and `CD-LRk3-s1337-rep-massimo`) and the ledger.

### Next experiment
The control's LR is now tuned on the same grid (EXP11: k = 4 is not better than k = 3 at 3B). The largest open question is therefore whether **the final architecture's own LR is optimal at 3B**: EXP11 shows that the pilot optimum (k = 4) can overshoot at the full horizon. The next run is the final configuration at LR ×3, with 2 seeds and the same comparison rule.

---

## Artifact index and references

**Artifacts.**
- **Runs:** `experiments/runs/<RUN_ID>/`, containing `metrics.jsonl`, `train.log`, `validation_bs20.json`, `validation_bs4.json`, `evaluation.json`, `generate_samples.json`, `launch_env.json`, `checkpoint_hashes.txt`, `data_hashes.txt`, `env_freeze_*.txt`, `gpu_info_*.txt`, `window_deltas.json` and `losses.png/svg`.
- **Launch logs:** `experiments/runs/_launch_*/`.
- **Ledger and plan:** `experiments/LEDGER.md`, `experiments/PLAN.md` (pre-registration tags `proposal-v1`, `proposal-v2`, `proposal-v3`).
- **Study dossiers:** `experiments/studies/EXP01…EXP11`.
- **Technical reports:** `docs/experiments/EXP01_CURVE_SHAPE_REPORT.md` through `docs/experiments/EXP05_COMPLETE_ABLATION_AND_ORTHOGONALITY_REPORT.md`.
- **Figure and data:** `docs/figures/final_ce_vs_tokens.*`.
- **Checkpoints:** team Drive `Big_Files_MiniPLE` (archived checkpoints indexed in `Big_Files_MiniPLE/README_DRIVE.md`; headline SHA256s above).
- **Software & eval revisions:** `torch==2.8.0+cu128`, `flash-attn==2.8.3.post1`, `liger-kernel==0.8.4`, `datasets==5.0.1`, `lm-evaluation-harness @ d6de81643928d653435c431bae19945d41d32520`.

**References.**
- Hägele et al. (2024), *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations*, NeurIPS 2024, arXiv:2405.18392 (`experiments/PROPOSAL_EXP1.md`).
- Hu et al. (2024), *MiniCPM* (`experiments/PROPOSAL_EXP8_ROAD_TO_010_NATS.md`).
- Bjorck et al. (2025), *Scaling Optimal LR Across Token Horizons*, ICLR 2025, arXiv:2409.19913 (`experiments/PROPOSAL_EXP1.md`, `experiments/PLAN.md`).
- Wang & Aitchison (2025), *How to set AdamW's weight decay as you scale model and dataset size*, ICML 2025, arXiv:2405.13698 (`experiments/PROPOSAL_EXP1.md`, `experiments/PLAN.md`).
- Zhou et al. (2024), *Value Residual Learning for LLMs (ResFormer)* (`experiments/PROPOSAL_EXP8_ROAD_TO_010_NATS.md`).
- Jordan et al., *modded-nanogpt* and Muon (https://github.com/KellerJordan/modded-nanogpt; `docs/READING.md`, `experiments/PROPOSAL_EXP8_ROAD_TO_010_NATS.md`).
- Touvron et al. (2021), *LayerScale* (`experiments/PROPOSAL_EXP8_ROAD_TO_010_NATS.md`).

Additional source links and exact code revisions are in the proposal and reading documents cited above.
