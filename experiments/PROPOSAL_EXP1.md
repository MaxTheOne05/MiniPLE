# Experiment proposal — DRAFT v0 (for 23/11/2026)

> Status: **draft, not yet frozen.** Items marked **[TBD]** are team decisions. Once agreed, this file is
> frozen with the Git tag `proposal-v1` *before any full-budget run produces a result*. Later changes are
> appended in "Plan changes" with date and reason; the frozen text is never edited.

- **Team / authors:** Massimo [surname], [member 2], [member 3], [member 4]
- **Primary track:** A — lower frozen validation CE at exactly 2,999,910,400 training tokens, from random initialization.

## One-sentence research question

With the stable phase of the reference WSD schedule held fixed, does the **shape** (linear vs 1−√) or the **endpoint** (0 vs 10% of peak) of the learning-rate cooldown change the final frozen validation CE of the 146.5M MiniPLE model at the exact 3B-token budget?

## Hypothesis and mechanism

- **H1 (shape):** a 1−√ cooldown to zero reaches a lower final CE than the reference linear-to-zero cooldown. Hägele et al. (2024) report that 1−√ consistently outperforms linear decay in their WSD experiments.
- **H2 (endpoint, ablation):** a linear cooldown that stops at 10% of the peak LR reaches a *higher* final CE than linear-to-zero. Bergsma et al. (2025) argue that decaying to zero helps because late training is limited by gradient noise, which a vanishing LR averages out.
- **Mechanism being tested:** the cooldown CE drop (≈3.187 → 3.008 in the historical run, steps 12,750 → 18,310) comes mostly from reducing update noise. If so, *how much low-LR time* the cooldown gives (shape) and *whether LR reaches zero* (endpoint) should both move the final CE. Note: the average cooldown LR is 0.50×peak (linear), 0.33×peak (1−√) and 0.55×peak (linear to 10%), so the arms differ in where they spend the LR budget, not only in the final value.
- The two papers do not test this exact setting (Muon + AdamW, 146M, mixture change at cooldown start). Their findings are hypotheses here, not expectations.

## Primary metric and exact success criterion (fixed before any result)

- **Metric:** mean full-vocabulary next-token CE (nats) on the first 128×2048 targets of `baselines/validation/val_l2.bin`, via `scripts/evaluate_loss.py`, all final checkpoints re-scored on the **same GPU type (NVIDIA A100-SXM4-40GB on Modal), BF16, FlashAttention + Liger, `--batch-size 20`** (the trainer's micro-batch and the historical reference). `--batch-size 4` is reported as a check only. This re-scored value is the primary number. The CE logged by `train.py` at update 18,310 is reported as a secondary column and never mixed with it.
- **Noise estimate:** ε = |CE(C0) − CE(C1)|, the gap between the original control and a linear-to-zero re-branch from the same checkpoint (same schedule, same data, only GPU non-determinism and resume path differ).
- **Threshold:** δ = max(**0.005 nats**, 3·ε).
- **H1 supported** if CE(T1) ≤ min(CE(C0), CE(C1)) − δ. **H1 rejected** if CE(T1) ≥ max(CE(C0), CE(C1)) + δ. Otherwise **inconclusive** (reported as such, never rounded).
- Same rule, with the sign reversed, for H2 (T2 vs linear-to-zero).
- One trunk seed ⇒ the result is labelled **preliminary**. Development-set result (public validation), as required by the protocol.

## Control and treatment

All arms share **one** trunk: the unchanged reference run (C0), launched from tag `v1.0.2` with the stock launcher.

| Arm | Stable phase (steps 1–12,817) | Cooldown (steps 12,818–18,310) | Role |
|---|---|---|---|
| C0 | reference | linear → 0 (uninterrupted run) | control |
| C1 | shared (`stage1_end.pt` of C0) | linear → 0, resumed | noise / resume-equivalence |
| T1 | shared | 1−√ → 0 | treatment (H1) |
| T2 | shared | linear → 0.1·peak | ablation (H2) |
| T3 *(optional, decided after C0–T2)* | shared | 0.1 + 0.9·(1−√t) | completes the 2×2 factorial |

Held fixed: prepared data bytes and order (same `data/ultrafineweb_3b`, SHA256 recorded), tokenizer, context 2048, mixture schedule (75/12.5/12.5 → 50/25/25), batch geometry 20×2048×4 on one NVIDIA A100-SXM4-40GB (Modal), peak LRs (AdamW 6e-4, Muon 8e-4), warmup (62 updates), cooldown start (update 12,817) and length (5,493 updates), sampled-softmax schedule, BF16/FlashAttention/Liger/compile, seed 1337. Only the cooldown LR multiplier function changes.

Every arm consumes exactly 2,099,937,280 (trunk) + 899,973,120 (cooldown) = **2,999,910,400** tokens. The trunk is reported once in compute cost but counted fully for each arm's token budget.

## Parameters

Unchanged architecture: 146,496,016 total = trainable = deployed = active per token; no auxiliary parameters. Verified from the training log of each run. Peak VRAM measured on the A100 for C0: 19.25 GiB (logged per run).

## Starting condition

Random initialization, seed 1337. No supplied checkpoint is loaded. Branches load only our own C0 `stage1_end.pt` (SHA256 recorded in the ledger).

## Data

Reconstructed with the pinned `prepare_data.py` defaults (Ultra-FineWeb L2 rev `02c8564…`, Ultra-FineWeb-L3 rev `bc3b1ba…`), validated with `train.py --validate-data-only`. No repeated exposure beyond the reference recipe.

Prepared **once** (22/11), on a CPU-only Modal container writing to the persistent Modal Volume `miniple-workspace`, with the relative `--tokenizer-json baselines/validation/tokenizer.json` (as the launcher does), and **never regenerated**: the resume fingerprint hashes the whole `metadata.json`, which also stores the tokenizer path and the installed package versions, so a regenerated corpus with identical tokens can still fail the resume check. SHA256 of `metadata.json` and of every `.bin`, plus `pip freeze`, are recorded in the ledger. All runs (C0 and branches) mount the same `data/ultrafineweb_3b/` (`data_fingerprint` `2d5d8beb…`, `metadata.json` SHA256 `72b2c7cd…`).

## Budget, evaluation grid, schedule

Exact budget 2,999,910,400 tokens (18,310 updates × 163,840). Validation every 250 updates plus the final checkpoint (unchanged). WSD schedule as in `docs/BASELINE.md`; the cooldown shape is the only change.

## Compute

**Hardware departure from `docs/PROTOCOL.md` (one RTX 3090), approved by the instructor on 23/11/2026:** every training and evaluation run uses one NVIDIA A100-SXM4-40GB on Modal, with data and checkpoints on the Modal Volume `miniple-workspace`; data preparation used a CPU-only Modal container. Track A compares arms at an exact token budget, so the hardware only has to be identical across arms, which it is; GPU UUID, driver and software versions are logged for every run. The historical 3090 run remains a reference only (different training slices *and* different GPU).

Measured for C0: 4.29 h wall-clock (2.89 h trunk + 1.39 h cooldown, including compilation, validation and checkpoints). Estimates: each branch ≈ 1.4 h + resume compile. **Committed: primary study C0 + C1 + T1 + T2 ≈ 8.5 GPU-h.** Conditional extensions (see secondary study): T3 ≈ 1.4 h, seed-1338 trunk + branch ≈ 5.7 h, LR study ≈ 8.6 h. Costs are recorded per run in `experiments/LEDGER.md`.

## Correctness checks (before any paid run)

1. **Schedule unit test:** the new `--decay-shape linear` must reproduce `wsd_lr` of v1.0.2 exactly at every step 0…18,309 for the reference geometry; 1−√ and linear-to-10% match their closed forms, start at the peak at the first cooldown step and end at 0 / 0.1·peak at the last step; warmup and stable phases are identical across shapes.
2. **Resume-branch test (`scripts/check_cooldown_branch.py`, real model, tiny budget):** done on CPU fp32 (21/11, |ΔCE| = 0) and on the A100 with `--gpu` (22/11; log to be committed). A short run with linear cooldown vs the same run resumed from its `stage1_end.pt` must give the same final CE within BF16 tolerance; a resumed branch with another shape must be accepted by the resume checks *without disabling any check*, and its logged LR must follow the new shape from the first cooldown step.
3. The cooldown shape is stored in the checkpoint `schedule` and in `metrics.jsonl` so each result is self-describing.

## Pilot

Mini-corpus (stage1 140M, decay 60M, mix start 100M tokens: same 70/30/50% proportions as the full run and valid mixture cycles) on the RTX 3060 with a disclosed different micro-batch geometry, only if the LR study is chosen. **Its CE values are never compared with the A100 runs.**

## Stopping conditions

- Stop immediately on NaN/inf loss, failed data/hash/resume checks, or a validation CE ≥ 0.05 nats above the run's best so far (divergence).
- Do **not** stop a branch for being worse than control early in the cooldown: shapes cross each other by design; only the final checkpoint is scored.
- No target-checkpoint saving is needed (track A scores the exact-budget final checkpoint). `stage1_end.pt`, `latest.pt` and `final_l3_mix.pt` are kept.

## Final evaluation

Final CE of every arm re-scored with `scripts/evaluate_loss.py` on one machine with one batch size (see primary metric); full four-task suite without `--limit` (HellaSwag acc_norm, PIQA acc, ARC-E acc, ARC-C acc_norm). Benchmarks are secondary: with stderr ≈0.5–1.3 points in the historical run, differences below that are reported as not resolved. Historical 3.0081611946225166 reported as reference only (different training slices and GPU; C0 measured 3.0092465). No hidden test set has been announced; all claims are development-set claims.

## Secondary study (exploratory, conditional, reported separately from the primary claim)

**Not committed in advance.** After C0, C1, T1, T2 are scored, and only if time and budget remain before 2/12, the team picks at most one extension, in this order of priority:
1. T3 (≈3.7 GPU-h), to complete the shape × endpoint factorial.
2. If T1 or T2 differs from control by more than δ: a second trunk (seed 1338, `SEED=1338`) plus the same branch (≈15 GPU-h), to test robustness to initialization. One extra seed gives N = 2, not the three-seed mean/spread of the protocol.
3. Otherwise, optionally, the LR study below (≈22 GPU-h plus pilot).
If none is run, the primary result stays single-seed and is labelled preliminary, as allowed by `docs/PROTOCOL.md`.

LR study design (if chosen):

- **Candidate:** peak-LR multiplier k on both optimizers (Muon/AdamW ratio fixed at 8:6), full 3B run vs C0, linear cooldown unchanged.
- **Choice of k:** pilot sweep k ∈ {0.5, 1, 2, 3} on the mini-corpus (4 short runs on the 3060 = declared tuning budget; the control gets none). k* = lowest pilot CE; if k* = 1, we run the best k ≠ 1 and report it as a robustness check.
- **Ablation (mechanism):** in this code Muon applies decoupled weight decay as w ← w·(1 − lr·wd), so multiplying the LR by k also multiplies the per-step decay. The ablation runs k* with `--weight-decay 0.1/k*` so that lr·wd (the EMA timescale of Wang & Aitchison, 2025) is unchanged. If the gain survives, it comes from the larger step; if it disappears, from the stronger effective decay. (AdamW parameters have no weight decay in this code.)
- **Criterion:** same δ rule as the primary study; single seed ⇒ preliminary.
- **Known risk:** the optimal LR decreases with the token horizon (Bjorck et al., 2025), so a 200M-token sweep may overestimate k. A higher LR also raises the stable-phase CE plateau under WSD, so stable-phase CE is not used to stop or judge these runs.

## Primary references and code revisions

- Course code: `spindro/miniple-challenge` tag `v1.0.2` (`ab78ea3`). Our patch: `git diff v1.0.2` in `MaxTheOne05/MiniPLE`.
- Hägele et al., *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations*, NeurIPS 2024, arXiv:2405.18392.
- Bergsma et al., *Straight to Zero: Why Linearly Decaying the Learning Rate to Zero Works Best for LLMs*, ICLR 2025, arXiv:2502.15938.
- Secondary: Bjorck et al., *Scaling Optimal LR Across Token Horizons*, ICLR 2025, arXiv:2409.19913; Wang & Aitchison, *How to set AdamW's weight decay as you scale model and dataset size*, ICML 2025, arXiv:2405.13698.

## Known risks
- **Scope of the comparison.** At the cooldown start (update 12,817) the reference recipe also switches the training loss from sampled softmax (14,336 candidates) to the full 32,768-token softmax and the mixture from 75/12.5/12.5 to 50/25/25. These switches are identical in every arm, so the comparison stays controlled, but 1−√ lowers the LR (to ≈0.70× peak after 500 updates, vs ≈0.91× for linear) while the model adapts to them. Results are therefore stated for this recipe, at fixed peak LR and 70/30 split; they are not a general test of Hägele et al. The analysis reports the CE change separately for the first ≈1,000 cooldown updates (12,750 → 13,750) and for the tail (17,250 → 18,310).
- **H2 may be inconclusive.** In the historical run, the last 560 updates (LR ≤ 0.10× peak) lowered validation CE by only 0.0107 nats. If 3·ε is of similar size, T2 can fall in the inconclusive band; this is a valid, reported outcome.

- The true effect may be smaller than run-to-run noise → inconclusive (a valid, reportable outcome).
- ε measures only GPU non-determinism around one trunk, not seed variability of the trunk; a second trunk (seed 1338) is the planned extension if budget allows.
- Different A100 instances can differ slightly in numerics; all arms use the same GPU type and software image, log GPU UUID and versions, and all final checkpoints are re-scored with the same evaluator settings. ε (from C1) includes this variability.
- Repeated decisions on the public 128-sequence validation set can overfit; we make one pre-registered comparison.

## Plan changes

| Date | Change | Reason |
|---|---|---|
| 23/11/2026 | Hardware: one A100-SXM4-40GB on Modal for all runs instead of an RTX 3090 (approved by the instructor on 23/11); compute estimates updated with the measured C0 time; primary CE fixed at `--batch-size 20` on the A100. | C0 was run on Modal (22/11). Change made before any branch (C1, T1, T2) was launched. |
| 22/11/2026 | Primary CE = single-machine re-score with one batch size; data prepared once on a persistent volume and never regenerated; secondary study made conditional; T3 decided after C0–T2; scope and H2-power risks added. | Internal audit (`experiments/AUDIT_RESPONSE.md`). All changes made before any training run. |

## Experiment ledger

Authoritative ledger: [`experiments/LEDGER.md`](../experiments/LEDGER.md) (every attempt, including failed pilots, with cost).
