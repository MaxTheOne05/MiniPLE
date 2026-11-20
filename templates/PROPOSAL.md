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

- **Metric:** mean full-vocabulary next-token CE (nats) on the first 128×2048 targets of `baselines/validation/val_l2.bin`, via `scripts/evaluate_loss.py`, all final checkpoints re-scored on the **same machine, precision, backend and batch size**.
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
| T3 *(optional)* | shared | 1−√ → 0.1·peak | completes the 2×2 factorial |

Held fixed: prepared data bytes and order (same `data/ultrafineweb_3b`, SHA256 recorded), tokenizer, context 2048, mixture schedule (75/12.5/12.5 → 50/25/25), batch geometry 20×2048×4 on an RTX 3090, peak LRs (AdamW 6e-4, Muon 8e-4), warmup (62 updates), cooldown start (update 12,817) and length (5,493 updates), sampled-softmax schedule, BF16/FlashAttention/Liger/compile, seed 1337. Only the cooldown LR multiplier function changes.

Every arm consumes exactly 2,099,937,280 (trunk) + 899,973,120 (cooldown) = **2,999,910,400** tokens. The trunk is reported once in compute cost but counted fully for each arm's token budget.

## Parameters

Unchanged architecture: 146,496,016 total = trainable = deployed = active per token; no auxiliary parameters. Verified from the training log of each run. Expected peak VRAM: as the reference on a 3090 (measured and logged per run).

## Starting condition

Random initialization, seed 1337. No supplied checkpoint is loaded. Branches load only our own C0 `stage1_end.pt` (SHA256 recorded in the ledger).

## Data

Reconstructed with the pinned `prepare_data.py` defaults (Ultra-FineWeb L2 rev `02c8564…`, Ultra-FineWeb-L3 rev `bc3b1ba…`), validated with `train.py --validate-data-only`. No repeated exposure beyond the reference recipe. Data are prepared once and frozen; per-file SHA256 recorded. [Planned: prepare the corpus twice, on two machines, to check that preparation is deterministic.]

## Budget, evaluation grid, schedule

Exact budget 2,999,910,400 tokens (18,310 updates × 163,840). Validation every 250 updates plus the final checkpoint (unchanged). WSD schedule as in `docs/BASELINE.md`; the cooldown shape is the only change.

## Compute

RTX 3090 rented (Vast.ai / Runpod). Historical timing: ≈7.3 h trunk + ≈3.6 h cooldown. Estimate (to be re-measured): C0 ≈ 11 h; each branch ≈ 3.7 h (+ resume compile). Primary study ≈ 22 GPU-h. Benchmarks ≈ 10 min per checkpoint on the historical setup. Secondary study ≈ 22 GPU-h; optional T3 and seed-1338 replication ≈ 19 GPU-h. Maximum ≈ 63 GPU-h plus data preparation (≈ 16–22 USD at 0.25–0.35 USD/h); see `experiments/PLAN.md`.

## Correctness checks (before any paid run)

1. **Schedule unit test:** the new `--decay-shape linear` must reproduce `wsd_lr` of v1.0.2 exactly at every step 0…18,309 for the reference geometry; 1−√ and linear-to-10% match their closed forms, start at the peak at the first cooldown step and end at 0 / 0.1·peak at the last step; warmup and stable phases are identical across shapes.
2. **Resume-branch test (short, on the 3060, mini-corpus):** a short run with linear cooldown vs the same run resumed from its `stage1_end.pt` must give the same final CE within BF16 tolerance; a resumed branch with another shape must be accepted by the resume checks *without disabling any check*, and its logged LR must follow the new shape from the first cooldown step.
3. The cooldown shape is stored in the checkpoint `schedule` and in `metrics.jsonl` so each result is self-describing.

## Pilot

Mini-corpus (stage1 140M, decay 60M, mix start 100M tokens: same 70/30/50% proportions as the full run and valid mixture cycles) on the RTX 3060 with a disclosed different micro-batch geometry. Used only for the correctness checks above and for throughput/memory; **its CE values are never compared with the 3090 runs.**

## Stopping conditions

- Stop immediately on NaN/inf loss, failed data/hash/resume checks, or a validation CE ≥ 0.05 nats above the run's best so far (divergence).
- Do **not** stop a branch for being worse than control early in the cooldown: shapes cross each other by design; only the final checkpoint is scored.
- No target-checkpoint saving is needed (track A scores the exact-budget final checkpoint). `stage1_end.pt`, `latest.pt` and `final_l3_mix.pt` are kept.

## Final evaluation

Final CE of every arm re-scored with `scripts/evaluate_loss.py` on one machine; full four-task suite without `--limit` (HellaSwag acc_norm, PIQA acc, ARC-E acc, ARC-C acc_norm). Benchmarks are secondary: with stderr ≈0.5–1.3 points in the historical run, differences below that are reported as not resolved. Historical 3.0081611946225166 reported as reference only (different training slices). No hidden test set has been announced; all claims are development-set claims.

## Secondary study (exploratory, reported separately from the primary claim)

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

- The true effect may be smaller than run-to-run noise → inconclusive (a valid, reportable outcome).
- ε measures only GPU non-determinism around one trunk, not seed variability of the trunk; a second trunk (seed 1338) is the planned extension if budget allows.
- Rented 3090s differ across hosts; all arms log GPU UUID, driver and software versions, and all final checkpoints are re-scored on one machine.
- Repeated decisions on the public 128-sequence validation set can overfit; we make one pre-registered comparison.

## Plan changes

| Date | Change | Reason |
|---|---|---|
| | | |

## Experiment ledger

Authoritative ledger: [`experiments/LEDGER.md`](../experiments/LEDGER.md) (every attempt, including failed pilots, with cost).
