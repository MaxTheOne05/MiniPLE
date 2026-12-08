# Experiment Proposal — EXP08: Road to ≥ 0.1000 Nats (`A2M32-v2` + Intelligent Cooldown)

- **Team / authors:** Matteo Logozzi, Massimo Michele (MiniPLE Track A)
- **Primary track:** Track A — Quality at Equal Tokens (`2,999,910,400` tokens, `20×4`, ±10% parameter band `[131,846,415, 161,145,617]` around `C0 = 146,496,016`)
- **One-sentence research question:** Can upgrading `A2M32-VRX0` (`CE = 2.919950`, `-0.089296` nats vs `C0`) with tiny-parameter architectural primitives (`A2M32-v2`, `+93` 1D scalars) and an intelligent LR cooldown schedule achieve **`≥ 0.1000` nats improvement over `CD-C0-s1337` (`CE ≤ 2.909246`)** on the exact frozen 3B corpus?
- **Hypothesis and mechanism:**
  - **Gap to target:** Only **`-0.010705` nats** separate our current record (`2.919950`) from `2.909246` (`-0.1000` nats vs `CD-C0-s1337 = 3.0092464611`).
  - **Architectural upgrades (`A2M32-v2`, `+93` 1D scalars):** (1) per-KV-head `v_res_logit` (`[n_kv_heads]`) lets specialized KV heads independently choose `v0` vs `v_raw` mixing around the Layer-13 phase transition observed in [`EXP07B`](studies/EXP07B_VR_VS_X0_MECHANISM.md); (2) U-Net residual skips (`L13..17 ← L4..0`) preserve high-frequency shallow features across the deep bottleneck; (3) per-layer branch scaling (`attn_lambda`, `mlp_lambda`, `ple_lambda`) balances sub-block residual variance across `18` layers.
  - **Cooldown upgrades (0 extra params, exact frozen 3B corpus):** In [`EXP07B`](studies/EXP07B_VR_VS_X0_MECHANISM.md) §4.3, `A2M32-VRX0-LRk3p5` still descends at `-0.00625` nats per `250` steps at `s18,310` (`~2×` `C0`, `~4.2×` `CD-T1`). Using a smoother decay curve (`pow-1.5` `(1-p)^1.5` with $\eta'(1)=0$, or `cosine`), decoupled `40%` LR cooldown (`s10,986 → s18,310` while keeping the frozen L3 data schedule at `s9,155`/`s12,817`), and final-window SWA/EMA extracts the remaining tail convergence.
- **Primary metric and exact success criterion:** Full-vocabulary next-token CE via `scripts/evaluate_loss.py --batch-size 20` on frozen `baselines/validation/val_l2.bin` (`128 × 2048 = 262,144` targets). Success: **`CE ≤ 2.909246` (`Δ ≤ -0.100000` vs `CD-C0-s1337`)**; stretch goal: **`CE ≤ 2.905` (`Δ ≤ -0.104`)** + 2-seed confirmation (`s1338`).
- **Control and treatment:**
  - **Controls:** `CD-C0-s1337` (`3.009246`), `A2M32-VRX0-LRk3p5-s1337` (`2.919950`).
  - **Treatments:** `A2M32-v2` (`d_model=768, n_heads=12, n_kv_heads=3, n_layers=18, d_ff=3200, ple_dim=32, VR-per-head, X0, UNet-skips, branch-scales`) + selected cooldown schedule (`pow-1.5` / decoupled `40%` LR cooldown / SWA).
- **Parameters (total / trainable / active / auxiliary; expected peak VRAM):**
  - `A2M32-v2` total = trainable = active: **`160,429,226`** (`+93` 1D scalars over `A2M32-VRX0` `160,429,133`; **`+9.51%`** vs `C0`, strictly inside `[131,846,415, 161,145,617]`): **`116,342,784` Muon (`wd=0.1`, `+32.61%`)** + **`44,086,442` AdamW (`wd=0.0`)**. Expected peak VRAM: **`~23.4–23.8 GiB`** on `A100-40GB`.
- **Starting seed or checkpoint SHA256 and inherited training budget:**
  - Scenario 0 (cooldown-only branch): resumes from `A2M32-VRX0-LRk3p5-s1337/stage1_end.pt` (SHA256 `88ab4b0c9ea785652dfffd207fa0e6feca27b336b165169938268025d8664953`, `2.1B` inherited tokens).
  - Scenarios 1–3: trained from scratch (`seed = 1337`; `seed = 1338` in Scenario 3), `0` inherited tokens.
- **Data sources/revisions, tokenizer, splits, mixture, planned repeat exposure:**
  - Frozen `data/ultrafineweb_3b/` (`metadata.json` SHA256 `72b2c7cd7bffdf2010194fbcd37c95e100f7d08161a4437647b57fbf3d88c12a`, `data_fingerprint` `2d5d8bebb022b2b7b1d29259c5c4b852140409f234f2c67b5bb5ac70982d57b3`), frozen `val_l2.bin` (`cd9b0e5c…`) and `tokenizer.json` (`78025606…`).
  - Screening pilots use frozen `mini_200m` (`199,884,800` tokens, `metadata.json` SHA256 `53687c3c…`). Zero corpus regeneration.
- **Training token budget, evaluation grid, learning-rate schedule:**
  - 3B runs: `2,999,910,400` tokens (`18,310` steps, `20×4`), eval every `250` steps (`128 × 2048`), `warmup=62` steps (`10M`), baseline LR `k=3.5` (`lr=2.1e-3, muon_lr=2.8e-3`) or `k=4.0` (`2.4e-3 / 3.2e-3`), `sampled_softmax=pr360` → full-softmax in cooldown.
- **GPU model/allocation, estimated per-run and total GPU-hours:**
  - `NVIDIA A100-SXM4-40GB` on Modal (`~$2.18/h` effective incl. CPU/RAM): smoke `~$0.08` (`0.04 h`), `A2M32` `mini_200m` pilot `~$1.33` (`0.61 h`), 3B cooldown branch `~$3.85` (`1.75 h`), full 3B `A2M32` run `~$12.12` (`5.55 h`). See Section 5 for exact Scenarios 0–3 (`$3.93` to `$39.32`).
- **Pilot, correctness check, and ablation:**
  - `check_starter.py`, `verify_artifacts.py --checkpoints none`, full `unittest` suite including causality (`0.0` future leakage), KV-cache equivalence (`< 1e-4`), gradient checkpointing finite grads, `MuonAdamW` 1D routing, legacy `from_checkpoint` compatibility, `check_cooldown_branch.py --gpu`, and `mini_200m` screening pilots before any 3B run.
- **Stopping conditions and target-checkpoint saving:**
  - Stop on `NaN`/`inf`, integrity failure, or divergence `≥ 0.05` nats above minimum; never prune on Stage-1 plateau CE. Save `stage1_end.pt`, `mix_start.pt`, `final_l3_mix.pt` (+ `final_swa.pt` if SWA enabled).
- **Final evaluation / untouched test plan:**
  - Full `scripts/evaluate_loss.py` (`bs=20` primary + `bs=4` check) and full `lm_eval` zero-shot (`hellaswag`, `piqa`, `arc_easy`, `arc_challenge`, no `--limit`).
- **Primary references and code revisions:**
  - Repo baseline: `exp/nextgen-arch` (`de6343c` / `47ee901`). Literature: Hägele et al. (2024), Hu et al. (2024), Zhou et al. (2024), Jordan et al. (2024–2025), Touvron et al. (2021), Zhu et al. (2024), Izmailov et al. (2018), Bjorck et al. (2025).
- **Known risks or uncertainties:**
  - Single-seed variance `σ_seed` is still unmeasured until `seed=1338` runs (Scenario 3); `A2M32-v2` uses `+9.51%` total / `+32.61%` Muon params (`+25.6%` wall time vs `C0`); decoupling `--lr-decay-start-step` from data mix must be verified not to alter token accounting.

---

## 1. Evidence Provenance Matrix

| Design Choice | Internal Empirical Evidence | Primary Literature Reference |
|---|---|---|
| `A2M-32` (`D=768, H=12, KV=3, d_ff=3200, ple=32`) | [`EXP06`](studies/EXP06_NEXTGEN_ARCH_PILOTS.md) (`3.440286`, `-0.0536` vs `A2W-k4`) & [`EXP07`](studies/EXP07_A2M32_VRX0_3B.md) (`2.919950`) | Balanced width-to-MLP scaling (`d_ff/d_model = 4.17` vs `7.8` saturation in `A2X-16max`) |
| `VR` per-KV-head (`[n_kv_heads]`) | [`EXP07B`](studies/EXP07B_VR_VS_X0_MECHANISM.md) (`Δ(VR) = -0.013279`, 100% of `grad_norm` stabilization, bimodal Layer-13 `α` spike) | Zhou et al. (2024), *Value Residual Learning for LLMs (ResFormer)* |
| `X0` + U-Net skips (`L13..17 ← L4..0`) | [`EXP07B`](studies/EXP07B_VR_VS_X0_MECHANISM.md) (`Δ(X0\|VR) = -0.012018`, `x0_lambda` sign flip `+0.49 → -0.076`) | Jordan et al. (2024–2025), *modded-nanogpt* (`x0_lambda`, U-Net skip connections) |
| Per-layer branch scaling (`attn/mlp/ple_lambda`) | [`EXP07B`](studies/EXP07B_VR_VS_X0_MECHANISM.md) (`resid_lambda` variance damping `0.23 → 1.25`) | Touvron et al. (2021) *LayerScale*; Zhu et al. (2024) *Hyper-Connections* |
| `pow-1.5` / `40%` decoupled LR cooldown | [`EXP01`](studies/EXP01_COOLDOWN_SHAPE.md) (`1-sqrt` stalls in tail) & [`EXP07B`](studies/EXP07B_VR_VS_X0_MECHANISM.md) (`-0.00625 / 250` steps at `s18,310`) | Hägele et al. (2024) *Scaling Laws & Compute-Optimal Training Beyond Fixed Durations*; Hu et al. (2024) *MiniCPM* |
| Final-window SWA / EMA | Steep late descent (`-0.0371` in last `1,060` steps of `EXP07`) with `lr > 0` | Izmailov et al. (2018) *Averaging Weights Leads to Wider Optima (SWA)* |
| `k_3B* = 3.5` (and optional `k=4.0`) | [`EXP06`](studies/EXP06_NEXTGEN_ARCH_PILOTS.md) (`k_200M* = 4.39` → `3.5`), [`EXP07`](studies/EXP07_A2M32_VRX0_3B.md) (`grad_norm` max `0.331`) | Bjorck et al. (2025) *Scaling Laws for Optimal Learning Rate* |

---

## 2. Architectural Proposal: `A2M32-v2` (`160,429,226` Params = `+93` 1D Scalars)

Starting from `A2M32-VRX0` (`160,429,133` params = `116,342,784` Muon + `44,086,349` AdamW):
1. **Per-KV-head `v_res_logit` (`+34` params):** change `v_res_logit` on `GQAAttention` (`layer_idx > 0`) from shape `(1,)` to `(cfg.n_kv_heads,)` (`3` scalars/layer × `17` layers = `51` vs `17`, net `+34`), broadcast as `[1, 1, n_kv_heads, 1]` before KV-cache write and GQA repeat.
2. **U-Net residual skips (`+5` params):** on layers `l ∈ {13, 14, 15, 16, 17}`, save `x_enc` at output of layers `{4, 3, 2, 1, 0}` and add `self.unet_skip_lambda.to(x.dtype) * x_{17-l}` (`init = 0.0`) at block entry. Strictly per-token along `T` (zero future leakage, works identically in `forward_cached`).
3. **Per-layer branch scaling (`+54` params):** add `attn_lambda`, `mlp_lambda`, `ple_lambda` (`nn.Parameter(torch.ones(1))`, `3 × 18 = 54`) multiplying each residual delta on `MiniPLEBlock`.
- **Exact total:** `160,429,133 + 34 + 5 + 54 =` **`160,429,226`** (`+9.51%` vs `C0`, strictly inside `[131,846,415, 161,145,617]`; all `+93` scalars routed to AdamW `wd = 0.0`).

---

## 3. Intelligent Cooldown Proposal (Zero Extra Params, Exact Frozen 3B Corpus)

| Curve / Mechanism | Formula (`p ∈ [0, 1]` over cooldown) | Physical Mechanism | Expected ΔCE vs `linear` | Risk |
|---|---|---|---|---|
| **`1-sqrt`** *(existing)* | `1 - sqrt(p)` | Front-loads low LR; stalled at `-0.0014` on `C0` (`k=1`), untested at `k=3.5` | `-0.002` to `-0.005` | Early LR drop stalls tail |
| **`pow-1.5`** *(new)* | `(1 - p)**1.5` | Smoothly convex with **zero derivative at end** ($\eta'(1)=0$); keeps higher mid-cooldown LR than `1-sqrt` while still giving gentle landing | **`-0.003` to `-0.007`** | Mildly slower mid-cooldown drop |
| **`cosine`** *(new)* | `0.5 * (1 + cos(pi * p))` | Classic S-curve: high early LR, smooth $\eta'(1)=0$ landing | `-0.002` to `-0.005` | Slightly less time at very low LR |
| **Decoupled `40%` LR Cooldown** | Linear/pow-1.5 from **`s10,986` (`1.8B`)** while keeping L3 data mix at `s9,155`/`s12,817` | Gives `7,324` steps (`+33%` cooldown steps) **without** violating frozen `301M`-token `qa`/`style` `.bin` bounds | **`-0.004` to `-0.009`** | Cuts Stage-1 high-LR duration from `12,817` to `10,986` steps |
| **Final-window SWA / EMA** | Uniform/EMA average of weights over last `500–1,000` steps | Smooths late-step stochasticity when `lr > 0` | `-0.001` to `-0.003` | Needs eval of both `final` and `swa` checkpoints |

- **Optional Stage-2 checks (only if validated on `mini_200m` first):** `k = 4.0` (`lr=2.4e-3, muon_lr=3.2e-3`, motivated by `grad_norm` med `0.102`/max `0.331`) and `--sampled-softmax off` (`+10%` GPU time).

---

## 4. Implementation Blueprint (NOT Yet Implemented)

1. **`model.py`:** add `vr_per_head: bool = False`, `unet_skips: bool = False`, `branch_scales: bool = False` to `MiniPLEConfig` (all default `False` for 100% legacy `from_checkpoint` compatibility); update `GQAAttention`, `MiniPLEBlock`, and `MiniPLE._decoder` (including `checkpoint(..., use_reentrant=False)` and `forward_cached`).
2. **`train.py` / `scripts/train.sh` / `scripts/modal_miniple.py`:** add `--vr-per-head`, `--unet-skips`, `--branch-scales`, `--decay-shape {linear,1-sqrt,pow-1.5,cosine}`, `--lr-decay-start-step` (decoupled from data mix, default `0` = Stage-1 end), `--swa-steps` (default `0`), with resume mismatch guards and non-default-only `train.sh` forwarding.
3. **`tests/test_exp08_arch.py`:** exact param count `160,429,226`, strict causality (`0.0`), KV-cache equivalence (`< 1e-4`), gradient checkpointing finite grads, `MuonAdamW` routing, legacy `from_checkpoint` defaults, `check_starter.py`.

---

## 5. Exact Cost Calculation, Budget Scenarios & Credit Inventory

Unit costs calibrated strictly to measured `A100-40GB` Modal billing: `smoke_check_gpu` **`$0.08`** (`0.04 h`), `A2M32` `mini_200m` pilot **`$1.33`** (`0.61 h`), 3B cooldown branch **`~$3.85`** (`~1.75 h`), full 3B `A2M32` run **`$12.12`** (`5.55 h`).

| Scenario | Runs Included | Est. GPU-h | Est. Cost ($) | Expected Outcome |
|---|---|---:|---:|---|
| **Scenario 0** *(Cooldown-only branch)* | `A2M32-VRX0-1sqrt-s1337` (or `pow-1.5`) from `stage1_end.pt` (`88ab4b0c…`) + smoke | `~1.79 h` | **`$3.93`** | Quick `CE ≈ 2.915–2.917` check (`-0.092` to `-0.094` nats vs `C0`) |
| **Scenario 1** *(Recommended Lean Push)* | Smoke (`$0.08`) + 4 `mini_200m` pilots (`$5.32`: `A2M32-v2`, `pow-1.5`, `40%`-LR-decoupled, `k=4.0`) + 1 flagship 3B `A2M32-v2` run (`$12.12`) | `~8.03 h` | **`$17.52`** | Targets **`CE ≤ 2.905` (`≥ 0.104` nats vs `C0`)** |
| **Scenario 2** *(Lean + extra `k=4.0` / full-softmax screening)* | Scenario 1 + 2 extra `mini_200m` pilots (`$2.66`) + optional full-softmax 3B delta (`~$1.20`) | `~9.2–9.7 h` | **`$20.18–$21.38`** | Full hyperparameter + softmax-bias sweep |
| **Scenario 3** *(Complete Multi-Seed Finale)* | Scenario 1 (`$17.52`) + `CD-C0-s1338` (`$9.68`) + `A2M32-v2-s1338` (`$12.12`) | `~17.99 h` | **`$39.32`** | Measures true `σ_seed` + 2-seed confirmation |

- **Honest Credit Inventory (2026-12-04):**
  - `matteologozzi`: **`~$0.92`** remaining (`$29.08 / $30.00` used).
  - `logozzi-2109096`: **`~$4.86`** remaining (`$25.14 / $30.00` used) — sufficient for Scenario 0 (`$3.93`) if migrated/resumed.
  - Massimo's account: `$6.11` used on Nov 28 per [`LEDGER.md`](LEDGER.md); exact current December balance must be verified before any launch.

---

## Experiment ledger

| Run | Change / hypothesis | Seed | Tokens | GPU-hours | Result / status | Next decision |
|---|---|---:|---:|---:|---|---|
| `CD-C0-s1337` | Baseline control (`v1.0.2`) | 1337 | 2,999,910,400 | 4.43 | `3.009246` (complete) | Reference control |
| `A2M32-VRX0-LRk3p5-s1337` | `A2M-32` + `VR+X0`, `k=3.5` | 1337 | 2,999,910,400 | 5.55 | `2.919950` (complete) | Current record (`-0.0893` nats) |
| `EXP08` candidates | `A2M32-v2` + intelligent cooldown | 1337 | 2,999,910,400 | 1.8–18.0 | Proposed (not launched) | Awaiting budget approval |
