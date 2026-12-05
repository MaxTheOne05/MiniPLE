---
experiment_id: EXP07B
title: "Causal Dissection of VR vs X0, 18-Layer Weight Anatomy, and Cooldown Derivative Diagnostics"
status: complete_mechanistic_study
registration: causal follow-up to EXP06/EXP07 (tag run/PILOT-A2W-VRonly-k4-s1337 at de6343c)
track: Track A (mini_200m dissection + read-only 3B checkpoint/log analysis)
hardware: "NVIDIA A100-SXM4-40GB + Modal CPU (matteologozzi)"
seed: [1337]
control_run: PILOT-A2W-k4-s1337
control_ce: 3.4939178675
best_run: PILOT-A2W-VRonly-k4-s1337
best_ce: 3.4806393012
delta_ce_vs_control: -0.0132785663
cost_usd_metered: 1.2246
verdict: vr_52.5pct_plus_grad_stabilization_x0_47.5pct_orthogonal_identity_control
raw_runs:
  - experiments/runs/PILOT-A2W-VRonly-k4-s1337/
  - experiments/runs/PILOT-A2W-VRX0-k4-s1337/
  - experiments/runs/A2M32-VRX0-LRk3p5-s1337/
full_report: docs/experiments/EXP03_NEXTGEN_A2M32_VRX0_REPORT.md
---

# EXP07B — Dissezione Causale `VR` vs `X0`, Anatomia 18-Layer & Diagnostica Cooldown

## 1. Cosa Abbiamo Fatto
Per isolare il meccanismo fisico del guadagno ottenuto in [`EXP06`](EXP06_NEXTGEN_ARCH_PILOTS.md) (`-0.025296` nats da `+53` scalari 1D) e in [`EXP07`](EXP07_A2M32_VRX0_3B.md) (`CE = 2.919950`, `-0.089296` nats vs `C0`), abbiamo eseguito tre analisi complementari:
1. **Dissezione causale su `mini_200m` (`PILOT-A2W-VRonly-k4-s1337`):** `A2W` (`18/640/8/2/4096/32`) a `k=4` con **`--value-residual` ONLY** (`+17` scalari 1D, `150,108,129` param., **senza** `--x0-residual`), su `A100-40GB` (`ap-EHLeZ4S4R6RSzg0KQS5uV2`, `0.556 h`, `$1.2173`).
2. **Ispezione CPU-only dei pesi appresi (`INSPECT-vrx0-cpu`, `ap-kZdiOmN9H8fItdKRMvvYoN`, `$0.0073` across 4 CPU calls):** lettura di tutti i `v_res_logit` (`α = sigmoid(v_res_logit)`), `resid_lambda` e `x0_lambda` su 3B (`stage1_end.pt → final_l3_mix.pt`) e sui 4 pilot `200M` (`A2W`, `A2M32`, `A2M16`, `A2D32`).
3. **Diagnostica quantitativa della derivata di cooldown e dei limiti del corpus 3B congelato:** analisi di `metrics.jsonl` e `data_metadata.json` su `CD-C0`, `CD-T1`, `A2W-LRk3` e `A2M32-VRX0-LRk3p5`.

## 2. Ipotesi & Risultati Attesi
- **Dissezione `VR` vs `X0`:** misurare la quota esatta `Δ(VR) = CE(VRonly) − CE(A2W-k4)` e `Δ(X0 | VR) = CE(VRX0) − CE(VRonly)` e verificare quale dei due meccanismi guida la riduzione del `26%` di `grad_norm`.
- **Anatomia 18-layer:** verificare se `α` si concentra sui layer profondi o globali (`G`) e se `x0_lambda` cambia segno verso `lm_head`.

## 3. Dati Grezzi
- Artefatti leggeri `PILOT-A2W-VRonly-k4-s1337` (`23` file, zero `.pt`): [`../runs/PILOT-A2W-VRonly-k4-s1337/`](../runs/PILOT-A2W-VRonly-k4-s1337/)
- Confronto diretto: [`../runs/PILOT-A2W-k4-s1337/`](../runs/PILOT-A2W-k4-s1337/), [`../runs/PILOT-A2W-VRX0-k4-s1337/`](../runs/PILOT-A2W-VRX0-k4-s1337/), [`../runs/A2M32-VRX0-LRk3p5-s1337/`](../runs/A2M32-VRX0-LRk3p5-s1337/)
- Report integrato: [`../../docs/experiments/EXP03_NEXTGEN_A2M32_VRX0_REPORT.md`](../../docs/experiments/EXP03_NEXTGEN_A2M32_VRX0_REPORT.md)

## 4. Analisi dei Dati

### 4.1 Dissezione Causale `VR` vs `X0` (`mini_200m`, `A2W`, `k=4`, `seed=1337`)
| Arm | `val CE (bs=20)` | `val CE (bs=4)` | Δ vs `A2W-k4` | Quota di `VR+X0` | `grad_norm` (`>100` med/p99/max) | VRAM / Wall |
|---|---:|---:|---:|---:|---|---:|
| `PILOT-A2W-k4-s1337` *(Baseline)* | `3.493918` | `3.493891` | `0.000000` | — | `0.2237 / 0.3455 / 0.3750` | `21.88 GiB` / `27.56 m` |
| **`PILOT-A2W-VRonly-k4-s1337`** *(`+17` VR)* | **`3.480639`** | `3.480686` | **`-0.013279`** | **`52.49%`** (`Δ(VR)`) | **`0.1577 / 0.3022 / 0.3554`** | `22.05 GiB` / `27.93 m` |
| `PILOT-A2W-VRX0-k4-s1337` *(`+53` VR+X0)* | `3.468622` | `3.468601` | `-0.025296` | **`47.51%`** (`Δ(X0\|VR) = -0.012018`) | `0.1651 / 0.3367 / 0.3996` | `22.88 GiB` / `28.66 m` |

- **`VR` da solo spiega il 100% della stabilizzazione di `grad_norm`** (`0.2237 → 0.1577`, max `0.3554`, addirittura più basso di `VR+X0`).

### 4.2 Anatomia 18-Layer Appresa — 3B `A2M32-VRX0-LRk3p5-s1337` (`stage1_end.pt → final_l3_mix.pt`)
| Layer | Type | `α = sig(v_res)` (`s1_end → final`) | `resid_lambda` (`s1_end → final`) | `x0_lambda` (`s1_end → final`) |
|---:|:---:|---:|---:|---:|
| `0` | `G` | `N/A` | `+1.2038 → +0.9628` | `+0.2038 → -0.0372` |
| `1` | `G` | `0.4474 → 0.4312` | `+0.1512 → +0.2319` | `+0.5075 → +0.3534` |
| `2` | `L` | `0.4164 → 0.3941` | `+0.7463 → +0.6863` | `+0.6801 → +0.4922` |
| `3` | `L` | `0.3946 → 0.3618` | `+0.6365 → +0.5922` | `+0.3470 → +0.2016` |
| `4` | `L` | `0.3037 → 0.2626` | `+0.6716 → +0.6207` | `+0.4033 → +0.2736` |
| `5` | `G` | `0.2210 → 0.1717` | `+0.7149 → +0.6618` | `+0.3411 → +0.1895` |
| `6` | `L` | `0.2405 → 0.1848` | `+0.6585 → +0.6282` | `-0.0153 → -0.0299` |
| `7` | `L` | `0.1686 → 0.1181` | `+0.7521 → +0.7214` | `+0.0425 → +0.0041` |
| `8` | `L` | `0.0635 → 0.0353` | `+0.6847 → +0.6459` | `-0.0617 → -0.0483` |
| `9` | `G` | `0.1451 → 0.0622` | `+0.6508 → +0.6192` | `+0.0351 → +0.0126` |
| `10` | `L` | `0.1357 → 0.0800` | `+0.7338 → +0.7127` | `+0.1294 → +0.0657` |
| `11` | `L` | `0.1221 → 0.0764` | `+0.6840 → +0.6388` | `+0.0136 → +0.0055` |
| `12` | `L` | `0.1915 → 0.1184` | `+0.6634 → +0.6441` | `+0.0772 → +0.0376` |
| `13` | `G` | `0.7956 →` **`0.7861`** | `+0.5206 → +0.4768` | `-0.1033 → -0.0485` |
| `14` | `L` | `0.5121 → 0.4960` | `+1.0378 → +1.0484` | `+0.1381 → +0.0891` |
| `15` | `L` | `0.7376 →` **`0.7451`** | `+0.9396 → +0.8861` | `-0.0675 → -0.0352` |
| `16` | `L` | `0.7762 →` **`0.7769`** | `+0.9295 → +0.8965` | `-0.0685 → -0.0283` |
| `17` | `G` | `0.6655 →` **`0.7247`** | `+1.2755 → +1.2534` | `-0.1404 → -0.0756` |

- **Consistenza cross-modello a `200M` (`A2W`, `A2M32`, `A2M16`, `A2D32` 23L):** in tutti e 4 i modelli `α` scende nei layer centrali (`0.27–0.33` a `L6–8`) e risale bruscamente dal layer `13` (`0.75–0.76` a `G13`, `0.53–0.69` a `L15–G17`; su `A2D32` 23L `G17=0.757`, `L18–G22=0.53–0.64`). `resid_lambda` scende a `0.31–0.37` a `G1` e sale a `1.12–1.20` a `G17`; `x0_lambda` è positivo nei primi layer (`+0.72..+0.87` a `G0`, `+0.41..+0.48` a `L2`) e **negativo a `G17`** (`-0.26` su `A2D32`, `-0.31` su `A2M32`, `-0.33` su `A2W`, fino a **`-0.424` su `A2M16`** compensando `ple_dim=16`).

### 4.3 Diagnostica Derivata di Cooldown & Vincolo del Corpus 3B Congelato
- **Pendenza finale (`18,000 → 18,310`, normalizzata per `250` step):**
  - `CD-C0-s1337`: `-0.00324 / 250` (`-0.00402` su 310 step)
  - `CD-T1-s1337` (`1-sqrt`): `-0.00148 / 250` (`-0.00183` su 310 step; picco di vantaggio `-0.03491` a `s14,500`, poi si ferma presto nella coda)
  - `A2W-LRk3-s1337`: `-0.00566 / 250` (`-0.00702` su 310 step)
  - **`A2M32-VRX0-LRk3p5-s1337`:** **`-0.00625 / 250`** (`-0.00776` su 310 step — **`~2×` `CD-C0` e `~4.2×` `CD-T1`**!)
- **Vincolo corpus congelato (`data_metadata.json`, `train.py:659-686`):** `decay_l3_qa.bin` e `decay_l3_style.bin` contengono `301,000,001` token ciascuno → massimo cooldown L3 senza rigenerare il corpus = `5,541` step (`30.26%`). Estendere il cooldown LR al `40%` (`s10,986`) **senza** cambiare il corpus richiede quindi di disaccoppiare `--lr-decay-start-step` dalla data schedule congelata (`s9,155` / `s12,817`). Inoltre in `muon.py:41,141,162` il weight decay di Muon scala linearmente con `lr_factor` (`1 - lr * wd → 1.0` a fine cooldown).

## 5. Esito dell'Esperimento
- **Dissezione completata:** `VR` (`52.49%` + 100% stabilizzazione `grad_norm`) e `X0` (`47.51%`, re-iniezione iniziale + sottrazione identità pre-`lm_head`) agiscono tramite **meccanismi ortogonali e complementari**.
- **Transizione di fase al Layer 13:** i layer profondi (`13..17`) re-importano massicciamente `v0` (`α ≈ 0.72–0.79`) mentre i layer intermedi (`6..12`) usano quasi solo `v_raw` (`α = 0.035–0.18`).

## 6. Cosa Abbiamo Imparato
1. Un singolo `v_res_logit` scalare condiviso tra tutte le `3` KV-head forza le head a condividere la stessa finestra di mixing `α` (motivando il passaggio a **`v_res_logit` per-KV-head** `[n_kv_heads]`).
2. `resid_lambda` + `x0_lambda` mostrano che il modello apprende attivamente il bilanciamento dei flussi residui, suggerendo **branch scaling (`attn_lambda`, `mlp_lambda`, `ple_lambda`)** e **U-Net residual skips (`L13..17 ← L4..0`)**.
3. Con `linear → 0.0` a `k=3.5`, `A2M32-VRX0` colpisce `lr=0` con pendenza ancora ripida (`-0.00625 / 250` step): servono curve a coda dolce (`pow-1.5` / `cosine` / `40%` LR cooldown disaccoppiato) + SWA finale.

## 7. Come Incorporarlo negli Esperimenti Futuri
Tutte queste evidenze alimentano direttamente la proposta formale [`../PROPOSAL_EXP8_ROAD_TO_010_NATS.md`](../PROPOSAL_EXP8_ROAD_TO_010_NATS.md) per superare `0.1000` nats (`CE ≤ 2.909246`).

> **Addendum `EXP09` (`2026-12-06`):** `PILOT-A2W-X0only-k4-s1337` (`3.487146`, `-0.006772` vs `A2W-k4`) chiude la fattoriale `2×2` `VR × X0` confermando una **super-additività del `126.2%`** (`-0.005245` nats di sinergia pura); a scala `3B`, `A2M32-noVRX0-LRk3p5-s1337` (`2.947487`) isola il guadagno puro di `VR+X0` a **`-0.027537` nats** (`108.9%` transfer da `200M`). Vedi [`EXP09_COMPLETE_ABLATION_AND_MULTISEED.md`](EXP09_COMPLETE_ABLATION_AND_MULTISEED.md).
