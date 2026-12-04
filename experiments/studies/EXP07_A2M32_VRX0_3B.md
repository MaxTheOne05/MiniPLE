---
experiment_id: EXP07
title: "Flagship 3B Run: A2M32-VRX0-LRk3p5-s1337 (D=768, VR+X0, k=3.5)"
status: complete_single_seed_promoted_from_exp06
registration: promoted from EXP06 (experiments/PROPOSAL_EXP6_NEXTGEN_ARCH.md + EXP06_NEXTGEN_ARCH_PILOTS.md, tag run/A2M32-VRX0-LRk3p5-s1337 at a83ba62)
track: Track A (Equal Tokens, 2,999,910,400; ±10% param band 131.85M–161.15M)
hardware: "NVIDIA A100-SXM4-40GB (Modal, matteologozzi)"
seed: [1337]
control_run: CD-C0-s1337
control_ce: 3.0092464611
best_run: A2M32-VRX0-LRk3p5-s1337
best_ce: 2.9199504629
delta_ce_vs_c0: -0.0892959982
cost_usd_metered: 12.12
verdict: flagship_record_ce_2.9200_minus_0.0893_nats_vs_c0
raw_runs:
  - experiments/runs/A2M32-VRX0-LRk3p5-s1337/
full_report: docs/experiments/EXP03_NEXTGEN_A2M32_VRX0_REPORT.md
---

# EXP07 — Flagship 3B Run: `A2M32-VRX0-LRk3p5-s1337` (`D=768`, `VR+X0`, `k=3.5`)

## 1. Cosa Abbiamo Fatto
Promossa dal vincitore di [`EXP06`](EXP06_NEXTGEN_ARCH_PILOTS.md) (`PILOT-A2M32-VRX0-k4-s1337`, `3.440286`) e calibrata con il bracket `k ∈ {3, 4, 5}` (`k_200M* = 4.39` → sconto d'orizzonte `0.75×–0.85×` → `k_3B* = 3.5`), abbiamo eseguito la run completa da zero a `2,999,910,400` token (`18,310` step, `20×4`, `seed = 1337`) sul corpus congelato `data/ultrafineweb_3b/` (`NVIDIA A100-SXM4-40GB`, `matteologozzi`, app `ap-Vw25NUE1RqVOgcg24mU9J1`, tag `run/A2M32-VRX0-LRk3p5-s1337` @ `a83ba62`):
- **Architettura (`A2M-32 + VR/X0`):** `n_layers=18`, `d_model=768`, `n_heads=12`, `n_kv_heads=3`, `head_dim=64`, `d_ff=3200`, `ple_dim=32`, `attention_pattern="GGLLLGLLLGLLLGLLLG"`, `--value-residual`, `--x0-residual` (`+53` scalari 1D).
- **Parametri esatti:** **`160,429,133`** totali (**`+9.51%`** vs `C0 = 146,496,016`, entro la banda Track A ±10% `[131,846,415, 161,145,617]`) = **`116,342,784` Muon (`+32.61%`, `wd=0.1`)** + **`44,086,349` AdamW (`wd=0.0`)**.
- **Ottimizzazione:** `--lr 2.1e-3 --muon-lr 2.8e-3` (`k = 3.5`, rapporto `8:6`), `linear → 0.0`, `sampled_softmax=pr360` → full-softmax nel cooldown, benchmark zero-shot completi (`lm_eval` senza `--limit`).

## 2. Ipotesi & Risultati Attesi
- **Ipotesi:** combinare l'espansione bilanciata di larghezza (`D=768`), i meccanismi residui a ~zero parametri (`VR+X0`), e il peak LR calibrato (`k=3.5`) trasferisce il salto visto su `mini_200m` (`-0.0536` vs `A2W-k4`) alla scala `3B`, superando nettamente `A2W-LRk3-s1337` (`2.965695`).

## 3. Dati Grezzi
- Report completo: [`../../docs/experiments/EXP03_NEXTGEN_A2M32_VRX0_REPORT.md`](../../docs/experiments/EXP03_NEXTGEN_A2M32_VRX0_REPORT.md)
- Artefatti leggeri (`25` file, zero `.pt`): [`../runs/A2M32-VRX0-LRk3p5-s1337/`](../runs/A2M32-VRX0-LRk3p5-s1337/)
- Checkpoint su Modal (`/workspace/runs/A2M32-VRX0-LRk3p5-s1337/`):
  - `final_l3_mix.pt`: SHA256 `de3011bd6dbf454828106e5d2852fba1f42a953f0076ea0e93f0bd97094375c2`
  - `stage1_end.pt`: SHA256 `88ab4b0c9ea785652dfffd207fa0e6feca27b336b165169938268025d8664953`
  - `mix_start.pt`: SHA256 `06fbaaf67e5df786bfc22b0487514a644a85416eaf65609c1d26c35c1b529913`
  - `latest.pt`: SHA256 `0561219ad5f77eaa24dfd18ecdd854c656653d2a2b9248fd469e3d38953b5e15`

## 4. Analisi dei Dati

### Progressione Completa a 3B Token (`128 × 2048` Frozen Validation, `bs = 20`)
| Run ID | Config (`L/D/H/KV/dff/ple`, `k`, `VR/X0`) | Parametri (Muon) | **CE `bs=20`** | **Δ vs `C0`** | **Δ vs Target (`3.008161`)** | PPL | Train / Billed h | Costo $ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `baselines/3b` *(hist)* | `18/640/8/2/3072/64`, `k=1` | `146.50M` (`87.7M`) | `3.008161` | `-0.001085` | `0.000000` | `20.250` | — | — |
| `CD-C0-s1337` *(control)* | `18/640/8/2/3072/64`, `k=1` | `146.50M` (`87.7M`) | `3.009246` | `0.000000` | `+0.001085` | `20.272` | `4.29 h` / `4.43 h` | `$9.68` |
| `CD-T1-s1337` | `18/640/8/2/3072/64`, `k=1`, `1-sqrt` | `146.50M` (`87.7M`) | `3.007846` | `-0.001401` | `-0.000316` | `20.244` | `1.41 h` / `1.58 h` *(br.)* | `$3.45` |
| `CD-LRk3-s1337` | `18/640/8/2/3072/64`, `k=3` | `146.50M` (`87.7M`) | `2.989761` | `-0.019485` | `-0.018400` | `19.881` | `4.22 h` / `4.35 h` | `$9.57` |
| `A2H-3b-s1337` | `18/640/8/2/3584/64`, `k=1` | `158.29M` (`99.5M`) | `2.988081` | `-0.021166` | `-0.020081` | `19.848` | `4.49 h` / `4.62 h` | `$10.10` |
| `A2W-3b-s1337` | `18/640/8/2/4096/32`, `k=1` | `150.11M` (`110.2M`) | `2.979916` | `-0.029331` | `-0.028246` | `19.686` | `4.74 h` / `4.88 h` | `$10.65` |
| `A2W-LRk3-s1337` | `18/640/8/2/4096/32`, `k=3` | `150.11M` (`110.2M`) | `2.965695` | `-0.043551` | `-0.042466` | `19.408` | `4.74 h` / `4.85 h` | `$10.69` |
| **`A2M32-VRX0-LRk3p5-s1337`** | **`18/768/12/3/3200/32`, `k=3.5`, `VR+X0`** | **`160.43M` (`116.3M`)** | **`2.919950`** | **`-0.089296`** | **`-0.088211`** | **`18.540`** | **`5.39 h` / `5.55 h`** | **`$12.12`** |

- **`bs=4` check:** `2.9200000018` (`bs4 - bs20 = +0.000050`, PPL `18.541`).
- **Target crossing (`< 3.0081611946`):** preceding step `16,000` (`2,621,440,000` tok, `3.012699`) → qualifying **step `16,250` (`2,662,400,000` tok, `3.001131`)**, **`337.5M` token / `2,060` step prima del budget**.
- **Dinamica & stabilità:** `0` righe non finite; `val(12750)=3.158661` → `val(13750)=3.099941` (`-0.058720`) → `val(17250)=2.957085` → `val(18310)=2.919950` (`-0.037134` negli ultimi `1,060` step; cooldown drop totale **`-0.238710`**). `grad_norm (>100)`: med `0.1020`, p99 `0.2396`, max `0.3307`; `muon_weight_rms`: `0.11060` (step `12,810`) → `0.09124` (step `18,310`); throughput `166,613 tok/s` (stable) / `150,450 tok/s` (decay); peak VRAM **`23.30 GiB`**.

### Zero-Shot Benchmarks (`evaluation.json`, full, no `--limit`)
| Task | `CD-C0-s1337` (`acc` / `acc_norm`) | `A2W-LRk3-s1337` (`acc` / `acc_norm`) | **`A2M32-VRX0-LRk3p5-s1337`** (`acc` / `acc_norm`) |
|---|---|---|---|
| `hellaswag` | `0.2964` / `0.3314` | `0.2998` / `0.3441` | **`0.3109 ± 0.0046` / `0.3607 ± 0.0048`** (`+2.93 pp` vs `C0`) |
| `piqa` | `0.6387` / `0.6393` | `0.6518` / `0.6409` | `0.6398 ± 0.0112` / `0.6398 ± 0.0112` |
| `arc_easy` | `0.5400` / `0.4739` | `0.5438` / `0.4878` | **`0.5577 ± 0.0102` / `0.4916 ± 0.0103`** (`+1.77 pp` vs `C0`) |
| `arc_challenge` | `0.2287` / `0.2543` | `0.2389` / `0.2645` | `0.2355 ± 0.0124` / `0.2509 ± 0.0127` |
| **4-task mean** | `0.4259` / `0.4247` | `0.4336` / `0.4343` | **`0.4360` / `0.4357`** |

## 5. Esito dell'Esperimento
- **NUOVO RECORD ASSOLUTO DEL PROGETTO (`CE = 2.919950`, `-0.089296` nats vs `C0`, `-0.088211` sotto il target):** raddoppia e oltre il guadagno precedente di `A2W-LRk3` (`-0.043551` → `-0.089296`), con `HellaSwag acc_norm = 36.07%` (`+2.93 pp` vs `C0`) e `ARC-Easy acc = 55.77%` (`+1.77 pp`).
- **Dichiarazione metodologica obbligatoria:** run a **singolo seed (`1337`)**, promossa da `EXP06`, con **`160,429,133` parametri (`+9.51%` nella banda Track A ±10%)**, **`+32.61%` parametri Muon (`116.34M`)**, **`+53` scalari 1D (`VR+X0`)**, e **`+25.6%` di wall time training (`5.39 h` vs `4.29 h`)**.

## 6. Cosa Abbiamo Imparato
1. **L'accoppiata `D=768` + `VR+X0` + `k=3.5` scala in modo super-additivo da `200M` a `3B`:** `grad_norm` resta ultra-stabile (`max 0.3307`, `med 0.1020`, meno della metà di `C0`), confermando che l'architettura potrebbe persino tollerare `k=4.0` o un cooldown più lungo.
2. **Coda del cooldown ancora ripida (`-0.0371` nats negli ultimi `1,060` step):** c'è ulteriore margine estraibile con `1-sqrt` o frazione di cooldown `40%` dal `stage1_end.pt` già salvato (`88ab4b0c…`).

## 7. Come Incorporarlo negli Esperimenti Futuri
Vedi l'analisi teorica dettagliata in [`../../docs/experiments/EXP03_NEXTGEN_A2M32_VRX0_REPORT.md`](../../docs/experiments/EXP03_NEXTGEN_A2M32_VRX0_REPORT.md) §6:
1. Ablation `VR` vs `X0` e perché `VR+X0` dimezza `grad_norm`;
2. Cooldown `1-sqrt` / `40%` cooldown fraction su `stage1_end.pt`;
3. `k=4.0` a 3B, conferma multi-seed (`s1338`), e upgrade `full-softmax` / `PLE-context`.
