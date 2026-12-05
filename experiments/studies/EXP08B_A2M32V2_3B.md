---
experiment_id: EXP08B
title: "Flagship 3B Run: A2M32v2-40lin-fullce-LRk4-s1337 (D=768, A2M32-v2, 40% lin, fullce, k=4)"
status: complete_single_seed_promoted_from_exp08a
registration: promoted from EXP08A (experiments/PROPOSAL_EXP8_ROAD_TO_010_NATS.md + EXP08A_ROAD_TO_010_PILOTS.md, tag run/A2M32v2-40lin-fullce-LRk4-s1337 at 5ee95e7)
track: Track A (Equal Tokens, 2,999,910,400; ±10% param band 131.85M–161.15M)
hardware: "NVIDIA A100-SXM4-40GB (Modal, iotu2534)"
seed: [1337]
control_run: CD-C0-s1337
control_ce: 3.0092464611
best_run: A2M32v2-40lin-fullce-LRk4-s1337
best_ce: 2.9099342301487923
delta_ce_vs_c0: -0.0993122310
cost_usd_metered: 13.80
verdict: flagship_record_ce_2.9099_minus_0.0993_nats_vs_c0
raw_runs:
  - experiments/runs/A2M32v2-40lin-fullce-LRk4-s1337/
---

# EXP08B — Flagship 3B Run: `A2M32v2-40lin-fullce-LRk4-s1337` (`D=768`, `A2M32-v2`, `40% lin`, `fullce`, `k=4`)

## 1. Cosa Abbiamo Fatto
Promossa dal vincitore di [`EXP08A`](EXP08A_ROAD_TO_010_PILOTS.md) (`PILOT-A2M32v2-40lin-k5-s1337`, `3.422527`) con la regola di scala `k_3B* = 0.80 × k_200M* = 4.0`, abbiamo eseguito la run completa da zero a `2,999,910,400` token (`18,310` step, `20×4`, `seed = 1337`) sul corpus congelato `data/ultrafineweb_3b/` (`NVIDIA A100-SXM4-40GB`, `iotu2534`, app `ap-CtDS0WglZnvMLbiYETg2QO`, tag `run/A2M32v2-40lin-fullce-LRk4-s1337` @ `5ee95e7`):
- **Architettura (`A2M32-v2`):** `n_layers=18`, `d_model=768`, `n_heads=12`, `n_kv_heads=3`, `head_dim=64`, `d_ff=3200`, `ple_dim=32`, `attention_pattern="GGLLLGLLLGLLLGLLLG"`, `--value-residual`, `--x0-residual`, `--value-residual-per-head`, `--unet-skip`, `--branch-scale` (`+146` scalari 1D vs architettura base).
- **Parametri esatti:** **`160,429,226`** totali (**`+9.51%`** vs `C0 = 146,496,016`, entro la banda Track A ±10% `[131,846,415, 161,145,617]`) = **`116,342,784` Muon (`+32.61%`, `wd=0.1`)** + **`44,086,442` AdamW (`wd=0.0`)** + `216` learned attention sinks.
- **Ottimizzazione:** `--lr 2.4e-3 --muon-lr 3.2e-3` (`k = 4.0`), `--sampled-softmax off` (full-vocabulary cross-entropy per ogni step), `--decay-shape linear --lr-decay-start-step 10986` (`40%` cooldown LR lineare verso `0.0`), `mix_start=9155`, `decay=5493`, benchmark zero-shot completi (`lm_eval` senza `--limit`).

## 2. Ipotesi & Risultati Attesi
- **Ipotesi ([`PROPOSAL_EXP8_ROAD_TO_010_NATS.md`](../PROPOSAL_EXP8_ROAD_TO_010_NATS.md)):** combinare i tre upgrade ortogonali validati in `EXP08A` (`A2M32-v2` per-KV-head VR + U-Net skips + branch_scale, `40%` linear cooldown disaccoppiato, e `full-softmax` su tutto il training a `k=4.0`) riduce ulteriormente la val CE oltre `EXP07` (`2.919950`) puntando a `CE ≤ 2.909246` (`≥ 0.1000` nats sotto `CD-C0-s1337`).

## 3. Dati Grezzi
- Proposta di riferimento: [`../PROPOSAL_EXP8_ROAD_TO_010_NATS.md`](../PROPOSAL_EXP8_ROAD_TO_010_NATS.md)
- Artefatti leggeri (`25` file, zero `.pt`): [`../runs/A2M32v2-40lin-fullce-LRk4-s1337/`](../runs/A2M32v2-40lin-fullce-LRk4-s1337/)
- Checkpoint su Modal (`/workspace/runs/A2M32v2-40lin-fullce-LRk4-s1337/`):
  - `final_l3_mix.pt`: SHA256 `5c7c88d813d3ad69a054e4845ddad5592ced2471ecd20b81b122e639f735cc45`
  - `stage1_end.pt`: SHA256 `005d115736666bc72288ea64c2a4c3457c8aba8006901b5017e79e6d1e0bbcc0`
  - `mix_start.pt`: SHA256 `4ed8df11df9f8d310c2988f0164418fdea90a63c7c997fc59f811e42a9c4b8df`
  - `latest.pt`: SHA256 `50458f88b2bed4e96556712cca57454ffaa9195d49cfbd89665c74ab310c90b9`

## 4. Analisi dei Dati

### Progressione Completa a 3B Token (`128 × 2048` Frozen Validation, `bs = 20`)
| Run ID | Config (`L/D/H/KV/dff/ple`, `k`, Upgrade) | Parametri (Muon) | **CE `bs=20`** | **Δ vs `C0`** | **Δ vs Target (`3.008161`)** | PPL | Train / Billed h | Costo $ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `baselines/3b` *(hist)* | `18/640/8/2/3072/64`, `k=1` | `146.50M` (`87.7M`) | `3.008161` | `-0.001085` | `0.000000` | `20.250` | — | — |
| `CD-C0-s1337` *(control)* | `18/640/8/2/3072/64`, `k=1` | `146.50M` (`87.7M`) | `3.009246` | `0.000000` | `+0.001085` | `20.272` | `4.29 h` / `4.43 h` | `$9.68` |
| `CD-LRk3-s1337` | `18/640/8/2/3072/64`, `k=3` | `146.50M` (`87.7M`) | `2.989761` | `-0.019485` | `-0.018400` | `19.881` | `4.22 h` / `4.35 h` | `$9.57` |
| `A2W-LRk3-s1337` | `18/640/8/2/4096/32`, `k=3` | `150.11M` (`110.2M`) | `2.965695` | `-0.043551` | `-0.042466` | `19.408` | `4.74 h` / `4.85 h` | `$10.69` |
| `A2M32-VRX0-LRk3p5-s1337` | `18/768/12/3/3200/32`, `k=3.5`, `VR+X0` | `160.43M` (`116.3M`) | `2.919950` | `-0.089296` | `-0.088211` | `18.540` | `5.39 h` / `5.55 h` | `$12.12` |
| **`A2M32v2-40lin-fullce-LRk4-s1337`** | **`18/768/12/3/3200/32`, `k=4`, `v2+40%lin+fullce`** | **`160.43M` (`116.3M`)** | **`2.909934`** | **`-0.099312`** | **`-0.098227`** | **`18.356`** | **`5.902 h` / `6.330 h`** | **`$13.80`** |

- **`bs=4` check:** `2.9099475219845772` (PPL `18.355835`, `bs4 - bs20 = +0.000013`).
- **Confronti diretti (`bs=20`):** `-0.099312` nats vs `CD-C0-s1337` (`99.31%` dell'obiettivo `-0.1000`, a soli `0.000688` nats), `-0.098227` nats vs target (`3.008161`), `-0.055761` nats vs `A2W-LRk3-s1337`, e **`-0.010016` nats vs `EXP07` (`2.919950`)**.
- **Target crossing (`< 3.0081611946`):** preceding eval step `15,500` (`2,539,520,000` token, `3.010434`) → qualifying **step `15,750` (`2,580,480,000` token, `3.001214`)**, **`419.4M` token (`14.0%` / `2,560` step) prima del budget**.
- **Dinamica & stabilità:** `0` righe non finite; `val(10750)=3.153763` → `val(11000)=3.154729` → `val(12750)=3.097713` → `val(13750)=3.068774` → `val(17250)=2.941279` → `val(18310)=2.909934` (`-0.243829` da `10750`, `-0.187779` da `12750`). Pendenze finali per finestra da `250` step: `17250→17500` `-0.008611`, `17500→17750` `-0.008557`, `17750→18000` `-0.007545`, `18000→18310` `-0.006632` (`-0.005349 / 250` step). `grad_norm (>100)`: med `0.1076`, p99 `0.2759`, max `0.4011`; `muon_weight_rms`: `0.12105` (`10980`) → `0.11598` (`12810`) → `0.09226` (`18310`); throughput `144,715 tok/s` (stable) / `144,586 tok/s` (decay); peak VRAM **`25.41 GiB`**; `5.9023 h` train (`21,248.2 s`) / `6.330 h` billed (`$13.7990`).

### Zero-Shot Benchmarks (`evaluation.json`, full, no `--limit`)
| Task | `CD-C0-s1337` (`acc` / `acc_norm`) | `EXP07` (`acc` / `acc_norm`) | **`A2M32v2-40lin-fullce-LRk4-s1337`** (`acc` / `acc_norm`) |
|---|---|---|---|
| `hellaswag` | `0.2964` / `0.3314` | `0.3109` / `0.3607` | `0.3118 ± 0.0046` / `0.3569 ± 0.0048` (`+2.55 pp` vs `C0`) |
| `piqa` | `0.6387` / `0.6393` | `0.6398` / `0.6398` | **`0.6447 ± 0.0112` / `0.6431 ± 0.0112`** |
| `arc_easy` | `0.5400` / `0.4739` | `0.5577` / `0.4916` | **`0.5694 ± 0.0102` / `0.4865 ± 0.0103`** (`+2.94 pp` `acc` vs `C0`) |
| `arc_challenge` | `0.2287` / `0.2543` | `0.2355` / `0.2509` | **`0.2398 ± 0.0125` / `0.2816 ± 0.0131`** (`+3.07 pp` vs `EXP07`) |
| **4-task mean** | `0.4259` / `0.4247` | `0.4360` / `0.4357` | **`0.4414` / `0.4420`** (**`+1.73 pp` `acc_norm` vs `C0`**, **`+0.63 pp` vs `EXP07`**) |

### Anatomia Appresa a 18 Layer (`final_l3_mix.pt`, CPU inspection `ap-KA8kQDxVvpDZPYIXw5Ail3`, step `18,309`)
| Layer | Type | `sig(v_res_logit)` `[h0, h1, h2]` | `u_lambda` | `resid_lambda` | `x0_lambda` | `attn_lambda` | `mlp_lambda` | `ple_lambda` |
|---:|:---:|---|---:|---:|---:|---:|---:|---:|
| `0` | `G` | `N/A` | `N/A` | `+0.9929` | `-0.0071` | `+1.1395` | `+0.2718` | **`+2.9635`** |
| `1` | `G` | `[0.3359, 0.4771, 0.5046]` | `N/A` | `+0.5024` | `+0.6011` | `+0.8915` | `+0.0737` | `+1.8841` |
| `2` | `L` | `[0.4873, 0.4018, 0.3400]` | `N/A` | `+0.5042` | `+0.3568` | `+1.2618` | `+0.5123` | `+2.0984` |
| `3` | `L` | `[0.1314, 0.3946, 0.3506]` | `N/A` | `+0.5565` | `+0.2013` | `+1.2053` | `+0.3804` | `+1.7224` |
| `4` | `L` | `[0.4872, 0.1269, 0.3051]` | `N/A` | `+0.6267` | `+0.2382` | `+1.3492` | `+0.3802` | `+1.3868` |
| `5` | `G` | `[0.3022, 0.0880, 0.1221]` | `N/A` | `+0.6553` | `+0.0974` | `+1.0818` | `+0.3293` | `+2.0991` |
| `6` | `L` | `[0.1238, 0.0918, 0.1709]` | `N/A` | `+0.6820` | `+0.0213` | `+1.2258` | `+0.3659` | `+2.2628` |
| `7` | `L` | `[0.0752, 0.1710, 0.1113]` | `N/A` | `+0.6866` | `+0.0317` | `+1.2247` | `+0.3682` | `+2.1816` |
| `8` | `L` | `[0.0683, 0.0853, 0.0999]` | `N/A` | `+0.6263` | `-0.0568` | `+1.3902` | `+0.3200` | `+1.8999` |
| `9` | `G` | `[0.2072, 0.0506, 0.0979]` | `N/A` | `+0.6540` | `+0.0193` | `+1.2952` | `+0.2859` | `+2.3403` |
| `10` | `L` | `[0.2594, 0.0466, 0.0288]` | `N/A` | `+0.6360` | `+0.0499` | `+1.3135` | `+0.2633` | `+2.0689` |
| `11` | `L` | `[0.2815, 0.0379, 0.1149]` | `N/A` | `+0.6457` | `+0.0183` | `+1.3826` | `+0.2765` | `+2.3444` |
| `12` | `L` | `[0.0392, 0.0762, 0.5770]` | `N/A` | `+0.6555` | `+0.0162` | `+1.3163` | `+0.2896` | **`+2.6719`** |
| `13` | `G` | `[0.8810, 0.7813, 0.8516]` | `+0.1330` | `+0.6798` | `-0.1230` | **`+2.2432`** | `+0.3062` | `+1.7821` |
| `14` | `L` | `[0.8093, 0.4809, 0.6411]` | `-0.0581` | `+0.9700` | `+0.1245` | `+1.7028` | `+0.3733` | `+1.8192` |
| `15` | `L` | `[0.7088, 0.8202, 0.6943]` | `-0.0087` | `+0.9128` | `-0.0239` | **`+2.0582`** | `+0.3801` | `+2.2029` |
| `16` | `L` | `[0.7708, 0.5409, 0.8267]` | **`+0.3198`** | `+0.9182` | `-0.3813` | `+1.9525` | `+0.3617` | `+2.2757` |
| `17` | `G` | `[0.7453, 0.7821, 0.7661]` | `-0.1825` | `+1.0034` | `+0.0700` | `+1.7828` | `+0.3374` | `+1.9699` |

## 5. Esito dell'Esperimento
- **NUOVO RECORD ASSOLUTO DEL PROGETTO (`CE = 2.909934`, `-0.099312` nats vs `CD-C0-s1337`, `-0.098227` sotto il target, PPL `18.3556`):** raggiunge il `99.31%` del traguardo `-0.1000` nats (a soli `0.000688` nats), migliorando `EXP07` di **`-0.010016` nats**, anticipando il target di **`419.4M` token (`14.0%`)**, e portando la media zero-shot a **`44.14%` `acc` / `44.20%` `acc_norm`** (`+1.73 pp` `acc_norm` vs `C0`, `+0.63 pp` vs `EXP07`, `ARC-Challenge acc_norm = 28.16%`).
- **Dichiarazione metodologica obbligatoria (Track A):** run a **singolo seed (`1337`)**, promossa da `EXP08A` (`esplorativa` come configurazione combinata), con **`160,429,226` parametri (`+9.51%`, entro la banda Track A ±10%)**, **`+32.61%` parametri Muon (`116.34M`)**, e **`+42.9%` di tempo fatturato (`6.330 h` billed / `5.902 h` train vs `4.43 h` / `4.29 h` di `CD-C0-s1337`)**.

## 6. Cosa Abbiamo Imparato
1. **`ple_lambda` amplificato `1.39×–2.96×` ovunque (`L0 = 2.9635`, `L12 = 2.6719`):** `branch_scale` ha liberato `PLEInjection` dal collo di bottiglia unitario di `out_norm`.
2. **Ribilanciamento netto Attention vs MLP (`attn_lambda` `1.70×–2.24×` in `L13–17` vs `mlp_lambda` `0.26×–0.38×`, `0.0737×` a `G1`):** il modello impara a potenziare l'attenzione profonda smorzando il ramo MLP.
3. **Specializzazione per KV-head di `v_res_logit`:** ad es. a `L12` `[0.0392, 0.0762, 0.5770]` prima del salto congiunto di tutte e 3 le head a `0.78–0.88` in `G13`.
4. **U-Net skips (`u_lambda`):** skip positivo forte a `L16←L1` (`+0.3198`) e `L13←L4` (`+0.1330`), negativo a `L17←L0` (`-0.1825`).

## 7. Come Incorporarlo negli Esperimenti Futuri
1. **Conferma multi-seed (`s1338` / `s1339`):** verificare la varianza inter-seed della ricetta `A2M32v2-40lin-fullce-LRk4`.
2. **Sfruttare l'anatomia appresa:** l'amplificazione di `ple_lambda` (`~2–3×`) e `attn_lambda` in profondità (`~2×`) suggerisce di testare inizializzazioni/scaling dedicati e la potatura selettiva degli skip `u_lambda`.

## 8. `EXP08C` — Cooldown Branch Control: `linear-tail-sqrt` (`A2M32v2-40lintail-fullce-LRk4-s1337`)

Per verificare se una coda `1-sqrt` nell'ultimo `25%` del cooldown (`frac > 0.75`, da step `16,479` a `18,310`) potesse estrarre quell'ultimo `0.0007` nats di margine rispetto a `40% linear`, abbiamo eseguito un branch controllato da `A2M32v2-40lin-fullce-LRk4-s1337/stage1_end.pt` (`005d1157…`, step `12,817`) su `NVIDIA A100-SXM4-40GB` (`logozzi-2109096`, app `ap-ysyd0KacAfrjeMcfag7kIn`, tag `run/A2M32v2-40lintail-fullce-LRk4-s1337` @ `1af59f4`, `--skip-benchmarks`, `23` file leggeri in [`../runs/A2M32v2-40lintail-fullce-LRk4-s1337/`](../runs/A2M32v2-40lintail-fullce-LRk4-s1337/), `final_l3_mix.pt` SHA256 `a04fbe4b3f433a39b1608a8fbb7112a40395eb4bbb3361d66fb8f62a1062a935`):

- **Risultato finale (`128 × 2048` frozen val):** `bs=20` **`CE = 2.9110860974`** (`PPL = 18.3767`), `bs=4` `CE = 2.9110683575` (`PPL = 18.3764`), **`+0.0011518672` nats peggio del tronco `40lin` (`2.9099342301`)** (`-0.098160` vs `CD-C0-s1337`, `-0.097075` vs target). Costo: `1.9967 h` wall (`1.8852 h` train) / **`$4.5657`** (`$4.56573650`).
- **Traiettoria della coda (`16,500 → 18,310`):**

| Step | `linear-tail-sqrt` CE | `40lin` Trunk CE | Δ (`tail - 40lin`) |
|---:|---:|---:|---:|
| `16,500` | `2.970763` | `2.971833` | `-0.001070` |
| `16,750` | `2.952235` | `2.961726` | `-0.009491` |
| `17,000` | `2.939873` | `2.950871` | **`-0.010997`** |
| `17,250` | `2.931102` | `2.941279` | `-0.010177` |
| `17,500` | `2.924248` | `2.932668` | `-0.008420` |
| `17,750` | `2.918697` | `2.924111` | `-0.005415` |
| `18,000` | `2.914259` | `2.916567` | `-0.002308` |
| `18,250` | `2.911224` | `2.910240` | `+0.000984` |
| `18,310` | **`2.911086`** | **`2.909934`** | **`+0.001152`** |

- **Diagnosi & Verdetto:** `linear-tail-sqrt` scatta avanti fino a **`-0.0110` nats** a step `17,000` grazie al decadimento iniziale più rapido, ma poi si blocca sulla coda a LR troppo basso (`lr = 5.3e-5` a `18,000`, guadagnando solo `-0.020016` da `17,250→18,310` contro `-0.031345` di `40lin`) venendo superato da `40% linear` dopo step `18,000` (`+0.000984` a `18,250`, `+0.001152` a `18,310`). **`A2M32v2-40lin-fullce-LRk4-s1337` (`CE = 2.909934`, `-0.099312` nats vs `C0`) rimane il nostro miglior modello a 3B.**

> **Addendum `EXP09` (`2026-12-06`):** in [`EXP09_COMPLETE_ABLATION_AND_MULTISEED.md`](EXP09_COMPLETE_ABLATION_AND_MULTISEED.md), la replica `s1338` (`2.910908`) fissa la media 2-seed a **`2.910421 ± 0.000487`** (`-0.097042` vs 2-seed `C0`), l'isolamento `30lin` (`2.918226`) quantifica il `40% linear` a **`-0.008292` nats**, l'isolamento `v1` (`2.912312`) quantifica `v1 → v2` a **`-0.002378` nats**, e il leave-one-out su `200M` mostra che **`--branch-scale` genera il `102.4%`** del guadagno di `v2`.
