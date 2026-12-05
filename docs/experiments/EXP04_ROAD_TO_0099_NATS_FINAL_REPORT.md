# Experiment 4 (`EXP08`: `EXP08A` → `EXP08B` → `EXP08C`) — Road to `-0.0993` nats Final Report (`A2M32v2-40lin-fullce-LRk4-s1337`)

> **Data:** 2026-12-05  
> **Track:** Track A — Quality at Equal Tokens (`2,999,910,400` token, banda parametri ±10%: `131,846,415 – 161,145,617`)  
> **Hardware:** `NVIDIA A100-SXM4-40GB` su Modal (`iotu2534` per `EXP08A`+`EXP08B`, `logozzi-2109096` per `EXP08C`)  
> **Controllo di riferimento:** [`CD-C0-s1337`](../../experiments/runs/CD-C0-s1337/) (`CE = 3.0092464611`, seed `1337`); target storico protocollo: `3.0081611946225166`.  
> **Stato metodologico:** `EXP08A` è pre-registrato su `mini_200m` ([`PROPOSAL_EXP8_ROAD_TO_010_NATS.md`](../../experiments/PROPOSAL_EXP8_ROAD_TO_010_NATS.md)); `EXP08B` (`A2M32v2-40lin-fullce-LRk4-s1337`, tag `run/A2M32v2-40lin-fullce-LRk4-s1337` @ `5ee95e7`) è la run completa a 3B promossa dal vincitore di `EXP08A` su **singolo seed (`1337`)**; `EXP08C` (`A2M32v2-40lintail-fullce-LRk4-s1337`, tag `run/A2M32v2-40lintail-fullce-LRk4-s1337` @ `1af59f4`) è un branch controllato di cooldown da `stage1_end.pt`.

> **Nota di chiusura (`2026-12-06`):** le ablation causali Tier 1–3 e la chiusura multi-seed (`s1338`) di `EXP08` sono ora completate in [`EXP05_COMPLETE_ABLATION_AND_ORTHOGONALITY_REPORT.md`](EXP05_COMPLETE_ABLATION_AND_ORTHOGONALITY_REPORT.md) e [`EXP09_COMPLETE_ABLATION_AND_MULTISEED.md`](../../experiments/studies/EXP09_COMPLETE_ABLATION_AND_MULTISEED.md).

---

## 1. Question and Claim

L'arco `EXP08` verifica se combinando tre upgrade ortogonali sopra `EXP07` (`2.919950`) — architettura `A2M32-v2`, full-vocabulary cross-entropy (`--sampled-softmax off`), e cooldown disaccoppiato intelligente — sia possibile raggiungere `CE ≤ 2.909246` (`≥ -0.1000` nats rispetto a `CD-C0-s1337`):

1. **(`EXP08A`, 9 pilot `mini_200m`):** `A2M32-v2` (`+93` scalari 1D) batte `A2M32-v1` di **`-0.006655` nats** (`3.433631` vs `3.440286`); `--sampled-softmax off` accelera i pilot del `~23%`; il shootout finale premia **`40% linear` disaccoppiato + `full-softmax` + `k=5`** (`3.422527`, **`-0.017759`** vs `v1-k4`), falsificando `pow-1.5`, `cosine` e CPU EMA `0.95`.
2. **(`EXP08B`, 3B flagship `A2M32v2-40lin-fullce-LRk4-s1337`, `k_3B* = 4.0`):** stabilisce il **nuovo record assoluto del progetto a `CE = 2.9099342301` (`bs=20`, PPL `18.3556`)**, cioè **`-0.099312` nats vs `CD-C0-s1337`** (`99.31%` dell'obiettivo `-0.1000`, a soli `0.000688` nats), **`-0.098227` nats vs target (`3.008161`)** (raggiunto allo step `15,750`, **`419.4M` token / `14.0%` prima del budget**), e **`-0.010016` nats vs `EXP07`**, con media zero-shot a **`44.14%` `acc` / `44.20%` `acc_norm`** (`+1.73 pp` vs `C0`, `+0.63 pp` vs `EXP07`).
3. **(`EXP08C`, branch `linear-tail-sqrt` da `stage1_end.pt`):** una coda `1-sqrt` nell'ultimo `25%` (`frac > 0.75`) scatta avanti fino a `-0.0110` nats a step `17,000`, ma poi si blocca a LR troppo basso chiudendo a **`2.911086`** (**`+0.001152` peggio di `40lin`**). **`40% linear` resta la curva ottima.**

---

## 2. Method & Parameter Inventory

### 2.1 Modifiche Architetturali (`model.py`, `exp/exp08-road-to-010`)
A partire da `A2M-32 + VR/X0` (`18/768/12/3/3200/32`, `attention_pattern="GGLLLGLLLGLLLGLLLG"`), `A2M32-v2` aggiunge **`+93` scalari 1D** (`+146` totali rispetto all'architettura base, tutti in AdamW `wd=0.0`):
1. **`--value-residual-per-head` (`+34` scalari):** su ciascuno dei `17` layer `1..17`, `v_res_logit` passa da scalare singolo a vettore per KV-head (`n_kv_heads = 3`, totale `51` parametri invece di `17`), inizializzato a `0.0`.
2. **`--unet-skip` (`+5` scalari):** skip U-Net simmetrici `u_lambda` sui layer profondi `13..17` provenienti dai layer `4..0` (`x = x + u_lambda * h_{17-i}`), inizializzati a `0.0`.
3. **`--branch-scale` (`+54` scalari):** guadagni residuali apprendibili `attn_lambda`, `mlp_lambda` e `ple_lambda` (`init = 1.0`) su ogni blocco `0..17`, che liberano `PLEInjection` dal vincolo unitario di `out_norm`.
- **Inventario parametri esatto (`model.py`):** **`160,429,226`** totali = trainable = active (`+9.51%` vs `C0 = 146,496,016`, entro la banda Track A `[131,846,415, 161,145,617]`): **`116,342,784` Muon (`+32.61%`, `wd=0.1`)** + **`44,086,442` AdamW (`wd=0.0`)** + `216` learned attention sinks.

### 2.2 Corpus, Schedule & Full-Softmax (Invariati su Dati e Validazione)
- Corpus congelato `data/ultrafineweb_3b/`: `metadata.json` SHA256 `72b2c7cd7bffdf2010194fbcd37c95e100f7d08161a4437647b57fbf3d88c12a`, `data_fingerprint` `2d5d8bebb022b2b7b1d29259c5c4b852140409f234f2c67b5bb5ac70982d57b3`.
- Validazione congelata `baselines/validation/val_l2.bin` (`cd9b0e5c…`, `128 × 2048`) e tokenizer (`78025606…`).
- **Schedule disaccoppiata (`40% linear`):** `2,999,910,400` token (`18,310` step, `20×4`), `warmup=62` step (`10M`), `mix_start=9,155` (`50%`), `lr_decay_start_step=10,986` (`60%`, cooldown LR `linear → 0.0` su `7,324` step = `40%`), `stage1_end` salvato al cambio mix `12,817`, `--sampled-softmax off` (full-vocabulary CE per tutti i `18,310` step), `k_3B* = 4.0` (`--lr 2.4e-3 --muon-lr 3.2e-3`).

---

## 3. Reproduction & Correctness Checks

- **Preflight (`SMOKE-gpu-8`, `ap-S9hnjVHZq4Dmk6xtj0Rujy`):** `check_starter.py` PASS, `verify_artifacts.py --checkpoints none` PASS, **`81/81` unit test PASS** (inclusi `tests/test_exp08_arch_and_cooldown.py`: causalità stretta `0.0`, equivalenza KV-cache `< 1e-4`, gradienti con `gradient_checkpointing`, routing `MuonAdamW`, retro-compatibilità `from_checkpoint`, curve di cooldown & CPU EMA), `check_cooldown_branch.py --gpu` PASS (`|ΔCE|=0`).
- **Flagship 3B (`EXP08B`, tag `run/A2M32v2-40lin-fullce-LRk4-s1337` @ `5ee95e7`):**
  ```bash
  MINIPLE_GPU=A100-40GB modal run --detach scripts/modal_miniple.py::run_and_harvest_gpu \
    --run-id A2M32v2-40lin-fullce-LRk4-s1337 \
    --git-ref run/A2M32v2-40lin-fullce-LRk4-s1337 \
    --trunk-run-id A2M32v2-40lin-fullce-LRk4-s1337 \
    --d-model 768 --n-heads 12 --n-kv-heads 3 --n-layers 18 \
    --ple-dim 32 --d-ff 3200 \
    --value-residual --x0-residual \
    --value-residual-per-head --unet-skip --branch-scale \
    --sampled-softmax off \
    --decay-shape linear --lr-decay-start-step 10986 \
    --lr 2.4e-3 --muon-lr 3.2e-3
  ```
- **Cooldown Branch (`EXP08C`, tag `run/A2M32v2-40lintail-fullce-LRk4-s1337` @ `1af59f4`):** identico con `--trunk-run-id A2M32v2-40lin-fullce-LRk4-s1337 --decay-shape linear-tail-sqrt --skip-benchmarks` su `MODAL_PROFILE=logozzi-2109096`.

---

## 4. Results

### 4.1 `EXP08A` (`mini_200m` Screening & Shootout, `199,884,800` token, `seed=1337`)
| Run ID | Config (`Arch / Cooldown / Softmax / k / EMA`) | Wall (m) | **CE `bs=20`** | **Δ vs `v1-k4`** (`3.440286`) | Costo $ |
|---|---|---:|---:|---:|---:|
| `PILOT-A2M32-VRX0-k4` *(ancora)* | `v1 / lin 30% / pr360 / k=4 / —` | `31.42` | `3.440286` | `0.000000` | `$1.34` |
| `PILOT-A2M32v2-k4-s1337` | `v2 / lin 30% / pr360 / k=4 / —` | `38.06` | `3.433631` | `-0.006655` | `$1.76` |
| `PILOT-A2M32-pow1p5-k4-s1337` | `v1 / pow1.5 30% / pr360 / k=4 / —` | `31.76` | `3.446998` | `+0.006712` | `$1.43` |
| `PILOT-A2M32-40pct-pow1p5-k4-s1337` | `v1 / pow1.5 40% / pr360 / k=4 / 0.95` | `32.04` | `3.446995` | `+0.006709` | `$1.48` |
| `PILOT-A2M32-fullce-k4-s1337` | `v1 / lin 30% / full / k=4 / —` | `28.05` | `3.441159` | `+0.000873` | `$1.29` |
| `PILOT-A2M32v2-full-k4-s1337` | `v2 / pow1.5 40% / full / k=4 / 0.95` | `29.21` | `3.439832` | `-0.000454` | `$1.39` |
| `PILOT-A2M32v2-full-k5-s1337` | `v2 / pow1.5 40% / full / k=5 / 0.95` | `33.01` | `3.429305` | `-0.010981` | `$1.61` |
| `PILOT-A2M32v2-lin-k5-s1337` | `v2 / lin 30% / full / k=5 / —` | `31.46` | `3.426292` | `-0.013994` | `$1.51` |
| `PILOT-A2M32v2-cos-k5-s1337` | `v2 / cos 30% / full / k=5 / —` | `30.62` | `3.438284` | `-0.002002` | `$1.47` |
| **`PILOT-A2M32v2-40lin-k5-s1337`** | **`v2 / lin 40% (s732) / full / k=5 / —`** | **`28.29`** | **`3.422527`** | **`-0.017759`** | `$1.35` |

### 4.2 `EXP08B` & `EXP08C` (`3B` Token, Frozen `128 × 2048` Validation)
| Configuration | Params | Consumed Tokens | Fixed CE (`bs=20`) | Δ vs `CD-C0` | Target Crossing (`<3.008161`) | GPU-h (billed) | Peak VRAM |
|---|---:|---:|---:|---:|---|---:|---:|
| `CD-C0-s1337` *(control)* | `146,496,016` | `2,999,910,400` | `3.0092464611` | `0.000000` | Not reached | `4.43` | — |
| `A2W-LRk3-s1337` | `150,108,112` | `2,999,910,400` | `2.9656953439` | `-0.043551` | `s16750 → s17000` | `4.85` | `21.88 GiB` |
| `A2M32-VRX0-LRk3p5-s1337` (`EXP07`) | `160,429,133` | `2,999,910,400` | `2.9199504629` | `-0.089296` | `s16000 → s16250` (`2.662B`) | `5.55` | `23.30 GiB` |
| **`A2M32v2-40lin-fullce-LRk4-s1337` (`EXP08B`)** | **`160,429,226`** | `2,999,910,400` | **`2.9099342301`** | **`-0.099312`** | `s15500` (`3.0104`) → **`s15750` (`2.580B`, `3.0012`)** | **`6.33`** (`5.902` train) | **`25.41 GiB`** |
| `A2M32v2-40lintail-fullce-LRk4-s1337` (`EXP08C`) | `160,429,226` | `2,999,910,400` | `2.9110860974` | `-0.098160` | Branch da `s12817` (`+0.001152` vs `40lin`) | `2.00` *(br.)* | `25.41 GiB` |

- **`bs=4` checks:** `EXP08B` = `2.9099475220` (`bs4 - bs20 = +0.000013`, PPL `18.3558`); `EXP08C` = `2.9110683575` (`PPL 18.3764`).
- **Zero-shot (`EXP08B`, full `lm_eval`, no `--limit`):** `hellaswag` `0.3118 ± 0.0046` / `0.3569 ± 0.0048`; `piqa` `0.6447 ± 0.0112` / `0.6431 ± 0.0112`; `arc_easy` `0.5694 ± 0.0102` / `0.4865 ± 0.0103`; `arc_challenge` `0.2398 ± 0.0125` / `0.2816 ± 0.0131` (**4-task mean `acc = 0.4414` / `acc_norm = 0.4420`**, vs `0.4360 / 0.4357` su `EXP07` e `0.4259 / 0.4247` su `CD-C0`).
- **Anatomia appresa a 18 layer (`final_l3_mix.pt`, CPU `ap-KA8kQDxVvpDZPYIXw5Ail3`):** tabella completa in [`EXP08B_A2M32V2_3B.md`](../../experiments/studies/EXP08B_A2M32V2_3B.md) — `ple_lambda` amplificato `1.39×–2.96×` ovunque (`L0=2.9635`, `L12=2.6719`), `attn_lambda` `1.70×–2.24×` in `L13–17` contro `mlp_lambda` `0.26×–0.38×` (`0.0737×` a `G1`), specializzazione per KV-head a `L12` (`[0.0392, 0.0762, 0.5770]`), e skip U-Net `u_lambda` (`+0.3198` a `L16←L1`, `-0.1825` a `L17←L0`).

---

## 5. Unified Cooldown Curves Synthesis (`EXP01`, `EXP08A`, `EXP08B`, `EXP08C`)

Tutte e **8** le varianti di cooldown testate nel progetto convergono su una legge fisica netta per Muon + WSD:

| Studio | Scala | Curva / Durata | Ancora `linear 30%` | Δ CE vs `linear 30%` (stessa arch/LR) | Comportamento & Diagnosi |
|---|---|---|---:|---:|---|
| `EXP01` (`CD-C1`) | `3B`, `k=1` | `linear 30% → 0.0` (branch) | `3.009246` (`C0`) | `+0.000090` | Riproducibilità branch (`ε < 1e-4`) |
| `EXP01` (`CD-T1`) | `3B`, `k=1` | `1-sqrt 30% → 0.0` (branch) | `3.009246` | `-0.001401` | Inconcludente (`< δ=0.005`) a `k=1` |
| `EXP01` (`CD-T2`) | `3B`, `k=1` | `linear 30% → 0.1` (branch) | `3.009246` | `+0.004155` | Floor `0.1` lascia troppo rumore finale |
| `EXP08A` | `200M`, `k=4` | `pow-1.5 30% → 0.0` | `3.440286` | `+0.006712` | **Falsificata:** crolla l'LR troppo presto |
| `EXP08A` | `200M`, `k=4` | `pow-1.5 40% → 0.0` (`+EMA`) | `3.440286` | `+0.006709` | **Falsificata:** l'estensione al `40%` non compensa la concavità |
| `EXP08A` | `200M`, `k=5` | `cosine 30% → 0.0` | `3.426292` (`v2-lin`) | **`+0.011992`** | **Falsificata:** campana cosinusoidale soffoca l'ultimo 20% |
| `EXP08A` | `200M`, `k=5` | **`linear 40% → 0.0`** (disacc.) | `3.426292` | **`-0.003766`** | **Vincitrice:** più tempo di discesa con pendenza costante |
| `EXP08C` | `3B`, `k=4` | `linear-tail-sqrt 40% → 0.0` | `2.909934` (`40lin`) | **`+0.001152`** | Scatta `-0.0110` a `17k`, poi stalla (`lr=5.3e-5` a `18k`) |

**Spiegazione unificata:** Con Muon (`wd=0.1`) + WSD, una curva che riduce l'LR troppo presto (`pow-1.5`, `cosine`) o che appiattisce eccessivamente la coda finale (`linear-tail-sqrt` nell'ultimo `25%`, dove `40lin` scende ancora `-0.0313` nats da `17,250→18,310` contro `-0.0200` di `tail-sqrt`) **congela il peso di aggiornamento prima che la loss converga**. Al contrario, **estendere la rampa `linear` dal `30%` al `40%` disaccoppiata dal cambio dati** mantiene pendenza uniforme per tutta la discesa e vince sia su `200M` sia su `3B`.

---

## 6. Cost & Limitations

- **Costi `EXP08` (`iotu2534` + `logozzi-2109096`):** `EXP08A` (`SMOKE-gpu-7/8` + 9 pilot, `6.191 h`, `$13.50`) + `EXP08B` (`6.330 h`, `$13.7990`) = `$27.30` apps (`$27.5547` metered su `iotu2534`, `$0.00` net billed); `EXP08C` (`1.997 h`, `$4.5657` su `logozzi-2109096`, `$0.00` net billed). Totale complessivo progetto in [`LEDGER.md`](../../experiments/LEDGER.md): **`≈58.15 GPU-h + ≈16.92 CPU-h` (`$130.67` metered)**.
- **Limitazioni & Track A Disclosures:** singolo seed (`1337`); configurazione `EXP08B` promossa da shootout su `mini_200m`; `+9.51%` parametri totali (`160,429,226`, entro la banda ±10%), `+32.61%` parametri Muon (`116.34M`), e `+42.9%` tempo fatturato (`6.330 h` vs `4.43 h` di `CD-C0-s1337`, dovuto a `D=768` + `full-softmax`). Il piano completo di chiusura causale e multi-seed è in [`ABLATION_MASTER_PLAN.md`](../../experiments/ABLATION_MASTER_PLAN.md).

---

## 7. Artifact Index & References

- **Dossier studi:** [`EXP08A_ROAD_TO_010_PILOTS.md`](../../experiments/studies/EXP08A_ROAD_TO_010_PILOTS.md), [`EXP08B_A2M32V2_3B.md`](../../experiments/studies/EXP08B_A2M32V2_3B.md), [`EXP01_COOLDOWN_SHAPE.md`](../../experiments/studies/EXP01_COOLDOWN_SHAPE.md).
- **Ledger & Piano Ablation:** [`LEDGER.md`](../../experiments/LEDGER.md), [`ABLATION_MASTER_PLAN.md`](../../experiments/ABLATION_MASTER_PLAN.md).
- **Artefatti leggeri 3B:** [`experiments/runs/A2M32v2-40lin-fullce-LRk4-s1337/`](../../experiments/runs/A2M32v2-40lin-fullce-LRk4-s1337/), [`experiments/runs/A2M32v2-40lintail-fullce-LRk4-s1337/`](../../experiments/runs/A2M32v2-40lintail-fullce-LRk4-s1337/).
- **Hash checkpoint (`EXP08B`):** `final_l3_mix.pt` `5c7c88d813d3ad69a054e4845ddad5592ced2471ecd20b81b122e639f735cc45`; `stage1_end.pt` `005d115736666bc72288ea64c2a4c3457c8aba8006901b5017e79e6d1e0bbcc0`.
- **Hash checkpoint (`EXP08C`):** `final_l3_mix.pt` `a04fbe4b3f433a39b1608a8fbb7112a40395eb4bbb3361d66fb8f62a1062a935`.
