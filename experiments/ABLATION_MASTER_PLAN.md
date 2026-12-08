# Master Plan — 3-Tier Impeccable Ablation & Multi-Seed Closure

> **Obiettivo:** chiudere ogni anello causale mancante e la replicazione multi-seed per il record Track A [`A2M32v2-40lin-fullce-LRk4-s1337`](runs/A2M32v2-40lin-fullce-LRk4-s1337/) (`CE = 2.909934`, `-0.099312` nats vs `CD-C0-s1337`), descritto in [`../docs/experiments/EXP04_ROAD_TO_0099_NATS_FINAL_REPORT.md`](../docs/experiments/EXP04_ROAD_TO_0099_NATS_FINAL_REPORT.md).

---

## 1. Cost Summary

| Tier | Scope | Runs | Est. GPU-h | Est. Cost (A100-40GB) | Cumulative |
|---|---|---:|---:|---:|---:|
| **Tier 1** | Multi-Seed Scientific Closure (`seed=1338`, 3B) | 3 | `~15.11 h` | **`~$33.05`** | `$33.05` |
| **Tier 2** | 3B Causal Isolation (`seed=1337`, 3B) | 3 | `~17.15 h` | **`~$37.50`** | **`$70.55`** (`Tier 1+2`) |
| **Tier 3** | `mini_200m` Micro-Ablations (`seed=1337`, 200M) | 6 | `~3.98 h` | **`~$8.70`** | **`$79.25`** (`Full Tier 1+2+3`) |

---

## 2. Tier 1 — Multi-Seed Scientific Closure (`seed=1338`, 3 runs, `~$33.05`)

Verifica che i tre cardini del percorso `C0 → LRk3 → EXP08B` non dipendano dal seed `1337`:

| Run ID | Config | Corpus / Budget | Est. Cost | Cosa dimostra |
|---|---|---|---:|---|
| `CD-C0-s1338` | `18/640/8/2/3072/64`, `k=1`, `lin 30%`, `pr360` | `ultrafineweb_3b`, `seed=1338` | `$9.68` | Varianza inter-seed della baseline di controllo |
| `CD-LRk3-s1338` | `18/640/8/2/3072/64`, `k=3`, `lin 30%`, `pr360` | `ultrafineweb_3b`, `seed=1338` | `$9.57` | Replica indipendente del guadagno gratuito da `k=3` |
| `A2M32v2-40lin-fullce-LRk4-s1338` | `A2M32-v2`, `k=4`, `40% lin`, `full-softmax` | `ultrafineweb_3b`, `seed=1338` | `$13.80` | Replica multi-seed del record `EXP08B` |

---

## 3. Tier 2 — 3B Causal Isolation (`seed=1337`, 3 runs, `~$37.50`)

Isola a scala `3B` i fattori che in `EXP07`/`EXP08B` sono stati introdotti congiuntamente:

| Run ID | Config | Confronto Causale | Est. Cost | Cosa isola |
|---|---|---|---:|---|
| `A2M32-LRk3p5-s1337` | `A2M-32` (`D=768`, **NO `VR/X0`**), `k=3.5`, `30% lin`, `pr360` | vs `A2M32-VRX0-LRk3p5-s1337` (`2.919950`) | `~$11.50` | Isola il contributo puro di `D=768` vs `VR+X0` a 3B |
| `A2M32v2-30lin-pr360-LRk3p5-s1337` | `A2M32-v2`, `k=3.5`, `30% lin`, `pr360` | vs `A2M32-VRX0-LRk3p5-s1337` (`2.919950`) | `~$12.50` | Isola i `+93` scalari `v2` (`VR-per-head`, `U-Net`, `branch_scale`) a 3B |
| `A2M32v2-40lin-pr360-LRk4-s1337` | `A2M32-v2`, `k=4`, `40% lin`, **`pr360`** | vs `A2M32v2-40lin-fullce-LRk4-s1337` (`2.909934`) | `~$13.50` | Isola `full-softmax` vs `pr360` a 3B |

---

## 4. Tier 3 — `mini_200m` Micro-Ablations (`seed=1337`, 6 pilots, `~$8.70`)

Dissezione fine su `mini_200m` (`199,884,800` token, `--skip-benchmarks`) prima di eventuali ulteriori cambi architetturali o di cooldown:

| Run ID | Config | Confronto | Est. Cost | Cosa isola |
|---|---|---|---:|---|
| `PILOT-A2W-X0only-k4-s1337` | `A2W` + `--x0-residual` ONLY, `k=4` | vs `PILOT-A2W-VRonly-k4` (`3.480639`) & `VRX0` (`3.468622`) | `~$1.25` | Chiude la dissezione `VR` vs `X0` (verifica interazione `VR×X0`) |
| `PILOT-A2M32-branchscale-k4-s1337` | `v1` + `--branch-scale` ONLY, `k=4` | vs `v1-k4` (`3.440286`) & `v2-k4` (`3.433631`) | `~$1.58` | Quota `branch_scale` (`+54` scalari) in `A2M32-v2` |
| `PILOT-A2M32-vrhead-k4-s1337` | `v1` + `--value-residual-per-head` ONLY, `k=4` | vs `v1-k4` & `v2-k4` | `~$1.58` | Quota `VR-per-head` (`+34` scalari) in `A2M32-v2` |
| `PILOT-A2M32-unetskip-k4-s1337` | `v1` + `--unet-skip` ONLY, `k=4` | vs `v1-k4` & `v2-k4` | `~$1.59` | Quota `unet_skip` (`+5` scalari) in `A2M32-v2` |
| `PILOT-A2M32v2-45lin-k5-s1337` | `v2`, `fullce`, `k=5`, `45% linear` (`s671`) | vs `40lin-k5` (`3.422527`) | `~$1.35` | Verifica se la durata ottima del cooldown supera il `40%` |
| `PILOT-A2M32v2-50lin-k5-s1337` | `v2`, `fullce`, `k=5`, `50% linear` (`s610`) | vs `40lin-k5` (`3.422527`) | `~$1.35` | Verifica l'altro lato della curva (U-curve `40% / 45% / 50%`) |

---

## 5. Execution Order (If Budget-Constrained) & Protocol Rules

1. **Ordine consigliato sotto vincolo di budget:**
   1. **Tier 3 prima (`~$8.70`):** costo minimo, chiude subito `VR×X0`, la scomposizione di `A2M32-v2` e l'ottimo `40% vs 45% vs 50%`.
   2. **`A2M32v2-40lin-fullce-LRk4-s1338` + `CD-C0-s1338` (`~$23.48`):** replica multi-seed minima del record e del controllo.
   3. **`CD-LRk3-s1338` (`~$9.57`)** per completare Tier 1 (`$33.05`).
   4. **Tier 2 (`~$37.50`)** in ordine: `A2M32-LRk3p5-s1337` → `A2M32v2-30lin-pr360-LRk3p5-s1337` → `A2M32v2-40lin-pr360-LRk4-s1337`.
2. **Regole operative invarianti:**
   - **Tag:** ogni run valutata parte da un tag Git `run/<Run ID>` su albero pulito (zero `.pt`/`.bin` in Git).
   - **Corpus:** `data/ultrafineweb_3b/` (`72b2c7cd…`, `2,999,910,400` token) per Tier 1 & 2; `mini_200m` (`53687c3c…`, `199,884,800` token) per Tier 3. Mai confrontare CE tra `200M` e `3B`.
   - **Seed & Logging:** `seed=1338` per Tier 1, `seed=1337` per Tier 2 & 3; tutte le run (incluse negative/fallite) vanno registrate in [`LEDGER.md`](LEDGER.md).

---

## 6. Finalized 3-Account (`$90`) Bin-Packed Execution Schedule (`EXP09`)

Con 3 account Modal da `$30.00` ciascuno (`$90.00` cap totale), il piano operativo `EXP09` alloca **13 run** (`~$80.40` stimati totali, **`$2.40–$3.60`** di buffer per account) con isolamento causale completo e slot adattivo in Wave-2:

| Account Modal | Cap | Run Assegnate (`Tag = run/<Run ID>`) | Est. Cost | Buffer |
|---|---:|---|---:|---:|
| **`matteologozzi25`** | `$30.00` | `CD-C0-s1338` (`$9.68`) + `CD-LRk3-s1338` (`$9.57`) + 5 pilot `mini_200m` (`PILOT-A2W-X0only-k4-s1337`, `PILOT-A2M32-v2-branch-only-k4-s1337`, `PILOT-A2M32-v2-vrhead-only-k4-s1337`, `PILOT-A2M32-v2-unet-only-k4-s1337`, `PILOT-CD-LRk3-wd033-s1337`, `~$7.15`) | **`~$26.40`** | `~$3.60` |
| **`modalspam1`** | `$30.00` | `A2M32v2-40lin-fullce-LRk4-s1338` (`$13.80`) + `A2M32v2-30lin-fullce-LRk4-s1337` (`$13.80`) | **`~$27.60`** | `~$2.40` |
| **`modalspam2`** | `$30.00` | **Wave-1:** `PILOT-A2M32v2-45lin-k5-s1337` (`$1.40`) + `PILOT-A2M32v2-50lin-k5-s1337` (`$1.40`) + `A2M32-noVRX0-LRk3p5-s1337` (`$11.80`) · **Wave-2 (Adattivo):** default `A2M32-VRX0-40lin-fullce-LRk4-s1337` (`$11.80`, isolamento 1-fattore `v1 vs v2` a 3B) oppure push 3B `45%/50% linear` se Wave-1 guadagna `≥ 0.003` nats su `40% linear` | **`~$26.40`** | `~$3.60` |
| **Totale `EXP09`** | **`$90.00`** | **13 run taggate** (`7` `mini_200m` + `6` `3B`) | **`~$80.40`** | **`~$9.60`** |

---

## 7. Execution Closure — `EXP09` Complete

Tutte le **13 run** di `EXP09` sono state eseguite, raccolte senza `.pt` in `experiments/runs/` e verificate su `matteologozzi25` (`$27.10`, `$2.90` residui), `modalspam1` (`$27.66`, `$2.34` residui) e `modalspam2` (`$28.60`, `$1.40` residui):
- **Spesa effettiva:** **`$83.3620` metered** (`38.08 GPU-h`, `$0` billed) contro `$80.40` stimati (`$6.64` crediti residui complessivi).
- **Esiti principali:**
  1. **Multi-seed (`s1337` vs `s1338`):** `CD-C0` `3.007463 ± 0.001784`; `CD-LRk3` `2.987589 ± 0.002172` (paired `-0.019874 ± 0.000389`, chiude `LR-3`); flagship `A2M32v2-40lin-fullce-LRk4` **`2.910421 ± 0.000487`** (paired `-0.097042 ± 0.002271` vs `CD-C0`, target superato a `s15750` su entrambi i seed).
  2. **Isolamenti `3B`:** `VR+X0` = `-0.027537` (`108.9%` transfer da 200M); `30% → 40% linear` = `-0.008292` (`2.20×` amplificazione); `v1 → v2` = `-0.002378`; `pr360` lossless (`+0.000654` vs `fullce`).
  3. **Micro-ablation `200M`:** `VR × X0` super-additivo (`126.2%`), **`--branch-scale` ONLY = `102.4%` di `v2`** (`3.433468` vs `3.433631`), `wd=0.0333` (`98.64%` dinamica LR), e U-curve cooldown (`45%` `3.422341`, `50%` `3.423868`).
- **Documentazione completa:** [`studies/EXP09_COMPLETE_ABLATION_AND_MULTISEED.md`](studies/EXP09_COMPLETE_ABLATION_AND_MULTISEED.md) e [`../docs/experiments/EXP05_COMPLETE_ABLATION_AND_ORTHOGONALITY_REPORT.md`](../docs/experiments/EXP05_COMPLETE_ABLATION_AND_ORTHOGONALITY_REPORT.md).
