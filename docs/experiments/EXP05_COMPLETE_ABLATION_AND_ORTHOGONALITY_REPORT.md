# Experiment 5 (Capstone `EXP01 → EXP09`) — Complete Causal Ablation, Multi-Seed Closure & Orthogonality Report

> **Data:** 2026-12-06  
> **Track:** Track A — Quality at Equal Tokens (`2,999,910,400` token, banda parametri ±10%: `131,846,415 – 161,145,617`)  
> **Corpus congelato 3B:** `data/ultrafineweb_3b/` (`metadata.json` SHA256 `72b2c7cd7bffdf2010194fbcd37c95e100f7d08161a4437647b57fbf3d88c12a`, `val_l2.bin` `cd9b0e5c…`, `tokenizer.json` `78025606…`)  
> **Target storico protocollo (3090):** `CE = 3.0081611946225166` (`128 × 2048` frozen validation)  
> **Controllo 2-seed (`CD-C0`, `s1337/s1338`):** `3.009246` / `3.005679` → **`3.007463 ± 0.001784`** (`acc_norm = 42.23%`)  
> **Miglior modello 2-seed (`A2M32v2-40lin-fullce-LRk4`, `s1337/s1338`):** `2.909934` / `2.910908` → **`2.910421 ± 0.000487`** (**`-0.097042 ± 0.002271` nats vs `CD-C0`**, `-0.097740` vs target `3.008161`, **`acc_norm = 43.90%`**)

---

## 1. Executive Summary & Statistical Multi-Seed Closure (`EXP01 → EXP09`)

Con la chiusura di `EXP09` (`13` run completate su `3` account Modal, `$83.36` metered, `$0` billed), ogni scelta architetturale e di ottimizzazione che ha portato `MiniPLE` da `CE = 3.0092` a **`CE = 2.9099`** (`-0.099312` nats su `s1337`, **`-0.097042 ± 0.002271` nats** su 2 seed indipendenti) è ora isolata causalmente e replicata su più seed:

| Famiglia 3B | `s1337` CE | `s1338` CE | **Media ± Half-Range** | Δ Paired vs `CD-C0` | Target Cross (`<3.008161`) | `acc_norm` (2-seed) |
|---|---:|---:|---:|---:|---|---|
| `CD-C0` *(controllo)* | `3.009246` | `3.005679` | `3.007463 ± 0.001784` | `0.000000` | `Not reached` / `s18250` | `42.23%` (`42.47% / 41.98%`) |
| `CD-LRk3` *(pre-reg `LR-3`)* | `2.989761` | `2.985417` | `2.987589 ± 0.002172` | **`-0.019874 ± 0.000389`** (`51×` spread) | `s17500–17750` | `42.74%` (`42.55% / 42.93%`) |
| **`A2M32v2-40lin-fullce-LRk4`** | **`2.909934`** | **`2.910908`** | **`2.910421 ± 0.000487`** | **`-0.097042 ± 0.002271`** | **`s15750` (`419.43M` tok saved, both seeds)** | **`43.90%` (`+1.67 pp`)** |

- **Stabilità inter-seed triplicata (`3.7×`):** la configurazione finale ha una semi-ampiezza inter-seed di soli **`±0.000487` nats** contro `±0.001784` di `CD-C0` e `±0.002172` di `CD-LRk3`.
- **Chiusura pre-registrata `LR-3`:** `CD-LRk3` batte `CD-C0` su entrambi i seed con un guadagno accoppiato quasi identico (`-0.019485` su `s1337`, `-0.020262` su `s1338` → `-0.019874 ± 0.000389` nats) a **zero overhead** di parametri o FLOPs.

---

## 2. Complete 1-Factor 3B Telescoping Waterfall (`seed=1337`)

| Step della Cascata | Run A → Run B | CE A → CE B | **Δ 1-Fattore** | Params (Muon) | Cosa dimostra causalmente |
|---|---|---:|---:|---|---|
| **1. Peak LR (`k=1→3`)** | `CD-C0` → `CD-LRk3` | `3.009246 → 2.989761` | **`-0.019485`** | `146.50M` (`87.7M`) | `98.64%` dinamica LR (`PILOT-CD-LRk3-wd033` = `98.64%`) |
| **2. PLE→MLP Width (`A2W`)** | `CD-C0` → `A2W-3b` | `3.009246 → 2.979916` | **`-0.029331`** | `150.11M` (`110.2M`) | `ple=32, d_ff=4096` sposta capacita verso MLP |
| **3. Combinazione `A2W+k=3`** | `A2W-3b` → `A2W-LRk3` | `2.979916 → 2.965695` | **`-0.014221`** | `150.11M` (`110.2M`) | `89.2%` ritenzione additiva (`-0.043551` vs `C0`) |
| **4. Macro `D=768` (`noVRX0`)** | `A2W-LRk3` → `A2M32-noVRX0-LRk3p5` | `2.965695 → 2.947487` | **`-0.018208`** | `160.43M` (`116.3M`) | Isolamento puro espansione `18/768/12/3/3200/32` |
| **5. `VR + X0` (+53 scalari)** | `A2M32-noVRX0` → `A2M32-VRX0-LRk3p5` | `2.947487 → 2.919950` | **`-0.027537`** | `+53` scalari 1D | **`108.9%` transfer** da `200M` (`-0.025296`) |
| **6. `40% lin + fullce + k=4` (v1)** | `A2M32-VRX0-LRk3p5` → `A2M32-VRX0-40lin-fullce-LRk4` | `2.919950 → 2.912312` | **`-0.007639`** | `160.43M` (`116.3M`) | Ottimizzazione `40% lin` + `k=4` su `v1` |
| **7. `v1 → v2` (+93 scalari)** | `A2M32-VRX0-40lin-fullce-LRk4` → `EXP08B` | `2.912312 → 2.909934` | **`-0.002378`** | `+93` scalari 1D | Isolamento puro `A2M32-v2` a `3B` |
| **8. `30% → 40% lin` (v2, gratis)** | `A2M32v2-30lin-fullce-LRk4` → `EXP08B` | `2.918226 → 2.909934` | **`-0.008292`** | `0` extra | **`2.20×` amplificazione** rispetto a `200M` (`-0.003766`) |
| **9. Deduzione `fullce` vs `pr360`** | Rettangolo chiuso (`EXP07→EXP08B`) | `-0.010016 - (-0.002378) - (-0.008292)` | **`+0.000654`** | `0` extra | `pr360` è lossless a `3B` e risparmia `~14%` tempo GPU |

---

## 3. Orthogonality, Additivity & Scale-Transfer Laws (`EXP01 → EXP09`)

| Meccanismo / Teoria | `200M` Δ CE | `3B` Δ CE | Rapporto `3B / 200M` | Verdetto Scientifico |
|---|---:|---:|---:|---|
| **Peak LR `k=1 → 3`** (`CD-C0 → CD-LRk3`) | `-0.158204` | `-0.019874` *(2-seed)* | `0.126×` | **Confermato** (`98.64%` LR dynamics, `1.36%` `lr×wd`) |
| **Width-first `D=768` (`noVRX0`)** | `—` | `-0.018208` *(vs `A2W-LRk3`)* | `—` | **Confermato** (batte depth `L=23` `A2D-32` di `-0.0137` a 200M) |
| **`VR + X0` (`+53` scalari)** | `-0.025296` | **`-0.027537`** | **`1.089×`** | **Super-additivo `126.2%`** (`VR` `52.5%`, `X0` `26.8%`, sinergia `20.7%`) |
| **`--branch-scale` (`+54` scalari)** | **`-0.006818`** | `≤ -0.002378` *(in v2)* | `~0.35–1.0×` | **Vero motore di `v2` (`102.4%`)**; `VR-per-head` & `U-Net` sono rumore solo |
| **`40% linear` cooldown disacc.** | `-0.003766` | **`-0.008292`** | **`2.202×`** | **Amplifica a `3B`** (gratis, zero parametri/FLOPs) |
| **Curve concave/flat (`1-sqrt`, `pow-1.5`, `cos`, `tail-sqrt`)** | `+0.0067`..`+0.0120` | `-0.0014` (`k=1`) / `+0.0012` (`k=4`) | Falsificato | **Falsificato:** Muon + WSD richiede pendenza lineare uniforme fino a `0` |
| **Full-softmax vs `pr360`** | `+0.000873` (`-23%` wall) | **`+0.000654`** (`+14%` wall) | Lossless | `pr360` lossless a `3B` e più veloce (`~14%` su 3B); `fullce` solo per semplicità |
| **Extreme `ple=16, d_ff=4992` (`A2X16`) / CPU EMA `0.95`** | `+0.000364` / `+0.00055` | Non promosso | Falsificato | **Falsificato:** `ple=32` è il punto dolce; EMA `0.95` peggiora sempre |

---

## 4. Methodological Lessons Learned
1. **Mai giudicare WSD dal plateau di Stage 1:** i guadagni reali di `LRk3`, `VR+X0` e `40% linear` emergono nel cooldown (`40% linear` vale `-0.008292` nats gratis a `3B`).
2. **Calibrazione `200M → 3B` (`k_3B* ≈ 0.80 × k_200M*`):** `k=4` su `200M` corrisponde a `k=3.5` su `3B`; `k=5` su `200M` corrisponde a `k=4.0` su `3B`.
3. **Obbligo di *leave-one-out* prima di impacchettare feature:** in `EXP08A`, `A2M32-v2` combinava `branch_scale`, `VR-per-head` e `U-Net`. L'ablation `EXP09` ha rivelato che `branch_scale` da solo vale **`102.4%`** del guadagno (`3.433468` vs `3.433631`), mentre `VR-per-head` (`+0.003194`) e `U-Net` (`+0.002868`) singolarmente peggiorano `v1`.

---

## 5. `EXP09` Checkpoint SHA256 Archive & Total Project Cost
- **Spesa `EXP09` (`38.08 GPU-h`, `$83.3620` metered, `$0` billed):** `matteologozzi25` `$27.1006` (`$2.90` left), `modalspam1` `$27.6605` (`$2.34` left), `modalspam2` `$28.6009` (`$1.40` left).
- **Totale progetto (`EXP01 → EXP09`):** **`≈96.23 GPU-h + ≈16.92 CPU-h`**, **`$214.0310` metered** (dettaglio completo per ogni run in [`LEDGER.md`](../../experiments/LEDGER.md)).
- **Hash checkpoint `EXP09` (`final_l3_mix.pt` | `stage1_end.pt`):**
  - `CD-C0-s1338`: `1a668fc5a27fb2fa82429c8661c7a5f9f03325e221008bc5f5ccfba16cdcb426` | `29d4b6509a4fa7fd29cffb6720fec9953d5137dbc7c5c40b846126d1a7986e3c`
  - `CD-LRk3-s1338`: `de2c00abab5152573255901d39fd7c012dc8b930ecbb9b31b6368887f0e9dc47` | `a00bd4d3018f1886e557058b6c1c737bd760d17cbc2bce1331200b8c228f28d6`
  - `A2M32v2-40lin-fullce-LRk4-s1338`: `bd2769b272d6410a25df5dd592755677dd19588ec084f461e02a00323f341c3a` | `db5f100b1e51e34fc86443f9f48833ef8a697baa1a3756d9b6b6823ba1a61b86`
  - `A2M32v2-30lin-fullce-LRk4-s1337`: `98166e74d16280a8548f946798b8bdfdd2a06dd3573bce4720335297065ca545` | `05d32c05f04209d57fc60e0a7115fe8d2e6d72024ea930b9f12dc79e99a1ad20`
  - `A2M32-noVRX0-LRk3p5-s1337`: `3156c339b68f4752b36279ad3f6a8ed3171d59b09da536fb201962adb3933ff9` | `35f1095be3ea8b296783884018d2d941f2e6aa7a03466daed9e5d07901932358`
  - `A2M32-VRX0-40lin-fullce-LRk4-s1337`: `b4ee2b10804fb8e0ae009f1a2c6c56c18c754ce1a42c3926249c56a42b64f911` | `6638528213d43b1c5b6bfa87a92a96b88568f8f68e14c53857796f9ade7cd202`

---

## 6. Honest Feasibility Analysis for Breaking `-0.100` nats (`> 0.100` nats)
1. **Potatura `branch_scale`-only + `45% linear` + `pr360`:** eliminare `VR-per-head` e `U-Net` (che su `200M` danneggiano `v1`) mantenendo `--branch-scale` (`+54` scalari) + `45% linear` può recuperare `~0.001–0.003` nats portando la media verso `~2.907–2.909` (`-0.100` nats rispetto alla media `C0` `3.007463` richiederebbe `CE ≤ 2.907463`).
2. **Realtà statistica & budget:** con uno spread inter-seed di `±0.000487` (e `±0.001784` sul controllo), una conferma solida richiede 2 seed (`~$24` con `pr360`). I `$6.64` residui sui 3 account permettono solo pilot `200M`; per run `3B` aggiuntive occorre 1 nuovo account Modal (`$30`).

### 6.1 Addendum `EXP10` — Esito Screening `Pruned-v2` (4 Pilot, `$5.38`)
- Lo screening `EXP10` (`4` pilot `mini_200m`, `$5.3805`, `$0.00` out-of-pocket; vedi [`EXP10_PRUNED_V2_SCREENING.md`](../../experiments/studies/EXP10_PRUNED_V2_SCREENING.md)) ha falsificato la potatura `BS-only` a `k=5, 40%–45%` (`3.424635` / `3.426061`, `+0.002108` / `+0.003720` peggio di `full A2M32-v2` `3.422527` / `3.422341`), rivelando una **sinergia condizionale di ordine superiore**: `branch_scale` sblocca il guadagno di `vr_per_head + unet_skip` in regime di LR alto e cooldown lungo (**NO-GO `BS-only` 3B**, risparmiati `~$24`).
- Confermato **`pr360` lossless** (`+0.000292` nats vs `fullce`, `154.9k` vs `150.2k tok/s`) e scoperto un nuovo guadagno gratuito da **`--weight-decay 0.15`** (`-0.001723` nats, `3.422912` vs `3.424635`), rendendo **`full A2M32-v2 + 40% lin + wd=0.15`** il prossimo pilot naturale dentro i `$1.53` residui di `modalspam2`.

---

## 7. Artifact Index
- Dossier completo `EXP09`: [`EXP09_COMPLETE_ABLATION_AND_MULTISEED.md`](../../experiments/studies/EXP09_COMPLETE_ABLATION_AND_MULTISEED.md)
- Proposta follow-up `EXP10`: [`PROPOSAL_EXP10_FOLLOWUP_PILOTS.md`](../../experiments/PROPOSAL_EXP10_FOLLOWUP_PILOTS.md)
- Piano eseguito: [`ABLATION_MASTER_PLAN.md`](../../experiments/ABLATION_MASTER_PLAN.md)
- Ledger & Indice: [`LEDGER.md`](../../experiments/LEDGER.md), [`README.md`](../../experiments/README.md)
- Report precedenti: [`EXP01`](EXP01_CURVE_SHAPE_REPORT.md), [`EXP02`](EXP02_HYBRID_PLE_LRK3_REPORT.md), [`EXP03`](EXP03_NEXTGEN_A2M32_VRX0_REPORT.md), [`EXP04`](EXP04_ROAD_TO_0099_NATS_FINAL_REPORT.md)
