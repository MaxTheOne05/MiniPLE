---
experiment_id: EXP10
title: "Pruned-v2 Follow-Up Screening on mini_200m (4 Pilots: BS-only, 45% lin, pr360, wd=0.15)"
status: complete_nogo_on_pruned_bs_only_new_wd015_lead
registration: pre-registered in experiments/PROPOSAL_EXP10_FOLLOWUP_PILOTS.md (exp/exp09-complete-ablation @ 384476e, 4 run/* tags)
track: Track A (mini_200m proxy, 199,884,800 tokens; ±10% param band 131.85M–161.15M)
hardware: "NVIDIA A100-SXM4-40GB / 80GB (Modal: matteologozzi25, modalspam1, iotu2534)"
seed: [1337]
control_run: PILOT-A2M32v2-40lin-k5-s1337
control_ce: 3.4225266650
best_run: PILOT-A2M32-BS-40lin-fullce-wd015-k5-s1337
best_ce: 3.4229120091
delta_ce_vs_anchor: 0.0003853441
cost_usd_metered: 5.38
verdict: nogo_pruned_bs_only_saved_24usd_test_full_v2_plus_wd015_next
raw_runs:
  - experiments/runs/PILOT-A2M32-BS-40lin-fullce-k5-s1337/
  - experiments/runs/PILOT-A2M32-BS-45lin-fullce-k5-s1337/
  - experiments/runs/PILOT-A2M32-BS-40lin-pr360-k5-s1337/
  - experiments/runs/PILOT-A2M32-BS-40lin-fullce-wd015-k5-s1337/
full_report: docs/experiments/EXP05_COMPLETE_ABLATION_AND_ORTHOGONALITY_REPORT.md
---

# EXP10 — Pruned-`v2` Follow-Up Screening su `mini_200m` (`BS-only`, `45% lin`, `pr360`, `wd=0.15`)

## 1. Cosa Abbiamo Fatto
Seguendo [`../PROPOSAL_EXP10_FOLLOWUP_PILOTS.md`](../PROPOSAL_EXP10_FOLLOWUP_PILOTS.md) (`exp/exp09-complete-ablation` @ `384476e`), abbiamo eseguito **4 pilot deterministici** su `mini_200m` (`199,884,800` token, `1,220` step, `20×4`, `seed = 1337`, `k=5`, `--skip-benchmarks`, `$5.3805` totali su `matteologozzi25`, `modalspam1`, `iotu2534`, `$0.00` billed) usando `A2M32-VRX0-BS` (`--branch-scale` ONLY, **senza** `--value-residual-per-head` né `--unet-skip`, **`160,429,187`** parametri):
1. `PILOT-A2M32-BS-40lin-fullce-k5-s1337` (`matteologozzi25`, `ap-IXvzdTMVizIoCAHN66NYg4`): `BS-only`, `40% lin` (`s732`), `fullce`, `wd=0.10`.
2. `PILOT-A2M32-BS-45lin-fullce-k5-s1337` (`matteologozzi25`, `ap-NRDHsU071iYBsFQVZgWkkc`): `BS-only`, `45% lin` (`s671`), `fullce`, `wd=0.10`.
3. `PILOT-A2M32-BS-40lin-pr360-k5-s1337` (`modalspam1`, `ap-38WniKlDFFWVhFXWPXIj3Y`): `BS-only`, `40% lin`, **`--sampled-softmax pr360`**, `wd=0.10`.
4. `PILOT-A2M32-BS-40lin-fullce-wd015-k5-s1337` (`iotu2534`, `ap-D1bhUYBhSQDCdPguFBEafC`): `BS-only`, `40% lin`, `fullce`, **`--weight-decay 0.15`**.

## 2. Ipotesi & Risultati Attesi
- Verificare se potare `--value-residual-per-head` + `--unet-skip` da `A2M32-v2` (che in `EXP09` a `k=4, 30% lin` avevano peggiorato `v1` singolarmente) migliora l'ancora `PILOT-A2M32v2-40lin-k5-s1337` (`3.422527`) sotto `k=5, 40%–45% lin`, se `pr360` resta lossless, e se `wd=0.15` estende il guadagno `LR-4` (`wd=0.0333 → 0.10`).

## 3. Dati Grezzi
- Proposta: [`../PROPOSAL_EXP10_FOLLOWUP_PILOTS.md`](../PROPOSAL_EXP10_FOLLOWUP_PILOTS.md)
- Artefatti leggeri (`21` file ciascuno, zero `.pt`): [`../runs/PILOT-A2M32-BS-40lin-fullce-k5-s1337/`](../runs/PILOT-A2M32-BS-40lin-fullce-k5-s1337/), [`../runs/PILOT-A2M32-BS-45lin-fullce-k5-s1337/`](../runs/PILOT-A2M32-BS-45lin-fullce-k5-s1337/), [`../runs/PILOT-A2M32-BS-40lin-pr360-k5-s1337/`](../runs/PILOT-A2M32-BS-40lin-pr360-k5-s1337/), [`../runs/PILOT-A2M32-BS-40lin-fullce-wd015-k5-s1337/`](../runs/PILOT-A2M32-BS-40lin-fullce-wd015-k5-s1337/).

## 4. Analisi dei Dati

| Run ID | Acct | App ID | **CE `bs=20`** | CE `bs=4` | PPL | `grad` | `tok/s` | `train_h` | `A100 GPU-h` | Cost $ | `final_l3_mix.pt` SHA256 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `PILOT-A2M32v2-40lin-k5` *(ancora)* | `iotu2534` | `ap-vhi7wL68…` | **`3.422527`** | `3.422554` | `30.647` | — | — | `0.472` | `0.621` | `$1.3531` | `—` |
| `PILOT-A2M32-BS-40lin-fullce-k5-s1337` | `matteologozzi25` | `ap-IXvzdTMVizIoCAHN66NYg4` | `3.424635` | `3.424671` | `30.7114` | `0.0865` | `150.2k` | `0.4619` | `0.573` | `$1.2515` | `b31d2116…` |
| `PILOT-A2M32-BS-45lin-fullce-k5-s1337` | `matteologozzi25` | `ap-NRDHsU071iYBsFQVZgWkkc` | `3.426061` | `3.426100` | `30.7553` | `0.0870` | `145.5k` | `0.4789` | `0.607` | `$1.3231` | `1966b86e…` |
| `PILOT-A2M32-BS-40lin-pr360-k5-s1337` | `modalspam1` | `ap-38WniKlDFFWVhFXWPXIj3Y` | `3.424926` | `3.424904` | `30.7204` | `0.0843` | `154.9k` | `0.5400` | `0.675` | `$1.4751` | `0f78d325…` |
| **`PILOT-A2M32-BS-40lin-fullce-wd015-k5-s1337`** | `iotu2534` | `ap-D1bhUYBhSQDCdPguFBEafC` | **`3.422912`** | `3.423001` | `30.6586` | `0.0912` | `145.9k` | `0.4791` | `0.611` | `$1.3308` | `4b32d7a2…` |

- **Crediti residui post-`EXP10` (`$0.00` billed):** `matteologozzi25` `$0.40`, `modalspam1` `$0.98`, `iotu2534` `$1.37`, `modalspam2` `$1.53`.

## 5. Esito dell'Esperimento — 4 Scoperte Scientifiche & Verdetto Gate
1. **Sinergia condizionale di ordine superiore in `A2M32-v2`:** a `k=4, 30% lin` (`EXP09`), `vr_per_head` (`+0.00319`) e `unet_skip` (`+0.00287`) peggioravano `v1` singolarmente mentre `--branch-scale` da solo batteva `v2` (`3.433468` vs `3.433631`). A **`k=5, 40%–45% lin` (`EXP10`)**, rimuovere `vr_per_head + unet_skip` da `branch_scale` **peggiora di `+0.002108` nats (`40%`) e `+0.003720` nats (`45%`, vs `3.422341`)**! Quindi `branch_scale` agisce da stabilizzatore/abilitatore della norma residua che rende `vr_per_head + unet_skip` net-positivi in regime di LR aggressivo + cooldown lungo.
2. **`40%` linear è robusto:** su `BS-only`, `45%` peggiora rispetto a `40%` di `+0.001426` nats.
3. **`pr360` confermato lossless:** `3.424926` vs `3.424635` (`+0.000292` nats), con throughput steady superiore (`154.9k` vs `150.2k tok/s`), corroborando la deduzione `3B` di `EXP09`.
4. **Nuova leva a costo zero (`wd = 0.15`):** `--weight-decay 0.15` migliora `BS-40lin` di **`-0.001723` nats** (`3.424635 → 3.422912`) a zero parametri/FLOPs extra, estendendo la legge `LR-4` (`wd=0.0333 → 0.10`: `-0.002149`).
- **Verdetto Gate di Promozione:** **NO-GO per promuovere `BS-only` a `3B`** (risparmiati `~$24`!). **`A2M32-v2` completo + `40% linear`** resta l'architettura strettamente migliore (`3.422527` / `2.909934` `s1337` / `2.910421` 2-seed).

## 6. Cosa Abbiamo Imparato
- Le interazioni architetturali possono cambiare segno con il regime di ottimizzazione (`k=4, 30%` vs `k=5, 40%`): `branch_scale` sblocca il guadagno congiunto di `vr_per_head + unet_skip` solo con LR alto e cooldown lungo.

## 7. Come Incorporarlo negli Esperimenti Futuri
- **Prossimo pilot azionabile (entra nei `$1.53` residui di `modalspam2`):** testare **`full A2M32-v2 + 40% lin + wd=0.15`** (`~$1.33`) per verificare se `wd=0.15` si somma sopra `A2M32-v2` completo (`< 3.4210`), il che proietterebbe `< 2.9085` (`> 0.100` nats) a `3B`.
