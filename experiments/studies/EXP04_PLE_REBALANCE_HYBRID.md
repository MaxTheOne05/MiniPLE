---
experiment_id: EXP04
title: "PLE-to-MLP Rebalance (A2H, A2W) & Hybrid Combination with LR k=3 (A2W-LRk3)"
status: complete_single_seed_exploratory
registration: exploratory (reopening shelved PROPOSAL_EXP2 + 2x2 factorial with LR-2)
track: Track A (Equal Tokens, 2,999,910,400; ±10% param band 131.85M–161.15M)
hardware: "NVIDIA A100-SXM4-40GB (Modal)"
seed: [1337]
control_run: CD-C0-s1337
control_ce: 3.0092464611
best_run: A2W-LRk3-s1337
best_ce: 2.9656953439
delta_ce_vs_c0: -0.0435511172
cost_usd_metered: 31.44
verdict: strong_exploratory_gain_needs_seed1338
raw_runs:
  - experiments/runs/A2H-3b-s1337/
  - experiments/runs/A2W-3b-s1337/
  - experiments/runs/A2W-LRk3-s1337/
full_report: docs/experiments/EXP02_HYBRID_PLE_LRK3_REPORT.md
---

# EXP04 — Ribilanciamento PLE → MLP (`A2H`, `A2W`) & Combinazione Ibrida (`A2W-LRk3`)

## 1. Cosa Abbiamo Fatto
Sulla base dell'asimmetria Zipfiana emersa in [`EXP02_TOKEN_FREQ_P2.md`](EXP02_TOKEN_FREQ_P2.md) (`Gini = 0.830`), abbiamo eseguito 3 run esplorative da zero a 3B token (`seed = 1337`) su Modal (`logozzi-2109096`) costruendo un disegno fattoriale `2×2` con `CD-C0` e `CD-LRk3` + un controllo headroom (`A2H`):
- **`A2H-3b-s1337`**: `ple_dim=64, d_ff=3584` (`158.29M`, `+8.05%` tot., `+13.45%` Muon), LR default `k=1`.
- **`A2W-3b-s1337`**: `ple_dim=32, d_ff=4096` (`150.11M`, `+2.47%` tot., `+25.63%` Muon, `-32.1%` AdamW), LR default `k=1`.
- **`A2W-LRk3-s1337`**: **`A2-Width` (`ple_dim=32, d_ff=4096`) + `LR k=3` (`lr=1.8e-3, muon_lr=2.4e-3`)**.

## 2. Ipotesi & Risultati Attesi
- **Ipotesi architetturale (`A2W` vs `C0` e `A2H`):** spostare parametri dalla tabella lookup `ple_embedding` (usata in modo fortemente sbilanciato) verso gli strati densi `ReLU2MLP` (attivi sul 100% dei token) riduce nettamente la CE entro la banda Track A ±10%, battendo anche `A2H` pur con meno parametri totali.
- **Ipotesi combinata (`A2W-LRk3`):** il guadagno architetturale (`A2W`) e il guadagno di ottimizzazione (`k = 3`) agiscono su meccanismi distinti e dovrebbero sommarsi quasi ortogonalmente.

## 3. Dati Grezzi
- Report completo: [`../../docs/experiments/EXP02_HYBRID_PLE_LRK3_REPORT.md`](../../docs/experiments/EXP02_HYBRID_PLE_LRK3_REPORT.md)
- Artefatti leggeri (`25` file per run):
  - [`../runs/A2H-3b-s1337/`](../runs/A2H-3b-s1337/)
  - [`../runs/A2W-3b-s1337/`](../runs/A2W-3b-s1337/)
  - [`../runs/A2W-LRk3-s1337/`](../runs/A2W-LRk3-s1337/)
- Billing Modal: [`../runs/_launch_20261201/billing_report_hourly.json`](../runs/_launch_20261201/billing_report_hourly.json)

## 4. Analisi dei Dati

| Run ID | Config | Parametri (Muon) | **CE `bs=20`** | **Δ vs `C0`** | PPL | Media `acc` / `acc_norm` | Train h | Costo $ |
|---|---|---:|---:|---:|---:|---|---:|---:|
| `CD-C0-s1337` | `64 / 3072 / k=1` | `146.50M` (`87.7M`) | `3.009246` | `0.000000` | `20.272` | `42.59%` / `42.47%` | `4.29 h` | `$9.68` |
| `A2H-3b-s1337` | `64 / 3584 / k=1` | `158.29M` (`99.5M`) | `2.988081` | `-0.021166` | `19.848` | `42.54%` / `42.23%` | `4.49 h` | `$10.10` |
| `A2W-3b-s1337` | `32 / 4096 / k=1` | `150.11M` (`110.2M`) | `2.979916` | `-0.029331` | `19.686` | **`43.40%`** / `42.46%` | `4.74 h` | `$10.65` |
| `CD-LRk3-s1337` | `64 / 3072 / k=3` | `146.50M` (`87.7M`) | `2.989761` | `-0.019485` | `19.881` | `42.68%` / `42.55%` | `4.22 h` | `$9.57` |
| **`A2W-LRk3-s1337`** | **`32 / 4096 / k=3`** | **`150.11M`** (`110.2M`) | **`2.965695`** | **`-0.043551`** | **`19.408`** | `43.36%` / **`43.42%`** | `4.74 h` | `$10.69` |

- **Decomposizione `2×2`:** `Δ(A2W) = -0.029331`, `Δ(LRk3) = -0.019485`, somma additiva attesa `-0.048816`, osservato **`-0.043551`** → interazione `+0.005265` nats (**89.2% della somma preservato**).
- **`A2W` vs `A2H`:** `A2W` batte `A2H` di `-0.008165` nats con **8.18M parametri totali in meno**.
- **Zero-shot:** `A2W-LRk3` è l'unico modello che batte `C0` su **tutti e 4 i task** in `acc_norm` (`+0.95 pp` medio; `HellaSwag acc_norm = 34.41%`, `+1.27 pp`; `ARC-Easy acc_norm = 48.78%`, `+1.39 pp`).

## 5. Esito dell'Esperimento
- **FORTE CONFERMA ESPLORATIVA su singolo seed (`1337`):** **`CE = 2.965695` (`-0.043551` nats vs `C0`, `-0.042466` sotto il target storico `3.008161`)**.
- **Dichiarazione metodologica obbligatoria:** risultato etichettato come **esplorativo** (fuori da `proposal-v2`), a **singolo seed**, con **`+25.63%` di parametri Muon** e **`+10.5%` di tempo GPU** (`4.74 h` vs `4.29 h`).

## 6. Cosa Abbiamo Imparato
1. **I parametri densi MLP valgono molto più dei parametri lookup PLE a 3B token:** dimezzare `ple_dim` (`64→32`) per espandere `d_ff` (`3072→4096`) è la singola leva più forte trovata finora (`-0.0293` nats).
2. **Architettura (`A2W`) e ottimizzazione (`k = 3`) si compongono quasi linearmente (89.2%):** combinare le due leve porta la CE ben sotto `2.97` e fa emergere un miglioramento netto anche sui benchmark zero-shot (`acc_norm +0.95 pp`).
3. **Il cooldown di `A2W-LRk3` è ancora ripido alla fine (`-0.0369` nats negli ultimi `1,060` step):** c'è ulteriore margine estraibile sul cooldown.

## 7. Come Incorporarlo negli Esperimenti Futuri
1. **Priorità immediata (`~$3.5`, `1.5 h`):** lanciare `A2W-LRk3-1sqrt-s1337` dal `stage1_end.pt` già salvato per verificare se `1-sqrt` estrae altri `-0.003 / -0.006` nats.
2. **Conferma multi-seed:** replicare su seed `1338` (`CD-C0-s1338`, `CD-LRk3-s1338`, e idealmente `A2W-LRk3-s1338`).
3. **Frontiera architetturale (`mini_200m` prima di 3B):** testare ribilanciamenti più spinti in banda ±10% (`A2X-16max`: `ple_dim=16, d_ff=4992`, `160.76M`, `+48.5%` Muon) e `k = 4` / LR disaccoppiato — piano completo in [`../NEXT_STUDY_LR45_REBALANCE_HPO.md`](../NEXT_STUDY_LR45_REBALANCE_HPO.md).
