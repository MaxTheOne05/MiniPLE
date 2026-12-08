---
experiment_id: EXP03
title: "Peak Learning Rate Scaling Study (LR-1 Pilot mini_200m + LR-2 3B)"
status: lr2_complete_triggers_lr3
registration: pre-registered (proposal-v2 / PLAN.md §3)
track: Track A (Equal Tokens, 2,999,910,400; pilot 199,884,800)
hardware: "NVIDIA A100-SXM4-40GB (Modal)"
seed: [1337]
control_run: CD-C0-s1337
control_ce: 3.0092464611
best_run: CD-LRk3-s1337
best_ce: 2.9897610620
delta_ce_vs_c0: -0.0194853991
cost_usd_metered: 25.26  # 15.68 + 9.58 della prima esecuzione di LR-2 (CD-LRk3-s1337-rep-massimo)
verdict: triggers_lr3_seed1338_confirmation
raw_runs:
  - experiments/runs/PILOT-LR-k0.5-s1337/
  - experiments/runs/PILOT-LR-k1-s1337/
  - experiments/runs/PILOT-LR-k1.5-s1337/
  - experiments/runs/PILOT-LR-k2-s1337/
  - experiments/runs/PILOT-LR-k3-s1337/
  - experiments/runs/CD-LRk3-s1337/
  - experiments/runs/CD-LRk3-s1337-rep-massimo/
full_report: docs/experiments/EXP02_HYBRID_PLE_LRK3_REPORT.md
---

# EXP03 — Studio Peak Learning Rate (`LR-1` Pilot `mini_200m` → `LR-2` 3B `CD-LRk3-s1337`)

## 1. Cosa Abbiamo Fatto
La ricetta di riferimento da 3B usa esattamente gli stessi peak LR della run da 50B (`lr = 6e-4`, `muon_lr = 8e-4`, `wd = 0.1`), entrando in cooldown dopo solo `1.025` costanti di tempo EMA Muon (`τ = 12,500` step). Seguendo `proposal-v2` ([`../PLAN.md`](../PLAN.md) §3):
1. **`LR-1` (Pilot su `mini_200m`, 28/11):** sweep di 5 moltiplicatori `k ∈ {0.5, 1.0, 1.5, 2.0, 3.0}` (`lr = 6e-4·k`, `muon_lr = 8e-4·k`, `199.88M` token, `1,220` step, warmup `62` step) sull'account di Massimo (`$6.11` totali).
2. **`LR-2` (Run completa 3B, 01/12):** lanciata **`CD-LRk3-s1337`** con `k* = 3` (`lr = 1.8e-3`, `muon_lr = 2.4e-3`, architettura `C0` identica: `146.50M` parametri) su Modal (`logozzi-2109096`, `$9.57`).

## 2. Ipotesi & Risultati Attesi
- **Ipotesi:** su orizzonte 3B (`16.7×` più corto di 50B), un peak LR più alto (`k > 1`) accelera l'equilibrazione di Muon e migliora la CE finale a **zero costo aggiuntivo di parametri o FLOPs**.
- **Regola di selezione `k*` (`PLAN.md` §3.3):** scegliere il `k` con CE finale più bassa su `mini_200m` (accettando `k* = 3` se sull'estremo alto).
- **Soglia di attivazione `LR-3` (`PLAN.md` §3.4):** `CE(CD-LRk3-s1337) ≤ CE(C0) − 0.0025 = 3.0067464611`.

## 3. Dati Grezzi
- Regole pre-registrate: [`../PLAN.md`](../PLAN.md) (§3.2–3.6) e review pre-lancio: [`../LR_STUDY_REVIEW.md`](../LR_STUDY_REVIEW.md)
- Pilot `mini_200m`: [`../runs/PILOT-LR-k0.5-s1337/`](../runs/PILOT-LR-k0.5-s1337/) … [`../runs/PILOT-LR-k3-s1337/`](../runs/PILOT-LR-k3-s1337/)
- Run completa 3B: [`../runs/CD-LRk3-s1337/`](../runs/CD-LRk3-s1337/)
- Report completo: [`../../docs/experiments/EXP02_HYBRID_PLE_LRK3_REPORT.md`](../../docs/experiments/EXP02_HYBRID_PLE_LRK3_REPORT.md)

## 4. Analisi dei Dati

### Fase 1 — Pilot `LR-1` (`mini_200m`, `1,220` step — *non confrontabile con CE 3B*)
| Run | `k` | `lr` / `muon_lr` | CE finale (`bs=20`) | Δ vs `k=1` | `w_rms` finale | Costo $ |
|---|---:|---|---:|---:|---:|---:|
| `PILOT-LR-k0.5` | `0.5` | `3e-4` / `4e-4` | `4.014130` | `+0.338534` | `0.0212` | `$1.16` |
| `PILOT-LR-k1` | `1.0` | `6e-4` / `8e-4` | `3.675596` | `0.000000` | `0.0286` | `$1.44` |
| `PILOT-LR-k1.5` | `1.5` | `9e-4` / `1.2e-3` | `3.584598` | `-0.090998` | `0.0370` | `$1.15` |
| `PILOT-LR-k2` | `2.0` | `1.2e-3` / `1.6e-3` | `3.549053` | `-0.126544` | `0.0456` | `$1.13` |
| **`PILOT-LR-k3`** | **`3.0`** | **`1.8e-3` / `2.4e-3`** | **`3.517392`** | **`-0.158204`** | `0.0625` | `$1.14` |

### Fase 2 — Run Completa `LR-2` (`3B`, `18,310` step)
| Run ID | `k` | CE `s12750` (fine Stage 1) | **CE finale (`bs=20`)** | **Δ vs `C0`** | `Δ` Cooldown | `w_rms` (s1 / fin) | `max gn` (>100) | Train h | Costo $ |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| `CD-C0-s1337` | `1` | `3.190139` | `3.009246` | `0.000000` | `-0.1809` | `0.0586` / `0.0561` | `0.566` | `4.29 h` | `$9.68` |
| **`CD-LRk3-s1337`** | **`3`** | `3.216417` (`+0.0263`) | **`2.989761`** | **`-0.019485`** | **`-0.2267`** | `0.1052` / `0.0894` | `0.452` | **`4.22 h`** | **`$9.57`** |

- Benchmark zero-shot (`CD-LRk3` vs `C0`): `acc` media `42.68%` vs `42.59%`, `acc_norm` media `42.55%` vs `42.47%` (`PIQA acc_norm` `64.53%` vs `63.93%`, `HellaSwag acc_norm` `33.51%` vs `33.14%`).

## 5. Esito dell'Esperimento
- **SUCCESSO PIENO su singolo seed (`1337`):** `CD-LRk3-s1337` guadagna **`-0.019485` nats** (`-0.018400` sotto il target storico `3.008161`) a **zero overhead di parametri, FLOPs e tempo GPU**.
- **Attivazione formale di `LR-3`:** la soglia `-0.0025` nats è superata di **7.8×**. Per la conferma definitiva (`PLAN.md` §3.5) manca solo la coppia con seed `1338` (`CD-C0-s1338` + `CD-LRk3-s1338`).

## 5b. Prima esecuzione di LR-2 e rumore tra esecuzioni (aggiunto l'08/12)
- `run/CD-LRk3-s1337` (`28f7771`) è stato eseguito **due volte**, con stessa configurazione e stesso seed 1337:
  - **30/11**, account di Massimo: CE **2.9914887**;
  - **01/12**, account `logozzi-2109096`: CE **2.9897611**.
- La prima esecuzione è la LR-2 pre-registrata. Evidenze in [`../runs/CD-LRk3-s1337-rep-massimo/`](../runs/CD-LRk3-s1337-rep-massimo/) e riga nel registro.
- **Rumore tra esecuzioni identiche:** |Δ| = **0.001728 nats**, dovuto solo a host e GPU diversi (non-determinismo dei kernel su 18.310 update). È circa 19 volte ε (0.0000897, stesso tronco) e circa metà dello scarto tra i due seed di C0 (0.003568).
- **Conseguenza:** differenze tra singole run da 3B sotto circa 0.002 nats non sono risolvibili (`docs/TRACKS.md`: *"A smaller loss difference than run-to-run variability is inconclusive"*).
- **Il verdetto di LR-3 non cambia** con nessuna delle due esecuzioni:
  - con il 01/12: Δ_1337 = −0.019485, media −0.019874;
  - con il 30/11: Δ_1337 = −0.017758, media −0.019010;
  - in entrambi i casi la media è ≤ −δ₂ = −0.007135, e Δ_1338 = −0.020262 è negativo → **confermato** (`PLAN.md` §3.5).

## 6. Cosa Abbiamo Imparato
1. **Il proxy `mini_200m` (`~$1.15/run`) predice correttamente la direzione dell'ottimo LR a 3B**, evitando rischi alla cieca su run da `$10`.
2. **Dinamica WSD confermata:** a `k = 3` la loss di validazione in Stage 1 è *peggiore* di `C0` (`+0.0263` nats) ma il cooldown recupera `-0.2267` nats (contro `-0.1809`), producendo un guadagno netto enorme. **Mai giudicare o fare pruning di una run WSD dalla loss di Stage 1.**
3. **Nessuna instabilità a `k = 3`** (`max grad_norm = 0.452 < 0.566`), ma `muon_weight_rms` quasi raddoppia (`0.1052` vs `0.0586`).

## 7. Come Incorporarlo negli Esperimenti Futuri
- **Adottare `k = 3` (`lr=1.8e-3, muon_lr=2.4e-3`) come nuovo riferimento operativo** per tutte le nuove run da 3B.
- **Chiudere `LR-3` su seed `1338`** (`CD-C0-s1338` + `CD-LRk3-s1338`) per fissare $\sigma_{\text{seed}}$ e $\delta_2$.
- **Prima di testare `k = 4` o `k = 5` a 3B**, fare screening su `mini_200m` includendo **LR disaccoppiato** (`muon_lr` alto, `adamw_lr` moderato per proteggere il gruppo AdamW `wd=0.0`) e l'ablation `LR-4` (`lr·wd` costante, `--weight-decay 0.0333`) — dettagli in [`../NEXT_STUDY_LR45_REBALANCE_HPO.md`](../NEXT_STUDY_LR45_REBALANCE_HPO.md).
