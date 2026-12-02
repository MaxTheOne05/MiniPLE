# Experiment 2 & LR-2 Hybrid Study — Report Completo (`A2H`, `A2W`, `CD-LRk3`, `A2W-LRk3`)

> **Data:** 2026-12-02  
> **Track:** Track A — Quality at Equal Tokens (`2,999,910,400` token, banda parametri ±10%: `131,846,415 – 161,145,617`)  
> **Hardware:** `NVIDIA A100-SXM4-40GB` su Modal (account `logozzi-2109096`, volume `miniple-workspace`)  
> **Controllo di riferimento:** [`CD-C0-s1337`](../../experiments/runs/CD-C0-s1337/) (`CE = 3.0092464611`, seed `1337`); target storico protocollo: `3.0081611946225166`.  
> **Stato metodologico:** `CD-LRk3-s1337` è **pre-registrata** ([`PLAN.md`](../../experiments/PLAN.md) §3.6, `proposal-v2`, tag `run/CD-LRk3-s1337`). `A2H-3b-s1337`, `A2W-3b-s1337` e `A2W-LRk3-s1337` sono **esplorative** (riapertura di [`PROPOSAL_EXP2.md`](../../experiments/PROPOSAL_EXP2.md) e combinazione ibrida). Tutte le run sono a **singolo seed (`1337`)**.

---

## 1. Sintesi Esecutiva

1. **Conferma piena dello Studio LR (`k* = 3`) a 3B token (`CD-LRk3-s1337`):**
   - Portare il moltiplicatore del learning rate a **`k = 3`** (`lr = 1.8e-3`, `muon_lr = 2.4e-3`) sulla stessa identica architettura `C0` (`146.50M` parametri) riduce la full-vocabulary next-token CE da `3.009246` a **`2.989761`** (**`-0.019485` nats**, PPL `19.881` vs `20.272`), a **zero overhead di parametri, FLOPs e tempo GPU** (`4.22 h`, `$9.57` metered).
   - Supera di **7.8×** la soglia di attivazione `LR-3` di `PLAN.md` §3.4 (`-0.0025` nats, `CE ≤ 3.006746`), attivando formalmente la replica su seed `1338`.
2. **Riequilibrio architetturale PLE → MLP (`A2W-3b-s1337` e `A2H-3b-s1337`):**
   - **`A2W-3b-s1337`** (`ple_dim = 32`, `d_ff = 4096`, `150.11M`, `+2.47%` tot., `+25.63%` Muon) raggiunge **`CE = 2.979916`** (**`-0.029331` nats** vs `C0`), battendo **`A2H-3b-s1337`** (`ple_dim = 64`, `d_ff = 3584`, `158.29M`, **`CE = 2.988081`**, `-0.021166` nats) di **`-0.008165` nats** pur avendo **8.18M parametri totali in meno**.
   - **Dichiarazione esplicita sul calcolo:** `A2W` aumenta i parametri densi Muon del `+25.63%`, con un overhead misurato di **`+10.5%` di tempo GPU** (`4.74 h` vs `4.29 h`) e `-10.8%` di throughput in Stage 1 (`188k` vs `211k tok/s`).
3. **Combinazione ibrida (`A2W-LRk3-s1337`: `A2-Width` + `LR k = 3`):**
   - Raggiunge **`CE = 2.965695`** (**`-0.043551` nats** vs `C0`, **`-0.042466` nats** sotto il target storico `3.008161`, PPL **`19.408`**), con lo stesso tempo GPU di `A2W-3b` (`4.74 h`, `$10.69` metered).
   - Nella decomposizione fattoriale `2×2`, i due interventi sono quasi ortogonali: si conserva l'**89.2%** della somma dei guadagni individuali (interazione lievemente sub-additiva di `+0.005265` nats).
   - Sui benchmark zero-shot full (senza `--limit`), `A2W-LRk3-s1337` è l'unico modello che migliora `C0` su **tutti e 4 i task** sia in `acc` (`43.36%` vs `42.59%`, `+0.77 pp`) sia in `acc_norm` (`43.42%` vs `42.47%`, `+0.95 pp`).

---

## 2. Integrità del Confronto & Provenienza

Tutte le 4 nuove run condividono con `CD-C0-s1337` lo stesso identico corpus congelato, validazione congelata, tokenizer, budget di token (`2,999,910,400`), geometria di batching (`20×4`, `163,840` tok/step, `18,310` step), backend (`flash` + `liger`, `bfloat16`, `sampled-softmax pr360` + `full-softmax` nel cooldown) e seed (`1337`):

- **`metadata.json` SHA256:** `72b2c7cd7bffdf2010194fbcd37c95e100f7d08161a4437647b57fbf3d88c12a`
- **`data_fingerprint`:** `2d5d8bebb022b2b7b1d29259c5c4b852140409f234f2c67b5bb5ac70982d57b3`
- **`val_l2.bin` SHA256:** `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8` (`128 × 2048 = 262,144` target)
- **`tokenizer.json` SHA256:** `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272`

| Run ID | Modal App ID | Git ref / Commit | `final_l3_mix.pt` SHA256 | Parametri totali (banda ±10%) |
|---|---|---|---|---:|
| `A2H-3b-s1337` | `ap-qmKQZbN0qUPJyTkN9JIxBd` | `run/A2H-3b-s1337` (`8079d863`) | `b452e116e9cdbcf6...` | `158,292,496` (`+8.05%`, IN) |
| `A2W-3b-s1337` | `ap-QyAKWF88fBPEjXwv0LtUuF` | `run/A2W-3b-s1337` (`8079d863`) | `1441356b579459b3...` | `150,108,112` (`+2.47%`, IN) |
| `CD-LRk3-s1337` | `ap-LpSVorQy90oY89hSdgLmAB` | `run/CD-LRk3-s1337` (`28f7771e`) | `6cf597ce0aa8deb9...` | `146,496,016` (`+0.00%`, IN) |
| `A2W-LRk3-s1337` | `ap-uhE9pJIRffacnfqZYgBd89` | `run/A2W-LRk3-s1337` (`b76f3939`*) | `6192624293f1175c...` | `150,108,112` (`+2.47%`, IN) |

*\*Nota di provenienza:* il commit `b76f3939` usato per `A2W-LRk3-s1337` proviene dal branch di lancio locale; i suoi parametri effettivi registrati in `metrics.jsonl` (`event: start`) e `launch_env.json` coincidono integralmente con `main` + `--ple-dim 32 --d-ff 4096 --lr 1.8e-3 --muon-lr 2.4e-3`.

---

## 3. Risultati Principali — Validation CE, Dinamica e Costi

| Run ID | `ple_dim` / `d_ff` | `lr` / `muon_lr` | **CE `bs=20`** | **Δ vs `C0`** | **Δ vs `3.008161`** | CE `bs=4` | PPL (`bs=20`) | `tok/s` (st / dec) | Train h | Costo $ |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| **`CD-C0-s1337`** | `64` / `3072` | `6e-4` / `8e-4` | `3.0092464611` | `0.000000` | `+0.001085` | `3.009267` | `20.2721` | `210.9k` / `187.5k` | `4.285` | `$9.68` |
| **`CD-T1-s1337`** | `64` / `3072` | `6e-4` / `8e-4` (`1-sqrt`) | `3.0078456923` | `-0.001401` | `-0.000316` | `3.007841` | `20.2437` | — / `190.2k` | `1.410` | `$3.45` |
| **`A2H-3b-s1337`** | `64` / `3584` | `6e-4` / `8e-4` | **`2.9880805612`** | **`-0.021166`** | `-0.020081` | `2.988087` | `19.8475` | `200.7k` / `178.7k` | `4.486` | `$10.10` |
| **`A2W-3b-s1337`** | `32` / `4096` | `6e-4` / `8e-4` | **`2.9799155667`** | **`-0.029331`** | `-0.028246` | `2.979868` | `19.6862` | `188.0k` / `169.1k` | `4.736` | `$10.65` |
| **`CD-LRk3-s1337`** | `64` / `3072` | `1.8e-3` / `2.4e-3` | **`2.9897610620`** | **`-0.019485`** | `-0.018400` | `2.989764` | `19.8809` | `213.2k` / `189.6k` | `4.224` | `$9.57` |
| **`A2W-LRk3-s1337`** | **`32` / `4096`** | **`1.8e-3` / `2.4e-3`** | **`2.9656953439`** | **`-0.043551`** | **`-0.042466`** | `2.965711` | **`19.4082`** | `188.2k` / `169.6k` | `4.735` | `$10.69` |

*(Costi Modal estratti da [`experiments/runs/_launch_20261201/billing_report_hourly.json`](../../experiments/runs/_launch_20261201/billing_report_hourly.json). Spesa totale metered su `logozzi-2109096`: `$41.2937`, di cui `$0.2818` per `ap-EGAA87algRHcUyhNE6WmEz` preflight/smoke.)*

---

## 4. Decomposizione Fattoriale `2×2` (`A2-Width × LR k=3`)

| Fattore / Confronto | Formula | Valore (nats) | Interpretazione |
|---|---|---:|---|
| Effetto principale `A2W` a `k = 1` | `CE(A2W) − CE(C0)` | **`-0.029331`** | Forte guadagno da riallocazione PLE → MLP denso |
| Effetto principale `LR k = 3` su base | `CE(CD-LRk3) − CE(C0)` | **`-0.019485`** | Forte guadagno a zero costo di compute/parametri |
| Effetto marginale `A2W` a `k = 3` | `CE(A2W-LRk3) − CE(CD-LRk3)` | **`-0.024066`** | `A2W` mantiene l'82.0% del suo guadagno anche a `k=3` |
| Effetto marginale `LR k = 3` su `A2W` | `CE(A2W-LRk3) − CE(A2W)` | **`-0.014220`** | `k=3` mantiene il 73.0% del suo guadagno anche su `A2W` |
| Predizione puramente additiva | `CE(C0) + Δ(A2W) + Δ(LRk3)` | `2.960430` (`-0.048816`) | Caso teorico di ortogonalità perfetta |
| **Interazione osservata** | `CE(A2W-LRk3) − Predizione` | **`+0.005265`** | **Lieve sub-additività (89.2% della somma preservato)** |

---

## 5. Traiettoria di Validazione & Dinamica WSD

| Step | `CD-C0` | `A2H-3b` | `A2W-3b` | `CD-LRk3` | `A2W-LRk3` | Fase |
|---:|---:|---:|---:|---:|---:|---|
| `250` | `5.437583` | `5.419998` | `5.430549` | `4.586742` | **`4.542211`** | Stable L2 (post-warmup) |
| `1,000` | `3.869780` | `3.858931` | `3.846470` | `3.743536` | **`3.738095`** | Stable L2 |
| `3,000` | `3.469671` | `3.461273` | `3.453958` | `3.447849` | **`3.425530`** | Stable L2 |
| `6,000` | `3.336614` | `3.316126` | **`3.306551`** | `3.335606` | `3.320348` | Stable L2 (plateau LR alto) |
| `9,000` | `3.258573` | `3.242113` | **`3.235221`** | `3.276994` | `3.258148` | Fine Stable L2 |
| `12,750` | `3.190139` | `3.171680` | **`3.165652`** | `3.216417` | `3.201738` | Fine Stage 1 (`mix`) |
| `13,750` | `3.136109` | `3.117208` | **`3.111198`** | `3.158739` | `3.143480` | Cooldown iniziale (`Δ` early) |
| `15,000` | `3.099651` | `3.078730` | **`3.073805`** | `3.116531` | `3.097053` | Metà cooldown |
| `17,250` | `3.031268` | `3.011122` | `3.002793` | `3.024685` | **`3.002612`** | Sorpasso delle run `k=3` |
| **`18,310`** | `3.009246` | `2.988081` | `2.979916` | `2.989761` | **`2.965695`** | **Finale (`final_l3_mix.pt`)** |

### Finestre di Cooldown & Dinamica Pesi/Gradienti

| Run ID | `Δ` Early (`12750→13750`) | `Δ` Tail (`17250→18310`) | `Δ` Totale Cooldown | `muon_weight_rms` (s1 / fin) | `max grad_norm` (`>100`) |
|---|---:|---:|---:|---|---:|
| `CD-C0-s1337` | `-0.054030` | `-0.022021` | `-0.180892` | `0.0586` / `0.0561` | `0.566` (`@1440`) |
| `A2H-3b-s1337` | `-0.054472` | `-0.023042` | `-0.183599` | `0.0588` / `0.0562` | `0.549` (`@5200`) |
| `A2W-3b-s1337` | `-0.054454` | `-0.022878` | `-0.185737` | `0.0590` / `0.0564` | `0.539` (`@240`) |
| `CD-LRk3-s1337` | `-0.057677` | `-0.034924` | **`-0.226655`** | `0.1052` / `0.0894` | `0.452` (`@500`) |
| `A2W-LRk3-s1337` | `-0.058258` | **`-0.036916`** | **`-0.236042`** | `0.1060` / `0.0900` | `0.451` (`@500`) |

**Osservazione fisica chiave:** nelle run `k = 3`, il guadagno non nasce in Stage 1 (dove il rumore di gradiente da alto LR mantiene la val CE `+0.026` / `+0.036` nats sopra le controparti `k = 1`), bensì dall'**esplorazione più ampia in Stage 1 seguita da una discesa del cooldown molto più profonda** (`-0.227` / `-0.236` nats contro `-0.181` / `-0.186` a `k = 1`). Inoltre la coda finale (`17,250 → 18,310`) scende ancora rapidamente (`-0.0369` nats in `A2W-LRk3`), segnalando che la forma del cooldown (`1-sqrt` vs `linear`) potrebbe avere un impatto maggiore a `k = 3` rispetto a `k = 1`.

---

## 6. Benchmark Zero-Shot (Full, senza `--limit`)

### Accuratezza grezza (`acc,none`, % ± stderr)

| Run ID | HellaSwag | PIQA | ARC-Easy | ARC-Challenge | **Media** |
|---|---:|---:|---:|---:|---:|
| `CD-C0-s1337` | `29.64 ± 0.46` | `63.87 ± 1.12` | `54.00 ± 1.02` | `22.87 ± 1.23` | `42.59%` |
| `A2H-3b-s1337` | `29.87 ± 0.46` | `64.36 ± 1.12` | `53.58 ± 1.02` | `22.35 ± 1.22` | `42.54%` |
| `A2W-3b-s1337` | `29.98 ± 0.46` | **`65.29 ± 1.11`** | **`54.25 ± 1.02`** | **`24.06 ± 1.25`** | **`43.40%`** |
| `CD-LRk3-s1337` | `30.11 ± 0.46` | `64.53 ± 1.12` | `53.37 ± 1.02` | `22.70 ± 1.22` | `42.68%` |
| `A2W-LRk3-s1337` | **`30.45 ± 0.46`** | `65.13 ± 1.11` | `54.21 ± 1.02` | `23.63 ± 1.24` | `43.36%` |

### Accuratezza normalizzata per lunghezza (`acc_norm,none`, % ± stderr)

| Run ID | HellaSwag | PIQA | ARC-Easy | ARC-Challenge | **Media** |
|---|---:|---:|---:|---:|---:|
| `CD-C0-s1337` | `33.14 ± 0.47` | `63.93 ± 1.12` | `47.39 ± 1.02` | `25.43 ± 1.27` | `42.47%` |
| `A2H-3b-s1337` | `33.47 ± 0.47` | `63.11 ± 1.13` | `46.76 ± 1.02` | `25.60 ± 1.28` | `42.23%` |
| `A2W-3b-s1337` | `33.70 ± 0.47` | `62.24 ± 1.13` | `47.10 ± 1.02` | **`26.79 ± 1.29`** | `42.46%` |
| `CD-LRk3-s1337` | `33.51 ± 0.47` | **`64.53 ± 1.12`** | `47.69 ± 1.02` | `24.49 ± 1.26` | `42.55%` |
| **`A2W-LRk3-s1337`** | **`34.41 ± 0.47`** | `64.15 ± 1.12` | **`48.78 ± 1.03`** | `26.37 ± 1.29` | **`43.42%`** |

---

## 7. Limiti e Archiviazione

- **Singolo seed (`1337`):** i guadagni sono ampi (`-0.0195` a `-0.0436` nats), ma la conferma formale contro la variabilità cross-seed (`PLAN.md` §3.5) richiede almeno il seed `1338`.
- **Evidenze leggere nel repository:** importate in `experiments/runs/{A2H-3b-s1337,A2W-3b-s1337,CD-LRk3-s1337,A2W-LRk3-s1337}/` (25 file ciascuna, nessun `.pt`).
- **Checkpoint pesanti per Google Drive (`Big_Files_MiniPLE`):** scaricati localmente in `runs/drive_upload/` con verifica SHA256 (`final_l3_mix.pt` per tutte e 4 le run + `stage1_end.pt` per `CD-LRk3-s1337` e `A2W-LRk3-s1337`).
- **Prossimi passi teorici e piano di ablation:** vedi [`experiments/NEXT_STUDY_LR45_REBALANCE_HPO.md`](../../experiments/NEXT_STUDY_LR45_REBALANCE_HPO.md).
