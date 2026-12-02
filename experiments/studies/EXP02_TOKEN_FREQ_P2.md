---
experiment_id: EXP02_P2
title: "3B Corpus Token Frequency Analysis (Pre-Launch Check for PLE Rebalance)"
status: closed_verified
registration: diagnostic_cpu_check
track: Track A (Read-Only Corpus Analysis)
hardware: "Modal CPU (2 vCPU, 4 GiB)"
seed: []
control_run: PREP-data
control_ce: null
best_run: null
best_ce: null
delta_ce_vs_c0: null
cost_usd_metered: 0.01
verdict: original_hypothesis_falsified_refined_mechanism_found
raw_runs:
  - experiments/analysis/token_freq_3b.json
  - experiments/analysis/token_freq_3b.log
full_report: experiments/PROPOSAL_EXP2.md
---

# EXP02 (P2) — Analisi Frequenza Token su 3B & Verifica Ipotesi PLE

## 1. Cosa Abbiamo Fatto
Prima di spendere `$11` su GPU per `A2-Width`, abbiamo eseguito uno script CPU-only in sola lettura (`scripts/analyze_token_freq.py`, `< 2 min`, `< $0.01`) sull'intero corpus congelato `data/ultrafineweb_3b/` (`3,003,000,004` token totali, `vocab_size = 32,768`) per misurare la distribuzione esatta delle occorrenze per riga della tabella `ple_embedding`.

## 2. Ipotesi & Risultati Attesi
- **Ipotesi iniziale di `PROPOSAL_EXP2.md`:** su un corpus da 3B token (contro 50B), molte righe di `ple_embedding` (`37.75M` parametri, `25.8%` del modello) ricevono pochissimi aggiornamenti (`< 100` o `< 1,000` occorrenze) e restano quasi sotto-addestrate.
- **Criterio di falsificazione:** se la frazione di token rari è trascurabile, la motivazione "righe PLE mai aggiornate" è falsa.

## 3. Dati Grezzi
- JSON completo: [`../analysis/token_freq_3b.json`](../analysis/token_freq_3b.json)
- Log esecuzione: [`../analysis/token_freq_3b.log`](../analysis/token_freq_3b.log)
- Bozza originale & sezione P2: [`../PROPOSAL_EXP2.md`](../PROPOSAL_EXP2.md) (§2.1)

## 4. Analisi dei Dati

| Metrica / Soglia | Valore Misurato |
|---|---:|
| Token analizzati totali | `3,003,000,004` (`V = 32,768`) |
| Righe viste `< 1` volta (mai viste) | `69` (`0.21%`) |
| Righe viste `< 100` volte | `189` (`0.58%`) |
| Righe viste `< 1,000` volte | `636` (`1.94%`) |
| Quantili occorrenze (`p10` / `mediana` / `p90` / `p99`) | `4,165` / `16,436` / `113,719` / `883,662` |
| **Indice di Gini** | **`0.8302`** |
| **Massa coperta dal `bottom 50%` del vocabolario** | **`4.54%` dei token** |
| Massa coperta dai `top 100` / `top 1,000` token | `40.26%` / `63.01%` dei token |

## 5. Esito dell'Esperimento
- **Ipotesi originale FALSIFICATA:** il `90%` del vocabolario compare `> 4,165` volte (mediana `16,436`); solo lo `0.58%` compare `< 100` volte.
- **Meccanismo alternativo emerso:** pur essendo quasi tutte le righe aggiornate, esiste un'**asimmetria di utilizzo estrema (`Gini = 0.830`)**: metà della tabella `ple_embedding` (`18.87M` parametri) lavora solo sul `4.54%` dei token, mentre i pesi densi `ReLU2MLP` lavorano sul `100%` dei token.

## 6. Cosa Abbiamo Imparato
1. Un controllo CPU da `< $0.01` può salvare errori concettuali prima di lanciare run da `$10+`.
2. Anche quando un'ipotesi meccanica iniziale è falsa ("token mai visti"), i dati grezzi possono rivelare un meccanismo diverso e più preciso ("asimmetria Zipfiana lookup vs dense compute"), successivamente confermato su GPU in [`EXP04_PLE_REBALANCE_HYBRID.md`](EXP04_PLE_REBALANCE_HYBRID.md).

## 7. Come Incorporarlo negli Esperimenti Futuri
- Eseguire sempre verifiche diagnostiche a `$0` / CPU prima di nuove proposte architetturali.
- Nelle future proposte di ribilanciamento (`ple_dim = 16`, vedi [`../NEXT_STUDY_LR45_REBALANCE_HPO.md`](../NEXT_STUDY_LR45_REBALANCE_HPO.md)), motivare il taglio della PLE con l'**efficienza di utilizzo per parametro (Zipf/Gini `0.830`)** e **non** con la rarità estrema dei token.
