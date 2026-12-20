---
study: EXP12
title: Terzo seed (1339) per il confronto principale C0 contro modello finale
status: complete_confirmed
preregistration: experiments/PLAN.md §3.9 (tag proposal-v4 → cebd20f)
seeds: [1337, 1338, 1339]
cost_usd_metered: 23.66
raw_runs:
  - experiments/runs/CD-C0-s1339/
  - experiments/runs/A2M32v2-40lin-fullce-LRk4-s1339/
launch_logs: experiments/runs/_launch_20261214/
---
# EXP12: terzo seed per il confronto principale

## Domanda
`docs/PROTOCOL.md` (sezione Seeds) chiede di ripetere il confronto finale riferimento/candidato con due seed in più se il budget lo permette. Il distacco del modello finale da C0 regge anche con il seed 1339?

## Disegno (pre-registrato, `proposal-v4`)
- **Run:** `CD-C0-s1339` e `A2M32v2-40lin-fullce-LRk4-s1339`, identiche alle run con seed 1338 salvo `--seed 1339`. Codice di training identico a `6a7d039`.
- **Corpus:** copiato su un nuovo account Modal senza rigenerarlo. SHA256 locali 7/7, dimensioni sul volume 7/7, SHA256 dei file riscaricati 3/3.
- **Regola:** Δ_1339 = CE(finale) − CE(C0). Confermato su 3 seed se Δ_1339 ≤ −δ₂ = −0.007135 (§3.5).

## Risultati (CE finale, bs 20)
| Seed | C0 | Modello finale | Δ_s |
|---|---:|---:|---:|
| 1337 | 3.0092465 | 2.9099342 | −0.0993122 |
| 1338 | 3.0056789 | 2.9109076 | −0.0947713 |
| **1339** | **3.0052113** | **2.9085627** | **−0.0966486** |
| Media ± SD | 3.006712 ± 0.002207 | 2.909802 ± 0.001178 | **−0.096911 ± 0.002282** |

- **Verdetto:** **confermato su 3 seed**. Il distacco è 44 volte la deviazione standard di C0 e 82 volte quella del modello finale. La t appaiata sui 3 seed vale circa −74.
- **Soglia storica (3.0081612):** il modello finale la supera a 2.580B token (s15750) su tutti e tre i seed. C0 con seed 1339 la supera solo a 2.990B (s18250).
- **Controllo tarato (C0 + LR ×3):** resta su 2 seed (escluso per budget). Il modello finale con seed 1339 è a −0.0790 dalla sua media; con la media su 3 seed del finale si ottiene −0.0778.

### Benchmark zero-shot (%, media su 3 seed; HellaSwag e ARC-C acc_norm, PIQA e ARC-E acc)
| Benchmark | C0 | Finale | Differenza | Δ per seed (1337 / 1338 / 1339) |
|---|---:|---:|---:|---|
| HellaSwag | 33.12 | 35.66 | +2.54 | +2.55 / +2.48 / +2.58 |
| PIQA | 63.84 | 65.07 | +1.23 | +0.60 / +0.82 / +2.29 |
| ARC-Easy | 53.61 | 56.37 | +2.76 | +2.95 / +2.90 / +2.44 |
| ARC-Challenge | 25.14 | 26.79 | +1.65 | +2.73 / +0.85 / +1.37 |
| Media dei 4 | 43.93 | 45.97 | +2.04 | tutti positivi |

L'errore standard di una singola valutazione è circa 0.5 punti su HellaSwag e 1.0–1.3 punti sugli altri tre. HellaSwag è l'unico miglioramento netto. Gli altri tre hanno sempre lo stesso segno, ma presi singolarmente sono vicini al rumore.

## Dettagli di esecuzione
| Run | Training | VRAM | Checkpoint SHA256 (`final_l3_mix.pt`) | Costo |
|---|---|---|---|---|
| CD-C0-s1339 | 4.21 h | 19.25 GiB | `95ad5038223f9ebb31d733d7b61b24a32712b2dd155ce63d3e893f0bb693571b` | 9.90 $ |
| A2M32v2-40lin-fullce-LRk4-s1339 | 5.89 h | 25.41 GiB | `46c62245e321ee3428fbd93443b9d1499d3d8033cdb9056aa69a95565bb7443b` | 13.76 $ |

Entrambe sono girate su A100-SXM4-40GB, con 2,999,910,400 token, hash dei dati uguali alle run precedenti, nessuna ripresa e nessun NaN.

## Conclusione
Il risultato principale (finale contro C0 invariato) ora soddisfa lo standard di 3 seed del protocollo: −0.0969 ± 0.0023. Restano su meno seed il confronto con il controllo tarato (2 seed) e le ablation (1 seed, preliminari).
