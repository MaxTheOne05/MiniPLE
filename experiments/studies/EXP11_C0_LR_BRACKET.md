---
study: EXP11
title: C0 sulla stessa griglia di LR delle architetture A2 (parità di taratura)
status: complete_inconclusive_at_3b
preregistration: experiments/PLAN.md §3.8 (tag proposal-v3 → cc8e976)
seed: 1337
cost_usd_metered: 12.74
raw_runs:
  - experiments/runs/PILOT-LR-k3.5-s1337/
  - experiments/runs/PILOT-LR-k4-s1337/
  - experiments/runs/PILOT-LR-k5-s1337/
  - experiments/runs/CD-LRk4-s1337/
---
# EXP11: C0 sulla stessa griglia di LR delle architetture A2

## Domanda
Le architetture A2 sono state tarate con prove brevi fino a k = 5, mentre C0 si era fermato a k = 3 (LR-1, 28/11). Con la stessa griglia, C0 recupera parte del distacco a 3B?

## Disegno (pre-registrato, `proposal-v3`)
- **Prove brevi:** C0 su `mini_200m` con k ∈ {3.5, 4, 5}, nello stesso setup di LR-1 (k = 3 già misurato).
- **Run da 3B:** una sola, solo se il k migliore delle prove brevi batte k = 3 di almeno 0.005.
- **Confronto a 3B:** con `CD-LRk3-s1337` (media di 2 esecuzioni identiche), con soglia \|Δ\| = 0.005.

## Risultati
| Run | Corpus | LR AdamW / Muon | CE finale (bs 20) | Δ |
|---|---|---|---:|---:|
| PILOT-LR-k3 (28/11) | mini_200m | 1.8e-3 / 2.4e-3 | 3.5173922 | — |
| PILOT-LR-k3.5 | mini_200m | 2.1e-3 / 2.8e-3 | 3.5110025 | −0.00639 |
| **PILOT-LR-k4** | mini_200m | 2.4e-3 / 3.2e-3 | **3.5064740** | **−0.01092** |
| PILOT-LR-k5 | mini_200m | 3.0e-3 / 4.0e-3 | 3.5077575 | −0.00963 |
| CD-LRk3-s1337 (2 esecuzioni) | 3B | 1.8e-3 / 2.4e-3 | 2.9897611 / 2.9914887 (media 2.9906249) | — |
| **CD-LRk4-s1337** | 3B | 2.4e-3 / 3.2e-3 | **2.9945882** | **+0.00396 → inconcludente** |

### Dettagli di `CD-LRk4-s1337`
- **Esecuzione:** 18,310 update; `data_fingerprint` `2d5d8beb…`; nessuna ripresa; nessun NaN; picco di memoria 19.25 GiB; training 3.89 h.
- **Checkpoint:** SHA256 `b7a9ff7c6678419079eb442adb2a26008ec8075bf300144fe5a076bf140fd4ca`.
- **Cooldown:** parte più in alto (CE 3.2419 all'update 12,750, contro 3.2187 per k = 3) e cala di più nella coda (17,250 → 18,310: −0.0405 contro −0.0349), ma non abbastanza da sorpassare k = 3.
- **Benchmark (acc_norm):** HellaSwag 33.53, PIQA 63.22, ARC-E 47.10, ARC-C 25.43. Tutti nell'intervallo di C0 e di LR ×3.

## Conclusione
- **Prove brevi:** C0 risponde all'LR come le architetture A2: l'ottimo è a k = 4, con un guadagno su k = 3 di circa 0.009–0.011 per tutte.
- **A 3B:** il vantaggio di k = 4 **non si trasferisce**. La differenza con k = 3 (+0.004) è sotto la soglia, ma ha il segno di un leggero peggioramento. È coerente con l'LR ottimale che scende con l'orizzonte (Bjorck et al. 2025).
- **Il controllo tarato migliore resta C0 + LR ×3,** quindi il vantaggio dell'architettura finale rispetto al C0 tarato è **−0.0772** (2 seed appaiati: −0.0798 / −0.0745).
- **Limiti:**
  - un seed a 3B;
  - l'architettura finale usa k = 4, scelto con la stessa euristica delle prove brevi, e non è stata provata a 3B con k = 3: il suo LR potrebbe non essere ottimale.
