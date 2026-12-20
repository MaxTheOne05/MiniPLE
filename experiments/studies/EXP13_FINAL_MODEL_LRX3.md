---
study: EXP13
title: Modello finale con LR ×3 a 3B (parità di taratura dell'LR)
status: complete_inconclusive
preregistration: experiments/PLAN.md §3.10 (tag proposal-v5 → 8fbe215)
seed: 1337
cost_usd_metered: 13.79
raw_runs:
  - experiments/runs/A2M32v2-40lin-fullce-LRk3-s1337/
launch_logs: experiments/runs/_launch_20261220/
---
# EXP13: modello finale con LR ×3 a 3B

## Domanda
Il modello finale usa k = 4, scelto dalle prove brevi (su questa architettura la migliore era k = 5, e a 3B si è preso un passo sotto). Su C0 l'ottimo delle prove brevi non si è confermato a 3B (EXP11), in linea con Bjorck et al. 2025 (arXiv:2409.19913). k = 3 è migliore a 3B anche per il modello finale?

## Disegno (pre-registrato, `proposal-v5`)
- **Run:** `A2M32v2-40lin-fullce-LRk3-s1337`, identica a `A2M32v2-40lin-fullce-LRk4-s1337` salvo `--lr 1.8e-3 --muon-lr 2.4e-3`. Seed 1337, codice invariato.
- **Regola:** Δ = CE(k = 3) − CE(k = 4), con δ = 0.005 come in §3.8.
  - Δ ≤ −0.005: k = 3 migliore (preliminare, un seed).
  - |Δ| < 0.005: inconclusivo, resta k = 4.
  - Δ ≥ +0.005: k = 4 migliore.
- **Risultato principale:** resta in ogni caso quello con k = 4 su 3 seed (EXP12).

## Risultati (seed 1337, bs 20)
| Run | LR AdamW / Muon | CE finale | Δ |
|---|---|---:|---:|
| A2M32v2-40lin-fullce-LRk4-s1337 | 2.4e-3 / 3.2e-3 | 2.9099342 | — |
| **A2M32v2-40lin-fullce-LRk3-s1337** | 1.8e-3 / 2.4e-3 | **2.9075725** | **−0.0024 → inconclusivo** |

- **Rumore:** esecuzioni identiche differiscono di 0.0017 (EXP03 §5b); i 3 seed di k = 4 coprono 0.0023.
- **Segno:** va nella direzione prevista (un LR più basso aiuta sull'orizzonte lungo), ma senza significatività.
- **Soglia storica:** superata a 2.499B token (s15250), contro 2.580B (s15750) per k = 4. Sono due valutazioni prima, ma la differenza finale resta nel rumore.
- **Benchmark (%, k = 4 → k = 3):** HellaSwag (acc_norm) 35.69 → 35.79, PIQA (acc) 64.47 → 65.18, ARC-E (acc) 56.94 → 56.02, ARC-C (acc_norm) 28.16 → 26.11. La media dei 4 passa da 46.32 a 45.78. Le differenze sono miste e tutte dentro il rumore.
- **Esecuzione:**
  - training 5.93 h, picco 25.41 GiB, 160,429,226 parametri (nella fascia ±10%), A100-SXM4-40GB;
  - checkpoint `cb5271b3fa071c85a8663a6781874430a646acbc96df40b4c79377febcaae960`;
  - costo 13.79 $.

## Conclusione
k = 3 e k = 4 danno lo stesso modello a 3B, dentro il rumore, quindi la scelta di k = 4 era sicura. Ora anche il modello finale ha avuto due LR provate a 3B, come C0. Su entrambe le architetture l'LR ottimale a 3B sta allo stesso livello o poco sotto quello indicato dalle prove brevi da 200M token.
