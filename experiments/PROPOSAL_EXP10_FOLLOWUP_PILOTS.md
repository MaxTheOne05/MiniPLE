# Proposal `EXP10` — Follow-Up Pilot Screening & Pruned-`v2` Modifications

> **Data:** 2026-12-06  
> **Track:** Track A — Quality at Equal Tokens (`mini_200m` `199,884,800` token per screening → `3B` `2,999,910,400` token per eventuale promozione; banda parametri ±10%: `131,846,415 – 161,145,617`)  
> **Base di partenza:** [`EXP09`](studies/EXP09_COMPLETE_ABLATION_AND_MULTISEED.md) & [`EXP05_COMPLETE_ABLATION_AND_ORTHOGONALITY_REPORT.md`](../docs/experiments/EXP05_COMPLETE_ABLATION_AND_ORTHOGONALITY_REPORT.md)  
> **Ancora `mini_200m`:** `PILOT-A2M32v2-40lin-k5-s1337` (`CE = 3.422527`)  
> **Target `3B` per superare `-0.1000` nats:** `CE ≤ 2.907463` (vs media 2-seed `CD-C0` `3.007463 ± 0.001784`) o `≤ 2.909246` (vs `CD-C0-s1337` `3.009246`).

---

## 1. Motivazione & 5 Modifiche Candidate da `EXP09`

Le ablation causali di `EXP09` hanno isolato cinque ipotesi concrete per verificare se una ricetta `A2M32` potata e ricalibrata possa migliorare ulteriormente il record (`2.909934` su `s1337`, `2.910421 ± 0.000487` su 2 seed) e superare stabilmente la soglia di `-0.1000` nats:

1. **Potatura `A2M32-VRX0-BS` (`--branch-scale` ONLY, rimuovendo `--value-residual-per-head` e `--unet-skip`):**
   - *Evidenza `EXP09`:* nel leave-one-out su `mini_200m`, `--branch-scale` da solo ha ottenuto **`3.433468`** (`-0.006818` vs `v1-k4`, **`102.4%`** di `v2` completo `3.433631`), mentre `--value-residual-per-head` (`3.443480`, `+0.003194`) e `--unet-skip` (`3.443154`, `+0.002868`) singolarmente peggiorano `v1`.
   - *Ipotesi:* testare `A2M32-VRX0-BS` (`+54` scalari) sotto `40% linear + fullce + k=5` contro `PILOT-A2M32v2-40lin-k5-s1337` (`3.422527`) per misurare il guadagno netto senza i due rami dannosi.
2. **`pr360` vs `full-softmax` su `A2M32-VRX0-BS + 40%/45% linear`:**
   - *Evidenza `EXP09`:* la deduzione a rettangolo chiuso a `3B` (`EXP07 → EXP08B`) indica che `full-softmax + k=3.5→4` differisce da `pr360 + k=3.5` di soli `+0.000654` nats (~0, entro il rumore), mentre `pr360` risparmia **`~14%` di wall-time** (`~$12.20` per run `3B` invece di `~$13.80`).
   - *Ipotesi:* verificare su `mini_200m` se `pr360` mantiene la CE di `full-softmax` anche con `BS-only + 40% lin`, rendendo fattibili **2 seed `3B` dentro 1 solo account Modal da `$30`** (`~$24.40`).
3. **Ottimo cooldown `40%` vs `45%` linear su `A2M32-VRX0-BS`:**
   - *Evidenza `EXP09`:* `45% linear` (`3.422341`) ha battuto `40% linear` (`3.422527`) di `-0.000186` su `200M`, e l'estensione `30% → 40%` si è amplificata `2.20×` passando a `3B` (`-0.003766 → -0.008292`).
   - *Ipotesi:* verificare se `BS-only + 45% lin` (`--lr-decay-start-step 671` su `200M`) si somma in modo pulito.
4. **Check weight decay verso l'alto (`wd = 0.15` vs `0.10`):**
   - *Evidenza `EXP09`:* `LR-4` (`PILOT-CD-LRk3-wd033-s1337`) ha dimostrato che `wd = 0.10` batte `wd = 0.0333` di `-0.002149` nats (`1.36%` del guadagno `k=1→3` da timescale `lr × wd` più rapido).
   - *Ipotesi:* verificare se un `wd = 0.15` moderatamente più forte migliora ulteriormente la regolarizzazione di Muon o se risale.
5. **Candidati ortogonali successivi (se necessari per media 2-seed `< 2.9074`):**
   - Bracket fine di peak LR (`k = 4.25–4.5` a `3B` con cooldown `40%–45%`) e decadimento del momentum/Nesterov di Muon nel cooldown finale.

---

## 2. Piano di Screening a Costo Zero Sui Crediti Residui (`$6.64` disponibili)

Utilizzando esclusivamente i **`$6.64`** di crediti residui sui 3 account Modal già configurati (nessun nuovo account richiesto per lo screening):

| Account Modal | Credito Residuo | Pilot Assegnato (`mini_200m`, `k=5`, `seed=1337`) | Modifica vs Ancora (`3.422527`) | Costo Stimato |
|---|---:|---|---|---:|
| **`matteologozzi25`** | `$2.90` | `PILOT-A2M32-BS-40lin-fullce-k5-s1337` | `BS-only` (`NO vr_per_head`, `NO unet_skip`), `40% lin`, `fullce` | `~$1.35` |
| **`matteologozzi25`** | *(same)* | `PILOT-A2M32-BS-45lin-fullce-k5-s1337` | `BS-only` + `45% lin` (`s671`), `fullce` | `~$1.35` |
| **`modalspam1`** | `$2.34` | `PILOT-A2M32-BS-40lin-pr360-k5-s1337` | `BS-only`, `40% lin`, **`pr360`** (`sampled-softmax`) | `~$1.45` |
| **`modalspam2`** | `$1.40` | `PILOT-A2M32-BS-40lin-fullce-wd015-k5-s1337` | `BS-only`, `40% lin`, `fullce`, **`--weight-decay 0.15`** | `~$1.30` |
| **Totale Screening** | **`$6.64`** | **4 pilot `mini_200m`** | — | **`~$5.45`** (`$1.19` buffer) |

---

## 3. Criterio di Promozione a `3B` & Budget

- **Gate di promozione:** promuovere la ricetta vincente potata (`A2M32-VRX0-BS`) a una **conferma `3B` a 2 seed (`s1337 + s1338`)** **SOLO SE** lo screening su `mini_200m` mostra un miglioramento netto rispetto all'ancora `PILOT-A2M32v2-40lin-k5-s1337` (`3.422527`).
- **Budget per la conferma `3B`:** utilizzando `pr360` (`~$12.20` per run `3B`), entrambi i seed (`~$12.20 × 2 = ~$24.40`) rientrano comodamente in **1 solo nuovo account Modal (`$30.00`)**.

---

## 4. Risultati & Decisione Gate (`2026-12-06`)

Tutti e **4 i pilot** sono completati (`$5.3805` totali, `$0.00` out-of-pocket; dettagli completi in [`studies/EXP10_PRUNED_V2_SCREENING.md`](studies/EXP10_PRUNED_V2_SCREENING.md)):

| Run ID | **CE `bs=20`** | Δ vs Ancora `full v2 40lin` (`3.422527`) | Cost $ | Esito |
|---|---:|---:|---:|---|
| `PILOT-A2M32-BS-40lin-fullce-k5-s1337` | `3.424635` | `+0.002108` | `$1.2515` | Potare `vr_per_head+unet_skip` peggiora a `k=5, 40%` |
| `PILOT-A2M32-BS-45lin-fullce-k5-s1337` | `3.426061` | `+0.003534` | `$1.3231` | `45%` peggiora su `BS-only` (`+0.001426` vs `BS-40lin`) |
| `PILOT-A2M32-BS-40lin-pr360-k5-s1337` | `3.424926` | `+0.002400` (`+0.000292` vs `BS-fullce`) | `$1.4751` | `pr360` confermato lossless (`154.9k` vs `150.2k tok/s`) |
| `PILOT-A2M32-BS-40lin-fullce-wd015-k5-s1337` | **`3.422912`** | `+0.000385` (**`-0.001723` vs `BS-40lin`**) | `$1.3308` | **`wd=0.15` guadagna `-0.001723` nats gratis** |

- **Verdetto Gate:** **NO-GO per promuovere `BS-only` a `3B`** (risparmiati `~$24`). `full A2M32-v2 + 40% lin` resta strettamente superiore per sinergia condizionale con `branch_scale` a `k=5, 40%`.
- **Prossimo pilot azionabile (dentro i `$1.53` residui di `modalspam2`):** testare **`full A2M32-v2 + 40% lin + wd=0.15`** (`~$1.33`).
