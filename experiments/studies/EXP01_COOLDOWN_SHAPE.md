---
experiment_id: EXP01
title: "WSD Cooldown Curve Shape & Decay Floor"
status: closed_preliminary
registration: pre-registered (proposal-v1)
track: Track A (Equal Tokens, 2,999,910,400)
hardware: "NVIDIA A100-SXM4-40GB (Modal)"
seed: [1337]
control_run: CD-C0-s1337
control_ce: 3.0092464611
best_run: CD-T1-s1337
best_ce: 3.0078456923
delta_ce_vs_c0: -0.0014007688
cost_usd_metered: 21.33
verdict: inconclusive_single_seed
raw_runs:
  - experiments/runs/CD-C0-s1337/
  - experiments/runs/CD-C1-s1337/
  - experiments/runs/CD-T1-s1337/
  - experiments/runs/CD-T2-s1337/
full_report: docs/experiments/EXP01_CURVE_SHAPE_REPORT.md
---

# EXP01 — Forma del Cooldown WSD (`1-sqrt`) & Decay Floor (`0.1`)

## 1. Cosa Abbiamo Fatto
Abbiamo addestrato da zero il controllo di riferimento **`CD-C0-s1337`** sul corpus congelato `data/ultrafineweb_3b` (`2,999,910,400` token, `18,310` step, `20×4`, seed `1337`, `lr=6e-4`, `muon_lr=8e-4`, `146.50M` parametri) salvando il tronco di fine Stage 1 (`stage1_end.pt`, step `12,817`, SHA256 `3c7f0463...`). Da quello stesso tronco abbiamo diramato 3 cooldown da `5,493` step (`899.97M` token):
- **`CD-C1-s1337`**: replica `linear → 0.0` (misura del rumore non-deterministico BF16 sullo stesso tronco `ε`).
- **`CD-T1-s1337`**: curva **`1-sqrt → 0.0`** (Hägele et al., 2024).
- **`CD-T2-s1337`**: curva `linear` con **floor `0.1`** (`decay_floor = 0.1`).

## 2. Ipotesi & Risultati Attesi
- **H1 (`T1`, `1-sqrt → 0.0`):** spendere più step a LR bassi nella coda del cooldown riduce la full-vocabulary CE rispetto a `linear → 0.0` oltre la soglia pre-registrata `δ = max(0.005, 3ε) = 0.005` nats (`CE ≤ 3.004246`).
- **H2 (`T2`, `linear → 0.1`):** troncare il cooldown al 10% del peak LR peggiora la CE oltre `+δ` (`CE ≥ 3.014336`).

## 3. Dati Grezzi
- Proposta pre-registrata (`proposal-v1`): [`../PROPOSAL_EXP1.md`](../PROPOSAL_EXP1.md)
- Report completo: [`../../docs/experiments/EXP01_CURVE_SHAPE_REPORT.md`](../../docs/experiments/EXP01_CURVE_SHAPE_REPORT.md)
- Artefatti grezzi (`validation_bs20.json`, `evaluation.json`, `metrics.jsonl`, `window_deltas.json`, `train.log`, `losses.png`):
  - [`../runs/CD-C0-s1337/`](../runs/CD-C0-s1337/)
  - [`../runs/CD-C1-s1337/`](../runs/CD-C1-s1337/)
  - [`../runs/CD-T1-s1337/`](../runs/CD-T1-s1337/)
  - [`../runs/CD-T2-s1337/`](../runs/CD-T2-s1337/)

## 4. Analisi dei Dati

| Run ID | Cooldown | CE `bs=20` | Δ vs `C0` | PPL | `Δ` Cooldown (`12750→18310`) | Media `acc` / `acc_norm` | GPU-h | Costo $ |
|---|---|---:|---:|---:|---:|---|---:|---:|
| `CD-C0-s1337` | `linear → 0.0` (da step `0`) | `3.009246` | `0.000000` | `20.272` | `-0.1809` | `42.59%` / `42.47%` | `4.43` | `$9.68` |
| `CD-C1-s1337` | `linear → 0.0` (branch) | `3.009336` | `+0.000090` | `20.274` | `-0.1808` | — | `1.56` | `$3.40` |
| **`CD-T1-s1337`** | **`1-sqrt → 0.0`** (branch) | **`3.007846`** | **`-0.001401`** | `20.244` | `-0.1823` | `42.62%` / `42.45%` | `1.58` | `$3.45` |
| `CD-T2-s1337` | `linear → 0.1` (branch) | `3.013402` | `+0.004155` | `20.357` | `-0.1767` | — | `1.56` | `$3.41` |

- Rumore sullo stesso tronco: `ε = |CE(C0) − CE(C1)| = 0.0000897` nats (molto piccolo, ma **non** rappresenta la variabilità tra seed indipendenti da zero).
- Tutti i benchmark zero-shot di `T1` restano entro `1 stderr` da `C0`.

## 5. Esito dell'Esperimento
- **Verdetto formale (`proposal-v1`, `δ = 0.005`):** **INCONCLUDENTE** su singolo seed `1337` per entrambe le ipotesi (`T1`: `-0.001401`, sotto soglia; `T2`: `+0.004155`, sotto soglia).
- La direzione di entrambi gli effetti è coerente con la teoria (`1-sqrt` migliora leggermente, `floor 0.1` peggiora), ma la magnitudine a `k = 1` è troppo piccola per giustificare `$20` di replica su seed `1338`.

## 6. Cosa Abbiamo Imparato
1. A LR di default (`k = 1`), la forma del cooldown è una **leva di secondo ordine** (`~0.0014` nats): il modello arriva a fine Stage 1 con poco margine residuo da spremere nel cooldown (`-0.181` nats totali).
2. Il branching da `stage1_end.pt` funziona con riproducibilità altissima (`ε < 1e-4` nats) e taglia il costo di test sul cooldown a soli **`~$3.4` (`1.5 h`)**.
3. `ε` sullo stesso tronco non va mai confuso con la varianza tra seed da zero.

## 7. Come Incorporarlo negli Esperimenti Futuri
- **Mantenere sempre `decay_floor = 0.0`** (il floor `0.1` costa `+0.0042` nats senza alcun vantaggio).
- **Non sprecare budget per replicare `T1` a `k = 1`.**
- **Rivalutare `1-sqrt` solo in regimi ad alto LR (`k = 3`, es. `A2W-LRk3-1sqrt-s1337`):** a `k = 3` il cooldown vale `-0.236` nats (non `-0.181`) e la coda finale scende ancora rapidamente (`-0.0369` nats negli ultimi `1,060` step), quindi il branching `1-sqrt` da `A2W-LRk3-s1337/stage1_end.pt` (`~$3.5`) ha un rapporto costo/valore molto più alto che a `k = 1`.
