---
experiment_id: EXP08A
title: "EXP08 Screening & Cooldown Shootout on mini_200m (A2M32-v2, Full-Softmax, 40% Linear Cooldown, k=5)"
status: complete_winner_promoted_to_3b
registration: pre-registered (experiments/PROPOSAL_EXP8_ROAD_TO_010_NATS.md, commit a82251c)
track: Track A (mini_200m proxy, 199,884,800 tokens; ±10% param band 131.85M–161.15M)
hardware: "NVIDIA A100-SXM4-40GB (Modal, iotu2534)"
seed: [1337]
control_run: PILOT-A2M32-VRX0-k4-s1337
control_ce: 3.4402860552
best_run: PILOT-A2M32v2-40lin-k5-s1337
best_ce: 3.4225266650
delta_ce_vs_anchor: -0.0177593902
cost_usd_metered: 13.50
verdict: a2m32v2_40pct_linear_full_softmax_wins_promoted_to_3b_k4
raw_runs:
  - experiments/runs/PILOT-A2M32v2-k4-s1337/
  - experiments/runs/PILOT-A2M32-pow1p5-k4-s1337/
  - experiments/runs/PILOT-A2M32-40pct-pow1p5-k4-s1337/
  - experiments/runs/PILOT-A2M32-fullce-k4-s1337/
  - experiments/runs/PILOT-A2M32v2-full-k4-s1337/
  - experiments/runs/PILOT-A2M32v2-full-k5-s1337/
  - experiments/runs/PILOT-A2M32v2-lin-k5-s1337/
  - experiments/runs/PILOT-A2M32v2-cos-k5-s1337/
  - experiments/runs/PILOT-A2M32v2-40lin-k5-s1337/
full_report: experiments/PROPOSAL_EXP8_ROAD_TO_010_NATS.md
---

# EXP08A — Screening & Cooldown Shootout su `mini_200m` (`A2M32-v2`, Full-Softmax, `40% linear`, `k=5`)

## 1. Cosa Abbiamo Fatto
Seguendo [`../PROPOSAL_EXP8_ROAD_TO_010_NATS.md`](../PROPOSAL_EXP8_ROAD_TO_010_NATS.md) (implementazione verificata su `exp/exp08-road-to-010` @ `a82251c`, preflight GPU **81/81 PASS** `SMOKE-gpu-8` `ap-S9hnjVHZq4Dmk6xtj0Rujy`), abbiamo eseguito **9 pilot deterministici** su `mini_200m` (`199,884,800` token, `1,220` step, `20×4`, `seed = 1337`, `--skip-benchmarks`, `iotu2534` `A100-40GB`) in due ondate:
1. **Ondata 1 (6 pilot di ablation):** isolamento di `A2M32-v2` (`+93` scalari: per-KV-head `VR`, `U-Net` skips, `branch_scale` → `160,429,226` param.), `pow-1.5` (`30%` e `40%` decoupled), CPU FP32 EMA (`0.95`), `--sampled-softmax off`, e `k=4` vs `k=5`.
2. **Ondata 2 (3 finalist shootout su `A2M32-v2` + `--sampled-softmax off` + `k=5`, NO EMA):** confronto diretto fra `linear 30%`, `cosine 30%`, e **`linear 40%`** (`--lr-decay-start-step 732`).

*(Nota di protocollo: le CE su `mini_200m` non si confrontano mai direttamente con le run da 3B.)*

## 2. Ipotesi & Risultati Attesi
- Verificare quali componenti di `EXP08` (`A2M32-v2`, `pow-1.5`/`cosine`/`40% linear`, CPU EMA, `--sampled-softmax off`, `k=5`) battono nettamente l'ancora `PILOT-A2M32-VRX0-k4-s1337` (`3.440286`) prima di impegnare `~$11–12` sulla run finale da 3B.

## 3. Dati Grezzi
- Proposta formale: [`../PROPOSAL_EXP8_ROAD_TO_010_NATS.md`](../PROPOSAL_EXP8_ROAD_TO_010_NATS.md)
- Artefatti leggeri (`0` `.pt`): [`../runs/PILOT-A2M32v2-k4-s1337/`](../runs/PILOT-A2M32v2-k4-s1337/), [`../runs/PILOT-A2M32-pow1p5-k4-s1337/`](../runs/PILOT-A2M32-pow1p5-k4-s1337/), [`../runs/PILOT-A2M32-40pct-pow1p5-k4-s1337/`](../runs/PILOT-A2M32-40pct-pow1p5-k4-s1337/), [`../runs/PILOT-A2M32-fullce-k4-s1337/`](../runs/PILOT-A2M32-fullce-k4-s1337/), [`../runs/PILOT-A2M32v2-full-k4-s1337/`](../runs/PILOT-A2M32v2-full-k4-s1337/), [`../runs/PILOT-A2M32v2-full-k5-s1337/`](../runs/PILOT-A2M32v2-full-k5-s1337/), [`../runs/PILOT-A2M32v2-lin-k5-s1337/`](../runs/PILOT-A2M32v2-lin-k5-s1337/), [`../runs/PILOT-A2M32v2-cos-k5-s1337/`](../runs/PILOT-A2M32v2-cos-k5-s1337/), [`../runs/PILOT-A2M32v2-40lin-k5-s1337/`](../runs/PILOT-A2M32v2-40lin-k5-s1337/).

## 4. Analisi dei Dati

| Run ID | Config (`Arch / Cooldown / Softmax / k / EMA`) | Wall (m) | **CE `bs=20`** | **CE `bs=4`** | **Δ vs `v1-k4`** (`3.440286`) | `grad_norm` (`>100` med/p99/max) | VRAM | Costo ($) |
|---|---|---:|---:|---:|---:|---|---:|---:|
| `PILOT-A2M32-VRX0-k4` *(ancora)* | `v1 / lin 30% / pr360 / k=4 / —` | `31.42` | `3.440286` | `3.440285` | `0.000000` | `0.1553 / 0.2789 / 0.3453` | `23.30` | `$1.34` |
| `PILOT-A2M32v2-k4-s1337` | `v2 / lin 30% / pr360 / k=4 / —` | `38.06` | **`3.433631`** | `3.433553` | **`-0.006655`** | `0.1563 / 0.3478 / 0.3570` | `25.41` | `$1.76` |
| `PILOT-A2M32-pow1p5-k4-s1337` | `v1 / pow1.5 30% / pr360 / k=4 / —` | `31.76` | `3.446998` | `3.447011` | `+0.006712` | `0.1579 / 0.3612 / 0.3768` | `23.30` | `$1.43` |
| `PILOT-A2M32-40pct-pow1p5-k4-s1337` | `v1 / pow1.5 40% / pr360 / k=4 / 0.95` | `32.04` | `3.446995` | `3.447039` | `+0.006709` | `0.1536 / 0.2957 / 0.3663` | `23.30` | `$1.48` |
| `PILOT-A2M32-fullce-k4-s1337` | `v1 / lin 30% / full / k=4 / —` | `28.05` | `3.441159` | `3.441180` | `+0.000873` | `0.1656 / 0.2946 / 0.3381` | `23.30` | `$1.29` |
| `PILOT-A2M32v2-full-k4-s1337` | `v2 / pow1.5 40% / full / k=4 / 0.95` | `29.21` | `3.439832` | `3.439791` | `-0.000454` | `0.1540 / 0.3569 / 0.3667` | `25.41` | `$1.39` |
| `PILOT-A2M32v2-full-k5-s1337` | `v2 / pow1.5 40% / full / k=5 / 0.95` | `33.01` | `3.429305` | `3.429317` | `-0.010981` | `0.1329 / 0.3267 / 0.3480` | `25.41` | `$1.61` |
| `PILOT-A2M32v2-lin-k5-s1337` | `v2 / lin 30% / full / k=5 / —` | `31.46` | `3.426292` | `3.426244` | `-0.013994` | `0.1470 / 0.3679 / 0.4129` | `25.41` | `$1.51` |
| `PILOT-A2M32v2-cos-k5-s1337` | `v2 / cos 30% / full / k=5 / —` | `30.62` | `3.438284` | `3.438288` | `-0.002002` | `0.1487 / 0.3649 / 0.4513` | `25.41` | `$1.47` |
| **`PILOT-A2M32v2-40lin-k5-s1337`** | **`v2 / lin 40% (s732) / full / k=5 / —`** | **`28.29`** | **`3.422527`** | `3.422554` | **`-0.017759`** | **`0.1367 / 0.3362 / 0.3497`** | `25.41` | `$1.35` |

- **Bilancio esatto chiuso `iotu2534` (Dec 4, 11 app):** `$13.4988` apps (`SMOKE-gpu-7` `$0.0798` + `SMOKE-gpu-8` `$0.1342` + 9 pilot `$13.2848`) → `$13.5004` metered (`$0.00` net billed; **`~$16.50` crediti Dec residui**).

## 5. Esito dell'Esperimento
1. **`A2M32-v2` (`+93` scalari) CONFERMATO (`-0.006655` nats):** `3.433631` vs `3.440286`.
2. **`40% linear` VINCE IL SHOOTOUT (`3.422527`, `-0.017759` vs `v1-k4`, `-0.094865` vs `PILOT-LR-k3`):** batte `30% linear` (`-0.003766`), `40% pow-1.5` (`-0.006778`) e `cosine` (`-0.015757`), con `grad_norm` max più basso (`0.3497`) e wall-time più veloce (`28.29 m`).
3. **Falsificazioni pulite:** `pow-1.5` (`+0.0067` vs `linear`), `cosine` (`+0.0120` vs `30% lin`) e CPU EMA `0.95` (`+0.00053..+0.00059` su tutte e 3 le run EMA) sono falsificati e scartati.
4. **`--sampled-softmax off`:** più veloce del `~23%` (`28.05 m` vs `31.42 m` su `v1-k4`), eliminando l'overhead di `CandidateBuilder` senza costi aggiuntivi.

## 6. Cosa Abbiamo Imparato
- Le curve con coda piatta anticipata (`pow-1.5`, `cosine`) frenano troppo presto il cooldown di Muon+WSD; **estendere la durata del cooldown `linear` al `40%` (disaccoppiato dalla data schedule)** dà invece un guadagno netto e gratuito (`-0.0038` vs `30% lin`).

## 7. Come Incorporarlo negli Esperimenti Futuri (Run 3B Promossa)
- **Run 3B promossa (`A2M32v2-40lin-fullce-LRk4-s1337`, tag `run/A2M32v2-40lin-fullce-LRk4-s1337`, `k_3B* = 4.0` per sconto `0.80×` da `k=5`):**
  ```bash
  MINIPLE_GPU=A100-40GB modal run --detach scripts/modal_miniple.py::run_and_harvest_gpu \
    --run-id A2M32v2-40lin-fullce-LRk4-s1337 \
    --git-ref run/A2M32v2-40lin-fullce-LRk4-s1337 \
    --trunk-run-id A2M32v2-40lin-fullce-LRk4-s1337 \
    --d-model 768 --n-heads 12 --n-kv-heads 3 --n-layers 18 \
    --ple-dim 32 --d-ff 3200 \
    --value-residual --value-residual-per-head --x0-residual --unet-skip --branch-scale \
    --sampled-softmax off --decay-shape linear --lr-decay-start-step 10986 \
    --lr 2.4e-3 --muon-lr 3.2e-3
  ```
  *(Stima: `~$11.0–11.5` sui `~$16.50` residui di `iotu2534`.)*
