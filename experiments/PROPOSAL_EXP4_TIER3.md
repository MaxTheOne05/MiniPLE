# Experiment Proposal — Tier 3 Frontier Pilots (`A2W` LR `k = 4/5`, Decoupled LR & `A2X-16max`)

> **Data:** 2026-12-03  
> **Stato:** **PRE-REGISTRAZIONE TIER 3 (`mini_200m`)** — nessuna run a 3B lanciata senza promozione dai pilot e approvazione scritta di budget.  
> **Riferimenti:** [`experiments/NEXT_STUDY_LR45_REBALANCE_HPO.md`](NEXT_STUDY_LR45_REBALANCE_HPO.md) (§1, §2, §5 Tier 3), [`experiments/PLAN.md`](PLAN.md) (`proposal-v2`), [`docs/experiments/EXP02_HYBRID_PLE_LRK3_REPORT.md`](../docs/experiments/EXP02_HYBRID_PLE_LRK3_REPORT.md) (`CD-C0 = 3.009246`, `A2W = 2.979916`, `CD-LRk3 = 2.989761`, `A2W-LRk3 = 2.965695`).  
> **Vincolo Track A:** banda parametri ±10% rispetto a `C0` (`131,846,415 – 161,145,617`), validazione congelata `baselines/validation/val_l2.bin` (`128 × 2048`). **Le CE su `mini_200m` non si confrontano mai direttamente con le run da 3B.**

---

## 1. Obiettivo, Ancora & Ipotesi

I pilot precedenti su `mini_200m` (`PILOT-LR-k{0.5,1,1.5,2,3}-s1337`, `3.5174` a `k=3`) sono stati eseguiti sull'architettura **baseline `C0`** (`ple_dim=64, d_ff=3072`). Per valutare senza bias né `k > 3` (accoppiato o disaccoppiato) su `A2W`, né il ribilanciamento estremo `A2X-16max` (`ple_dim=16, d_ff=4992`), è obbligatorio includere l'ancora iso-architettura **`PILOT-A2W-k3-s1337`**.

**Ipotesi sui 5 bracci (`mini_200m`, `seed=1337`, `199,884,800` token):**
- **H1 (Estensione LR accoppiata su `A2W`):** `PILOT-A2W-k4-s1337` (`k=4`: `lr=2.4e-3, muon_lr=3.2e-3`) continua a migliorare rispetto all'ancora `PILOT-A2W-k3-s1337`, mentre `PILOT-A2W-k5-s1337` (`k=5`: `lr=3.0e-3, muon_lr=4.0e-3`) identifica la soglia di saturazione o di overshooting.
- **H2 (Disaccoppiamento AdamW/Muon):** mantenere `adamw_lr` moderato (`1.2e-3`, `k_A = 2`, dato `wd = 0.0` su embedding/PLE/RMSNorm/sinks) mentre si spinge `muon_lr = 3.2e-3` (`k_M = 4`) in `PILOT-A2W-kM4kA2-s1337` riduce il rischio di deriva/instabilità rispetto a `k=4` accoppiato.
- **H3 (Ribilanciamento estremo a zero modifiche codice):** `PILOT-A2X16-k3-s1337` (`ple_dim=16, d_ff=4992`, `k=3`) migliora rispetto a `PILOT-A2W-k3-s1337` a parità di LR (`1.8e-3 / 2.4e-3`) spostando ulteriori `9.44M` parametri dalla PLE e saturando il margine `+9.74%` della banda Track A verso matrici dense Muon (`130.31M`).

---

## 2. Matrice dei 5 Pilot Tier 3 (`mini_200m`, `seed = 1337`)

Parametri comuni: `--data-subdir mini_200m --stage1-tokens 140000000 --decay-tokens 60000000 --mix-start-tokens 100000000 --skip-benchmarks` (`1,220` step, `20×4`, `warmup = 62` step / `10M` token, `decay_shape = linear → 0.0`, `weight_decay = 0.1` su Muon, `0.0` su AdamW, metrica primaria `validation_bs20.json`).

| Run ID | Ruolo | `ple_dim` / `d_ff` | `lr` (AdamW) / `muon_lr` | Parametri Totali (Muon / AdamW) | Δ Muon vs `C0` | Costo est. |
|---|---|---|---|---:|---:|---:|
| **`PILOT-A2W-k3-s1337`** | **Ancora iso-arch `A2W`** | `32` / `4096` | `1.8e-3` / `2.4e-3` (`k=3`) | `150,108,112` (`110.22M` / `39.88M`) | `+25.63%` | `~$1.20` |
| **`PILOT-A2W-k4-s1337`** | Sweep LR `k=4` su `A2W` | `32` / `4096` | `2.4e-3` / `3.2e-3` (`k=4`) | `150,108,112` (`110.22M` / `39.88M`) | `+25.63%` | `~$1.20` |
| **`PILOT-A2W-k5-s1337`** | Sweep LR `k=5` su `A2W` | `32` / `4096` | `3.0e-3` / `4.0e-3` (`k=5`) | `150,108,112` (`110.22M` / `39.88M`) | `+25.63%` | `~$1.20` |
| **`PILOT-A2W-kM4kA2-s1337`** | LR disaccoppiato (`k_M=4, k_A=2`) | `32` / `4096` | `1.2e-3` / `3.2e-3` | `150,108,112` (`110.22M` / `39.88M`) | `+25.63%` | `~$1.20` |
| **`PILOT-A2X16-k3-s1337`** | Ribilanciamento estremo (`A2X-16max`) | **`16` / `4992`** | `1.8e-3` / `2.4e-3` (`k=3`) | **`160,761,520`** (`130.31M` / `30.45M`) | **`+48.53%`** | `~$1.20` |

### Dichiarazione Parametri & FLOPs (`A2X-16max`)
- `A2X-16max` (`ple_dim=16, d_ff=4992`) totalizza **`160,761,520`** parametri (**`+9.74%`** rispetto a `C0 = 146,496,016`), rispettando la banda Track A ±10% (`[131,846,415, 161,145,617]`), suddivisi in **`130,314,240` Muon (`+48.53%` vs `C0`, `+18.23%` vs `A2W`)** e **`30,447,280` AdamW**.
- Qualunque confronto di `A2X-16max` verso `C0` o `A2W` deve dichiarare esplicitamente che sfrutta sia il margine `+9.74%` della banda parametri sia `+48.53%` di FLOPs/parametri densi Muon per token.

---

## 3. Regole di Promozione, Stop & Budget

1. **Regola WSD — MAI fare pruning su Stage 1:** un LR più alto alza il plateau Stage 1 prima del cooldown; tutti i pilot completano gli `1,220` step salvo emergenza (`NaN`/`inf` o divergenza `≥ 0.05` nats sopra il minimo osservato in fase stabile / `val_loss > 6.5` dopo step `300`).
2. **Soglia di promozione a 3B:** un candidato viene promosso a una eventuale run da 3B (previa approvazione scritta di budget) **solo se**:
   - migliora la CE finale (`bs=20`) di **`≥ 0.015` nats** rispetto all'ancora **`PILOT-A2W-k3-s1337`**, **e**
   - presenta `grad_norm` pulito (nessun spike incontrollato o `NaN`/`inf`) e dinamica di cooldown regolare.
3. **Sconto conservativo d'orizzonte per `k ≥ 4`:** se `k=4` o `k=5` vince su `mini_200m`, prima dell'eventuale lancio a 3B (`15×` più lungo) si applica un fattore di sconto conservativo `0.75×–0.85×` sull'LR (es. `k=4 → 3.0–3.4` su 3B, in linea con [`NEXT_STUDY_LR45_REBALANCE_HPO.md`](NEXT_STUDY_LR45_REBALANCE_HPO.md) §4.1).
4. **Budget stimato:**
   - `PREP-mini200m` (se assente sul volume): `~$0.08` (`~15 min` CPU).
   - `5` pilot su `A100-40GB`: `5 × ~$1.20 ≈ $6.00` (totale **`~$6.1`**; nessuna run a 3B inclusa).

---

## 4. Comandi Esatti di Preparazione & Lancio (Modal)

### Passo 0 — Preparazione corpus ridotto `mini_200m` (solo se assente sul volume)
```bash
PYTHONIOENCODING=utf-8 modal run --detach scripts/modal_miniple.py::prepare_data_cpu \
  --git-ref run/TIER3-PILOTS-s1337 \
  --data-subdir mini_200m \
  --stage1-tokens 140000000 \
  --decay-tokens 60000000 \
  --mix-start-tokens 100000000
```

### Passo 1–5 — Lancio dei 5 Pilot Tier 3 (tag `run/<RUN_ID>` su `exp/tier3-pilots`)
```bash
# 1. Anchor A2W + k=3
MINIPLE_GPU=A100-40GB modal run --detach scripts/modal_miniple.py::run_and_harvest_gpu \
  --run-id PILOT-A2W-k3-s1337 --git-ref run/PILOT-A2W-k3-s1337 --trunk-run-id PILOT-A2W-k3-s1337 \
  --data-subdir mini_200m --stage1-tokens 140000000 --decay-tokens 60000000 --mix-start-tokens 100000000 \
  --ple-dim 32 --d-ff 4096 --lr 1.8e-3 --muon-lr 2.4e-3 --skip-benchmarks

# 2. A2W + k=4
MINIPLE_GPU=A100-40GB modal run --detach scripts/modal_miniple.py::run_and_harvest_gpu \
  --run-id PILOT-A2W-k4-s1337 --git-ref run/PILOT-A2W-k4-s1337 --trunk-run-id PILOT-A2W-k4-s1337 \
  --data-subdir mini_200m --stage1-tokens 140000000 --decay-tokens 60000000 --mix-start-tokens 100000000 \
  --ple-dim 32 --d-ff 4096 --lr 2.4e-3 --muon-lr 3.2e-3 --skip-benchmarks

# 3. A2W + k=5
MINIPLE_GPU=A100-40GB modal run --detach scripts/modal_miniple.py::run_and_harvest_gpu \
  --run-id PILOT-A2W-k5-s1337 --git-ref run/PILOT-A2W-k5-s1337 --trunk-run-id PILOT-A2W-k5-s1337 \
  --data-subdir mini_200m --stage1-tokens 140000000 --decay-tokens 60000000 --mix-start-tokens 100000000 \
  --ple-dim 32 --d-ff 4096 --lr 3.0e-3 --muon-lr 4.0e-3 --skip-benchmarks

# 4. A2W + Decoupled LR (k_M=4, k_A=2)
MINIPLE_GPU=A100-40GB modal run --detach scripts/modal_miniple.py::run_and_harvest_gpu \
  --run-id PILOT-A2W-kM4kA2-s1337 --git-ref run/PILOT-A2W-kM4kA2-s1337 --trunk-run-id PILOT-A2W-kM4kA2-s1337 \
  --data-subdir mini_200m --stage1-tokens 140000000 --decay-tokens 60000000 --mix-start-tokens 100000000 \
  --ple-dim 32 --d-ff 4096 --lr 1.2e-3 --muon-lr 3.2e-3 --skip-benchmarks

# 5. A2X-16max (ple_dim=16, d_ff=4992) + k=3
MINIPLE_GPU=A100-40GB modal run --detach scripts/modal_miniple.py::run_and_harvest_gpu \
  --run-id PILOT-A2X16-k3-s1337 --git-ref run/PILOT-A2X16-k3-s1337 --trunk-run-id PILOT-A2X16-k3-s1337 \
  --data-subdir mini_200m --stage1-tokens 140000000 --decay-tokens 60000000 --mix-start-tokens 100000000 \
  --ple-dim 16 --d-ff 4992 --lr 1.8e-3 --muon-lr 2.4e-3 --skip-benchmarks
```
