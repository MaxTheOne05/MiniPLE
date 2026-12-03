# Experiment Proposal — EXP06 Next-Gen Track A Architecture Pilots (`mini_200m`)

> **Data:** 2026-12-03  
> **Stato:** **PRE-REGISTRAZIONE EXP06 (`mini_200m`)** — nessuna run a 3B lanciata senza superamento dell'ancora e approvazione di budget.  
> **Riferimenti:** [`experiments/studies/EXP05_TIER3_FRONTIER_PILOTS.md`](studies/EXP05_TIER3_FRONTIER_PILOTS.md) (`PILOT-A2W-k4-s1337 = 3.493918`), [`experiments/NEXT_STUDY_LR45_REBALANCE_HPO.md`](NEXT_STUDY_LR45_REBALANCE_HPO.md), [`experiments/README.md`](README.md).  
> **Vincolo Track A:** banda parametri ±10% rispetto a `C0` (`131,846,415 – 161,145,617`), validazione congelata `baselines/validation/val_l2.bin` (`128 × 2048`). **Le CE su `mini_200m` non si confrontano mai direttamente con le run da 3B.**

---

## 1. Obiettivo, Ancora & Ipotesi

In `EXP05`, `A2W` (`ple_dim=32, d_ff=4096`) a `k=4` (`PILOT-A2W-k4-s1337 = 3.493918`) ha stabilito l'ancora da battere su `mini_200m`, mentre `A2X-16max` (`d_ff=4992` a `d_model=640`) ha mostrato saturazione (`3.503280`). Questa proposta testa su `mini_200m` (`seed=1337`, `199,884,800` token, `--skip-benchmarks`):
1. **`k = 3.5` su `A2W` (`PILOT-A2W-k3p5-s1337`):** verifica la curvatura tra `k=3` (`3.502916`) e `k=4` (`3.493918`).
2. **Primitive a ~zero parametri (`--value-residual` + `--x0-residual`, `+53` parametri su 18 layer):** mixing residuo di `v0` (ResFormer) e anchoring residuo di `x0` (modded-nanogpt), testati prima su `A2W` (`PILOT-A2W-VRX0-k4-s1337`) a parità di architettura.
3. **Nuove geometrie bilanciate in banda Track A ±10% (+ VR/X0):**
   - `A2M-32` (`d_model=768, n_heads=12, n_kv_heads=3, d_ff=3200, ple_dim=32`)
   - `A2M-16` (`d_model=768, n_heads=12, n_kv_heads=3, d_ff=3584, ple_dim=16`)
   - `A2D-32` (`n_layers=23, d_model=640, n_heads=10, n_kv_heads=2, d_ff=3072, ple_dim=32`, layout `GGLLLGLLLGLLLGLLLGLLLGG`)

---

## 2. Matrice dei 5 Pilot (`mini_200m`, `seed = 1337`) & Parametri Esatti

| Run ID | Config (`L/d/nh/nkv/dff/ple`) | VR / X0 | Peak LR (`lr` / `muon_lr`) | Totale Parametri (vs `C0`) | Muon (vs `C0`) | AdamW |
|---|---|---|---:|---:|---:|---:|
| `PILOT-A2W-k4-s1337` *(ancora `EXP05`)* | `18/640/8/2/4096/32` | No | `2.4e-3` / `3.2e-3` | `150,108,112` (`+2.47%`) | `110,223,360` (`+25.63%`) | `39,884,752` |
| **`PILOT-A2W-k3p5-s1337`** | `18/640/8/2/4096/32` | No | `2.1e-3` / `2.8e-3` | `150,108,112` (`+2.47%`) | `110,223,360` (`+25.63%`) | `39,884,752` |
| **`PILOT-A2W-VRX0-k4-s1337`** | `18/640/8/2/4096/32` | **Sì** (`+53`) | `2.4e-3` / `3.2e-3` | `150,108,165` (`+2.47%`) | `110,223,360` (`+25.63%`) | `39,884,805` |
| **`PILOT-A2M32-VRX0-k4-s1337`** | `18/768/12/3/3200/32` | **Sì** (`+53`) | `2.4e-3` / `3.2e-3` | **`160,429,133`** (`+9.51%`) | **`116,342,784`** (`+32.61%`) | `44,086,349` |
| **`PILOT-A2M16-VRX0-k4-s1337`** | `18/768/12/3/3584/16` | **Sì** (`+53`) | `2.4e-3` / `3.2e-3` | **`160,944,941`** (`+9.86%`) | **`126,296,064`** (`+43.95%`) | `34,648,877` |
| **`PILOT-A2D32-VRX0-k4-s1337`** | `23/640/10/2/3072/32` | **Sì** (`+68`) | `2.4e-3` / `3.2e-3` | **`159,600,906`** (`+8.95%`) | **`114,462,720`** (`+30.46%`) | `45,138,186` |

### Dichiarazione Parametri & FLOPs
- Tutti e 5 i candidati rientrano nella banda Track A ±10% (`[131,846,415, 161,145,617]`).
- `A2M-32`, `A2M-16` e `A2D-32` utilizzano il margine `+8.95%`–`+9.86%` sui parametri totali e aumentano i parametri densi Muon del `+30.46%`–`+43.95%` rispetto a `C0`; questo spostamento di FLOPs/parametri va dichiarato esplicitamente insieme al tempo GPU effettivo.

---

## 3. Regole di Promozione, Stop & Budget

1. **Regola WSD:** mai fare pruning sulla plateau loss di Stage 1; fermare solo per `NaN`/`inf` o divergenza `≥ 0.05` nats sopra il minimo osservato.
2. **Soglia di promozione:** il vincitore deve battere nettamente l'ancora **`PILOT-A2W-k4-s1337 = 3.493918`** con `grad_norm` pulito. Prima del lancio a 3B, il vincitore viene sottoposto a un mini-sweep mirato di `k` su `mini_200m` (perché `d_model=768` / `L=23` può spostare l'ottimo LR).
3. **Budget stimato su `matteologozzi` (`~$23.67` residui):** preflight `~$0.08` + `5` pilot `~$6.5` totali.

---

## 4. Comandi Esatti (Modal `matteologozzi`)

```bash
# Preflight GPU
MODAL_PROFILE=matteologozzi MINIPLE_GPU=A100-40GB modal run scripts/modal_miniple.py::smoke_check_gpu --git-ref run/EXP6-NEXTGEN-PREFLIGHT

# 1. A2W k=3.5
MODAL_PROFILE=matteologozzi MINIPLE_GPU=A100-40GB modal run --detach scripts/modal_miniple.py::run_and_harvest_gpu \
  --run-id PILOT-A2W-k3p5-s1337 --git-ref run/PILOT-A2W-k3p5-s1337 --trunk-run-id PILOT-A2W-k3p5-s1337 \
  --data-subdir mini_200m --stage1-tokens 140000000 --decay-tokens 60000000 --mix-start-tokens 100000000 \
  --ple-dim 32 --d-ff 4096 --lr 2.1e-3 --muon-lr 2.8e-3 --skip-benchmarks

# 2. A2W + VR/X0 k=4
MODAL_PROFILE=matteologozzi MINIPLE_GPU=A100-40GB modal run --detach scripts/modal_miniple.py::run_and_harvest_gpu \
  --run-id PILOT-A2W-VRX0-k4-s1337 --git-ref run/PILOT-A2W-VRX0-k4-s1337 --trunk-run-id PILOT-A2W-VRX0-k4-s1337 \
  --data-subdir mini_200m --stage1-tokens 140000000 --decay-tokens 60000000 --mix-start-tokens 100000000 \
  --ple-dim 32 --d-ff 4096 --value-residual --x0-residual --lr 2.4e-3 --muon-lr 3.2e-3 --skip-benchmarks

# 3. A2M-32 + VR/X0 k=4
MODAL_PROFILE=matteologozzi MINIPLE_GPU=A100-40GB modal run --detach scripts/modal_miniple.py::run_and_harvest_gpu \
  --run-id PILOT-A2M32-VRX0-k4-s1337 --git-ref run/PILOT-A2M32-VRX0-k4-s1337 --trunk-run-id PILOT-A2M32-VRX0-k4-s1337 \
  --data-subdir mini_200m --stage1-tokens 140000000 --decay-tokens 60000000 --mix-start-tokens 100000000 \
  --d-model 768 --n-heads 12 --n-kv-heads 3 --d-ff 3200 --ple-dim 32 --value-residual --x0-residual \
  --lr 2.4e-3 --muon-lr 3.2e-3 --skip-benchmarks

# 4. A2M-16 + VR/X0 k=4
MODAL_PROFILE=matteologozzi MINIPLE_GPU=A100-40GB modal run --detach scripts/modal_miniple.py::run_and_harvest_gpu \
  --run-id PILOT-A2M16-VRX0-k4-s1337 --git-ref run/PILOT-A2M16-VRX0-k4-s1337 --trunk-run-id PILOT-A2M16-VRX0-k4-s1337 \
  --data-subdir mini_200m --stage1-tokens 140000000 --decay-tokens 60000000 --mix-start-tokens 100000000 \
  --d-model 768 --n-heads 12 --n-kv-heads 3 --d-ff 3584 --ple-dim 16 --value-residual --x0-residual \
  --lr 2.4e-3 --muon-lr 3.2e-3 --skip-benchmarks

# 5. A2D-32 + VR/X0 k=4
MODAL_PROFILE=matteologozzi MINIPLE_GPU=A100-40GB modal run --detach scripts/modal_miniple.py::run_and_harvest_gpu \
  --run-id PILOT-A2D32-VRX0-k4-s1337 --git-ref run/PILOT-A2D32-VRX0-k4-s1337 --trunk-run-id PILOT-A2D32-VRX0-k4-s1337 \
  --data-subdir mini_200m --stage1-tokens 140000000 --decay-tokens 60000000 --mix-start-tokens 100000000 \
  --n-layers 23 --d-model 640 --n-heads 10 --n-kv-heads 2 --d-ff 3072 --ple-dim 32 --value-residual --x0-residual \
  --lr 2.4e-3 --muon-lr 3.2e-3 --skip-benchmarks
```
