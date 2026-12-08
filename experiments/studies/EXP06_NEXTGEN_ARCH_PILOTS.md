---
experiment_id: EXP06
title: "Next-Gen Track A Architecture Pilots on mini_200m (VR+X0, Width A2M-32/16 vs Depth A2D-32)"
status: complete_k_calibrated_ready_for_3b
registration: pre-registered (experiments/PROPOSAL_EXP6_NEXTGEN_ARCH.md, commit 8c15900)
track: Track A (mini_200m proxy, 199,884,800 tokens; ±10% param band 131.85M–161.15M)
hardware: "NVIDIA A100-SXM4-40GB (Modal, matteologozzi)"
seed: [1337]
control_run: PILOT-A2W-k4-s1337
control_ce: 3.4939178675
best_run: PILOT-A2M32-VRX0-k4-s1337
best_ce: 3.4402860552
delta_ce_vs_anchor: -0.0536318123
cost_usd_metered: 9.81
verdict: a2m32_vrx0_wins_k200m_4.39_maps_to_k3b_3.5
raw_runs:
  - experiments/runs/PILOT-A2W-k3p5-s1337/
  - experiments/runs/PILOT-A2W-VRX0-k4-s1337/
  - experiments/runs/PILOT-A2M32-VRX0-k4-s1337/
  - experiments/runs/PILOT-A2M16-VRX0-k4-s1337/
  - experiments/runs/PILOT-A2D32-VRX0-k4-s1337/
  - experiments/runs/PILOT-A2M32-VRX0-k3-s1337/
  - experiments/runs/PILOT-A2M32-VRX0-k5-s1337/
full_report: experiments/PROPOSAL_EXP6_NEXTGEN_ARCH.md
---

# EXP06 — Next-Gen Track A Architecture Pilots su `mini_200m` (`VR+X0`, `A2M-32/16` vs `A2D-32`)

## 1. Cosa Abbiamo Fatto
Seguendo la pre-registrazione [`../PROPOSAL_EXP6_NEXTGEN_ARCH.md`](../PROPOSAL_EXP6_NEXTGEN_ARCH.md) (commit `8c15900`, dopo preflight GPU `74/74` PASS `SMOKE-gpu-6` `ap-NPEo01q33pWYBM4RIYLDue`), abbiamo eseguito **5 pilot deterministici** su `mini_200m` (`199,884,800` token, `1,220` step, `20×4`, `seed = 1337`, `--skip-benchmarks`, `matteologozzi` `A100-40GB`):
- **`PILOT-A2W-k3p5-s1337`**: `A2W` (`18/640/8/2/4096/32`) a `k=3.5` (`lr=2.1e-3, muon_lr=2.8e-3`).
- **`PILOT-A2W-VRX0-k4-s1337`**: `A2W` + `--value-residual --x0-residual` (`+53` scalari 1D, `150,108,165` param.) a `k=4` (`2.4e-3 / 3.2e-3`).
- **`PILOT-A2M32-VRX0-k4-s1337`**: **`A2M-32`** (`L=18, D=768, H=12, KV=3, d_ff=3200, ple=32` + `VR+X0`, `160,429,133` param., `+9.51%` tot., `+32.61%` Muon) a `k=4`.
- **`PILOT-A2M16-VRX0-k4-s1337`**: **`A2M-16`** (`L=18, D=768, H=12, KV=3, d_ff=3584, ple=16` + `VR+X0`, `160,944,941` param., `+9.86%` tot., `+43.95%` Muon) a `k=4`.
- **`PILOT-A2D32-VRX0-k4-s1337`**: **`A2D-32`** (`L=23, D=640, H=10, KV=2, d_ff=3072, ple=32` + `VR+X0`, `159,600,906` param., `+8.95%` tot., `+30.46%` Muon) a `k=4`.

*(Nota di protocollo: le CE su `mini_200m` non si confrontano mai direttamente con le run da 3B.)*

## 2. Ipotesi & Risultati Attesi
- **`k=3.5` vs `k=4`:** verificare se la curva tra `k=3` (`3.502916`) e `k=4` (`3.493918`) ha un minimo intermedio.
- **`VR+X0` (`+53` scalari):** aggiungere `v0` value-residual mixing (ResFormer) e `x0` residual anchoring (modded-nanogpt) migliora il flusso del gradiente e riduce la CE a parità di parametri/FLOPs.
- **Width (`A2M-32/16`, `D=768`) vs Depth (`A2D-32`, `L=23`):** espandere `d_model` (attenzione + residual stream + embedding + MLP bilanciato) supera l'espansione di sola profondità o di solo `d_ff`.

## 3. Dati Grezzi
- Pre-registrazione: [`../PROPOSAL_EXP6_NEXTGEN_ARCH.md`](../PROPOSAL_EXP6_NEXTGEN_ARCH.md)
- Artefatti leggeri (`23` file per run, zero `.pt`):
  - [`../runs/PILOT-A2W-k3p5-s1337/`](../runs/PILOT-A2W-k3p5-s1337/)
  - [`../runs/PILOT-A2W-VRX0-k4-s1337/`](../runs/PILOT-A2W-VRX0-k4-s1337/)
  - [`../runs/PILOT-A2W-VRonly-k4-s1337/`](../runs/PILOT-A2W-VRonly-k4-s1337/)
  - [`../runs/PILOT-A2M32-VRX0-k4-s1337/`](../runs/PILOT-A2M32-VRX0-k4-s1337/)
  - [`../runs/PILOT-A2M16-VRX0-k4-s1337/`](../runs/PILOT-A2M16-VRX0-k4-s1337/)
  - [`../runs/PILOT-A2D32-VRX0-k4-s1337/`](../runs/PILOT-A2D32-VRX0-k4-s1337/)
  - [`../runs/PILOT-A2M32-VRX0-k3-s1337/`](../runs/PILOT-A2M32-VRX0-k3-s1337/)
  - [`../runs/PILOT-A2M32-VRX0-k5-s1337/`](../runs/PILOT-A2M32-VRX0-k5-s1337/)
- Ancore `mini_200m` precedenti: `PILOT-A2W-k4-s1337` (`3.493918`), `PILOT-A2W-k3-s1337` (`3.502916`), `PILOT-LR-k3-s1337` (`3.517392`).

## 4. Analisi dei Dati

| Run ID | **CE `bs=20`** | **CE `bs=4`** | **Δ vs `A2W-k4`** | **Δ vs `A2W-k3`** | **Δ vs `C0-k3`** | Cooldown (`s750 → s1220`) | `grad_norm` (`>100` med/p99/max) | `muon_w_rms` (`s854→s1220`) | VRAM / Wall |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `PILOT-A2W-k4-s1337` *(ancora)* | `3.493918` | `3.493891` | `0.000000` | `-0.008998` | `-0.023474` | `3.7912 → 3.4939` (`-0.2973`) | `0.2237 / 0.3455 / 0.3750` | `0.07596 → 0.07886` | `21.88 GiB` / `27.56 m` |
| `PILOT-A2W-k3p5-s1337` | `3.496597` | `3.496571` | `+0.002680` | `-0.006319` | `-0.020795` | `3.7987 → 3.4966` (`-0.3021`) | `0.2255 / 0.4110 / 0.4745` | `0.06815 → 0.07099` | `21.88 GiB` / `26.39 m` |
| `PILOT-A2W-VRX0-k4-s1337` | `3.468622` | `3.468601` | **`-0.025296`** | `-0.034294` | `-0.048770` | `3.7613 → 3.4686` (`-0.2927`) | `0.1651 / 0.3367 / 0.3996` | `0.07602 → 0.07889` | `22.88 GiB` / `28.66 m` |
| **`PILOT-A2M32-VRX0-k4-s1337`** | **`3.440286`** | **`3.440285`** | **`-0.053632`** | **`-0.062630`** | **`-0.077106`** | `3.7235 → 3.4403` (`-0.2833`) | **`0.1553 / 0.2789 / 0.3453`** | `0.07444 → 0.07725` | `23.30 GiB` / `31.42 m` |
| `PILOT-A2M16-VRX0-k4-s1337` | `3.441114` | `3.441143` | `-0.052804` | `-0.061802` | `-0.076278` | `3.7302 → 3.4411` (`-0.2891`) | `0.1569 / 0.3707 / 0.3857` | `0.07485 → 0.07769` | `24.26 GiB` / `32.06 m` |
| `PILOT-A2D32-VRX0-k4-s1337` | `3.454007` | `3.454045` | `-0.039911` | `-0.048909` | `-0.063385` | `3.7391 → 3.4540` (`-0.2851`) | `0.1505 / 0.3652 / 0.4021` | `0.07526 → 0.07812` | `25.81 GiB` / `34.22 m` |

- **Nessun NaN/inf:** tutte le run hanno completato i `1,220` step con `0` righe non finite.
- **Curva a U completa `k ∈ {3, 4, 5}` su `A2M32-VRX0` (`mini_200m`, `seed=1337`, `A100-40GB`):**

| Run ID | `k` (`lr / muon_lr`) | **CE `bs=20`** | **CE `bs=4`** | **Δ vs `k=4`** | Cooldown (`s750 → s1220`) | `grad_norm` (`>100` med/p99/max) | `muon_w_rms` (`s850→s1220`) | VRAM / Wall |
|---|---|---:|---:|---:|---:|---|---:|---:|
| `PILOT-A2M32-VRX0-k3-s1337` | `k=3` (`1.8e-3 / 2.4e-3`) | `3.449199` | `3.449163` | `+0.008913` | `3.7251 → 3.4492` (`-0.2759`) | `0.1801 / 0.3826 / 0.4071` | `0.05855 → 0.06115` | `23.30 GiB` / `31.42 m` |
| **`PILOT-A2M32-VRX0-k4-s1337`** | **`k=4` (`2.4e-3 / 3.2e-3`)** | **`3.440286`** | **`3.440285`** | **`0.000000`** | `3.7235 → 3.4403` (`-0.2833`) | `0.1553 / 0.2789 / 0.3453` | `0.07444 → 0.07725` | `23.30 GiB` / `31.42 m` |
| `PILOT-A2M32-VRX0-k5-s1337` | `k=5` (`3.0e-3 / 4.0e-3`) | `3.441389` | `3.441325` | `+0.001103` | `3.7343 → 3.4414` (`-0.2929`) | `0.1385 / 0.2914 / 0.3553` | `0.08974 → 0.09243` | `23.30 GiB` / `31.29 m` |

- **Minimo quadratico continuo & sconto d'orizzonte:** dai 3 punti `(3, 3.449199)`, `(4, 3.440286)`, `(5, 3.441389)` il minimo continuo su `mini_200m` cade a **`k_200M* = 4.39`**. Applicando lo sconto d'orizzonte pre-registrato `0.75×–0.85×` per la run da 3B (`15×` più lunga), l'intervallo proiettato è **`[3.29, 3.73]`** → selezionato **`k_3B* = 3.5`** (`--lr 2.1e-3 --muon-lr 2.8e-3`, rapporto esatto `8:6`, `linear → 0.0`).
- **Costi esatti Modal (`matteologozzi`, Dec 3, bucket orari chiusi per `EXP06`):**
  - `EXP06` (7 app = **`$6.7258`**): `SMOKE-gpu-5` (`$0.0456`, `0.021 h`, failed), `SMOKE-gpu-6` (`$0.0837`, `0.039 h`, pass), `PILOT-A2W-k3p5` (`$1.1342`, `0.519 h`), `PILOT-A2W-VRX0-k4` (`$1.2381`, `0.566 h`), `PILOT-A2M32-VRX0-k4` (`$1.3447`, `0.615 h`), `PILOT-A2M16-VRX0-k4` (`$1.3832`, `0.632 h`), `PILOT-A2D32-VRX0-k4` (`$1.4963`, `0.684 h`).
  - Bracket `k ∈ {3, 5}` (`PILOT-A2M32-VRX0-k3` + `k5`): **`$3.0886`** combinati (`~$1.54` ciascuno, in attesa chiusura bucket `16:00–17:00 CET`).
  - Totale cumulativo `matteologozzi` Dec 2026: **`$16.1411`** apps + `$0.3494` volume = **`$16.4894`** metered (`$0.00` net billed; **`~$13.86`** crediti residui).

### Dissezione Causale `VR` vs `X0` (`mini_200m`, `A2W` `ple=32, d_ff=4096, k=4`, `seed=1337`)

| Arm | `val CE (bs=20)` | `val CE (bs=4)` | Δ vs `A2W-k4` | Quota di `VR+X0` (`-0.025296`) | `grad_norm` (`>100` med/p99/max) | VRAM / Wall |
|---|---:|---:|---:|---:|---|---:|
| `PILOT-A2W-k4-s1337` *(Baseline)* | `3.493918` | `3.493891` | `0.000000` | — | `0.2237 / 0.3455 / 0.3750` | `21.88 GiB` / `27.56 m` |
| **`PILOT-A2W-VRonly-k4-s1337`** *(`+17` VR)* | **`3.480639`** | `3.480686` | **`-0.013279`** | **`52.49%`** (`Δ(VR)`) | **`0.1577 / 0.3022 / 0.3554`** | `22.05 GiB` / `27.93 m` |
| `PILOT-A2W-VRX0-k4-s1337` *(`+53` VR+X0)* | `3.468622` | `3.468601` | `-0.025296` | **`47.51%`** (`Δ(X0\|VR) = -0.012018`) | `0.1651 / 0.3367 / 0.3996` | `22.88 GiB` / `28.66 m` |

- **Meccanismo:** `VR` (`52.49%`) e `X0` (`47.51%`) contribuiscono quasi equamente in nats, ma **`VR` da solo spiega il 100% della stabilizzazione di `grad_norm`** (`0.2237 → 0.1577`, max `0.3554`), mentre `X0` aggiunge `-0.0120` nats ortogonali tramite re-iniezione nei primi layer (`x0_lambda > 0`) e sottrazione nei layer finali prima della `lm_head` legata (`x0_lambda < 0`).

### Ispezione Pesi Appresi 18 Layer — 3B `A2M32-VRX0-LRk3p5-s1337` (`ap-kZdiOmN9H8fItdKRMvvYoN`)
| Layer | Type | `alpha=sig(v_res)` (`s1_end` → `final`) | `resid_lambda` (`s1_end` → `final`) | `x0_lambda` (`s1_end` → `final`) |
|---:|:---:|---:|---:|---:|
| `0` | `G` | `N/A` | `+1.2038` → `+0.9628` | `+0.2038` → `-0.0372` |
| `1` | `G` | `0.4474` → `0.4312` | `+0.1512` → `+0.2319` | `+0.5075` → `+0.3534` |
| `2` | `L` | `0.4164` → `0.3941` | `+0.7463` → `+0.6863` | `+0.6801` → `+0.4922` |
| `3` | `L` | `0.3946` → `0.3618` | `+0.6365` → `+0.5922` | `+0.3470` → `+0.2016` |
| `4` | `L` | `0.3037` → `0.2626` | `+0.6716` → `+0.6207` | `+0.4033` → `+0.2736` |
| `5` | `G` | `0.2210` → `0.1717` | `+0.7149` → `+0.6618` | `+0.3411` → `+0.1895` |
| `6` | `L` | `0.2405` → `0.1848` | `+0.6585` → `+0.6282` | `-0.0153` → `-0.0299` |
| `7` | `L` | `0.1686` → `0.1181` | `+0.7521` → `+0.7214` | `+0.0425` → `+0.0041` |
| `8` | `L` | `0.0635` → `0.0353` | `+0.6847` → `+0.6459` | `-0.0617` → `-0.0483` |
| `9` | `G` | `0.1451` → `0.0622` | `+0.6508` → `+0.6192` | `+0.0351` → `+0.0126` |
| `10` | `L` | `0.1357` → `0.0800` | `+0.7338` → `+0.7127` | `+0.1294` → `+0.0657` |
| `11` | `L` | `0.1221` → `0.0764` | `+0.6840` → `+0.6388` | `+0.0136` → `+0.0055` |
| `12` | `L` | `0.1915` → `0.1184` | `+0.6634` → `+0.6441` | `+0.0772` → `+0.0376` |
| `13` | `G` | `0.7956` → **`0.7861`** | `+0.5206` → `+0.4768` | `-0.1033` → `-0.0485` |
| `14` | `L` | `0.5121` → `0.4960` | `+1.0378` → `+1.0484` | `+0.1381` → `+0.0891` |
| `15` | `L` | `0.7376` → **`0.7451`** | `+0.9396` → `+0.8861` | `-0.0675` → `-0.0352` |
| `16` | `L` | `0.7762` → **`0.7769`** | `+0.9295` → `+0.8965` | `-0.0685` → `-0.0283` |
| `17` | `G` | `0.6655` → **`0.7247`** | `+1.2755` → `+1.2534` | `-0.1404` → `-0.0756` |

## 5. Esito dell'Esperimento
- **VITTORIA NETTA DI `A2M32-VRX0` (`CE = 3.440286`):**
  1. **`VR+X0` (`+53` scalari 1D):** da solo guadagna **`-0.025296` nats** su `A2W-k4` (`3.493918 → 3.468622`) e taglia la mediana di `grad_norm` (`>100`) del **`26%`** (`0.2237 → 0.1651`).
  2. **Width (`A2M-32`, `D=768, L=18`) batte Depth (`A2D-32`) e `ple_dim=16` (`A2M-16`):** `PILOT-A2M32-VRX0-k4-s1337` raggiunge **`3.440286`** (**`-0.053632`** vs `A2W-k4`, **`-0.077106`** vs `PILOT-LR-k3`), battendo `A2D32` (`3.454007`) di `-0.013721` nats e `A2M16` (`3.441114`) di `-0.000828` nats con `~10M` parametri Muon in meno (`116.34M` vs `126.30M`), wall-time più rapido (`31.42 m` vs `32.06 m`), VRAM più bassa (`23.30 GiB` vs `24.26 GiB`) e `grad_norm` più pulito (`med 0.1553, max 0.3453`).
  3. **`k=3.5` vs `k=4` su `A2W`:** `k=3.5` (`3.496597`) è `+0.002680` peggiore di `k=4` (`3.493918`).

## 6. Cosa Abbiamo Imparato
1. **`value_residual` + `x0_residual` a ~zero parametri (`+53` scalari) sono un moltiplicatore strutturale enorme** sia sulla CE (`-0.0253` nats) sia sulla stabilità dei gradienti (`-26%` `grad_norm` mediano).
2. **Allargare `d_model = 768` (`A2M-32`) sblocca la saturazione vista a `d_model = 640`:** potenziare contemporaneamente attenzione (`12` head, `3` KV), residual stream, embedding e MLP (`3200`) batte l'aumento di profondità (`L=23`) e conferma che `ple_dim = 32` è preferibile a `ple_dim = 16`.

## 7. Come Incorporarlo negli Esperimenti Futuri
1. **Run completa 3B promossa (`A2M32-VRX0-LRk3p5-s1337`, `~$11.6–12.1` sui `~$13.86` crediti residui di `matteologozzi`):**
   - Architettura: `L=18, d_model=768, n_heads=12, n_kv_heads=3, d_ff=3200, ple_dim=32, value_residual=True, x0_residual=True` (`160,429,133` parametri totali = `116,342,784` Muon + `44,086,349` AdamW, dentro la banda Track A ±10%).
   - Ottimizzazione: `k_3B* = 3.5` (`--lr 2.1e-3 --muon-lr 2.8e-3`, `weight_decay=0.1`, `linear → 0.0`), `2,999,910,400` token (`20×4`), benchmark completi (`lm_eval` senza `--limit`).
   - Comando esatto di lancio (tag `run/A2M32-VRX0-LRk3p5-s1337`):
     ```bash
     MODAL_PROFILE=matteologozzi MINIPLE_GPU=A100-40GB modal run --detach scripts/modal_miniple.py::run_and_harvest_gpu \
       --run-id A2M32-VRX0-LRk3p5-s1337 \
       --git-ref run/A2M32-VRX0-LRk3p5-s1337 \
       --trunk-run-id A2M32-VRX0-LRk3p5-s1337 \
       --d-model 768 --n-heads 12 --n-kv-heads 3 --n-layers 18 \
       --ple-dim 32 --d-ff 3200 --value-residual --x0-residual \
       --lr 2.1e-3 --muon-lr 2.8e-3
     ```
