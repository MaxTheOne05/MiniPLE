---
experiment_id: EXP05
title: "Tier 3 Frontier Pilots on mini_200m (A2W LR k=3/4/5, Decoupled kM=4/kA=2, and A2X-16max)"
status: complete_no_3b_promotion
registration: pre-registered (experiments/PROPOSAL_EXP4_TIER3.md, commit 354e9e7)
track: Track A (mini_200m proxy, 199,884,800 tokens; ±10% param band 131.85M–161.15M)
hardware: "NVIDIA A100-SXM4-40GB (Modal, matteologozzi)"
seed: [1337]
control_run: PILOT-A2W-k3-s1337
control_ce: 3.5029159561
best_run: PILOT-A2W-k4-s1337
best_ce: 3.4939178675
delta_ce_vs_anchor: -0.0089980886
cost_usd_metered: 6.33
verdict: no_3b_promotion_k4_below_threshold_decoupled_and_a2x16_falsified
raw_runs:
  - experiments/runs/PILOT-A2W-k3-s1337/
  - experiments/runs/PILOT-A2W-k4-s1337/
  - experiments/runs/PILOT-A2W-k5-s1337/
  - experiments/runs/PILOT-A2W-kM4kA2-s1337/
  - experiments/runs/PILOT-A2X16-k3-s1337/
full_report: experiments/PROPOSAL_EXP4_TIER3.md
---

# EXP05 — Tier 3 Frontier Pilots su `mini_200m` (`k = 4/5`, LR Disaccoppiato & `A2X-16max`)

## 1. Cosa Abbiamo Fatto
Seguendo la pre-registrazione [`../PROPOSAL_EXP4_TIER3.md`](../PROPOSAL_EXP4_TIER3.md) (commit `354e9e7`), abbiamo eseguito **5 pilot brevi** sul corpus ridotto `mini_200m` (`199,884,800` token, `1,220` step, `20×4`, `warmup = 62` step, `seed = 1337`, `--skip-benchmarks`) sull'account Modal `matteologozzi` (`NVIDIA A100-SXM4-40GB`, dopo preflight `SMOKE-gpu-4` `ap-U5H3fTlYOt6jjd2zku9QnF`):
- **`PILOT-A2W-k3-s1337`** (**Ancora iso-architettura `A2W`**): `ple_dim=32, d_ff=4096` (`150.11M`), `lr=1.8e-3, muon_lr=2.4e-3` (`k=3`).
- **`PILOT-A2W-k4-s1337`**: `A2W` con `lr=2.4e-3, muon_lr=3.2e-3` (`k=4`).
- **`PILOT-A2W-k5-s1337`**: `A2W` con `lr=3.0e-3, muon_lr=4.0e-3` (`k=5`).
- **`PILOT-A2W-kM4kA2-s1337`**: `A2W` con LR disaccoppiato `lr=1.2e-3` (`k_A=2`, AdamW `wd=0.0`), `muon_lr=3.2e-3` (`k_M=4`).
- **`PILOT-A2X16-k3-s1337`**: ribilanciamento estremo `ple_dim=16, d_ff=4992` (`160,761,520` param., `+9.74%` tot., `+48.53%` Muon `130.31M`), `lr=1.8e-3, muon_lr=2.4e-3` (`k=3`).

*(Nota di protocollo: le CE su `mini_200m` non si confrontano mai direttamente con le run da 3B.)*

## 2. Ipotesi & Risultati Attesi
- **H1 (`k=4/5` su `A2W`):** verificare se la curva LR continua a scendere oltre `k=3` (`PILOT-A2W-k3`) superando la soglia di promozione pre-registrata (`ΔCE ≤ -0.015` nats su `mini_200m` con `grad_norm` pulito).
- **H2 (LR disaccoppiato `kM=4, kA=2`):** mantenere `adamw_lr` a `1.2e-3` (`wd=0.0`) spingendo `muon_lr` a `3.2e-3` evita derive tardive rispetto a `k=4` accoppiato.
- **H3 (`A2X-16max` `ple=16, d_ff=4992`):** tagliare `ple_dim` da `32 → 16` e saturare la banda `+9.74%` verso `ReLU2MLP` migliora rispetto a `PILOT-A2W-k3` a parità di LR (`k=3`).

## 3. Dati Grezzi
- Pre-registrazione: [`../PROPOSAL_EXP4_TIER3.md`](../PROPOSAL_EXP4_TIER3.md)
- Artefatti leggeri (`23` file per run, zero `.pt`):
  - [`../runs/PILOT-A2W-k3-s1337/`](../runs/PILOT-A2W-k3-s1337/)
  - [`../runs/PILOT-A2W-k4-s1337/`](../runs/PILOT-A2W-k4-s1337/)
  - [`../runs/PILOT-A2W-k5-s1337/`](../runs/PILOT-A2W-k5-s1337/)
  - [`../runs/PILOT-A2W-kM4kA2-s1337/`](../runs/PILOT-A2W-kM4kA2-s1337/)
  - [`../runs/PILOT-A2X16-k3-s1337/`](../runs/PILOT-A2X16-k3-s1337/)
- Ancora baseline `C0` su `mini_200m` (EXP03): [`../runs/PILOT-LR-k3-s1337/`](../runs/PILOT-LR-k3-s1337/) (`CE = 3.517392`).

## 4. Analisi dei Dati

| Run ID | Config (`ple/d_ff/LR`) | **CE `bs=20`** | **CE `bs=4`** | **Δ vs `A2W-k3`** | **Δ vs `C0-k3`** | Cooldown (`s750 → s1220`) | `grad_norm` med / p99 / max(`>100`) | `muon_w_rms` (`s854 → s1220`) | VRAM / Wall |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| `PILOT-LR-k3-s1337` *(ref C0)* | `64 / 3072 / k=3` | `3.517392` | `3.517399` | `+0.014476` | `0.000000` | `3.8089 → 3.5174` (`-0.2915`) | `— / — / 0.467` | `—` | `~0.441 h` |
| **`PILOT-A2W-k3-s1337`** *(anchor)* | `32 / 4096 / k=3` | `3.502916` | `3.502994` | `0.000000` | `-0.014476` | `3.8085 → 3.5029` (`-0.3056`) | `0.2388 / 1.0501 / 0.4997` | `0.06010 → 0.06283` | `21.88 GiB` / `0.465 h` |
| **`PILOT-A2W-k4-s1337`** | `32 / 4096 / k=4` | **`3.493918`** | **`3.493891`** | **`-0.008998`** | `-0.023474` | `3.7912 → 3.4939` (`-0.2973`) | `0.2272 / 0.9914 / 0.3750` | `0.07596 → 0.07886` | `21.88 GiB` / `0.459 h` |
| `PILOT-A2W-k5-s1337` | `32 / 4096 / k=5` | `3.495942` | `3.495933` | `-0.006974` | `-0.021450` | `3.8022 → 3.4959` (`-0.3062`) | `0.1875 / 1.0817 / 0.3748` | `0.09133 → 0.09415` | `21.88 GiB` / `0.467 h` |
| `PILOT-A2W-kM4kA2-s1337` | `32 / 4096 / kM4,kA2` | `3.521929` | `3.521925` | **`+0.019013`** | `+0.004537` | `3.8226 → 3.5219` (`-0.3007`) | `0.2444 / 1.0130 / 0.4669` | `0.07610 → 0.07893` | `21.88 GiB` / `0.461 h` |
| `PILOT-A2X16-k3-s1337` | `16 / 4992 / k=3` | `3.503280` | `3.503281` | **`+0.000364`** | `-0.014112` | `3.8005 → 3.5033` (`-0.2972`) | `0.2300 / 1.2678 / 0.4302` | `0.06012 → 0.06290` | `24.41 GiB` / `0.497 h` |

- **Nessun NaN/inf:** tutte e 5 le run hanno completato i `1,220` step con `0` righe non finite.
- **Costo totale misurato (`matteologozzi`, Dec 3, bucket orario chiuso):** `2.895 GPU-h` / **`$6.3267`** ephemeral apps (`SMOKE-gpu-4` `$0.0769` / `0.036 h`, `PILOT-A2W-k3` `$1.2447` / `0.570 h`, `PILOT-A2W-k4` `$1.2353` / `0.565 h`, `PILOT-A2W-k5` `$1.2272` / `0.561 h`, `PILOT-A2W-kM4kA2` `$1.2265` / `0.561 h`, `PILOT-A2X16-k3` `$1.3162` / `0.602 h`) + `$0.3494` volume storage = **`$6.6794`** metered (`$0.00` net billed con crediti Modal; **`~$23.67`** crediti residui su `matteologozzi`).

## 5. Esito dell'Esperimento
- **NESSUNA PROMOZIONE A 3B (`#9` NON lanciato):**
  1. **`PILOT-A2W-k4-s1337`** (`3.493918`, **`-0.008998` nats** vs `PILOT-A2W-k3-s1337`) trova il minimo netto della curva a U su `mini_200m` (`k=5` risale a `3.495942`), ma resta **sotto la soglia pre-registrata di `-0.015` nats**. Applicando lo sconto d'orizzonte `0.75×–0.85×` verso 3B (`k=4 → 3.0–3.4`), **`k = 3` è già vicino all'ottimo a 3B**.
  2. **LR disaccoppiato (`kM4-kA2`) FALSIFICATO (`+0.019013` nats):** abbassare `adamw_lr` a `k=2` (`1.2e-3`) penalizza nettamente `token_embedding`/`ple_embedding` rispetto a `k=3–4`.
  3. **`A2X-16max` (`ple=16, d_ff=4992`) FALSIFICATO / piatto (`+0.000364` nats vs `A2W-k3`):** nonostante `+18.2%` di parametri Muon in più (`130.31M` vs `110.22M`), `+9.74%` parametri totali e `+2.53 GiB` VRAM, non migliora `A2W-k3`, risparmiando **`~$11.8`** di una run 3B inutile.

## 6. Cosa Abbiamo Imparato
1. **Curva a U del LR chiusa con rigore:** su `A2W` (`mini_200m`) l'ottimo cade esattamente a `k = 4`, ma il guadagno marginale `k=3 → k=4` (`-0.0090` nats a 200M) è troppo piccolo per giustificare un cambio da `k = 3` a 3B.
2. **AdamW (`token_embedding` + `ple_embedding`) beneficia di LR alto (`k=3–4`):** il collo di bottiglia temuto a `k=4` non si è manifestato nei pilot (`grad_norm` pulito), mentre ridurre `adamw_lr` a `k=2` costa `+0.019` nats.
3. **Saturazione sotto `ple_dim = 32` e oltre `d_ff = 4096` (`d_ff / d_model = 7.8`):** `ple_dim = 32, d_ff = 4096` rappresenta il punto dolce dell'architettura `d_model = 640`; spingere ancora `d_ff` a `4992` lascia invariata attenzione/residual stream e dà rendimenti nulli.

## 7. Come Incorporarlo negli Esperimenti Futuri
1. **Mantenere `A2W` (`ple_dim=32, d_ff=4096`) + `k = 3` (`lr=1.8e-3, muon_lr=2.4e-3`)** come configurazione ibrida di riferimento su `d_model = 640`.
2. **Prossime priorità sul budget residuo (`~$23.67` su `matteologozzi`):**
   - **Tier 2 #4 (`~$3.5`, `1.5 h`):** `A2W-LRk3-1sqrt-s1337` (cooldown `1-sqrt` da `A2W-LRk3-s1337/stage1_end.pt`).
   - **Tier 1 (`~$19.2`–`$20.3`):** conferma multi-seed su `seed = 1338` (`CD-C0-s1338` + `CD-LRk3-s1338` per chiudere `LR-3`, oppure `A2W-LRk3-s1338`).
   - Eventuale esplorazione architetturale futura solo bilanciando `d_model = 768` (`A2M-16`), non espandendo ulteriormente `d_ff` a `d_model = 640`.
