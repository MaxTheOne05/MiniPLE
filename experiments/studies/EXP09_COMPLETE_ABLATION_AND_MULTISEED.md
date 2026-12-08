---
experiment_id: EXP09
title: "Complete Causal Ablation & Multi-Seed Closure (13 Runs: 6 Full 3B + 7 mini_200m Pilots)"
status: complete_ablation_and_multiseed_closed
registration: pre-registered in experiments/ABLATION_MASTER_PLAN.md §6 (exp/exp09-complete-ablation @ 6a7d039, 13 run/* tags)
track: Track A (Equal Tokens, 2,999,910,400 / mini_200m 199,884,800; ±10% param band 131.85M–161.15M)
hardware: "NVIDIA A100-SXM4-40GB / 80GB (Modal: matteologozzi25, modalspam1, modalspam2)"
seed: [1337, 1338]
control_run: CD-C0-s1337 / CD-C0-s1338
control_ce_mean: 3.0074626990
best_run: A2M32v2-40lin-fullce-LRk4-s1337 / s1338
best_ce_mean: 2.9104209244
delta_ce_vs_c0_mean: -0.0970417745
cost_usd_metered: 83.36
verdict: causal_chain_and_multiseed_closed_branch_scale_is_102pct_of_v2
raw_runs:
  - experiments/runs/PILOT-A2W-X0only-k4-s1337/
  - experiments/runs/PILOT-A2M32-v2-branch-only-k4-s1337/
  - experiments/runs/PILOT-A2M32-v2-vrhead-only-k4-s1337/
  - experiments/runs/PILOT-A2M32-v2-unet-only-k4-s1337/
  - experiments/runs/PILOT-CD-LRk3-wd033-s1337/
  - experiments/runs/PILOT-A2M32v2-45lin-k5-s1337/
  - experiments/runs/PILOT-A2M32v2-50lin-k5-s1337/
  - experiments/runs/CD-C0-s1338/
  - experiments/runs/CD-LRk3-s1338/
  - experiments/runs/A2M32v2-40lin-fullce-LRk4-s1338/
  - experiments/runs/A2M32v2-30lin-fullce-LRk4-s1337/
  - experiments/runs/A2M32-noVRX0-LRk3p5-s1337/
  - experiments/runs/A2M32-VRX0-40lin-fullce-LRk4-s1337/
full_report: docs/experiments/EXP05_COMPLETE_ABLATION_AND_ORTHOGONALITY_REPORT.md
---

# EXP09 — Complete Causal Ablation & Multi-Seed Closure (13 Run: `6` 3B + `7` `mini_200m`)

## 1. Cosa Abbiamo Fatto
Seguendo il piano bin-packed su 3 account Modal ([`../ABLATION_MASTER_PLAN.md`](../ABLATION_MASTER_PLAN.md) §6, `exp/exp09-complete-ablation` @ `6a7d039`), abbiamo eseguito **tutte le 13 run** (`6` run complete a `2,999,910,400` token + `7` pilot `mini_200m` a `199,884,800` token) per chiudere ogni anello causale mancante e la replicazione multi-seed (`1337` vs `1338`) dell'intero arco `EXP01 → EXP08B`:
- **`matteologozzi25` (`$27.10` / `12.39 GPU-h`):** `CD-C0-s1338`, `CD-LRk3-s1338` (chiusura pre-registrata `LR-3`), e `5` pilot `mini_200m` (`X0only`, leave-one-out `branch-only`/`vrhead-only`/`unet-only`, `wd=0.0333`).
- **`modalspam1` (`$27.66` / `12.63 GPU-h`):** `A2M32v2-40lin-fullce-LRk4-s1338` (replica multi-seed del flagship `EXP08B`) e `A2M32v2-30lin-fullce-LRk4-s1337` (isolamento puro `30% → 40%` cooldown a `3B`).
- **`modalspam2` (`$28.60` / `13.06 GPU-h`):** `PILOT-A2M32v2-45lin-k5-s1337`, `PILOT-A2M32v2-50lin-k5-s1337`, `A2M32-noVRX0-LRk3p5-s1337` (isolamento puro `D=768` vs `VR+X0` a `3B`), e Wave-2 `A2M32-VRX0-40lin-fullce-LRk4-s1337` (isolamento puro 1-fattore `v1` vs `v2` a `3B`).

## 2. Ipotesi & Risultati Attesi
1. **Multi-seed (`1338`):** verificare che `CD-LRk3` e `A2M32v2-40lin-fullce-LRk4` mantengano i rispettivi guadagni (`-0.0195` e `-0.0993` su `s1337`) su un secondo seed indipendente da zero.
2. **Isolamento causale 3B (`1337`):** misurare separatamente i contributi 1-fattore a 3B di `D=768` (`noVRX0`), `VR+X0`, `v1 → v2` (`+93` scalari), `30% → 40%` linear cooldown, e `full-softmax`.
3. **Micro-ablation `mini_200m` (`1337`):** chiudere la fattoriale `2×2` `VR × X0`, scomporre `A2M32-v2` (leave-one-out), separare dinamica LR vs timescale `lr × wd`, e tracciare la curva a U del cooldown (`30% / 40% / 45% / 50%`).

## 3. Dati Grezzi
- Report esteso completo: [`../../docs/experiments/EXP05_COMPLETE_ABLATION_AND_ORTHOGONALITY_REPORT.md`](../../docs/experiments/EXP05_COMPLETE_ABLATION_AND_ORTHOGONALITY_REPORT.md)
- Piano di riferimento: [`../ABLATION_MASTER_PLAN.md`](../ABLATION_MASTER_PLAN.md)
- Tutte le `13` cartelle in `experiments/runs/<Run ID>/` contengono zero `.pt` (`21` file per i pilot `mini_200m`, `23` file per le run `3B`).

## 4. Analisi dei Dati

### 4.1 Tutte le 13 Run `EXP09` — Telemetria, Costi & Hash
| Run ID | Acct | App ID | Corpus | **CE `bs=20`** | CE `bs=4` | PPL | Cross (`s<3.0082`) | `train_h` | Cost $ | `final_l3_mix.pt` SHA256 (`stage1_end.pt`) |
|---|---|---|---|---:|---:|---:|---|---:|---:|---|
| `PILOT-A2W-X0only-k4-s1337` | `matteologozzi25` | `ap-aaqK6Hcb9gj6SHv2gpJUbi` | `200M` | `3.487146` | `3.487194` | `32.692` | — | `0.4694` | `$1.3368` | `—` *(pilot)* |
| `PILOT-A2M32-v2-branch-only-k4-s1337` | `matteologozzi25` | `ap-24E86hiBa2CRr0K4FAYI1H` | `200M` | **`3.433468`** | `3.433413` | `30.984` | — | `0.5391` | `$1.4525` | `—` *(pilot)* |
| `PILOT-A2M32-v2-vrhead-only-k4-s1337` | `matteologozzi25` | `ap-o71iWpsxNJ0kwduFRyWY2q` | `200M` | `3.443480` | `3.443435` | `31.296` | — | `0.5212` | `$1.4256` | `—` *(pilot)* |
| `PILOT-A2M32-v2-unet-only-k4-s1337` | `matteologozzi25` | `ap-51YH5iNZH9eqZticdFwTN7` | `200M` | `3.443154` | `3.443146` | `31.285` | — | `0.5252` | `$1.4526` | `—` *(pilot)* |
| `PILOT-CD-LRk3-wd033-s1337` | `matteologozzi25` | `ap-zd8cbvrhheljPganz1zWIp` | `200M` | `3.519541` | `3.519529` | `33.769` | — | `0.4465` | `$1.2443` | `—` *(pilot)* |
| `PILOT-A2M32v2-45lin-k5-s1337` | `modalspam2` | `ap-hnXJKZC1A7zqh8VU86jqBS` | `200M` | **`3.422341`** | `3.422350` | `30.641` | — | `0.4833` | `$1.3373` | `—` *(pilot)* |
| `PILOT-A2M32v2-50lin-k5-s1337` | `modalspam2` | `ap-rRJuAKjslRE5MBDNruDbdm` | `200M` | `3.423868` | `3.423848` | `30.688` | — | `0.4786` | `$1.3462` | `—` *(pilot)* |
| `CD-C0-s1338` | `matteologozzi25` | `ap-vQIDQ1pMFei74LLL9aljT7` | `3B` | `3.005679` | `3.005697` | `20.200` | `s18250` (`9.83M`) | `4.2904` | `$10.1162` | `1a668fc5…` (`29d4b650…`) |
| `CD-LRk3-s1338` | `matteologozzi25` | `ap-0H9C2JpeSsmET2RPFpl7Nc` | `3B` | `2.985417` | `2.985407` | `19.795` | `s17750` (`91.75M`) | `4.2441` | `$10.0009` | `de2c00ab…` (`a00bd4d3…`) |
| `A2M32v2-40lin-fullce-LRk4-s1338` | `modalspam1` | `ap-bHmSFnxpizD58x2hfGWj9w` | `3B` | **`2.910908`** | `2.910863` | `18.374` | `s15750` (`419.43M`) | `5.9030` | `$13.7825` | `bd2769b2…` (`db5f100b…`) |
| `A2M32v2-30lin-fullce-LRk4-s1337` | `modalspam1` | `ap-WiOKUBCdaKmBVNfL0DSVpR` | `3B` | `2.918226` | `2.918201` | `18.508` | `s16250` (`337.51M`) | `5.9047` | `$13.7604` | `98166e74…` (`05d32c05…`) |
| `A2M32-noVRX0-LRk3p5-s1337` | `modalspam2` | `ap-btIU4PcPZgTUHWf7odamp0` | `3B` | `2.947487` | `2.947584` | `19.058` | `s17000` (`214.63M`) | `5.2491` | `$12.2689` | `3156c339…` (`35f1095b…`) |
| `A2M32-VRX0-40lin-fullce-LRk4-s1337` | `modalspam2` | `ap-KDtc99L9p1mFQToGj3CMAR` | `3B` | `2.912312` | `2.912408` | `18.399` | `s15750` (`419.43M`) | `5.7974` | `$13.5165` | `b4ee2b10…` (`66385282…`) |

- **Totale EXP09 (`38.08 GPU-h`):** `$83.0407` app sum / **`$83.3620` metered (`$0` billed)** — `matteologozzi25`: `$27.1006` (`$2.90` left), `modalspam1`: `$27.6605` (`$2.34` left), `modalspam2`: `$28.6009` (`$1.40` left). Totale crediti residui: `$6.64`.

### 4.2 Chiusura Multi-Seed (`seed=1337` vs `1338`, 3B) & Zero-Shot (`lm_eval`, full)
| Famiglia 3B | `s1337` CE | `s1338` CE | **Media ± Half-Range** | Δ Paired vs `CD-C0` | `acc_norm` (`s1337` / `s1338` / Media) |
|---|---:|---:|---:|---:|---|
| `CD-C0` *(controllo)* | `3.009246` | `3.005679` | `3.007463 ± 0.001784` | `0.000000` | `42.47%` / `41.98%` / `42.23%` |
| `CD-LRk3` *(pre-reg `LR-3`)* | `2.989761` | `2.985417` | `2.987589 ± 0.002172` | **`-0.019874 ± 0.000389`** (`51×` spread!) | `42.55%` / `42.93%` / `42.74%` |
| **`A2M32v2-40lin-fullce-LRk4`** | **`2.909934`** | **`2.910908`** | **`2.910421 ± 0.000487`** | **`-0.097042 ± 0.002271`** (`-0.097740` vs `3.008161`) | **`44.20%` / `43.59%` / `43.90%` (`+1.67 pp`)** |

- **`A2M32v2-40lin-fullce-LRk4`** ha una varianza inter-seed **`3.7×` più bassa** di `CD-C0` (`±0.000487` vs `±0.001784`) ed entrambi i seed attraversano il target `3.008161` esattamente allo **step `15,750`** (`419.43M` token risparmiati).
- Zero-shot `EXP09` (`avg_acc` / `avg_acc_norm`): `CD-C0-s1338` `42.68% / 41.98%`; `CD-LRk3-s1338` `42.63% / 42.93%`; `A2M32v2-40lin-fullce-LRk4-s1338` `43.80% / 43.59%`; `A2M32v2-30lin-fullce-LRk4-s1337` `43.95% / 44.14%`; `A2M32-noVRX0-LRk3p5-s1337` `43.64% / 43.28%`; `A2M32-VRX0-40lin-fullce-LRk4-s1337` `44.15% / 44.14%`.

### 4.3 Cascata Causale Completa 1-Fattore a `3B` (`seed=1337`)
1. `CD-C0` (`3.009246`) → `CD-LRk3` (`2.989761`, `-0.019485`) & `A2W` (`2.979916`, `-0.029331`) → `A2W-LRk3` (`2.965695`, `-0.043551`, `89.2%` additivo).
2. `A2W-LRk3` (`2.965695`) → `A2M32-noVRX0-LRk3p5` (`2.947487`, **`-0.018208`** puro da Macro `D=768/H=12/KV=3 + k=3.5`).
3. `A2M32-noVRX0-LRk3p5` (`2.947487`) → `A2M32-VRX0-LRk3p5` (`2.919950`, **`-0.027537` puro 1-fattore da `VR+X0` (+53 scalari) = `108.9%` trasferimento da `200M`**).
4. `A2M32-VRX0-LRk3p5` (`2.919950`) → `A2M32-VRX0-40lin-fullce-LRk4` (`2.912312`, **`-0.007639`**) → `A2M32v2-40lin-fullce-LRk4` (`2.909934`, **`-0.002378` puro 1-fattore `v1 → v2` (+93 scalari)**).
5. **Isolamento puro 1-fattore `30% → 40%` cooldown linear a `3B` (`v2 + fullce + k=4`):** `A2M32v2-30lin-fullce-LRk4` (`2.918226`, cross `s16250`) → `A2M32v2-40lin-fullce-LRk4` (`2.909934`, cross `s15750`) = **`-0.008292` nats (`2.20×` amplificazione rispetto a `-0.003766` su `200M`) a ZERO parametri/FLOPs extra**.
6. **Deduzione a rettangolo chiuso per `full-softmax` (`off`) + `k=3.5→4` vs `pr360 + k=3.5`:** `EXP07 → EXP08B` (`-0.010016`) − `v1→v2` (`-0.002378`) − `30%→40% lin` (`-0.008292`) = **`+0.000654` nats** (~0, entro rumore), confermato da `EXP07` (`2.919950`) vs `A2M32v2-30lin-fullce-LRk4` (`2.918226`, `-0.001724` < `v2` da solo). **`pr360` è virtualmente lossless a 3B e risparmia `~14%` di tempo GPU (`~$1.64`/run).**

### 4.4 Le 4 Micro-Ablation su `mini_200m` (`seed=1337`)
1. **Fattoriale `2×2` `VR × X0` (`A2W, k=4, pr360`):** `A2W-k4` `3.493918` → `VRonly` `3.480639` (`-0.013279`) · `X0only` `3.487146` (`-0.006772`) · `VRX0` `3.468622` (`-0.025296`) → **Super-additivo al `126.2%` (`-0.005245` nats di sinergia pura!)**.
2. **Leave-One-Out `A2M32-v2` (`k=4, pr360`, vs `v1-k4` `3.440286` & `v2-k4` `3.433631` `-0.006655`):**
   - **`--branch-scale` ONLY:** `3.433468` (**`-0.006818`, `102.4%` di `v2` — BATTE `v2` completo!**)
   - **`--value-residual-per-head` ONLY:** `3.443480` (**`+0.003194` PEGGIO** di `v1`)
   - **`--unet-skip` ONLY:** `3.443154` (**`+0.002868` PEGGIO** di `v1`)
3. **Timescale `LR × WD` (`C0` arch, `k=3`, vs `PILOT-LR-k1` `3.675596` & `PILOT-LR-k3` `3.517392` `-0.158204`):** `wd=0.0333` (`PILOT-CD-LRk3-wd033-s1337`) = `3.519541` (`-0.156055` vs `k=1`, `+0.002149` vs `wd=0.1`) → **`98.64%` dinamica pura di LR, `1.36%` timescale `lr × wd`**.
4. **Curva a U Cooldown Lineare Disaccoppiato (`v2, fullce, k=5`):** `30%` `3.426292` → `40%` `3.422527` (`-0.003766`) → **`45%` `3.422341` (`-0.000186` vs `40%`, ottimo piatto)** → `50%` `3.423868` (`+0.001341` vs `40%`, risale).

## 5. Esito dell'Esperimento
- **Chiusura causale & multi-seed completata:** `LR-3` (`-0.019874 ± 0.000389`, `51×` spread) e il flagship `A2M32v2-40lin-fullce-LRk4` (`2.910421 ± 0.000487`, `-0.097042 ± 0.002271` nats vs `CD-C0`, `43.90%` `acc_norm`) sono solidi su 2 seed indipendenti.
- **Scoperta chiave di `EXP09`:** su `A2M32-v2`, **`--branch-scale` da solo genera il `102.4%` del guadagno** (`-0.006818`), mentre `--value-residual-per-head` e `--unet-skip` singolarmente peggiorano `v1`; inoltre **`40% linear` si amplifica `2.20×` da `200M` a `3B` (`-0.008292` nats gratis)**, e **`pr360` è lossless a 3B (`+0.000654` nats vs `fullce`, `-14%` costi)**.

## 6. Cosa Abbiamo Imparato & Fattibilità per Superare `-0.100` nats (`> 0.100` nats)
- **Perché `full-v2` ha perso `~0.0002–0.002` nats:** `VR-per-head` e `U-Net` aggiungono rumore senza `branch_scale`; potarli lasciando solo `--branch-scale` (`+54` scalari) migliora già su `200M`.
- **Analisi onesta per rompere `-0.1000` nats (`CE ≤ 2.907463` vs media `C0` `3.007463` o `≤ 2.909246` vs `C0-s1337`):** combinando `A2M32 + VR+X0 + branch_scale ONLY + 45% linear + pr360 + k=4` (e/o `k=4.25`) si stimano `~0.001–0.003` nats aggiuntivi (~`2.907–2.909`), ma il rumore inter-seed del flagship (`±0.000487`) implica che servano **almeno 2 seed** (`~$24` con `pr360`). Con **`$6.64`** residui totali sui 3 account (`$2.90 + $2.34 + $1.40`), si possono eseguire solo pilot `200M`; per una run `3B` serve **1 nuovo account Modal (`$30`)**.

## 7. Come Incorporarlo negli Esperimenti Futuri
1. **Default architetturale pulito (`A2M32-VRX0-BS`):** `A2M32 + VR + X0 + --branch-scale` (senza `VR-per-head` né `U-Net`), `pr360` (`--sampled-softmax pr360`, `-14%` costo senza perdita), e `40%–45% linear` disaccoppiato.
2. **Regola metodologica obbligatoria:** eseguire sempre ablation *leave-one-out* su `mini_200m` (`~$1.4` cad.) prima di promuovere pacchetti multi-feature a `3B`.
3. **Piano operativo immediato:** vedi [`../PROPOSAL_EXP10_FOLLOWUP_PILOTS.md`](../PROPOSAL_EXP10_FOLLOWUP_PILOTS.md) per i 4 pilot di screening sui `$6.64` crediti residui e il gate per eventuale conferma 2-seed `3B`.
