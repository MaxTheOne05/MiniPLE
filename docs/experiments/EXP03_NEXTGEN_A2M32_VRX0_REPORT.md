# Experiment 3 (EXP05 → EXP06 → EXP07) — Next-Gen Track A Architecture & Flagship 3B Report (`A2M32-VRX0-LRk3p5-s1337`)

> **Data:** 2026-12-04  
> **Track:** Track A — Quality at Equal Tokens (`2,999,910,400` token, banda parametri ±10%: `131,846,415 – 161,145,617`)  
> **Hardware:** `NVIDIA A100-SXM4-40GB` su Modal (`matteologozzi`, `miniple-workspace`, `GPU-415f08a5-6291-2693-423a-890a65b3181a`)  
> **Controllo di riferimento:** [`CD-C0-s1337`](../../experiments/runs/CD-C0-s1337/) (`CE = 3.0092464611`, seed `1337`); target storico protocollo: `3.0081611946225166`.  
> **Stato metodologico:** `EXP05` e `EXP06` sono pre-registrazioni su `mini_200m` ([`PROPOSAL_EXP4_TIER3.md`](../../experiments/PROPOSAL_EXP4_TIER3.md), [`PROPOSAL_EXP6_NEXTGEN_ARCH.md`](../../experiments/PROPOSAL_EXP6_NEXTGEN_ARCH.md)); `EXP07` (`A2M32-VRX0-LRk3p5-s1337`, tag `run/A2M32-VRX0-LRk3p5-s1337` @ `a83ba62`) è la run completa a 3B promossa da `EXP06` su **singolo seed (`1337`)**.

---

## 1. Question and Claim

L'arco sperimentale `EXP05 → EXP06 → EXP07` risponde a tre domande successive:
1. **(`EXP05`):** È possibile migliorare `A2W-LRk3` (`2.965695`) spingendo il solo LR (`k=4/5`), disaccoppiando AdamW/Muon (`kM=4, kA=2`), o comprimendo ulteriormente la PLE a `ple_dim=16, d_ff=4992` (`A2X-16max`) a `d_model=640`? **No:** `k=4` su `A2W` è sotto la soglia di promozione (`-0.0090 < -0.015` su `mini_200m`), `kM4-kA2` peggiora (`+0.0190`), e `A2X-16max` satura (`+0.0004` nonostante `+18.2%` Muon).
2. **(`EXP06`):** Sbloccare la saturazione di `d_model=640` con un'architettura bilanciata a **`d_model=768`** (`A2M-32`: `12` head, `3` KV, `d_ff=3200`, `ple_dim=32`) + primitive residue a ~zero parametri (**`--value-residual` + `--x0-residual`**, `+53` scalari 1D) batte `A2W` e `A2D-32` (`L=23`) su `mini_200m`? **Sì:** `PILOT-A2M32-VRX0-k4-s1337` raggiunge **`3.440286`** (**`-0.053632`** vs `A2W-k4`, **`-0.077106`** vs `PILOT-LR-k3`), e il bracket `k ∈ {3, 4, 5}` fissa `k_200M* = 4.39` → `k_3B* = 3.5`.
3. **(`EXP07`):** Il vantaggio di `A2M32-VRX0` + `k=3.5` si trasferisce alla scala completa da `3B` token? **Sì, in modo super-additivo:** **`A2M32-VRX0-LRk3p5-s1337` raggiunge `CE = 2.9199504629` (`bs=20`, PPL `18.540`)**, migliorando di **`−0.089296` nats** rispetto a `CD-C0-s1337`, **`−0.088211` nats** rispetto al target `3.0081611946` (raggiunto allo step `16,250`, `337.5M` token prima del budget), e **`−0.045745` nats** rispetto a `A2W-LRk3-s1337` (`2.965695`).

---

## 2. Method & Parameter Inventory

### 2.1 Modifiche Architetturali (`model.py`, `exp/nextgen-arch` @ `a83ba62`)
- **Bilanciamento Width-First (`A2M-32`):** `n_layers=18`, `d_model=768`, `n_heads=12`, `n_kv_heads=3`, `head_dim=64`, `d_ff=3200` (`d_ff/d_model = 4.17`), `ple_dim=32`, `attention_pattern="GGLLLGLLLGLLLGLLLG"`. A differenza di `A2X-16max` (`d_ff/d_model = 7.8`), potenzia simultaneamente attenzione, residual stream, `token_embedding` e MLP.
- **`value_residual` (ResFormer):** sui layer `1..17`, `GQAAttention` aggiunge 1 scalare `v_res_logit` (`init = 0.0`, `α = sigmoid(v_res_logit)`) che mescola `v = (1 - α) * v_raw + α * v0` prima della scrittura in KV-cache e dell'espansione GQA (`+17` parametri 1D).
- **`x0_residual` (modded-nanogpt):** su ogni blocco `0..17`, `MiniPLEBlock` aggiunge `resid_lambda` (`init = 1.0`) e `x0_lambda` (`init = 0.0` al layer `0`, `0.1` ai layer `1..17`) applicando `x = resid_lambda * x + x0_lambda * x0` in ingresso al blocco (`+36` parametri 1D; totale `+53` scalari 1D, instradati in AdamW con `wd = 0.0`).
- **Inventario parametri (`model.py`):** `160,429,133` totali = trainable = active (`+9.51%` vs `C0 = 146,496,016`, entro `[131,846,415, 161,145,617]`): **`116,342,784` Muon (`+32.61%`, `wd=0.1`)** + **`44,086,349` AdamW (`wd=0.0`)**.

### 2.2 Corpus, Schedule & Validazione (Invariati)
- Corpus congelato `data/ultrafineweb_3b/`: `metadata.json` SHA256 `72b2c7cd7bffdf2010194fbcd37c95e100f7d08161a4437647b57fbf3d88c12a`, `data_fingerprint` `2d5d8bebb022b2b7b1d29259c5c4b852140409f234f2c67b5bb5ac70982d57b3`.
- Validazione congelata `baselines/validation/val_l2.bin` (`cd9b0e5c…`, `128 × 2048`) e tokenizer (`78025606…`).
- Budget: `2,999,910,400` token (`18,310` step, `20×4`), `warmup=62` step (`10M`), `Stage 1=12,817` (`pr360`), `Cooldown=5,493` (`linear → 0.0`, full-softmax), `k_3B* = 3.5` (`--lr 2.1e-3 --muon-lr 2.8e-3`).

---

## 3. Reproduction & Correctness Checks

- **Commit & Tag:** `a83ba62162cdce47766feb72fb17ffeafc2d5ef0`, tag `run/A2M32-VRX0-LRk3p5-s1337` (branch locale `exp/nextgen-arch`).
- **Preflight verificato (`SMOKE-gpu-6`, `ap-NPEo01q33pWYBM4RIYLDue`):** `check_starter.py` PASS, `verify_artifacts.py --checkpoints none` PASS, **`74/74` unit test PASS** in `60.882s` (inclusi `tests/test_nextgen_arch.py`: causalità stretta `0.0`, equivalenza KV-cache `< 1e-4`, gradienti finiti con `gradient_checkpointing`, routing `MuonAdamW`, compatibilità `from_checkpoint`), `check_cooldown_branch.py --gpu` PASS (`|ΔCE|=0`, `max |Δweight|=0`).
- **Comando esatto di lancio:**
  ```bash
  MODAL_PROFILE=matteologozzi MINIPLE_GPU=A100-40GB modal run --detach scripts/modal_miniple.py::run_and_harvest_gpu \
    --run-id A2M32-VRX0-LRk3p5-s1337 \
    --git-ref run/A2M32-VRX0-LRk3p5-s1337 \
    --trunk-run-id A2M32-VRX0-LRk3p5-s1337 \
    --d-model 768 --n-heads 12 --n-kv-heads 3 --n-layers 18 \
    --ple-dim 32 --d-ff 3200 --value-residual --x0-residual \
    --lr 2.1e-3 --muon-lr 2.8e-3
  ```

---

## 4. Results

| Configuration | Total / Trainable Params | Consumed Tokens | Fixed CE (`bs=20`) | Target Reached? | Time to Target / Crossing | GPU-h (billed) | Peak VRAM |
|---|---:|---:|---:|---|---|---:|---:|
| `baselines/3b` *(hist ref)* | `146,496,016` | `2,999,910,400` | `3.0081611946` | Reference | — | — | — |
| `CD-C0-s1337` *(control)* | `146,496,016` | `2,999,910,400` | `3.0092464611` | Not reached | — | `4.43` | — |
| `CD-LRk3-s1337` *(LR-2)* | `146,496,016` | `2,999,910,400` | `2.9897610620` | Yes | `s17500 → s17750` | `4.35` | — |
| `A2W-3b-s1337` | `150,108,112` | `2,999,910,400` | `2.9799155667` | Yes | `s17000 → s17250` | `4.88` | `21.88 GiB` |
| `A2W-LRk3-s1337` | `150,108,112` | `2,999,910,400` | `2.9656953439` | Yes | `s16750 → s17000` | `4.85` | `21.88 GiB` |
| **`A2M32-VRX0-LRk3p5-s1337`** | **`160,429,133`** | `2,999,910,400` | **`2.9199504629`** | **Yes** (`-0.088211`) | `s16000` (`3.012699`) → **`s16250` (`2.662B`, `3.001131`)** | **`5.55`** (`5.39` train) | **`23.30 GiB`** |

- **`bs=4` check:** `2.9200000018` (`bs4 - bs20 = +0.000050`).
- **Zero-shot (`lm_eval`, no `--limit`):** `hellaswag` `0.3109 ± 0.0046` / `0.3607 ± 0.0048`; `piqa` `0.6398 ± 0.0112` / `0.6398 ± 0.0112`; `arc_easy` `0.5577 ± 0.0102` / `0.4916 ± 0.0103`; `arc_challenge` `0.2355 ± 0.0124` / `0.2509 ± 0.0127` (4-task mean `acc = 0.4360`, `acc_norm = 0.4357`).

---

## 5. Interpretation, Cost & Limitations

- **Decomposizione dell'arco (`3.0092 → 2.9200`, `-0.0893` nats):**
  1. `C0 → A2W-LRk3` (`-0.0436` nats): ribilanciamento PLE→MLP a `D=640` + `k=3`.
  2. `A2W-LRk3 → A2M32-VRX0-LRk3p5` (`-0.0457` nats aggiuntivi): `VR+X0` (`-0.0253` su `mini_200m`) + espansione bilanciata `D=768` (`-0.0283` aggiuntivi su `mini_200m`) + `k=3.5`.
- **Costi (`matteologozzi`, Dec 3–4):** `EXP05` (`$6.3267`, `2.895 h`) + `EXP06` (`$6.7258`, `3.076 h`) + `k`-bracket (`$2.6595`, `1.216 h`) + `A2M32-VRX0-LRk3p5-s1337` (`$12.1229`, `5.552 h`) = **`$27.8555` apps** (`$28.5909` metered con storage, `$0.00` net billed; `~$2.14` residui su `matteologozzi` + `~$4.86` su `logozzi-2109096`).
- **Limitazioni:** singolo seed (`1337`); `A2M-32` usa `+9.51%` parametri totali e `+32.61%` parametri Muon (`+25.6%` wall time training rispetto a `C0`).

---

## 6. Theoretical Analysis of Next Steps (Post-`EXP07`)

1. **`VR` vs `X0` ablation (`PILOT-A2W-VRonly-k4-s1337` completata) & ispezione pesi 18 layer:**
   - La dissezione causale su `mini_200m` (`A2W`, `k=4`, `seed=1337`) dimostra che `VR` e `X0` contribuiscono quasi equamente in nats: `PILOT-A2W-k4` (`3.493918`) → `PILOT-A2W-VRonly-k4` (`3.480639`, **`Δ(VR) = -0.013279`**, **`52.49%`**) → `PILOT-A2W-VRX0-k4` (`3.468622`, **`Δ(X0|VR) = -0.012018`**, **`47.51%`**).
   - **Scoperta meccanicistica:** **`VR` da solo produce il 100% della stabilizzazione di `grad_norm`** (`0.2237 → 0.1577`, max `0.3554` vs `0.3996` con `VR+X0`), ancorando i valori dei layer profondi (`alpha = 0.72–0.79` nei layer `13, 15, 16, 17` della 3B) a `v0` di layer `0`. `X0` invece opera un guadagno ortogonale di `-0.0120` nats tramite forte re-iniezione iniziale (`x0_lambda` fino a `+0.49` al layer `2` della 3B) e lieve sottrazione nei layer profondi (`-0.0756` al layer `17`) prima della `lm_head` legata (tabella completa dei 18 layer in [`EXP06_NEXTGEN_ARCH_PILOTS.md`](../../experiments/studies/EXP06_NEXTGEN_ARCH_PILOTS.md)).
2. **Cooldown `1-sqrt` e/o estensione al `40%` (`decay_tokens = 1.2B`) dal `stage1_end.pt` (`88ab4b0c…`):**
   - Negli ultimi `1,060` step (`17,250 → 18,310`) la CE di `A2M32-VRX0` scende ancora di **`-0.037134` nats** (`-0.2387` su tutto il cooldown), indicando che il cooldown lineare termina mentre la curva è ancora ripida. Un branch `1-sqrt` (`~$3.8`) dal `stage1_end.pt` già salvato è la leva a più alto ROI senza riaddestrare Stage 1.
3. **`k = 4.0` a 3B, conferma multi-seed (`s1338`), e upgrade `full-softmax` / `PLE-context`:**
   - A `k=3.5` su `A2M32-VRX0`, `grad_norm` max (`>100`) è rimasto a **`0.3307`** (meno della metà di `C0 = 0.566`) e `muon_weight_rms` è sceso da `0.1106` a `0.0912` durante il cooldown: c'è margine di stabilità per testare `k=4.0` a 3B o disaccoppiare `full-softmax` dallo step `0`. La priorità scientifica assoluta resta però la **replica multi-seed (`seed=1338`)** su `CD-C0` e `A2M32-VRX0` per quantificare $\sigma_{\text{seed}}$ reale.

---

## 7. Artifact Index

- **Run `A2M32-VRX0-LRk3p5-s1337`:** [`experiments/runs/A2M32-VRX0-LRk3p5-s1337/`](../../experiments/runs/A2M32-VRX0-LRk3p5-s1337/) (`25` file leggeri, zero `.pt`).
- **Dossier:** [`EXP05`](../../experiments/studies/EXP05_TIER3_FRONTIER_PILOTS.md), [`EXP06`](../../experiments/studies/EXP06_NEXTGEN_ARCH_PILOTS.md), [`EXP07`](../../experiments/studies/EXP07_A2M32_VRX0_3B.md).
- **Checkpoints (Modal `/workspace/runs/A2M32-VRX0-LRk3p5-s1337/`):** `final_l3_mix.pt` (`de3011bd6dbf454828106e5d2852fba1f42a953f0076ea0e93f0bd97094375c2`), `stage1_end.pt` (`88ab4b0c9ea785652dfffd207fa0e6feca27b336b165169938268025d8664953`), `mix_start.pt` (`06fbaaf67e5df786bfc22b0487514a644a85416eaf65609c1d26c35c1b529913`), `latest.pt` (`0561219ad5f77eaa24dfd18ecdd854c656653d2a2b9248fd469e3d38953b5e15`).
