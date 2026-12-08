# MiniPLE Experiments — Indice Unico, Stato & Regole (Human & AI-Agent Entrypoint)

> **Ultimo aggiornamento:** 2026-12-06  
> **Obiettivo Track A (Equal Tokens):** battere il target storico `CE = 3.0081611946225166` e il controllo `CD-C0` (`3.009246` su `s1337`, 2-seed `3.007463 ± 0.001784`) sul corpus congelato da `2,999,910,400` token restando nella banda parametri ±10% (`131,846,415 – 161,145,617`).  
> **Miglior risultato attuale:** **`A2M32v2-40lin-fullce-LRk4`** → **`s1337`: `CE = 2.909934` (`-0.099312` nats vs `C0-s1337`, PPL `18.356`, `acc_norm 44.20%`)** | **Media 2-seed (`s1337/s1338`): `2.910421 ± 0.000487` (`-0.097042 ± 0.002271` vs 2-seed `C0`, `acc_norm 43.90%`)**.

---

## 1. Mappa degli Esperimenti (1 Dossier Standard per Studio)

Ogni dossier in `experiments/studies/` segue una struttura fissa (**YAML frontmatter** per agenti AI + 7 sezioni: *Cosa abbiamo fatto*, *Ipotesi & Risultati attesi*, *Dati grezzi*, *Analisi*, *Esito*, *Cosa abbiamo imparato*, *Come incorporarlo nei prossimi esperimenti*):

| ID | Studio | Tipo | Miglior Run | CE `bs=20` | Δ vs `C0` | Verdetto | Dossier |
|---|---|---|---|---:|---:|---|---|
| **EXP01** | Forma Cooldown WSD (`1-sqrt` & `floor 0.1`) | Pre-registrato (`proposal-v1`) | `CD-T1-s1337` | `3.007846` | `-0.001401` | Inconcludente (sotto `δ=0.005`, s1337) | [`studies/EXP01_COOLDOWN_SHAPE.md`](studies/EXP01_COOLDOWN_SHAPE.md) |
| **EXP02 (P2)** | Frequenza Token 3B (Check PLE, CPU) | Diagnostico (`<$0.01`) | `P2-token-freq` | — | — | Ipotesi rarità falsificata; `Gini = 0.830` | [`studies/EXP02_TOKEN_FREQ_P2.md`](studies/EXP02_TOKEN_FREQ_P2.md) |
| **EXP03** | Studio Peak LR (`mini_200m` `k=0.5..3` → 3B) | Pre-registrato (`proposal-v2`) | **`CD-LRk3-s1337`** | **`2.989761`** | **`-0.019485`** | **Attiva `LR-3` (`7.8×` soglia)**, zero overhead | [`studies/EXP03_LR_PILOT_AND_3B.md`](studies/EXP03_LR_PILOT_AND_3B.md) |
| **EXP04** | Ribilanciamento PLE→MLP (`A2H`, `A2W`) + Ibrido `k=3` | Esplorativo (`2×2`) | **`A2W-LRk3-s1337`** | **`2.965695`** | **`-0.043551`** | **Miglior modello**, 89.2% additivo (s1337) | [`studies/EXP04_PLE_REBALANCE_HYBRID.md`](studies/EXP04_PLE_REBALANCE_HYBRID.md) |
| **EXP05** | Tier 3 Frontier Pilots (`mini_200m`: `k=3/4/5`, `kM4kA2`, `A2X16`) | Pre-registrato (`PROPOSAL_EXP4_TIER3`) | `PILOT-A2W-k4-s1337` | `3.493918` *(200M)* | `-0.0090` *(vs A2W-k3)* | **Nessuna promo 3B** (`<0.015`); `k=3` confermato | [`studies/EXP05_TIER3_FRONTIER_PILOTS.md`](studies/EXP05_TIER3_FRONTIER_PILOTS.md) |
| **EXP06** | Next-Gen Arch (`mini_200m`: `VR+X0`, `A2M-32/16` vs `A2D-32`) | Pre-registrato (`PROPOSAL_EXP6_NEXTGEN_ARCH`) | **`PILOT-A2M32-VRX0-k4-s1337`** | **`3.440286`** *(200M)* | **`-0.0536`** *(vs A2W-k4)* | **`A2M32-VRX0` vince**; bracket `k=3,5` poi 3B | [`studies/EXP06_NEXTGEN_ARCH_PILOTS.md`](studies/EXP06_NEXTGEN_ARCH_PILOTS.md) |
| **EXP07** | Flagship 3B (`D=768, VR+X0, k=3.5`) | Promosso da `EXP06` | **`A2M32-VRX0-LRk3p5-s1337`** | **`2.919950`** | **`-0.089296`** | **Record assoluto** (PPL `18.540`, HellaSwag `36.07%`) | [`studies/EXP07_A2M32_VRX0_3B.md`](studies/EXP07_A2M32_VRX0_3B.md) |
| **EXP07B** | Dissezione Causale `VR` vs `X0` & Anatomia 18L | Causale (`EXP06/07`) | `PILOT-A2W-VRonly-k4-s1337` | `3.480639` *(200M)* | `-0.013279` *(vs A2W-k4)* | **`VR` = 52.49%** + 100% stabilità `grad_norm`; `X0` = 47.51% | [`studies/EXP07B_VR_VS_X0_MECHANISM.md`](studies/EXP07B_VR_VS_X0_MECHANISM.md) |
| **EXP08** | Proposta Formale: `A2M32-v2` + Cooldown Intelligente | Proposta (`Road to 0.10 nats`) | — | — | — | Target **`CE ≤ 2.909246`** (`≥ 0.1000` nats vs `C0`) | [`PROPOSAL_EXP8_ROAD_TO_010_NATS.md`](PROPOSAL_EXP8_ROAD_TO_010_NATS.md) |
| **EXP08A** | Screening & Shootout `mini_200m` (`v2`, `full-softmax`, `40% lin`, `k=5`) | Pre-registrato (`EXP08`) | **`PILOT-A2M32v2-40lin-k5-s1337`** | **`3.422527`** *(200M)* | **`-0.017759`** *(vs v1-k4)* | **`v2 + 40% lin + fullce` vince**; promosso a 3B `k=4` | [`studies/EXP08A_ROAD_TO_010_PILOTS.md`](studies/EXP08A_ROAD_TO_010_PILOTS.md) |
| **EXP08B** | Flagship 3B (`A2M32-v2`, `40% lin`, `fullce`, `k=4`) | Promosso da `EXP08A` | **`A2M32v2-40lin-fullce-LRk4-s1337`** | **`2.909934`** | **`-0.099312`** | **Nuovo record assoluto** (PPL `18.356`, `acc_norm 44.20%`) | [`studies/EXP08B_A2M32V2_3B.md`](studies/EXP08B_A2M32V2_3B.md) |
| **EXP08C** | Cooldown Branch (`linear-tail-sqrt`, `frac>0.75`) | Branch da `EXP08B` | `A2M32v2-40lintail-fullce-LRk4-s1337` | `2.911086` | `-0.098160` | **Negativo (`+0.001152` vs `40lin`)**: `40lin` resta record | [`studies/EXP08B_A2M32V2_3B.md#8-exp08c--cooldown-branch-control-linear-tail-sqrt-a2m32v2-40lintail-fullce-lrk4-s1337`](studies/EXP08B_A2M32V2_3B.md#8-exp08c--cooldown-branch-control-linear-tail-sqrt-a2m32v2-40lintail-fullce-lrk4-s1337) |
| **EXP09** | Chiusura Causale & Multi-Seed (`6` 3B + `7` 200M) | Pre-reg (`ABLATION_MASTER_PLAN`) | **`A2M32v2-40lin-fullce-LRk4` (2-seed)** | **`2.910421 ± 0.000487`** | **`-0.097042`** *(2-seed)* | **Catena causale chiusa**: `VR+X0` `-0.0275`, `40% lin` `-0.0083`, `branch_scale` = `102.4%` di `v2` | [`studies/EXP09_COMPLETE_ABLATION_AND_MULTISEED.md`](studies/EXP09_COMPLETE_ABLATION_AND_MULTISEED.md) |
| **EXP10** | Screening `Pruned-v2` (`BS-only`, `45% lin`, `pr360`, `wd=0.15`) | Pre-reg (`PROPOSAL_EXP10`) | `PILOT-A2M32-BS-40lin-fullce-wd015-k5-s1337` | `3.422912` *(200M)* | `+0.000385` *(vs `v2-40lin`)* | **NO-GO `BS-only` 3B**; `pr360` lossless; **`wd=0.15` `-0.001723`** | [`studies/EXP10_PRUNED_V2_SCREENING.md`](studies/EXP10_PRUNED_V2_SCREENING.md) |
| **NEXT** | Proposta `k=4/5`, `ple_dim=16`, Optuna & Piano Ablation | Bozza per revisione | — | — | — | Tier 1–2 in attesa di approvazione budget | [`NEXT_STUDY_LR45_REBALANCE_HPO.md`](NEXT_STUDY_LR45_REBALANCE_HPO.md) |

---

## 2. Struttura della Cartella `experiments/`

```text
experiments/
├── README.md                          # <-- QUESTO FILE: indice unico & regole operative consolidate
├── LEDGER.md                          # Registro cronologico immutabile di OGNI run (costi, GPU-h, hash, CE)
├── studies/                           # <-- Dossier strutturati (1 file per esperimento, leggibili da umani & AI)
│   ├── EXP01_COOLDOWN_SHAPE.md
│   ├── EXP02_TOKEN_FREQ_P2.md
│   ├── EXP03_LR_PILOT_AND_3B.md
│   ├── EXP04_PLE_REBALANCE_HYBRID.md
│   ├── EXP05_TIER3_FRONTIER_PILOTS.md
│   ├── EXP06_NEXTGEN_ARCH_PILOTS.md
│   ├── EXP07_A2M32_VRX0_3B.md
│   ├── EXP07B_VR_VS_X0_MECHANISM.md
│   ├── EXP08A_ROAD_TO_010_PILOTS.md
│   ├── EXP08B_A2M32V2_3B.md
│   ├── EXP09_COMPLETE_ABLATION_AND_MULTISEED.md
│   └── EXP10_PRUNED_V2_SCREENING.md
├── NEXT_STUDY_LR45_REBALANCE_HPO.md   # Proposta prossima fase: k=4/5, ple=16, Optuna HPO, ablation Tier 1–3
├── PROPOSAL_EXP4_TIER3.md             # Pre-registrazione Tier 3 frontier pilots (mini_200m)
├── PROPOSAL_EXP6_NEXTGEN_ARCH.md      # Pre-registrazione EXP06 next-gen arch pilots (mini_200m)
├── PROPOSAL_EXP8_ROAD_TO_010_NATS.md  # Proposta formale EXP08 (A2M32-v2 + cooldown intelligente, ≥0.10 nats)
├── PROPOSAL_EXP10_FOLLOWUP_PILOTS.md  # Proposta EXP10: screening BS-only/pr360/45%lin/wd0.15 sui $6.64 residui
├── ABLATION_MASTER_PLAN.md            # Piano completo di ablation a 3 Tier (multi-seed + causale 3B + micro 200M)
├── runs/<Run ID>/                     # Evidenze leggere grezze per ogni run (25 file: json, log, plot, hash; ZERO .pt/.bin)
├── analysis/                          # Dati diagnostici grezzi (es. token_freq_3b.json)
├── data_hashes/                       # SHA256 dei corpus ausiliari (es. mini_200m)
├── PLAN.md                            # Piano operativo & regole pre-registrate proposal-v2 (§3)
├── PROPOSAL_EXP1.md                   # Copia congelata di proposal-v1
├── PROPOSAL_EXP2.md                   # Bozza storica A2-Width (accantonata il 28/11, riaperta in EXP04 come esplorativa)
├── LR_STUDY_REVIEW.md                 # Review tecnica pre-lancio LR-2 (29/11)
├── MODAL_WORKFLOW.md                  # Comandi e workflow Modal (`scripts/modal_miniple.py`)
├── DRIVE_AND_MODAL_MIGRATION.md       # Guida migrazione corpus 3B (Google Drive ↔ Modal Volume)
└── archive/                           # Documenti storici superati (sola lettura)
```

**Report estesi in `docs/experiments/`:**
- [`EXP01_CURVE_SHAPE_REPORT.md`](../docs/experiments/EXP01_CURVE_SHAPE_REPORT.md) (report completo EXP01)
- [`EXP02_HYBRID_PLE_LRK3_REPORT.md`](../docs/experiments/EXP02_HYBRID_PLE_LRK3_REPORT.md) (report completo EXP03 + EXP04)
- [`EXP03_NEXTGEN_A2M32_VRX0_REPORT.md`](../docs/experiments/EXP03_NEXTGEN_A2M32_VRX0_REPORT.md) (report completo EXP05 → EXP06 → EXP07)
- [`EXP04_ROAD_TO_0099_NATS_FINAL_REPORT.md`](../docs/experiments/EXP04_ROAD_TO_0099_NATS_FINAL_REPORT.md) (report finale EXP08A → EXP08B → EXP08C + sintesi 8 curve cooldown)
- [`EXP05_COMPLETE_ABLATION_AND_ORTHOGONALITY_REPORT.md`](../docs/experiments/EXP05_COMPLETE_ABLATION_AND_ORTHOGONALITY_REPORT.md) (capstone EXP01 → EXP09: chiusura causale, multi-seed & leggi di ortogonalità)

---

## 3. Regole Operative Consolidate (Unico Riferimento)

Queste regole consolidano `AGENTS.md`, `docs/PROTOCOL.md`, `CONTRIBUTING.md` e `PLAN.md` §3:

1. **Integrità Scientifica (Track A):**
   - Mai modificare `baselines/`, il corpus congelato `data/ultrafineweb_3b/` (`metadata.json` SHA256 `72b2c7cd...`, `data_fingerprint` `2d5d8beb...`), `val_l2.bin` (`cd9b0e5c...`) o `tokenizer.json` (`78025606...`).
   - Rispettare sempre la banda parametri ±10% (`131,846,415 – 161,145,617`) e il budget esatto (`2,999,910,400` token, batch `20×4`).
   - Metrica primaria unica: full-vocabulary next-token CE (`scripts/evaluate_loss.py --batch-size 20`). Mai confrontare le CE del pilot `mini_200m` con quelle da 3B.
   - Dichiarare sempre onestamente: **pre-registrato vs esplorativo**, **singolo seed vs multi-seed**, ed eventuali aumenti di parametri Muon / FLOPs / tempo GPU.
2. **Protocollo di Esecuzione & Budget:**
   - Prima di ogni run GPU: `python3 scripts/check_starter.py`, `python3 scripts/verify_artifacts.py --checkpoints none`, unit test, e approvazione scritta del budget per singola run.
   - Ogni run valutata parte da un tag Git `run/<Run ID>` su albero pulito e va registrata in [`LEDGER.md`](LEDGER.md) **anche se fallita o negativa**.
   - Con WSD, **mai** fermare o fare pruning di una run in base alla plateau loss di Stage 1 (solo su `NaN/inf` o divergenza `≥ 0.05` nats sopra il minimo).
3. **Storage & Git Hygiene:**
   - **In Git (`experiments/runs/<Run ID>/`):** solo artefatti leggeri (`metrics.jsonl`, `train.log`, `validation_bs{20,4}.json`, `evaluation.json`, `losses.{png,svg}`, `checkpoint_hashes.txt`, `launch_env.json`, ecc.).
   - **Fuori da Git (Modal Volume `miniple-workspace` & Google Drive `Big_Files_MiniPLE`):** tutti i `*.pt` e `*.bin`, accompagnati sempre da `README_DRIVE.md` e verifica `sha256sum`.
   - **Nuovo esperimento:** creare un nuovo dossier `experiments/studies/EXP0X_<NOME>.md` usando la stessa struttura YAML + 7 sezioni e aggiornare la tabella in questo `README.md` e in [`LEDGER.md`](LEDGER.md).
