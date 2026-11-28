# Piano Operativo & Scientifico — MiniPLE (Revisione P0–P5, Traccia A)

> **Stato:** Piano revisionato (25–26/11/2026) — sostituisce la bozza precedente del 24/11.  
> **Scadenza del progetto:** **10/12/2026** (nessuna nuova run dopo il **4/12/2026**, salvo rilanci già approvati).  
> **Regola operativa:** Nessuna run a pagamento senza approvazione scritta del gruppo con budget per singola run. Le voci marcate **`[DA DECIDERE]`** vanno decise dal gruppo.

---

## 1. Dati Verificati di Partenza (Esperimento 1 — Preliminare, Singolo Seed `1337`)

Valori verificati sui file grezzi in [`experiments/runs/`](runs/), [`experiments/LEDGER.md`](LEDGER.md) e [`docs/experiments/EXP01_CURVE_SHAPE_REPORT.md`](../docs/experiments/EXP01_CURVE_SHAPE_REPORT.md) (`NVIDIA A100-SXM4-40GB`, `2,999,910,400` token):

| Run ID | Cooldown | CE `bs=20` (Primaria) | `Δ` vs `C0` | GPU-h | Costo metered |
|---|---|---:|---:|---:|---:|
| **`CD-C0-s1337`** | `linear → 0.0` (da step `0`) | `3.0092464611` | — | `4.43` | `$9.68` |
| **`CD-C1-s1337`** | `linear → 0.0` (da `stage1_end.pt`) | `3.0093361139` | `+0.0000897` | `1.56` | `$3.40` |
| **`CD-T1-s1337`** | `1-sqrt → 0.0` (da `stage1_end.pt`) | `3.0078456923` | `-0.0014008` | `1.58` | `$3.45` |
| **`CD-T2-s1337`** | `linear → 0.1` (da `stage1_end.pt`) | `3.0134017393` | `+0.0041553` | `1.56` | `$3.41` |

- **Rumore sullo stesso tronco:** `ε = |CE(C0) − CE(C1)| = 0.0000897` nats. `ε` misura **solo il non-determinismo GPU BF16 sullo stesso `stage1_end.pt`**, **NON** la variabilità tra seed indipendenti da zero.
- **Verdetti sotto `proposal-v1` (`δ = max(0.005, 3ε) = 0.005`):**
  - **H1 (`T1`, forma `1-sqrt`):** **inconcludente** (`3.007846 > 3.004246`). Effetto descrittivo `-0.0014` nella direzione attesa, singolo seed (preliminare).
  - **H2 (`T2`, floor `0.1`):** **inconcludente** (`3.013402 < 3.014336`). Effetto descrittivo `+0.0042` nella direzione attesa, singolo seed (preliminare).
- **Corpus congelato e riuso:** `data/ultrafineweb_3b/metadata.json` SHA256 `72b2c7cd7bffdf2010194fbcd37c95e100f7d08161a4437647b57fbf3d88c12a`, `data_fingerprint` `2d5d8bebb022b2b7b1d29259c5c4b852140409f234f2c67b5bb5ac70982d57b3`.
- **Tariffa misurata A100-40GB su Modal:** `~$2.18/h` (`$21.33` metered per Exp 1; `$0` net billed con crediti Modal).

---

## 2. Priorità Operative (P0–P5)

| Priorità | Attività | Costo stimato | Motivazione |
|---|---|---:|---|
| **P0** | Correzioni documentali R1–R7 (branch `fix/exp1-review-r1-r7` + PR) | `$0` | Validità scientifica, ripristino `README.md`, `PROPOSAL_EXP1.md` e `archive/`, rimozione link locali |
| **P1** | **Replica seed `1338` dell'Esperimento 1**: tronco `CD-C0-s1338` da zero + branch `CD-C1/T1/T2-s1338` (`20×4`) | `~$20` | Elimina il limite del singolo seed su Exp 1 e misura la **variabilità cross-seed** delle run da zero, necessaria per calibrare Exp 2 |
| **P2** | **Conteggio frequenza token** su `data/ultrafineweb_3b/` (container Modal solo CPU) — **COMPLETATA (26/11)** | `< $0.01` | Eseguita (`470d4fb`, app `ap-70j6yqZJAYOkYcR8bgsFKT`): `<100` = `0.58%`, `p10 = 4,165`, `Gini = 0.830`, `bottom 50%` = `4.54%` token. Dati grezzi in [`analysis/token_freq_3b.json`](analysis/token_freq_3b.json) e discussione in [`PROPOSAL_EXP2.md`](PROPOSAL_EXP2.md) §2.1 |
| **P3** | **Esperimento 2 (`A2-Width`) seed `1337`**: `ple_dim=32`, `d_ff=4096`, `20×4`, `linear → 0.0`, salvando `stage1_end.pt` | `~$11–12` | Test causale principale (pre-registrato in `PROPOSAL_EXP2.md` / tag `proposal-v2`) |
| **P4** | **Branch `1-sqrt` su `A2-Width`** (`PLE-A2W-1sqrt-s1337`) | `~$3.5` | Disegno `2×2` (`A2 × 1-sqrt`); **solo se** P3 è stata eseguita e approvata |
| **P5** | **`A2-Headroom`** (`ple_dim=64`, `d_ff=3584`) | `~$11–12` | **Declassata:** solo con budget extra e solo come controllo descrittivo ("più parametri senza toccare la PLE"), **non** come ablation di isolamento |

### Elementi eliminati dal piano
- **Leva 2 — Batch `40×2` (`--logical-pack-factor 2`):** **eliminata.** Non cambia la CE, rischia di confondere il confronto (composizione update / `pr360` / cicli `8`/`4`) ed è al limite VRAM (`38–41 GiB`). Tutte le run restano a **`20×4`**.
- **Kernel Triton fuso per attention sink:** **eliminato.** Nessun effetto sulla CE, rischio numerico e test di equivalenza superflui a `20×4`.
- **Gate 4 — Porting su RTX 3090:** **eliminato.** Il docente ha approvato l'esecuzione su A100 il 23/11 e il gruppo non dispone di una 3090.
- **Esclusione di `B1` (full-softmax dallo step 0):** confermata (altera i gradienti, resta fuori).

---

## 3. Nota "Plan Changes" per P1 (Replica Seed `1338` di Esperimento 1)

La proposta pre-registrata [`PROPOSAL_EXP1.md`](PROPOSAL_EXP1.md) (tag `proposal-v1`) prevedeva la replica sul seed `1338` *solo se* `T1` o `T2` avessero superato `δ = 0.005`, condizione che **non** si è verificata sul seed `1337`.

Eseguire comunque P1 costituisce una **modifica del piano** esplicitamente annotata **prima del lancio**:
- **Motivazione:**
  1. Misurare la variabilità cross-seed tra due run indipendenti da zero (`|CE(C0-s1337) − CE(C0-s1338)|`) per definire la soglia dell'Esperimento 2;
  2. Verificare se gli effetti descrittivi sotto `δ` (`T1` `−0.0014`, `T2` `+0.0042`) si ripetono sul secondo tronco.
- **Regola di reporting:** i criteri di verdetto di `proposal-v1` non vengono modificati retroattivamente. Si riportano le CE di entrambi i seed (`1337` e `1338`), media e differenza, e gli effetti appaiati per seed (`T1 − C0` e `T2 − C0` su ciascun tronco).

---

## 4. Analisi Parametri & Rischi per Esperimento 2 (`A2-Width`)

Conteggi verificati istanziando `model.py` (banda Traccia A ±10%: `131,846,415 – 161,145,617`):

| Configurazione | `ple_dim` / `d_ff` / `L` | Totale Parametri | Muon (`wd=0.1`) | AdamW (`wd=0.0`) | Note |
|---|---|---:|---:|---:|---|
| **`C0` Baseline** | `64` / `3072` / `18` | `146,496,016` | `87,736,320` | `58,759,696` | Controllo (`s1337` e `s1338`) |
| **`A2-Width`** *(P3)* | **`32` / `4096` / `18`** | **`150,108,112`** | **`110,223,360`** (`+26%`) | **`39,884,752`** | `+26%` calcolo Muon per token: va dichiarato nel report (stima `~$11–12`/run) |
| **`A2-Headroom`** *(P5)* | `64` / `3584` / `18` | `158,292,496` | `99,532,800` | `58,759,696` | Non isola il meccanismo (`d_ff` `3584 < 4096`); solo controllo descrittivo con budget extra |

I dettagli completi di Esperimento 2 (domanda, variabile, controlli, metrica, soglia proposta `δ₂`, stop rule, budget e rischi 3.1–3.3) sono nella bozza [`PROPOSAL_EXP2.md`](PROPOSAL_EXP2.md), da finalizzare e taggare `proposal-v2` prima del lancio di P3.

---

## 5. Gate Tecnici & Decisioni Aperte (`[DA DECIDERE]`)

### Decisioni spettanti a Massimo (`[DA DECIDERE]`)
1. **Budget complessivo e per singola run (`[DA DECIDERE]`):** `P1 + P3` richiede circa **`$31–32`** di consumo metered (`~$20` per P1 + `~$11–12` per P3; `+$3.5` se P4).
2. **Account Modal (`[DA DECIDERE]`):** se si utilizza un nuovo profilo Modal per crediti aggiuntivi, verificare la conformità ai ToS Modal; se possibile, restare sul volume esistente (`miniple-workspace`). In caso di migrazione, verificare SHA256 di `metadata.json` (`72b2c7cd...`) **e** di ogni file `.bin`, registrando la verifica in [`LEDGER.md`](LEDGER.md).
3. **Soglia `δ₂` per Esperimento 2 (`[DA DECIDERE]`):** proposta `δ₂ = max(0.005, 2 · |CE(C0-s1337) − CE(C0-s1338)|)` (da confermare dopo P1 e prima del tag `proposal-v2`).

### Gate di codice & verifica pre-lancio (su branch `exp/ple-rebalance`)
- Opzioni `--ple-dim` e `--d-ff` in `train.py`, `scripts/train.sh`, `scripts/modal_miniple.py` con default di `C0` (`64`, `3072`) invariati.
- Test CPU obbligatori:
  - Conteggio esatto parametri (`C0 = 146,496,016`, `A2-Width = 150,108,112`) e test che fallisce fuori banda ±10%.
  - `python3 scripts/check_starter.py`, `python3 scripts/verify_artifacts.py --checkpoints none`, `python -m unittest discover -s tests -v`.
  - Ripresa di `A2-Width` da un suo `stage1_end.pt` verificata con `check_cooldown_branch.py` (CPU e `--gpu`).
- Test breve su GPU per `A2-Width` (memoria, `tok/s`, log salvato) prima del lancio da 3B.

---

## 6. Calendario Operativo

| Finestra | Attività | Costo est. |
|---|---|---:|
| **Gio 26 – Ven 27/11** | P0 (PR `fix/exp1-review-r1-r7`), P2 (conteggio token CPU), branch `exp/ple-rebalance` (`--ple-dim`, `--d-ff` + unit test), nota Plan changes P1, bozza `PROPOSAL_EXP2.md` | `~$0` (`< $0.50`) |
| **Ven 27 – Dom 29/11** | ⚠ **P1** (previa approvazione): `CD-C0-s1338` (`~4.4 h`), poi `CD-C1/T1/T2-s1338` in parallelo; test GPU breve per `A2-Width` | `~$20` |
| **Lun 30/11** | Conferma `δ₂` e tag **`proposal-v2`** su `PROPOSAL_EXP2.md` dopo approvazione del gruppo | `$0` |
| **Lun 30/11 – Mar 1/12** | ⚠ **P3** (`A2-Width`, `~5–5.5 h`); poi eventuale **P4** se approvato | `~$11–15` |
| **Mer 2 – Ven 4/12** | Margine per eventuale rilancio approvato; script in `analysis/` (curve CE/token, tabelle, effetti appaiati per seed) | `$0` |
| **Sab 5 – Mer 9/12** | `templates/REPORT.md`, `templates/result.json`, checkpoint su Google Drive con SHA256, demo | `$0` |
| **Gio 10/12** | Consegna | — |
