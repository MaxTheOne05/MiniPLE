# Riepilogo Esecutivo del Progetto MiniPLE — Track A (Aggiornato al 23/11/2026)

Questo documento riassume in modo chiaro e operativo **cosa è stato completato finora** e **cosa resta da fare** per completare lo studio sulla forma e sul punto finale del cooldown WSD (Track A).

> **Nota sui fondamenti teorici e protocollari:** Per la formulazione formale della domanda di ricerca, le ipotesi **H1** e **H2**, il meccanismo atteso (medie LR `0.50×`, `0.33×`, `0.55×`), la regola statistica di decisione (`supported` / `rejected` / `inconclusive` tramite $\varepsilon$ e $\delta$), le condizioni di stop, il disegno secondario condizionale sullo studio LR e la bibliografia completa (Hägele et al. 2024; Bergsma et al. 2025; Bjorck et al. 2025; Wang & Aitchison 2025), **si rimanda direttamente a `templates/PROPOSAL.md`** (su `origin/setup/structure`). Qui non vengono duplicati.

---

## 1. Cosa è stato fatto fino ad ora

### 1.1 Audit tecnico del codice, consolidamento PR #1/#2 e regole operative
- **Verifica del codice e delle PR (`v1.0.2`, PR #1, PR #2):**
  - Verificati i tag `v1.0` (`83e7465`), `v1.0.1` (`c5c2ddc`) e `v1.0.2` (`ab78ea34b49edc000e8dc05128857ce6b036c721`) su `origin`.
  - Verificata **PR #1** (`origin/setup/structure`, `e450f17`), che contiene `templates/PROPOSAL.md`, `experiments/AUDIT_RESPONSE.md`, `experiments/LEDGER.md`, `experiments/PLAN.md`, `experiments/STATUS.md` e `analysis/README.md`.
  - Verificata **PR #2** (`origin/feat/decay-shape`, `e8e25ea`), che implementa `--decay-shape` (`linear`, `1-sqrt`), `--decay-floor`, `check_decay_branch` in `train.py`, espone `LR`, `MUON_LR`, `WEIGHT_DECAY`, `DECAY_SHAPE`, `DECAY_FLOOR` e `SEED` (`1337`) in `scripts/train.sh`, aggiunge `scripts/check_cooldown_branch.py` e supera `40/40` unit test in `tests/test_lr_schedule.py` (con retrocompatibilità bit-per-bit su CPU `fp32` rispetto a `v1.0.2`: $|\Delta\text{CE}| = 0$).
- **Consolidamento di audit e protocolli interni:**
  - Risolti tutti i 5 punti dell'audit tecnico in [`AUDIT_RESPONSE.md`](./AUDIT_RESPONSE.md) e [`PROBLEMS.md`](./PROBLEMS.md): preparazione dati unica e mai rigenerata, metrica primaria fissata su una sola macchina e un solo `--batch-size`, analisi per finestre (`[12.750 → 13.750]` e `[17.250 → 18.310]`) sui soli punti programmati senza interpolazione, nessuna modifica a `T1`/`T2`, estensioni condizionali decise solo giovedì 26.
  - Definite le checklist di telemetria e salvataggio in [`REGOLE_FERREE.md`](./REGOLE_FERREE.md) e l'architettura cloud in [`MODAL_PLAN.md`](./MODAL_PLAN.md).

### 1.2 Setup Modal & script `.idea/modal_miniple.py`
- Installata globalmente la skill `modal` (`~/.agents/skills/modal/SKILL.md` e `~/.gemini/config/skills/modal/SKILL.md`) mantenendo pulito il repository Git.
- Creato il Volume persistente v2 `miniple-workspace` su Modal (`/workspace/data/ultrafineweb_3b`, `/workspace/runs/`, `/workspace/artifacts/`, `/workspace/hashes/`).
- Implementato [`.idea/modal_miniple.py`](./modal_miniple.py) con:
  - `prepare_data_cpu`: immagine solo CPU (`datasets==5.0.1`), guardia `RuntimeError` anti-rigenerazione se `metadata.json` esiste già;
  - `smoke_check_gpu`: pre-flight GPU rapido;
  - `run_and_harvest_gpu` (e `run_training_gpu` / `harvest_and_evaluate_gpu`): thread daemon `vol.commit()` ogni `600 s` + commit garantito nel `finally`, più estrazione automatica di hash, telemetria, validazioni `bs=20` e `bs=4`, benchmark 4-task completi, generazioni, plot e `window_deltas.json`.

### 1.3 Ricostruzione una tantum del corpus `data/ultrafineweb_3b` (CPU-only, 22/11)
- Eseguita una sola volta `prepare_data_cpu` da `v1.0.2` (`ab78ea34b49edc000e8dc05128857ce6b036c721`) con `--tokenizer-json baselines/validation/tokenizer.json` relativo e `--validation-reference baselines/validation/val_l2.bin`.
- Verificato con `train.py --data-dir /workspace/data/ultrafineweb_3b --validate-data-only`.
- Verificati gli SHA256 congelati in [`data_hashes.txt`](./first_run_bundle/CD-C0-s1337/artifacts/data_hashes.txt):
  - `val_l2.bin`: `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8` (match esatto)
  - `tokenizer.json`: `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272` (match esatto)
  - `metadata.json`: `72b2c7cd7bffdf2010194fbcd37c95e100f7d08161a4437647b57fbf3d88c12a` → **`data_fingerprint`**: `2d5d8bebb022b2b7b1d29259c5c4b852140409f234f2c67b5bb5ac70982d57b3`.

### 1.4 Smoke test GPU su `NVIDIA A100-SXM4-40GB` (22/11)
- Eseguito `smoke_check_gpu` su `NVIDIA A100-SXM4-40GB` (`origin/feat/decay-shape`):
  - Verificate tutte le dipendenze CUDA (`torch==2.8.0+cu128`, `flash-attn==2.8.3.post1`, `liger-kernel==0.8.4`, `datasets==5.0.1`).
  - Superati `check_starter.py`, `verify_artifacts.py --checkpoints none`, `40/40` unit test e `scripts/check_cooldown_branch.py --gpu` con **`|ΔCE| = 0`**.

### 1.5 Prima run completa `CD-C0-s1337` (`C0` controllo su `v1.0.2`) & harvesting (22–23/11)
- Eseguita l'intera run di controllo `CD-C0-s1337` (`18.310` step, `2.999.910.400` token, `146.496.016` parametri, seed `1337`) su **`NVIDIA A100-SXM4-40GB`** (`GPU-ea8a7372-4f5a-3994-3b2b-c1f785e24ddb`):
  - **Durata wall-clock:** `15.425,48 s` (`4,285 h` totali: `2,892 h` Stage 1 + `1,393 h` Cooldown), peak VRAM **`19,25 GiB`**.
  - **CE primaria congelata (`--batch-size 20`):** **`3.0092464610934258`** (`perplexity = 20.272118338442233`), identica bit-a-bit alla validazione online di `train.py` allo step `18.310` (`--batch-size 4`: `3.009267471730709`, differenza `+2,10×10⁻⁵` nats).
  - **Benchmark 4-task completi (`limit: null`, `truncated_requests: 0`):** HellaSwag `acc_norm` `33,14%`, PIQA `acc` `63,87%`, ARC-Easy `acc` `54,00%`, ARC-Challenge `acc_norm` `25,43%` (tutti entro `1` errore standard dal riferimento storico 3B).
  - **Separazione degli artefatti:** file leggeri (`< 5 MB`) scaricati in [`.idea/first_run_bundle/CD-C0-s1337/`](./first_run_bundle/CD-C0-s1337/) per il commit su Git (branch `first_run`); i 4 checkpoint `.pt` (`stage1_end.pt`, `final_l3_mix.pt`, `mix_start.pt`, `latest.pt`, ~1,31 GiB ciascuno) separati in `/home/matt/Uni/MiniPLE/drive_upload/CD-C0-s1337/` per il caricamento su Google Drive.
  - **Analisi dettagliata:** vedi [`FIRSTRESULTS.md`](./FIRSTRESULTS.md).

---

## 2. Cosa dovrà essere fatto ora (Piano verso la consegna del 2/12)

1. **Aggiornamento e congelamento della proposta (`proposal-v1`) + Merge PR #1 e PR #2:**
   - Aggiornare in `templates/PROPOSAL.md` i dettagli pratici (nomi autori, scelta della **`NVIDIA A100-SXM4-40GB`** su Modal dichiarata in sostituzione della `RTX 3090` di `docs/PROTOCOL.md:13`, e metrica primaria fissata a `--batch-size 20` su `A100-SXM4-40GB`).
   - Apporre il tag Git **`proposal-v1` prima di lanciare/leggere qualsiasi risultato dei branch** (`C1`, `T1`, `T2`), come richiesto da `templates/PROPOSAL.md` e [`STATUS.md`](./STATUS.md).
   - Fare il merge di **PR #1** (`setup/structure`) e **PR #2** (`feat/decay-shape`, `e8e25ea`) in modo che i branch di cooldown partano da un albero pulito e taggato (`run/CD-C1-s1337`, `run/CD-T1-s1337`, `run/CD-T2-s1337`).
   - Completare la riga di `CD-C0-s1337` in `experiments/LEDGER.md` e produrre `evaluation_metadata.json` + `run.json` (usando `templates/result.json`) per chiudere al 100% la checklist di [`REGOLE_FERREE.md`](./REGOLE_FERREE.md).

2. **Lancio dei 3 branch principali da `stage1_end.pt` (Mar 24 – Mer 25):**
   - Riprendere `/workspace/runs/CD-C0-s1337/stage1_end.pt` (`SHA256 3c7f04632ae8d3e1f6f9c78db83ec989560a4ba2257d4d5dbddd152aca2e01d8`) **sulla stessa `NVIDIA A100-SXM4-40GB`** e sullo stesso `/workspace/data/ultrafineweb_3b` (`data_fingerprint 2d5d8bebb...`), usando `run_and_harvest_gpu` di `.idea/modal_miniple.py` (dopo approvazione esplicita di Massimo):
     - **`CD-C1-s1337`** (`DECAY_SHAPE=linear DECAY_FLOOR=0.0`): branch di controllo lineare per misurare $\varepsilon = |\text{CE}(C_0) - \text{CE}(C_1)|$ e fissare $\delta = \max(0.005,\; 3\varepsilon)$;
     - **`CD-T1-s1337`** (`DECAY_SHAPE=1-sqrt DECAY_FLOOR=0.0`): test dell'ipotesi **H1** (forma);
     - **`CD-T2-s1337`** (`DECAY_SHAPE=linear DECAY_FLOOR=0.1`): ablation dell'ipotesi **H2** (punto finale).
   - *Stima aggiornata dei tempi su `A100-SXM4-40GB`:* poiché il cooldown di `C0` (`12.810 → 18.310`) ha richiesto `1,39 h` (`~83,5 min`), i 3 branch insieme richiederanno complessivamente **`~4,2–4,5 h` di training** (più ~15–20 min di harvest ciascuno).

3. **Valutazione unificata e script `analysis/` (entro Mer 25):**
   - Verificare che tutti i checkpoint finali siano valutati con `scripts/evaluate_loss.py --batch-size 20` sulla stessa `A100-SXM4-40GB` (con `bs=4` come backup) e con `scripts/evaluate.py` completo.
   - Implementare/completare lo script in `analysis/` che aggrega `metrics.jsonl` e `window_deltas.json` di `C0`, `C1`, `T1`, `T2` per calcolare $\Delta\text{CE}$ sulle finestre `[12.750 → 13.750]` e `[17.250 → 18.310]` (senza interpolazioni) e generare i grafici comparativi multi-braccio (CE vs token consumati, separando per numero di candidati softmax).

4. **Decisione sulle estensioni condizionali (Gio 26):**
   - Solo con i numeri di `C0–T2` in mano e se restano tempo e budget prima del 2/12, selezionare **al massimo una estensione** nell'ordine vincolato (vedi `templates/PROPOSAL.md` e [`PLAN.md`](./PLAN.md)):
     1. **`T3`** (`DECAY_SHAPE=1-sqrt DECAY_FLOOR=0.1`, ~`1,4 h` su A100): completa il disegno fattoriale $2 \times 2$;
     2. **`Seed 1338`** (`SEED=1338`, ~`4,3 h` trunk + ~`1,4 h` branch su A100): **solo** se `T1` o `T2` superano $\delta$;
     3. **Studio LR** (pilot 200M + run complete): solo se resta ulteriore tempo/interesse.

5. **Report finale e consegna (Lun 30 – Mer 2/12):**
   - Compilare `experiments/LEDGER.md`, `result.json` / `run.json`, caricare su Drive i checkpoint pesanti, preparare il report finale (`templates/REPORT.md`) seguendo `docs/DELIVERABLES.md`, e verificare riproducibilità e pulizia del repo.
