> Checklist di estrazione scritta dal collega (22/11, branch `first_run`). Spostata qui senza modifiche al contenuto.

# Regole Ferree di Estrazione Massima, Zero-Sprechi e Persistenza Totale per Ogni Run

> **Principio cardine:** Ogni ora GPU pagata costa denaro reale e non è ripetibile senza erodere il budget. Da **ogni singola run** — inclusi pilot su 3060, run completate su 3090/cloud GPU, e **anche run fallite, interrotte o con esito negativo** — dobbiamo estrarre, verificare e salvare il **100% dei dati, checkpoint, log, diagnostiche, metadati e valutazioni** prima di spegnere o distruggere qualsiasi istanza o container.

Queste regole integrano `AGENTS.md`, `docs/PROTOCOL.md`, `docs/DELIVERABLES.md`, `experiments/README.md` (PR #1) e `experiments/AUDIT_RESPONSE.md`.

---

## 1. Regole Assolute Anti-Spreco & Anti-Perdita

1. **Zero GPU a vuoto:** la preparazione dati (`prepare_data.py`) gira **una sola volta** su macchina/pod **solo CPU** con storage persistente, passando `--tokenizer-json baselines/validation/tokenizer.json` relativo e `--validation-reference baselines/validation/val_l2.bin`. **Mai** preparare dati su una GPU noleggiata a ore, e **mai** rigenerare `data/ultrafineweb_3b/`.
2. **Pre-flight locale prima di spendere:** prima di ogni lancio a pagamento devono passare su CPU/3060:
   - `python3 scripts/check_starter.py`
   - `python3 scripts/verify_artifacts.py --checkpoints none`
   - `python -m unittest discover -s tests -v`
   - `python train.py --data-dir data/ultrafineweb_3b --validate-data-only`
   - `python scripts/check_cooldown_branch.py --gpu` (almeno una volta sull'ambiente target / 3060 prima dei branch).
3. **Niente run lunghe/a pagamento senza approvazione esplicita di Massimo** (`AUDIT_RESPONSE.md`, regola 4).
4. **Mai sovrascrivere o cancellare log e run:** ogni tentativo usa una directory dedicata `runs/<RUN_ID>/` (es. `runs/CD-C0-s1337`) e una riga dedicata in `experiments/LEDGER.md`. In caso di crash e `--resume`, **conservare integralmente** `metrics.jsonl` e `train.log` precedenti (concatenando o archiviando i segmenti con timestamp, senza troncare), riconciliando i token rigiocati.
5. **Persistenza prima dello shutdown:** nessun pod Runpod viene terminato e nessun job Modal esce senza aver completato il commit/sync su storage persistente (`Network Volume` / `Modal Volume` con `vol.commit()`) e verificato localmente il download degli artefatti leggeri in `experiments/runs/<RUN_ID>/` e degli SHA256.
6. **Immutabilità e controllo dei check:** mai modificare `baselines/`, `val_l2.bin`, `tokenizer.json`, `metadata.json`; mai disattivare o aggirare controlli su `data_fingerprint`, `initial_lr` o `check_decay_branch`.

---

## 2. Bundle Obbligatorio di Estrazione per Ogni Run

Per ogni `<RUN_ID>` (formato `<studio>-<braccio>-s<seed>`, es. `CD-C0-s1337`, `CD-C1-s1337`, `CD-T1-s1337`, `CD-T2-s1337`, `CD-T3-s1337`), si distinguono:
- **Storage persistente off-Git** (`runs/<RUN_ID>/` su Network Volume / Modal Volume / disco locale archiviato): ospita i file pesanti (`*.pt`) oltre a tutti i log.
- **Archivio Git del gruppo** (`experiments/runs/<RUN_ID>/`): ospita **tutti** gli artefatti leggeri riproducibili, metriche, valutazioni, comandi, telemetria e hash (mai committare `.pt` o `.bin` in Git!).

### Checklist dei 7 blocchi obbligatori

#### Blocco A — Checkpoints e Hash (`runs/<RUN_ID>/` + `experiments/runs/<RUN_ID>/checkpoint_sha256.txt`)
- [ ] **`stage1_end.pt`** (~1.41 GB, salvato da `train.py` a `step = stage1_steps - 1` = `12,816`, corrispondente all'update `12,817`): **critico** su tutti i trunk (`C0`, eventuale `seed 1338`), perché tutti i branch di cooldown partono da qui.
- [ ] **`final_l3_mix.pt`** (~1.41 GB, salvato a completamento `step = total_steps - 1` = `18,309`, update `18,310`): modello finale per valutazione CE, benchmark e consegna.
- [ ] **`latest.pt`** (sovrascritto ogni `--save-interval` = `1,000` step): preservato a fine run o in caso di interruzione per eventuale resume/ispezione diagnostica.
- [ ] **`mix_start.pt`** (salvato su trunk all'update `9,155`): conservato su storage persistente (se spazio sufficiente) o almeno registrato con SHA256 prima di eventuale archiviazione selettiva.
- [ ] **`checkpoint_sha256.txt`** (in `experiments/runs/<RUN_ID>/`):
  ```bash
  sha256sum runs/<RUN_ID>/*.pt > experiments/runs/<RUN_ID>/checkpoint_sha256.txt
  ```

#### Blocco B — Metriche Complete (`metrics.jsonl`)
- [ ] Copiare integralmente `runs/<RUN_ID>/metrics.jsonl` in `experiments/runs/<RUN_ID>/metrics.jsonl`.
- [ ] Verificare che il file contenga **tutti e 4 i tipi di evento** scritti da `train.py`:
  1. `event="start"`: `step`, `total_steps`, `resume`, `args`, `model_config`, `schedule` (con `data_fingerprint` e in PR #2 `decay_shape`/`decay_floor`).
  2. `event="train"` (ogni `10` step + `start_step`): `step`, `tokens`, `stage` (`stable-L2` / `stable-l3_mix_75` / `decay-l3_mix_50`), `loss`, `averaged_steps`, `lr`, `muon_lr`, `grad_norm`, `tokens_per_second`, `candidate_min`, `candidate_max`, `muon_update_rms`, `muon_weight_rms`.
  3. `event="validation"` (ogni `250` step + step finale `18,310`): `step`, `tokens`, `loss` (CE full-vocab su `128×2048`), `perplexity`, `sequences=128`, `full_vocabulary=true`.
  4. `event="complete"`: `step`, `tokens`, `checkpoint`.
- [ ] Se la run ha subito un crash/resume, verificare che non ci siano buchi silenti negli step e documentare ogni token rigiocato.

#### Blocco C — Log Completi di Terminale & Launcher
- [ ] **`prepare.log`** (dalla preparazione iniziale unica) + **`prep_env.txt`** (`pip freeze` di `.venv-prep`).
- [ ] **`train.log`**: cattura completa `stdout + stderr` di `train.py` (via `tee` o `scripts/train.sh`). **Critico:** `train.py` stampa a stdout per ogni finestra di log il **peak VRAM in GiB**, dato che **non** viene scritto dentro `metrics.jsonl`. Senza `train.log` il picco di VRAM allocato va perso!
- [ ] **`status`** e **`job.log`** (se generati da `scripts/train.sh`).
- [ ] **`eval_loss.log`**: stdout/stderr di `scripts/evaluate_loss.py`.
- [ ] **`eval_benchmarks.log`**: stdout/stderr di `scripts/evaluate.py`.

#### Blocco D — Telemetria Ambiente & Hardware (`env_freeze.txt` + `env.txt`)
Salvare in `experiments/runs/<RUN_ID>/` prima di chiudere il pod/container:
- [ ] **`env_freeze.txt`**: `pip freeze > experiments/runs/<RUN_ID>/env_freeze.txt` (dentro `.venv`).
- [ ] **`env.txt`**: raccolta completa di hardware, driver, versioni e impostazioni runtime:
  - `nvidia-smi -q` (obbligatorio: **GPU UUID**, modello esatto GPU, driver NVIDIA, clock/power policy — *nota: non modificare mai impostazioni GPU condivise*),
  - versioni esatte di **CUDA** (`nvcc --version` / `torch.version.cuda`), **Python**, **PyTorch**, **`flash-attn`**, **`liger-kernel`**, **`lm_eval`**, **`datasets`**, **`numpy`**, **`tokenizers`**,
  - backend effettivi confermati dal log (`attn=flash`, `loss_backend=liger`, `dtype=bf16`, `compile_mode`),
  - **timestamp wall-clock** UTC di inizio e fine (`date -u --iso-8601=seconds`), durata processo totale (`seconds` e `GPU-h`),
  - **Peak VRAM** (`peak_allocated_gib`, `peak_reserved_gib` estratti da `train.log` / `nvidia-smi`),
  - CPU, RAM, tipo di storage/volume, `OMP_NUM_THREADS`, `TORCHINDUCTOR_COMPILE_THREADS`, stato della compile cache (**cold** vs **warm**).

#### Blocco E — Provenienza Git & Comandi Esatti
- [ ] Albero Git **pulito** al lancio (`git status --porcelain` vuoto) e tag annotato/pushato prima dell'avvio:
  ```bash
  git tag run/<RUN_ID> && git push origin run/<RUN_ID>
  ```
- [ ] Salvare in `experiments/runs/<RUN_ID>/git_info.txt`:
  - `git rev-parse HEAD`
  - `git status`
  - `git diff v1.0.2` (differenza esatta rispetto alla baseline `v1.0.2`)
- [ ] Salvare **`command.sh`** in `experiments/runs/<RUN_ID>/command.sh` con il comando esatto eseguito e **tutte** le variabili d'ambiente (`OUT_DIR`, `DATA_DIR`, `GPU_ID`, `LR`, `MUON_LR`, `WEIGHT_DECAY`, `DECAY_SHAPE`, `DECAY_FLOOR`, `SEED`, `OMP_NUM_THREADS`, `TORCHINDUCTOR_COMPILE_THREADS`, eventuale `--resume`).

#### Blocco F — Provenienza Dati (`data_hashes.txt` & `data_fingerprint`)
- [ ] **`data_hashes.txt`** (generato alla preparazione iniziale e verificato/copiato per ogni run):
  ```bash
  sha256sum data/ultrafineweb_3b/metadata.json data/ultrafineweb_3b/*.bin > experiments/runs/<RUN_ID>/data_hashes.txt
  ```
- [ ] Registrare lo **SHA256 di `metadata.json`** e il **`data_fingerprint`** (`schedule.data_fingerprint` in `metrics.jsonl` / checkpoint), verificando che **coincidano** tra `C0` (`stage1_end.pt`) e tutti i branch (`C1, T1, T2, T3`).
- [ ] Verificare e annotare gli hash congelati di riferimento:
  - `baselines/validation/val_l2.bin`: `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8`
  - `baselines/validation/tokenizer.json`: `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272`

#### Blocco G — Valutazioni Post-Run, Analisi Finestre, Grafici, Generazione & Ledger
Da eseguire e salvare **per ogni checkpoint finale** (e per i trunk ove applicabile):
1. **CE Primaria unificata (`scripts/evaluate_loss.py`):**
   - Eseguire su **un'unica macchina** con `--batch-size` identico per **tutti** i bracci (`--batch-size 20` se entra in VRAM, altrimenti `--batch-size 4` per tutti — mai mescolare batch size diversi né mescolare con la CE di `train.py` step `18,310`).
   - Salvare output JSON (`eval_loss.json`) e `eval_loss.log` (che riportano `checkpoint_sha256`, `validation_sha256`, `tokenizer_sha256`, `batch_size`, `device`, `dtype`, `attention_backend`, `loss_backend`, `loss`, `perplexity`).
2. **Benchmark 4-Task Completi (`scripts/evaluate.py` senza `--limit`):**
   - Eseguire sui 4 task canonici (`hellaswag`, `piqa`, `arc_easy`, `arc_challenge`) **senza `--limit`**:
     ```bash
     python scripts/evaluate.py --checkpoint runs/<RUN_ID>/final_l3_mix.pt \
       --data-dir data/ultrafineweb_3b \
       --out experiments/runs/<RUN_ID>/evaluation.json 2>&1 | tee experiments/runs/<RUN_ID>/eval_benchmarks.log
     ```
   - Poiché `scripts/evaluate.py` scrive **solo** il file `--out` (`evaluation.json`), produrre e salvare **anche `evaluation_metadata.json`** (sullo schema di `baselines/3b/evaluation_metadata.json`) registrando: `created_utc`, `completed_utc`, `elapsed_seconds`, `gpu_uuid`, `batch_size`, `checkpoint_sha256`, `tokenizer_sha256`, `versions` (`torch`, `lm_eval`, `datasets`, `numpy`, `tokenizers`, `flash-attn`), `model_config`, `exit_code`.
3. **Analisi per Finestre (Punto 1 di `AUDIT_RESPONSE.md`):**
   - Calcolare da `metrics.jsonl`, usando **solo i punti programmati** (multipli di `250` + `18,310`) **senza interpolare**, il $\Delta\text{CE}$ di validazione sulle due finestre:
     - `[12750 -> 13750]` (primi ~1,000 update di cooldown),
     - `[17250 -> 18310]` (coda finale).
   - Salvare i risultati tabellari in `analysis/`.
4. **Grafici e Dati Sottostanti:**
   - Generare `losses.png` e `losses.svg` per la singola run con:
     ```bash
     python loss_plots.py runs/<RUN_ID>
     ```
     e copiare entrambi in `experiments/runs/<RUN_ID>/`.
   - Esportare/aggiornare in `analysis/` i dati combinati (CSV/JSON) e i grafici multi-braccio di confronto (`CE` vs token consumati e split per numero di candidati softmax).
5. **Campioni di Generazione (`scripts/generate.py`):**
   - Poiché `scripts/generate.py` stampa JSON solo su **stdout** e non ha il flag `--out`, **redirigere sempre stdout** su `experiments/runs/<RUN_ID>/generate_samples.json` usando prompt fissi, `--seed 1337`, `--temperature`, `--top-p`, `--top-k` e `--max-new-tokens` dichiarati e identici tra i bracci.
6. **`run.json` + `experiments/LEDGER.md`:**
   - Compilare `experiments/runs/<RUN_ID>/run.json` basato su `templates/result.json` (includendo parametri, token consumati, `replayed_tokens`, timing, hardware, hash, CE primaria/secondaria, benchmark).
   - Aggiungere immediatamente la riga corrispondente in `experiments/LEDGER.md` (anche per run abortite, fallite o pilot, indicando `GPU-h`, costo USD, stato e decisione).

---

## 3. Protocollo Operativo Pre-Distruzione (Gate Obbligatorio)

Prima di terminare qualsiasi pod GPU (Runpod) o chiudere una sessione (Modal), l'operatore **deve** verificare tutti i punti seguenti:

1. **Sync / Commit persistente completato:**
   - Runpod: tutti i file (`data/ultrafineweb_3b/`, `runs/<RUN_ID>/`) risiedono sul Network Volume montato in `/workspace`.
   - Modal: eseguito `vol.commit()` e verificato con `modal volume ls`.
2. **Download e verifica locale / Git:** tutti i file di `experiments/runs/<RUN_ID>/` (`metrics.jsonl`, `train.log`, `command.sh`, `env.txt`, `env_freeze.txt`, `git_info.txt`, `data_hashes.txt`, `checkpoint_sha256.txt`, `eval_loss.json`, `eval_loss.log`, `evaluation.json`, `evaluation_metadata.json`, `eval_benchmarks.log`, `losses.png`, `losses.svg`, `generate_samples.json`, `run.json`) sono stati scaricati fuori dal pod effimero e verificati non vuoti.
3. **Integrità `.pt`:** su storage persistente esistono `final_l3_mix.pt` (e `stage1_end.pt` se trunk) con dimensione coerente (`~1.41 GB`) e `sha256sum -c checkpoint_sha256.txt` restituisce `OK`.
4. **Ledger aggiornato:** la riga in `experiments/LEDGER.md` è stata scritta con durata reale e costo effettivo fatturato.
