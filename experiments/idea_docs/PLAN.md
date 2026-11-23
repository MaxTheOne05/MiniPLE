# Piano operativo (aggiornato 22/11/2026)

Obiettivo: lanciare la run di controllo **C0** il prima possibile e chiudere tutti gli esperimenti entro il **2/12**.
I tempi GPU sono stime dal log storico: vanno rimisurati. ⚠ = serve l'approvazione esplicita di Massimo prima di avviare.
Le decisioni del 22/11 sono motivate in `AUDIT_RESPONSE.md` (repo: `experiments/AUDIT_RESPONSE.md`). I protocolli completi di estrazione e di esecuzione cloud sono in `REGOLE_FERREE.md` e `MODAL_PLAN.md`.

## Ruoli
- **Massimo** (senza GPU): coordinamento, approvazioni di spesa, Cloud GPU / Runpod / Modal (volume persistente, pod/container, run via SSH o `modal run --detach`), registro, proposta e report.
- **Collega con la 3060**: ambiente locale, `scripts/check_cooldown_branch.py --gpu` (su PR #2 `origin/feat/decay-shape`), test VRAM di `scripts/evaluate_loss.py --batch-size 20` su 12 GB, pilot di velocità/memoria, benchmark `scripts/evaluate.py` e nuovo calcolo unificato della CE di tutti i finali.
- **Altri due**: script di analisi (`analysis/`, inclusa analisi per finestre `12.750 → 13.750` e `17.250 → 18.310`), sezioni del report, studio dei paper per l'orale.

## Calendario

| Giorno | Cloud GPU (Runpod Secure Cloud / Modal) | 3060 / CPU locali | Codice e documenti |
|---|---|---|---|
| Dom 22 | Volume persistente (Runpod Network Volume ≥ 50 GB in datacenter RTX 3090, *oppure* `modal volume create miniple-workspace --version=2`) → pod/container **solo CPU** (`v1.0.2`, `.venv-prep` + `pip install -r requirements.txt`, **non** `install.sh`): `prepare_data.py` con `--tokenizer-json baselines/validation/tokenizer.json` e `--validation-reference baselines/validation/val_l2.bin`, `--validate-data-only`, `pip freeze > prep_env.txt`, `sha256sum` → istanza GPU sullo stesso volume (`bash scripts/install.sh` per `.venv` su Runpod, o `gpu_image` su Modal) → ⚠ **lancio C0** (tag `run/CD-C0-s1337` = `v1.0.2`) | WSL2/Linux + Python 3.12, `install.sh`, `check_starter.py`, `verify_artifacts.py --checkpoints none`, unit test, `check_cooldown_branch.py --gpu` (su `feat/decay-shape`), prova `evaluate_loss.py --batch-size 20` su 3060 (ckpt storico 3B) | Merge PR #1 e PR #2 (includendo `SEED` in `scripts/train.sh`); proposta finale; `MODAL_PLAN.md` e `REGOLE_FERREE.md` pronti |
| Lun 23 | C0 finisce (~11 h): `harvest` completo (SHA256 di `stage1_end.pt` e `final_l3_mix.pt`, `metrics.jsonl`, `train.log`, `prep_env.txt`, `prepare.log`, `data_hashes.txt`, `env.txt`, `env_freeze.txt`, `evaluation.json` + `evaluation_metadata.json`, `generate_samples.json`, `losses.png`/`.svg`) salvato su volume e copiato in `experiments/runs/CD-C0-s1337/` | Pilot di velocità e memoria (se necessario); conferma risultato `--batch-size 20` vs `4` su 3060 in `STATUS.md` | **Presentazione**; tag `proposal-v1` *prima* di leggere i risultati dei branch |
| Mar 24 – Mer 25 | ⚠ Branch `C1`, `T1`, `T2` (~3,7 h ciascuno) da `feat/decay-shape` (PR #2, tag `run/<ID>`) sullo stesso volume riprendendo `CD-C0-s1337/stage1_end.pt`; estrazione completa per ogni branch | Benchmark `scripts/evaluate.py` (4 task, senza `--limit`) + ricalcolo primario della CE di `C0–T2` con `scripts/evaluate_loss.py` su un'unica macchina e stesso `--batch-size` (`20`, o `4` per tutti) | Script `analysis/` per $\Delta\text{CE}$ su finestre `12.750 → 13.750` e `17.250 → 18.310` (solo punti programmati, senza interpolazione) entro Mer 25 |
| Gio 26 | **Decisione sulle estensioni** (vedi sotto, ordine vincolato) | — | Prima lettura dei risultati con la regola $\delta = \max(0{,}005\text{ nats};\, 3\cdot\varepsilon)$ |
| Gio 26 – Dom 29 | ⚠ Solo l'estensione scelta (al massimo una, se c'è) + estrazione completa | Benchmark dell'estensione e ricalcolo CE unificato | Bozza del report |
| Lun 30 – Mer 2/12 | Nessuna run nuova | Ultimi benchmark / verifiche finali | Analisi, grafici, report, checkpoint, `run.json`, `experiments/LEDGER.md`, `result.json` |

## Estensioni (decise giovedì 26, non prima)
In ordine di priorità rigido, al massimo una, solo se c'è tempo e budget:
1. **T3** (`1−√ → 10%`, formula affine `0,1 + 0,9·(1−√t)`, ~3,7 h): completa il disegno 2×2.
2. **Seed 1338** (trunk + stesso branch via `SEED=1338 ... bash scripts/train.sh` da PR #2, ~15 h): solo se `T1` o `T2` differiscono dal controllo più di $\delta$.
3. **Studio LR** (~22 h + pilot): solo se avanza tempo e c'è interesse per la seconda ipotesi.
Altrimenti ci si ferma a `C0–T2`, risultato etichettato *preliminary* come ammesso da `docs/PROTOCOL.md`.

## Budget (stima; prezzi Secure Cloud / Modal da verificare)

| Blocco | GPU-h | Stato |
|---|---:|---|
| Preparazione dati (pod/container solo CPU) | da misurare | Impegnato |
| C0 (controllo `v1.0.2`, trunk condiviso) | ~11 | Impegnato |
| C1 + T1 + T2 (cooldown da `stage1_end.pt`, PR #2) | ~11 | Impegnato |
| T3 (condizionale #1) | ~3,7 | Condizionale |
| Seed 1338: trunk + branch (condizionale #2) | ~15 | Condizionale |
| Studio LR: k* + ablation (condizionale #3) | ~22 | Condizionale |

Impegnato: ≈ 22 GPU-h di 3090 (o singola GPU 24 GB equivalente se dichiarata/approvata su Modal) + la preparazione su CPU + lo storage persistente.

## Regole operative
- **Dati preparati una sola volta e mai rigenerati.** `data_fingerprint` è lo SHA256 di tutto `metadata.json` (inclusi `tokenizer.source_path` e `preparation.packages`): usare sempre `--tokenizer-json baselines/validation/tokenizer.json` relativo e `--validation-reference baselines/validation/val_l2.bin` nella prima preparazione CPU e non rigenerare mai `data/ultrafineweb_3b/`.
- Tutte le run montano lo stesso volume persistente e la stessa `data/ultrafineweb_3b/`.
- **C0** parte da `v1.0.2` (`ab78ea3`, tag `run/CD-C0-s1337`) senza attendere il merge di PR #2; i branch `C1, T1, T2` (e `T3`) partono da PR #2 (`origin/feat/decay-shape`, `e8e25ea`, con `SEED` e parametri cooldown via env var) riprendendo `CD-C0-s1337/stage1_end.pt`.
- Ogni run valutata parte da un tag `run/<ID>` su un albero Git pulito; comando, hash dei dati, GPU UUID, ore e costo vanno in `experiments/LEDGER.md` (anche per run abortite o fallite).
- Il resume di un'istanza interrotta conserva integralmente i log precedenti, conta i token rigiocati e va dichiarato nel registro.
- **Metrica primaria e secondaria:** la CE primaria è il nuovo calcolo su **tutti** i checkpoint finali con `scripts/evaluate_loss.py` su un'unica macchina e con lo stesso `--batch-size` (`20`, oppure `4` per tutti se `20` non entra in 12 GB sulla 3060). La CE di `metrics.jsonl` allo step `18.310` resta una colonna secondaria e non si mescola mai con la primaria.
- **Analisi per finestre:** riportare $\Delta\text{CE}$ su `[12.750 → 13.750]` e `[17.250 → 18.310]` usando **solo** i punti programmati di validazione (multipli di `250` + `18.310`), senza interpolazioni.

---

## Regole Ferree di Estrazione Massima per Ogni Run

Riferimento completo: [`REGOLE_FERREE.md`](./REGOLE_FERREE.md). Nessun pod Runpod va spento né alcun container Modal chiuso prima di aver estratto, persistito sul volume e scaricato in locale l'intero bundle seguente (anche per run fallite, interrotte o pilot, così zero spesa GPU vada mai persa):

- **Checkpoints & SHA256:** su storage persistente `runs/<RUN_ID>/` preservare `stage1_end.pt` (step `12.817`, critico sui trunk), `final_l3_mix.pt` (step `18.310`), `latest.pt` e `mix_start.pt` (step `9.155`); salvare `checkpoint_sha256.txt` (`sha256sum runs/<RUN_ID>/*.pt`) in `experiments/runs/<RUN_ID>/` (mai committare `.pt`/`.bin` in Git).
- **Metriche & Log di Terminale:** copiare integralmente `metrics.jsonl` (verificando i 4 tipi di evento: `start`, `train`, `validation`, `complete`), `train.log` (**critico**: contiene il **peak VRAM in GiB** non presente in `metrics.jsonl`), `status`, `job.log`, `eval_loss.log`, `eval_benchmarks.log`, più `prepare.log` e `prep_env.txt`.
- **Telemetria Hardware, Ambiente & Git:** salvare `env_freeze.txt` (`pip freeze`), `env.txt` (`nvidia-smi -q` con **GPU UUID**, modello, driver, versioni CUDA/Python/PyTorch/`flash-attn`/`liger-kernel`/`lm_eval`/`datasets`, backend attivi, timestamp UTC inizio/fine, wall-clock e GPU-h, peak VRAM, compile cache cold/warm, `OMP_NUM_THREADS`), `git_info.txt` (`git rev-parse HEAD`, `git status`, `git diff v1.0.2`), tag `run/<RUN_ID>` pushato su `origin` e `command.sh` con tutte le variabili d'ambiente.
- **Provenienza Dati:** salvare `data_hashes.txt` (`sha256sum data/ultrafineweb_3b/metadata.json data/ultrafineweb_3b/*.bin`) e verificare `data_fingerprint` e gli hash congelati (`val_l2.bin` = `cd9b0e5c...`, `tokenizer.json` = `78025606...`).
- **Valutazioni Post-Run, Finestre, Grafici & Generazione:** per ogni checkpoint finale salvare `eval_loss.json` (`scripts/evaluate_loss.py` con batch size unificato `20` o `4`), `evaluation.json` (`scripts/evaluate.py` sui 4 task `hellaswag`, `piqa`, `arc_easy`, `arc_challenge` **senza `--limit`**) + **`evaluation_metadata.json`** (scritto separatamente sullo schema di `baselines/3b/evaluation_metadata.json`), `window_deltas.json` ($\Delta\text{CE}$ su `12.750 → 13.750` e `17.250 → 18.310` senza interpolazioni), `losses.png`/`losses.svg` (`python loss_plots.py runs/<RUN_ID>`), `generate_samples.json` (**redirigendo stdout** di `scripts/generate.py`, che non ha `--out`, su prompt fissi con `--seed 1337`), `run.json` (`templates/result.json`) e la riga aggiornata in `experiments/LEDGER.md`.
- **Gate Pre-Distruzione:** verificare `vol.commit()` / sync sul Network Volume, integrità non vuota dei download locali in `experiments/runs/<RUN_ID>/`, `sha256sum -c` sui `.pt` e riga nel Ledger prima di distruggere l'istanza.

---

## Integrazione e Prontezza Prima Run su Modal / Cloud GPU

Riferimento completo: [`MODAL_PLAN.md`](./MODAL_PLAN.md). La skill `modal` è installata globalmente (`~/.agents/skills/modal/SKILL.md` e `~/.gemini/config/skills/modal/SKILL.md`, verificabile con `npx -y skills ls -g`), mantenendo il worktree Git pulito.

- **Pre-flight locale (costo 0 $):**
  1. Autenticare CLI (`pip install modal`, `modal setup`) e creare una sola volta il Volume v2 (`modal volume create miniple-workspace --version=2`).
  2. Eseguire localmente su CPU: `python3 scripts/check_starter.py`, `python3 scripts/verify_artifacts.py --checkpoints none`, `python -m unittest discover -s tests -v`.
  3. *(Opzionale pre-C0)* Micro-check GPU da ~2 minuti di `scripts/check_cooldown_branch.py --gpu` su `origin/feat/decay-shape`.
- **Step 1 — Data Prep CPU-only (eseguita UNA sola volta):**
  1. Eseguire `modal run --detach modal_miniple.py::prepare_data_cpu --git-ref v1.0.2` (su `prep_image` senza `install.sh`, con guardia `RuntimeError` se `/workspace/data/ultrafineweb_3b/metadata.json` esiste già, passando `--tokenizer-json baselines/validation/tokenizer.json` e `--validation-reference baselines/validation/val_l2.bin`, seguito da `--validate-data-only`, `sha256sum` e `vol.commit()`).
  2. Scaricare subito `modal volume get miniple-workspace /hashes/...` (`data_hashes.txt`, `prep_env.txt`, `prepare.log`) e verificare lo SHA256 di `val_l2.bin` (`cd9b0e5cbf...`).
- **Scelta Hardware & Conformità `docs/PROTOCOL.md:13` prima di `C0`:**
  - *Opzione 1 (Modal puro `A10G`/`L4` 24 GB):* consentita solo se approvata/dichiarata al docente e usando esattamente la **stessa GPU** su tutti i bracci (`C0–T2`, eventuale `T3`), riportandola esplicitamente in `LEDGER.md` e report.
  - *Opzione 2 (Workflow Ibrido — stretto `PROTOCOL.md:13`):* CPU prep (su pod CPU Runpod o `prepare_data_cpu` Modal con copia intatta dei dati) + training principale `C0, C1, T1, T2` su **Runpod Secure Cloud RTX 3090** usando le stesse regole di estrazione di `REGOLE_FERREE.md`.
- **Lancio `C0` e Post-Run Extraction:**
  1. Verificare il tag `run/CD-C0-s1337` su `v1.0.2` (`ab78ea3`) e l'approvazione esplicita di Massimo.
  2. Su Modal lanciare sempre con `--detach`: `modal run --detach modal_miniple.py::run_training_gpu --run-id CD-C0-s1337 --git-ref run/CD-C0-s1337` (con guardia `metadata.json` presente, thread daemon `vol.commit()` ogni `600s` contro preemption + `vol.commit()` nel `finally`).
  3. Al termine, eseguire `modal run --detach modal_miniple.py::harvest_and_evaluate_gpu --run-id CD-C0-s1337 --git-ref run/CD-C0-s1337` (che calcola `checkpoint_hashes.txt`, `gpu_info.txt`, `env_freeze.txt`, `git_info.txt`, `validation_bs20.json` e `validation_bs4.json`, `evaluation.json` 4-task senza `--limit`, `generate_samples.json`, `window_deltas.json`, `losses.png`/`.svg` e copia in `harvest/` con `vol.commit()`), poi scaricare tutto con `modal volume get miniple-workspace /runs/CD-C0-s1337` e `/artifacts/CD-C0-s1337` e aggiornare `experiments/LEDGER.md` prima di avviare `C1, T1, T2`.
