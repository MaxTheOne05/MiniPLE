# Stato del progetto MiniPLE – traccia A

Aggiornato: lunedì 23/11/2026

## Fatto

### Analisi (verificata sul codice v1.0.2, `origin/setup/structure` e `origin/feat/decay-shape`)
- Letti `AGENTS.md`, `docs/PROTOCOL.md`, `docs/TRACKS.md` (A), `docs/BASELINE.md`, `docs/DELIVERABLES.md`, `docs/SETUP.md`, `train.py`, `muon.py`, `scripts/train.sh`, `scripts/evaluate_loss.py`, `scripts/evaluate.py`, `scripts/generate.py`.
- `check_starter.py` e `verify_artifacts.py --checkpoints none`: **PASS** (CPU, nessun download).
- Correzioni rispetto alle ipotesi iniziali:
  - Il mini-corpus **150M/50M/100M non è valido**: i cicli del mix non si chiudono. Si usa **140M/60M/100M**, con le stesse proporzioni della run completa (70/30/50%) — necessario solo per eventuale pilot su 3060 o se giovedì 26 si seleziona lo studio LR condizionale.
  - `scripts/train.sh` accetta solo `--resume` come argomento CLI, ma la limitazione sui parametri è stata **risolta in PR #2** (`origin/feat/decay-shape`, `e8e25ea`): il launcher espone le variabili d'ambiente `LR` (`6e-4`), `MUON_LR` (`8e-4`), `WEIGHT_DECAY` (`0.1`), `DECAY_SHAPE` (`linear`), `DECAY_FLOOR` (`0.0`) e `SEED` (`1337`).
  - Muon applica $w \leftarrow w\cdot(1 - \text{lr}\cdot\text{wd})$: alzare l'LR alza anche il weight decay effettivo. Da qui l'ablation con $\text{lr}\cdot\text{wd}$ costante.
  - Branch del cooldown da `stage1_end.pt`: **verificato** (PR #2, `scripts/check_cooldown_branch.py`, CPU fp32, modello reale da 146,5M su token sintetici). Run di controllo fatta con il `train.py` della `v1.0.2` invariato, come sarà `C0`. Risultati:
    - un branch lineare dallo `stage1_end.pt` riproduce il controllo esattamente: $|\Delta\text{CE}| = 0$ e pesi identici;
    - un branch `1−√` viene accettato da tutti i controlli e l'LR registrato segue `1−√` dal primo update del cooldown;
    - cambiare il cooldown a metà viene rifiutato (controllo nuovo);
    - un LR di picco diverso viene ancora rifiutato (dal controllo sullo stato dell'ottimizzatore Muon).
    - Manca la stessa prova sulla 3060 (`--gpu`: bf16, FlashAttention, Liger), dove `C0` e `C1` possono differire di poco (misura di $\varepsilon$).
  - Tempi dal log storico: ~7,3 h fino a `stage1_end.pt` + ~3,6 h di cooldown (il cooldown è più lento per step: softmax completa).
  - Errore standard dei benchmark storici: 0,5–1,3 punti. Differenze più piccole non sono risolvibili.
- Citazioni verificate (abstract): Hägele et al. 2024 (`1−√` meglio di lineare), Bergsma et al. 2025 (decadimento lineare a 0), Bjorck et al. 2025 (LR ottimale cala con l'orizzonte), Wang & Aitchison 2025 (weight decay come media mobile esponenziale).

### Scoperte durante l'implementazione e i test (21–22/11)
- **Le varianti di LR non possono partire da un checkpoint.** Il resume le blocca già al caricamento dello stato di Muon (`Muon checkpoint mismatch for initial_lr`), prima del controllo sullo schedule. Confermato con un test: lo studio LR richiede run complete da ~11 h ciascuna.
- **Il resume è deterministico bit per bit su CPU fp32.** RNG, stato dei loader e ottimizzatore vengono ripristinati senza differenze. Quindi sulla GPU ogni differenza tra `C0` e `C1` viene dal non-determinismo numerico di bf16 e dei kernel, cioè proprio ciò che $\varepsilon$ deve misurare.
- **`check_starter.py` estrae `parse_args()` da sola.** Dentro quella funzione non si possono usare costanti definite altrove in `train.py`, altrimenti il controllo fallisce.
- **Con token sintetici la CE resta ~10,47**, vicina a $\ln(32768) \approx 10{,}40$, cioè quella di un modello che non sa niente. Lo script di verifica controlla solo uguaglianze e accettazione, non la qualità.
- **`scripts/install.sh` richiede CUDA** (`assert torch.cuda.is_available()`): su un pod/container solo CPU fallisce, quindi la preparazione dati usa `.venv-prep` con `pip install -r requirements.txt` (separato da `.venv` sul pod GPU).
- **Ambiente dei test:** PyTorch 2.8.0 (da PyPI) su CPU, Python 3.13. Unit test e verifica dei branch girano anche senza GPU.

### Limiti degli strumenti
- **Tag su GitHub:** la sessione di Claude non può caricarli (bloccato dal proxy). I tag `run/<ID>` e `proposal-v1` li carica il gruppo. I tag `v1.0` (`83e7465`), `v1.0.1` (`c5c2ddc`), `v1.0.2` (`ab78ea3`) sono già su `origin` dal 21/11 (hash verificati contro la repo del prof).
- **Accesso al PC:** Claude lavora in una VM Linux che vede la cartella del progetto, senza GPU, con Python 3.10 e senza credenziali GitHub. I comandi GPU li lanciate voi da WSL o Cloud (`Runpod` / `Modal`); commit e push li fa Claude dal cloud oppure voi dal PC.

### Decisioni del gruppo (20/11)
- **Studio principale:** forma del cooldown (`1−√` contro lineare) + ablation sul punto finale (0 contro 10%), con branch da `stage1_end.pt` di `C0`.
- **Studio secondario:** moltiplicatore $k$ dell'LR di picco; ablation con $\text{lr}\cdot\text{wd}$ costante.

### Decisioni consolidate dopo la revisione interna (22/11, dettagli in `AUDIT_RESPONSE.md`)
- **Nessuna modifica al disegno di `T1`/`T2`:** `T1` resta `1−√ → 0` con LR di picco e split `70/30` fissi (ambito dichiarato nella proposta); `T2` resta `lineare → 10%` come ablation di H2 (accettando eventuale esito `inconclusive` se $3\cdot\varepsilon \sim 0{,}01\text{ nats}$).
- **Analisi per finestre (Punto 1):** aggiungere uno script in `analysis/` che legge `experiments/runs/<ID>/metrics.jsonl` e calcola $\Delta\text{CE}$ di validazione su `[12.750 → 13.750]` e `[17.250 → 18.310]` usando **solo** i punti programmati (multipli di `250` + `18.310`), senza interpolare.
- **Dati preparati una sola volta e mai rigenerati (Punto 3):** preparazione unica su pod/container **solo CPU** con volume persistente (Runpod Network Volume ≥ 50 GB in datacenter RTX 3090, o `miniple-workspace` su Modal), passando `--tokenizer-json baselines/validation/tokenizer.json` relativo e `--validation-reference baselines/validation/val_l2.bin`, seguita da `--validate-data-only`, `pip freeze > prep_env.txt` e `sha256sum`.
- **C0 su `v1.0.2` & Metrica primaria pre-registrata (Punto 5):** `C0` (`tag run/CD-C0-s1337`) parte direttamente da `v1.0.2` senza attendere il merge di PR #2; i branch `C1, T1, T2` (e eventuale `T3`) partono da PR #2 riprendendo `stage1_end.pt`. La **metrica primaria** è il ricalcolo della CE di tutti i checkpoint finali con `scripts/evaluate_loss.py` su un'unica macchina e con `--batch-size 20` (oppure `--batch-size 4` per tutti se 20 non entra nei 12 GB della 3060); la CE registrata da `train.py` allo step `18.310` resta una colonna secondaria e non va mescolata.
- **Estensioni condizionali (Punto 4):** impegnati solo `C0 + C1 + T1 + T2` (~22 GPU-h). Giovedì 26, con i risultati in mano, si sceglie al massimo una estensione in quest'ordine rigido: `1. T3 (~3,7 h) → 2. Seed 1338 (~15 h, solo se T1 o T2 > δ) → 3. Studio LR (~22 h + pilot)`.
- **PR #2 (`origin/feat/decay-shape`, `e8e25ea`):** aggiunta la variabile `SEED` (predefinita `1337`) in `scripts/train.sh` con test dedicato.
- **Soglia:** $\delta = \max(0{,}005\text{ nats};\, 3\cdot\varepsilon)$, con $\varepsilon = |\text{CE}(C0) - \text{CE}(C1)|$.

### Repo `MaxTheOne05/MiniPLE` & `.idea/`
- `main` = `v1.0.2` del prof (`ab78ea3`), invariata, con la storia completa; tag `v1.0`, `v1.0.1`, `v1.0.2` presenti su `origin`.
- PR #1 `origin/setup/structure` (`e450f17`): `templates/PROPOSAL.md`, `experiments/AUDIT_RESPONSE.md`, `experiments/LEDGER.md`, `experiments/README.md`, `experiments/PLAN.md`, `experiments/STATUS.md`, `analysis/README.md`.
- Clone locale in `C:\Users\massi\Desktop\FDS\Exam\Project\MiniPLE`, collegato a Claude.
- PR #2 `origin/feat/decay-shape` (`e8e25ea`, 2 commit su `v1.0.2`: `e69f9b6` + `e8e25ea`): forma e punto finale del cooldown in `train.py` (`--decay-shape`, `--decay-floor`, `check_decay_branch`), variabili d'ambiente in `scripts/train.sh` (inclusa `SEED=1337`), `scripts/check_cooldown_branch.py`, 11 test nuovi in `tests/test_lr_schedule.py` (40/40 OK su CPU PyTorch 2.8.0). I predefiniti riproducono la `v1.0.2` bit per bit.
- Documenti `.idea/` aggiornati il 22–23/11: `AUDIT_RESPONSE.md`, `PROBLEMS.md`, `REGOLE_FERREE.md`, `MODAL_PLAN.md`, `PLAN.md`, `STATUS.md`, `SUMMARY.md`, `FIRSTRESULTS.md`, più runner operativo `.idea/modal_miniple.py`.
- **Prima run completata (`CD-C0-s1337` su Modal `NVIDIA A100-SXM4-40GB`):**
  - **Preparazione dati CPU (`prepare_data_cpu`, 22/11):** `data/ultrafineweb_3b` generato **una sola volta** su CPU da `v1.0.2`, verificato con `--validate-data-only` e SHA256 congelati (`val_l2.bin` = `cd9b0e5c...`, `tokenizer.json` = `78025606...`, `metadata.json` = `72b2c7cd...`, `data_fingerprint` = `2d5d8bebb022b2b7b1d29259c5c4b852140409f234f2c67b5bb5ac70982d57b3`).
  - **Smoke check GPU (`smoke_check_gpu`, 22/11):** eseguito su `NVIDIA A100-SXM4-40GB` (`40/40` unit test + `scripts/check_cooldown_branch.py --gpu` con `|ΔCE| = 0`).
  - **Run `CD-C0-s1337` + Harvest (22–23/11):** completata in `15.425,48 s` (`4,285 h` wall-clock), peak VRAM `19,25 GiB`, CE primaria `--batch-size 20` = **`3.009246`** (`ppl 20.2721`, identica bit-a-bit a `metrics.jsonl` step `18.310`), `--batch-size 4` = `3.009267` (`Δ = +2,1×10⁻⁵` nats), benchmark 4-task completi senza `--limit`. Bundle leggero scaricato in `.idea/first_run_bundle/CD-C0-s1337/` e 4 `.pt` (`stage1_end.pt`, `final_l3_mix.pt`, `mix_start.pt`, `latest.pt`) separati in `drive_upload/CD-C0-s1337/`. Analisi completa in [`FIRSTRESULTS.md`](./FIRSTRESULTS.md).

## Le run in breve

| Run | Cosa | Ruolo |
|---|---|---|
| C0 | Modello del prof invariato (`v1.0.2`, tag `run/CD-C0-s1337`), da zero, sui nostri dati, 2.999.910.400 token (~11 h su 3090) | Controllo + tronco comune (`stage1_end.pt` allo step `12.817` = 2,1B token) |
| C1 | Branch da `stage1_end.pt` (PR #2), cooldown `linear → 0` | Misura del rumore $\varepsilon$ |
| T1 | Branch da `stage1_end.pt` (PR #2), cooldown `1−√ → 0` | Ipotesi H1 (forma) |
| T2 | Branch da `stage1_end.pt` (PR #2), cooldown `linear → 10%` | Ablation H2 (punto finale) |
| T3 | Branch da `stage1_end.pt` (PR #2), `0,1 + 0,9·(1−√t)` (condizionale #1, decisa Gio 26) | Completa il disegno 2×2 |

## Prossimi passi

| # | Cosa | Chi | Quando |
|---|---|---|---|
| 1 | ✅ Push dei tag `v1.0*` su `origin` (`v1.0`, `v1.0.1`, `v1.0.2` verificati) | Massimo | Fatto (21/11) |
| 2 | Revisione e merge della PR #1 (`setup/structure`) | Gruppo | Oggi/domani |
| 3 | ✅ PR #2 `feat/decay-shape` (`e8e25ea`, incl. `SEED` in `train.sh`) scritta e testata su CPU → revisione e merge | Gruppo | Oggi |
| 4 | 3060 / locale: WSL2 + Python 3.12, `bash scripts/install.sh`, `check_starter.py`, `verify_artifacts.py --checkpoints none`, unit test | Gruppo | Oggi |
| 5 | Mini-corpus (`data/mini_200m`, `140M/60M/100M`): solo se si sceglie lo studio LR Gio 26 (o pilot opzionale su 3060) | Gruppo (CPU) | Condizionale |
| 6 | Setup infrastruttura persistente: Runpod Secure Cloud (limite spesa, chiave SSH, Network Volume ≥ 50 GB in datacenter RTX 3090) *e/o* Modal (`modal setup`, `modal volume create miniple-workspace --version=2`) | Massimo | Dom 22 |
| 7a | ✅ Preparazione dati **unica** su container **solo CPU** Modal (`modal_miniple.py::prepare_data_cpu`, `v1.0.2`, `.venv`/image CPU, `--tokenizer-json baselines/validation/tokenizer.json`, `--validate-data-only`, `sha256sum` verificati) | Massimo / Modal | ✅ Completato (22/11) |
| 7b | ✅ **C0 (`CD-C0-s1337`)**: smoke check su `A100-SXM4-40GB` (`40/40` test, `|ΔCE|=0`) + run completa da `v1.0.2` (`4,285 h`, `CE=3.009246`) + estrazione massima post-run + separazione `.pt` in `drive_upload/CD-C0-s1337/` | Massimo / Modal | ✅ Completato (22–23/11) |
| 8 | 3060 / locale (opzionale post-A100): verifica locale se usata come macchina di eval; su `A100-SXM4-40GB` `check_cooldown_branch.py --gpu` (`|ΔCE|=0`) e `evaluate_loss.py --batch-size 20` (peak OK, `Δ=2,1e-5` vs `bs=4`) sono già verificati | Collega 3060 / Modal | ✅ Verificato su A100-40GB |
| 9 | Proposta finale, poi tag `proposal-v1` **prima** di qualunque risultato dei branch | Massimo + Gruppo | Dom 22 / Lun 23 |
| 10 | Presentazione | Gruppo | Lun 23 |
| 11 | ⚠ Branch `C1`, `T1`, `T2` (~3,7 h ciascuno da PR #2) + `harvest` completo; benchmark `scripts/evaluate.py` (4 task senza `--limit`) e ricalcolo CE unificato (`scripts/evaluate_loss.py` su un'unica macchina) | Approvazione di Massimo | Mar 24 – Mer 25 |
| 12 | Script di analisi in `analysis/` per $\Delta\text{CE}$ sulle finestre `[12.750 → 13.750]` e `[17.250 → 18.310]` (punti programmati, senza interpolazioni) | Analisi | Entro Mer 25 |
| 13 | Decisione sulle estensioni (`1. T3 → 2. Seed 1338 → 3. Studio LR`, al massimo una) | Gruppo | Gio 26 |
| 14 | Analisi, grafici, report, `run.json`, `experiments/LEDGER.md`, checkpoint e hash | Gruppo | Lun 30 – Mer 2/12 |

---

## Regole Ferree di Estrazione Massima per Ogni Run

Riferimento completo: [`REGOLE_FERREE.md`](./REGOLE_FERREE.md). Prima di spegnere qualsiasi pod o chiudere un container (incluse run fallite, interrotte o pilot), **ogni singolo elemento** sotto elencato deve essere salvato sul volume persistente (`runs/<RUN_ID>/`), verificato e copiato in `experiments/runs/<RUN_ID>/` (solo file leggeri in Git; mai `.pt` o `.bin`):

- **Checkpoints & SHA256:** `stage1_end.pt` (trunk, step `12.817`), `final_l3_mix.pt` (step `18.310`), `latest.pt`, `mix_start.pt` (step `9.155`) su volume + `checkpoint_sha256.txt` (`sha256sum runs/<RUN_ID>/*.pt`).
- **Metriche & Log di Terminale:** `metrics.jsonl` integrale (verificando eventi `start`, `train`, `validation`, `complete`), `train.log` (**obbligatorio** per recuperare il **peak VRAM in GiB** assente da `metrics.jsonl`), `status`, `job.log`, `eval_loss.log`, `eval_benchmarks.log`, `prepare.log`, `prep_env.txt`.
- **Telemetria Hardware, Ambiente & Git:** `env_freeze.txt` (`pip freeze`), `env.txt` (`nvidia-smi -q` con **GPU UUID**, modello, driver, CUDA/Python/PyTorch/`flash-attn`/`liger-kernel`/`lm_eval`/`datasets`, backend reali, timestamp UTC inizio/fine, wall-clock/GPU-h, peak VRAM, compile cache cold/warm, `OMP_NUM_THREADS`), `git_info.txt` (`HEAD`, `git status`, `git diff v1.0.2`), tag `run/<RUN_ID>` su `origin`, `command.sh` con tutte le env var.
- **Provenienza Dati:** `data_hashes.txt` (`sha256sum metadata.json *.bin`), verifica `data_fingerprint` identico tra `C0` e branch e verifica hash congelati (`val_l2.bin` = `cd9b0e5c...`, `tokenizer.json` = `78025606...`).
- **Valutazioni Post-Run, Finestre, Grafici & Generazione:**
  - `eval_loss.json` (`scripts/evaluate_loss.py` con `--batch-size` unificato `20` o `4` su un'unica macchina),
  - `evaluation.json` (`scripts/evaluate.py` su `hellaswag`, `piqa`, `arc_easy`, `arc_challenge` **senza `--limit`**) + **`evaluation_metadata.json`** (schema `baselines/3b/evaluation_metadata.json`),
  - `window_deltas.json` ($\Delta\text{CE}$ su `12.750 → 13.750` e `17.250 → 18.310` sui soli punti programmati),
  - `losses.png` e `losses.svg` (`python loss_plots.py runs/<RUN_ID>`),
  - `generate_samples.json` (redirigendo `stdout` di `scripts/generate.py` su prompt fissi con `--seed 1337`),
  - `run.json` (`templates/result.json`) e riga immediata in `experiments/LEDGER.md`.
- **Gate Pre-Distruzione:** `vol.commit()` / sync Network Volume completato, verifica non-vuota dei download locali, `sha256sum -c checkpoint_sha256.txt` OK e riga in `experiments/LEDGER.md` compilata.

---

## Integrazione e Prontezza Prima Run su Modal / Cloud GPU

Riferimento completo: [`MODAL_PLAN.md`](./MODAL_PLAN.md). La skill `modal` è **installata e attiva** in globale (`~/.agents/skills/modal/SKILL.md` e `~/.gemini/config/skills/modal/SKILL.md`, verificabile con `npx -y skills ls -g`), senza file untracked nel repo.

- **Stato Prontezza Infrastruttura:**
  - **Pre-flight locale (da eseguire prima di spendere):** `pip install modal && modal setup`, `modal volume create miniple-workspace --version=2`, verifiche CPU a costo zero (`check_starter.py`, `verify_artifacts.py --checkpoints none`, `unittest`), eventuale micro-test GPU ~2 min di `scripts/check_cooldown_branch.py --gpu` su `feat/decay-shape`.
  - **Step 1 Data Prep CPU-only:** pronto in `MODAL_PLAN.md` (`modal run --detach modal_miniple.py::prepare_data_cpu --git-ref v1.0.2` con guardia anti-rigenerazione su `metadata.json`, `--tokenizer-json baselines/validation/tokenizer.json`, `--validate-data-only`, `sha256sum` e `vol.commit()`), seguito da `modal volume get miniple-workspace /hashes/...`.
  - **Decisione Hardware eseguita per `C0` (`A100-SXM4-40GB`):** `C0` è stata eseguita su Modal con `NVIDIA A100-SXM4-40GB` (`GPU-ea8a7372-4f5a-3994-3b2b-c1f785e24ddb`). Di conseguenza, per coerenza di confronto (`MODAL_PLAN.md` §B e `AUDIT_RESPONSE.md`), tutti i branch (`C1, T1, T2` ed eventuale `T3`) dovranno girare su **`A100-SXM4-40GB`** sullo stesso volume `miniple-workspace` e la sostituzione rispetto alla `RTX 3090` di `docs/PROTOCOL.md:13` va dichiarata esplicitamente in proposta, ledger e report.
  - **Lancio & Post-Run completati per `C0` (`CD-C0-s1337`):** `prepare_data_cpu`, `smoke_check_gpu` e `run_and_harvest_gpu` completati. Restano da lanciare i branch `C1, T1, T2` riprendendo `/workspace/runs/CD-C0-s1337/stage1_end.pt` (`SHA256 3c7f04632ae...`) dopo il tag `proposal-v1` e il merge di PR #1/#2.

## Domande aperte
- La proposta va scritta in inglese o in italiano?
- Confermare l'aggiornamento di `templates/PROPOSAL.md` con la disclosure `NVIDIA A100-SXM4-40GB` (sostitutiva della `RTX 3090` di `PROTOCOL.md:13`) prima di taggare `proposal-v1`?
- Chi segue il caricamento dei 4 `.pt` (`drive_upload/CD-C0-s1337/`) su Google Drive e il push dei tag/branch su `origin`?
