> Audit interno scritto dal collega (versione del branch `first_run`, commit `55bb607`). La risposta punto per punto è in `experiments/AUDIT_RESPONSE.md`.

# Consolidamento Audit `PROBLEMS.md` & Decisioni Operative (`AUDIT_RESPONSE.md`)

Questo documento unifica i **5 punti dell'audit tecnico** con le precisazioni e le decisioni definitive di [`AUDIT_RESPONSE.md`](AUDIT_RESPONSE.md) (verificate su `v1.0.2` = `ab78ea3`, PR #1 `origin/setup/structure`, PR #2 `origin/feat/decay-shape`, `baselines/3b/metrics.jsonl` e `docs/PROTOCOL.md`). Le decisioni di `AUDIT_RESPONSE.md` sono applicate **così come sono**, senza riaprirle o ridiscuterle, e risultano già integrate in `templates/PROPOSAL.md`, `experiments/PLAN.md`, `experiments/STATUS.md` (PR #1) e `scripts/train.sh` (PR #2).

---

## 1. Regole Vincolanti per gli Agenti (valgono per tutti i punti)

1. **Lettura preventiva obbligatoria:** leggere prima `AGENTS.md`, `docs/PROTOCOL.md`, `templates/PROPOSAL.md`, `experiments/PLAN.md`, `experiments/STATUS.md` e `AUDIT_RESPONSE.md`.
2. **Immutabilità di riferimenti e controlli:** non modificare mai `baselines/`, `val_l2.bin`, `tokenizer.json`, né `data/ultrafineweb_3b/metadata.json`. Non disattivare né aggirare i controlli del trainer (`data_fingerprint`, resume, hash).
3. **Mai rigenerare i dati:** **non rigenerare mai `data/ultrafineweb_3b/`** dopo la prima preparazione (vedi Punto 3).
4. **Budget e approvazioni:** nessuna run GPU lunga o a pagamento senza l'approvazione esplicita di Massimo.
5. **Igiene Git e Ledger:** una modifica = un branch + una PR piccola con un test. Ogni run valutata parte da un tag `run/<ID>` su un albero pulito e va nel registro `experiments/LEDGER.md`, **anche se fallisce**.
6. **Integrità scientifica:** non inventare risultati, tempi o citazioni.

---

## 2. Tabella Sinottica Unificata

| # | Tema | Verdetto audit | Verifica del gruppo | Decisione definitiva | Dove è applicata |
|---|---|---|---|---|---|
| **1** | Cooldown `1−√` + transizioni allo step `12,817` | Ridimensionato | Confermata, con precisazione su training loss e `grad_norm` | Nessun cambio al disegno (`T1` e LR di picco invariati). Ambito dichiarato in proposta + analisi per finestre (`12,750→13,750` e `17,250→18,310`) | `PROPOSAL.md` ("Known risks") |
| **2** | `T2` (`linear→10%`), margine nella coda, `T3` | Ridimensionato | Confermata; verificati i drop storici nella coda (`0.010745` nats negli ultimi 560 step) | `T2` invariato (ablation H2); rischio `inconclusive` accettato; `T3 = 0.1 + 0.9·(1−√t)` condizionale deciso giovedì 26 | `PROPOSAL.md` (tabella bracci + "Known risks") |
| **3** | Preparazione dati e `data_fingerprint` | Confermato | **Confermato — punto più critico.** Precisati determinismo `.bin` e fragilità `metadata.json` | Dati preparati **una sola volta** su pod solo CPU con Network Volume (≥50 GB, `--tokenizer-json` relativo) e **mai rigenerati** | `PROPOSAL.md` ("Data"), `PLAN.md`, `STATUS.md` |
| **4** | Studio LR vs secondo seed `1338` | Ridimensionato | Confermata conformità del singolo seed `preliminary` a `PROTOCOL.md:72` | Impegnati solo `C0+C1+T1+T2` (~22 GPU-h). Estensioni condizionali decise giovedì 26 in ordine: `1. T3 → 2. Seed 1338 → 3. Studio LR` | `PROPOSAL.md` ("Secondary study"), `PLAN.md` |
| **5** | Compatibilità `C0` (`v1.0.2`) + batch size di valutazione | Confutato | Confermata retrocompatibilità PR #2 (`|ΔCE|=0` su CPU fp32) + mancava pre-registrazione batch | **Metrica primaria fissata:** `scripts/evaluate_loss.py` su macchina unica a `--batch-size 20` (o `--batch-size 4` per tutti); `C0` parte da `v1.0.2` | `PROPOSAL.md` ("Primary metric") |
| **4.1** | Tag `v1.0*` su `origin` | Già su `origin` | Confermato (`v1.0`, `v1.0.1`, `v1.0.2` già pushati dal 21/11; `STATUS.md` era indietro) | Passo #1 segnato come completato | `STATUS.md` |
| **4.3** | `SEED` non esposto in `scripts/train.sh` | Mancanza reale | Confermato (`train.sh` hardcodava `--seed 1337`) | Aggiunto `SEED` (default `1337`) in `scripts/train.sh` con unit test | PR #2 (`origin/feat/decay-shape`, `e8e25ea`) |

---

## 3. Analisi e Decisioni Punto per Punto (1–5)

### Punto 1 — Cooldown `1−√`, LR di picco fisso e transizioni allo step `12,817`

- **(a) Il problema sintetizzato:**
  Si era ipotizzato che adottare la forma `1−√` mantenendo fissi l'LR di picco (`6e-4` AdamW / `8e-4` Muon) e lo split 70/30 penalizzasse `T1` riducendone l'LR medio nel cooldown a `0.333×` (contro `0.500×` di `C0/C1`, `0.550×` di `T2` e `0.400×` di `T3`), proprio in coincidenza con lo step `12,817` in cui cambiano contemporaneamente: inizio del cooldown, passaggio da sampled softmax (`P=14,336`) a full-vocabulary softmax (`P=32,768`), e raddoppio del mix L3 (`75/12.5/12.5 → 50/25/25`). Dopo 500 update di cooldown, `T1` è già a `0.70×` del picco (`0.6983`) contro `0.91×` (`0.9090`) del lineare.

- **(b) Precisazione e decisione definitiva (`AUDIT_RESPONSE.md`):**
  - Le medie `0.500` (lineare), `0.333` (`1−√`), `0.550` (lineare → 10%) e `0.400` (`T3`) sono già documentate nella proposta e testate in PR #2 (`tests/test_lr_schedule.py`).
  - Il salto della loss di training in `baselines/3b/metrics.jsonl` da `2.8996` (step `12,810`) a `3.0351` (step `12,820`) dipende soprattutto dal **cambio di obiettivo** (la full-softmax normalizza su `32,768` classi invece di `14,336` candidati, e `docs/BASELINE.md` specifica che le training loss prima e dopo il cambio non si confrontano). Anche il salto di `grad_norm` (`0.21 → 0.27`) è modesto rispetto al valore `0.62` allo step `12,800`. Il rischio di interazione resta, ma è più debole di quanto ipotizzato inizialmente.
  - **Decisione:** nessuna modifica a `T1` né all'LR di picco (peraltro `MuonAdamW.load_state_dict` su `muon.py` blocca cambi di LR al resume da `stage1_end.pt`).

- **(c) Azioni operative vincolanti:**
  1. **Non fermare mai `T1`** se nelle prime validazioni di cooldown (`13,000–14,500`) rimane dietro a `C0/C1`.
  2. Dichiarare esplicitamente nella proposta e nel report l'**ambito** del risultato: valido per questa ricetta a LR di picco e split 70/30 fissi (non è un test generale di Hägele et al.).
  3. **Analisi per finestre (entro Mer 25):** scrivere uno script in `analysis/` che, per ogni braccio, legge `experiments/runs/<ID>/metrics.jsonl` e calcola $\Delta\text{CE}$ di validazione separatamente sulle due finestre:
     - **Adattamento iniziale cooldown:** `12,750 → 13,750`
     - **Coda finale:** `17,250 → 18,310`
     usando **solo i punti programmati** (multipli di `250` + `18,310`), **senza interpolare**.

---

### Punto 2 — Ruolo di `T2`, margine di segnale nella coda e `T3`

- **(a) Il problema sintetizzato:**
  Si era sollevato il rischio che `T2` (`linear → 10%`) peggiorasse la loss finale a 3B e che il margine nella coda a basso LR fosse stretto rispetto al rumore GPU (`δ = max(0.005 nats, 3·ε)`), oltre a mettere in discussione il costo (`~3.7 GPU-h`) e la formula di `T3`.

- **(b) Precisazione e decisione definitiva (`AUDIT_RESPONSE.md`):**
  - Verifica su `baselines/3b/metrics.jsonl`: negli ultimi `560` update del run storico (`LR ≤ 0.10×` picco, `17,750 → 18,310`) la CE di validazione scende di **`0.010745` nats** (`3.018906 → 3.008161`); negli ultimi `1,060` update (`17,250 → 18,310`) scende di **`0.023351` nats**.
  - **`T2` è intenzionalmente l'ablation di H2** (Bergsma et al. 2025): se `T2` peggiora rispetto al controllo oltre `δ`, **H2 è confermata**.
  - Se `3·ε` risulta dello stesso ordine di grandezza (`~0.01` nats), H2 può legittimamente risultare **`inconclusive`**: è un esito scientifico valido previsto dalla proposta.
  - **`T3` in PR #2** usa l'interpolazione affine $0.1 + 0.9\cdot(1 - \sqrt{t})$ (`decay_floor + (1 - decay_floor) * shape`, media `0.4000`), **non** il taglio con `max(0.1, 1 - √t)`.

- **(c) Azioni operative vincolanti:**
  1. **Mantenere `T2` invariato** nel nucleo primario `C0 + C1 + T1 + T2`.
  2. Accettare e riportare onestamente l'esito **`inconclusive`** qualora l'effetto di `T2` cada entro `±δ`.
  3. **Decidere `T3` solo giovedì 26**, dopo aver letto i risultati di `C0–T2` (prima opzione in ordine di priorità tra le estensioni).

---

### Punto 3 — Preparazione dati, `data_fingerprint` e persistenza tra istanze *(punto più critico)*

- **(a) Il problema sintetizzato:**
  Eseguire `prepare_data.py` su una RTX 3090 affittata spreca ore GPU a 0% utilizzo GPU (`~6.02 GB` finali, oltre `1.6 GB` di traffico HTTP già solo per i `10 MB` di `val_l2.bin`, e decine di minuti/ore di tokenizzazione CPU); inoltre, distruggere il pod tra `C0` e i branch o cambiare ambiente rigenerando i dati può rompere `data_fingerprint` al resume di `stage1_end.pt`.

- **(b) Precisazione e decisione definitiva (`AUDIT_RESPONSE.md`):**
  - `train.py` calcola `data_fingerprint` come SHA256 di **tutto** `metadata.json` (`json.dumps(meta, sort_keys=True, separators=(",", ":"))`) e al resume lo confronta con quello salvato nel checkpoint.
  - Anche se i byte dei `.bin` sono riproducibili con `datasets==5.0.1`, `metadata.json` contiene `tokenizer.source_path` (il cui default in `prepare_data.py` è un **percorso assoluto**, mentre `train.sh` passa il percorso relativo) e `preparation.packages` (dove in `requirements.txt` solo `datasets==5.0.1` ha versione fissa). Quindi **due preparazioni con token identici possono produrre `data_fingerprint` diversi**, causando il rifiuto di `stage1_end.pt`. Modificare manualmente `metadata.json` è vietato dal protocollo.
  - Inoltre `scripts/install.sh` richiede CUDA (`assert torch.cuda.is_available()`), quindi su pod solo CPU non funziona e si usa un virtualenv separato con `requirements.txt`.
  - **Decisione infrastrutturale:** **Runpod Secure Cloud** con **un unico Network Volume (≥ 50 GB)** in un datacenter che offra RTX 3090, montato prima su un pod **solo CPU** per preparare i dati e poi sullo **stesso volume** su pod RTX 3090.

- **(c) Azioni operative vincolanti:**
  1. **Preparare i dati una sola volta su pod solo CPU** (Python 3.12, repo su `/workspace/MiniPLE` al tag `v1.0.2`), creando `.venv-prep` separato da `.venv`:
     ```bash
     cd /workspace && git clone https://github.com/MaxTheOne05/MiniPLE.git && cd MiniPLE
     git checkout v1.0.2
     python3.12 -m venv .venv-prep && . .venv-prep/bin/activate
     pip install -r requirements.txt
     pip freeze > /workspace/prep_env.txt
     python -u prepare_data.py --out-dir data/ultrafineweb_3b \
       --tokenizer-json baselines/validation/tokenizer.json \
       --validation-reference baselines/validation/val_l2.bin 2>&1 | tee /workspace/prepare.log
     python train.py --data-dir data/ultrafineweb_3b --validate-data-only
     sha256sum data/ultrafineweb_3b/metadata.json data/ultrafineweb_3b/*.bin > /workspace/data_hashes.txt
     ```
  2. Spegnere il pod CPU, avviare il pod RTX 3090 sullo **stesso Network Volume**, installare `.venv` con `bash scripts/install.sh` e lanciare `C0` (previa approvazione di Massimo):
     ```bash
     cd /workspace/MiniPLE && git checkout v1.0.2
     tmux new -s c0
     GPU_ID=0 OUT_DIR=runs/CD-C0-s1337 bash scripts/train.sh
     ```
  3. **Mai rigenerare `data/ultrafineweb_3b/`** su un'altra macchina, mai lanciare senza `--tokenizer-json` relativo, e mai cancellare il volume prima della fine del progetto. Copiare hash, `prep_env.txt` e log in `experiments/runs/CD-C0-s1337/` e in `experiments/LEDGER.md`.

---

### Punto 4 — Studio secondario LR vs secondo seed `1338`

- **(a) Il problema sintetizzato:**
  Si era criticato lo studio secondario LR (`2 × ~11h = ~22 GPU-h` + pilot 200M su 3060) proponendo di sostituirlo a priori con un secondo seed (`1338`, `~14.7 GPU-h`) per timore che un singolo seed indebolisse la validità protocollare.

- **(b) Precisazione e decisione definitiva (`AUDIT_RESPONSE.md`):**
  - `docs/PROTOCOL.md` (riga 72) **legittima esplicitamente un solo seed** (`1337`) se etichettato come **`preliminary`**, e vieta di spendere ore GPU non allocate per repliche non richieste. Inoltre un solo seed extra (`1338`, $N=2$) non completa comunque la statistica a 3 seed (`1338+1339`), e a dati fissi varia quasi esclusivamente l'inizializzazione dei pesi (l'RNG del loader si attiva solo a fine file, mai raggiunta con il margine di `+1M` token).
  - **Decisione:** impegnati **solo `C0 + C1 + T1 + T2` (~22 GPU-h)**. Nessuna estensione impegnata a priori.

- **(c) Azioni operative vincolanti:**
  1. Completare prima `C0 + C1 + T1 + T2`.
  2. **Giovedì 26**, con i risultati primari in mano e solo se restano tempo e budget prima del `2/12`, scegliere **al massimo una estensione** nel seguente **ordine di priorità vincolante**:
     1. **`T3`** (`1−√ → 10%`, `~3.7 GPU-h`): completa il fattoriale $2 \times 2$.
     2. **`Seed 1338`** (trunk + stesso branch, `~15 GPU-h`): **solo se `T1` o `T2` superano `δ`**, lanciato con `SEED=1338 ... bash scripts/train.sh` (variabile aggiunta in PR #2).
     3. **`Studio LR`** (`~22 GPU-h` + pilot): solo se avanza ancora tempo e interesse per la seconda ipotesi.
  3. Se non viene scelta alcuna estensione, chiudere con `C0–T2` etichettato `preliminary`.

---

### Punto 5 — Compatibilità di `C0` su `v1.0.2` e `--batch-size` della valutazione finale

- **(a) Il problema sintetizzato:**
  Si temeva che lanciare `C0` da `v1.0.2` (`ab78ea3`) creasse incompatibilità con PR #2 (`origin/feat/decay-shape`) al resume dei branch, e che rivalutare con `scripts/evaluate_loss.py --batch-size 4` sulla 3060 introducesse bias rispetto al `micro_batch=20` usato da `train.py` sulla 3090.

- **(b) Precisazione e decisione definitiva (`AUDIT_RESPONSE.md`):**
  - **Compatibilità verificata:** PR #2 interpreta esplicitamente i checkpoint `v1.0.2` privi delle chiavi `decay_shape`/`decay_floor` come `("linear", 0.0)`. `scripts/check_cooldown_branch.py --control-train <v1.0.2>/train.py` ha già verificato `|ΔCE| = 0` e pesi identici su CPU `fp32`.
  - **Valutazione:** `scripts/evaluate_loss.py` usa di default `--batch-size 4`, mentre `train.py` valuta con `micro_batch=20`. Su CUDA BF16, batch diversi possono produrre micro-differenze di riduzione numerica (`docs/PROTOCOL.md:38`).
  - **Decisione pre-registrata (fissata prima dei risultati):**
    - **Metrica primaria:** nuovo calcolo della CE di **tutti** i checkpoint finali con `scripts/evaluate_loss.py` **su una singola macchina**, con **`--batch-size 20`**, oppure **`--batch-size 4` per tutti** se `20` non entra in memoria.
    - La CE registrata da `train.py` allo step `18,310` si riporta come **colonna secondaria** e **non si mescola mai** con la primaria.
    - `C0` parte da `v1.0.2` senza attendere il merge di PR #2.

- **(c) Azioni operative vincolanti:**
  1. Lanciare `C0` dal tag `v1.0.2` (`run/CD-C0-s1337`).
  2. **Per chi ha la RTX 3060 (Dom 22 – Lun 23):** provare subito se `scripts/evaluate_loss.py --batch-size 20` entra nei 12 GB di VRAM (es. sul checkpoint storico 3B scaricabile con `scripts/download_checkpoints.py --checkpoint 3b`), registrare l'esito in `STATUS.md`, ed eseguire `python scripts/check_cooldown_branch.py --gpu`.

---

## 4. Verifiche Aggiuntive dalle PR (#1 e #2) & Stato Attuale

- **4.1 Tag `v1.0*` già su `origin`:** i tag `v1.0` (`83e7465`), `v1.0.1` (`c5c2ddc`) e `v1.0.2` (`ab78ea3`) risultano già presenti su `origin` dal 21/11 (`STATUS.md` in PR #1 è già stato aggiornato di conseguenza).
- **4.3 Variabile `SEED` in `scripts/train.sh` (PR #2):** il commit `e8e25ea` su `origin/feat/decay-shape` ha esposto `SEED="${SEED:-1337}"` in `scripts/train.sh` (con relativo unit test in `tests/test_lr_schedule.py`), abilitando un eventuale lancio con `SEED=1338` via launcher standard. (`MICRO_BATCH=20` e `GRAD_ACCUM=4` restano invece fissi in `train.sh`).

### Azioni aperte immediate (`AUDIT_RESPONSE.md`)

| Cosa | Chi | Quando |
|---|---|---|
| Creare il Network Volume e il pod CPU; preparare e verificare i dati (`--tokenizer-json` relativo, `--validate-data-only`, SHA256) | Massimo | Dom 22 |
| `check_cooldown_branch.py --gpu` e prova di `evaluate_loss.py --batch-size 20` sulla 3060 | Collega con la 3060 | Dom 22 – Lun 23 |
| Approvazione e lancio di `C0` (`v1.0.2`) | Massimo | Appena i dati sono pronti |
| Script dell'analisi per finestre in `analysis/` (`12,750→13,750` e `17,250→18,310`, senza interpolare) | Analisi | Entro Mer 25 |
| Decisione sulle estensioni (`1. T3 → 2. Seed 1338 → 3. Studio LR`) | Gruppo | Gio 26 |
