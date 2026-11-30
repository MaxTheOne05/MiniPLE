# Guida Migrazione Dataset 3B (Google Drive ↔ Nuovo Account Modal) & Lancio LR-2

> **Data aggiornamento:** 2026-11-29  
> **Riferimento piano:** [`experiments/PLAN.md`](PLAN.md) (`proposal-v2`, `LR-1` completato con **`k* = 3`**)  
> **Workflow Modal completo:** [`experiments/MODAL_WORKFLOW.md`](MODAL_WORKFLOW.md)

---

## 1. Stato attuale di Drive (`Big_Files_MiniPLE`) vs Modal (`matteologozzi`)

- **Già presente su Google Drive (`Big_Files_MiniPLE`):**
  - Checkpoint di Esperimento 1: `C0/`, `CD-C1-s1337/`, `CD-T1-s1337/`, `CD-T2-s1337/` e `README_DRIVE.md`.
- **Scaricato il 29/11/2026 dal volume `miniple-workspace` di `matteologozzi` e verificato al 100% (da caricare su Drive):**
  - **`data/ultrafineweb_3b/`** (`~6.02 GB`) — corpus congelato 3B (`data_fingerprint` `2d5d8bebb022b2b7b1d29259c5c4b852140409f234f2c67b5bb5ac70982d57b3`).
  - **`hashes/`** (`~2.8 MB`) — `data_hashes.txt`, `prep_env.txt`, `prep_git_sha.txt`, `prepare.log`.

> **Nota:** i checkpoint `*.pt` di `C0` non servono sul nuovo volume Modal per **LR-2** (`CD-LRk3-s1337`) e **LR-3** (`CD-C0-s1338`, `CD-LRk3-s1338`), perché tutte le run dello studio LR partono **da zero**.

---

## 2. Inventario File & SHA256 Verificati (`data/ultrafineweb_3b/` e `hashes/`)

Questi sono i file da caricare su Google Drive (`Big_Files_MiniPLE`) e da verificare prima di ogni upload su Modal:

| File | Dimensione | SHA256 verificato |
|---|---:|---|
| `data/ultrafineweb_3b/metadata.json` | `2,626 B` | `72b2c7cd7bffdf2010194fbcd37c95e100f7d08161a4437647b57fbf3d88c12a` |
| `data/ultrafineweb_3b/stage1_l2.bin` | `3.00 GB` | `9f00d14ab300ca87c502f5f7ac5a74b2a17c2acab62f82e9f8513501cbdde454` |
| `data/ultrafineweb_3b/decay_l2.bin` | `1.80 GB` | `138786abc20a07f3e162b815ac71029fe65dbfd07cec06ea013499b0323fe007` |
| `data/ultrafineweb_3b/decay_l3_qa.bin` | `602 MB` | `1c50faaeecd7f1b4dfbe3633c2482328336eab3125944c5cfde99382252f5b4c` |
| `data/ultrafineweb_3b/decay_l3_style.bin` | `602 MB` | `4781f76e372668310009b5f67578fb6393856212ac2853c3bf6554df4cd510de` |
| `data/ultrafineweb_3b/val_l2.bin` | `10.0 MB` | `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8` |
| `data/ultrafineweb_3b/tokenizer.json` | `3.87 MB` | `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272` |

Cartella `hashes/`:
- `hashes/data_hashes.txt` (`788 B`)
- `hashes/prep_env.txt` (`1,413 B`)
- `hashes/prep_git_sha.txt` (`51 B`)
- `hashes/prepare.log` (`2.79 MB`)

*(Non committare mai `data/` o `hashes/` nel repository Git).*

---

## 3. Istruzioni Operative per Nuovo Account Modal (Compagno)

### Passo 1 — Aggiornare il repository e fare i controlli CPU
```bash
git checkout main
git pull origin main

python3 scripts/check_starter.py
python3 scripts/verify_artifacts.py --checkpoints none
python -m unittest discover -s tests -v
```

### Passo 2 — Autenticarsi sul nuovo account Modal
Installare la CLI (`pip install modal` oppure `uv tool install modal`) e autenticarsi sul profilo del compagno:
```bash
modal setup
modal profile current
```

### Passo 3 — Scaricare da Drive e verificare gli SHA256
Scaricare da Google Drive le cartelle `ultrafineweb_3b/` (in `./data/ultrafineweb_3b/`) e `hashes/` (in `./hashes/`), poi verificare gli hash:

- **Linux / macOS:**
  ```bash
  sha256sum ./data/ultrafineweb_3b/metadata.json ./data/ultrafineweb_3b/*.bin ./data/ultrafineweb_3b/tokenizer.json
  cat ./hashes/data_hashes.txt
  ```
- **Windows PowerShell:**
  ```powershell
  Get-FileHash .\data\ultrafineweb_3b\* -Algorithm SHA256 | Format-Table Hash, Path
  Get-Content .\hashes\data_hashes.txt
  ```

### Passo 4 — Caricare il corpus 3B sul volume `miniple-workspace` (costo `$0`)
> **Regola critica:** non eseguire mai `prepare_data_cpu` per `ultrafineweb_3b`; rigenerare il corpus invalida il confronto con `CD-C0-s1337`.

```bash
# Controllare se il volume esiste già; crearlo solo se assente
modal volume list
modal volume create miniple-workspace --version=2

# Caricare dataset congelato e hash
modal volume put miniple-workspace ./data/ultrafineweb_3b /data/ultrafineweb_3b
modal volume put miniple-workspace ./hashes /hashes

# Verifica sul volume remoto
modal volume ls miniple-workspace /data/ultrafineweb_3b
modal volume ls miniple-workspace /hashes
```

### Passo 4b — Verifica del corpus caricato (prima di qualunque run)
Il primo lancio esegue `train.py --validate-data-only` sul volume (controlla metadati e riferimenti congelati), ma l'unico confronto con C0 è l'impronta: nel log di training l'evento `start` deve riportare `data_fingerprint = 2d5d8bebb022b2b7b1d29259c5c4b852140409f234f2c67b5bb5ac70982d57b3`. In più, prima del lancio, riscaricare `metadata.json` dal volume e confrontarne lo SHA256 con `72b2c7cd…`:
```bash
modal volume get miniple-workspace /data/ultrafineweb_3b/metadata.json - | sha256sum
```

### Passo 5 — Preflight GPU (`~$0.07`; facoltativo sull'account di Massimo, dove le prove brevi hanno già usato la stessa immagine GPU)
- **Linux / macOS:**
  ```bash
  MINIPLE_GPU=A100-40GB modal run scripts/modal_miniple.py::smoke_check_gpu --git-ref main
  ```
- **Windows PowerShell:**
  ```powershell
  $env:PYTHONIOENCODING = "utf-8"
  $env:MINIPLE_GPU = "A100-40GB"
  modal run scripts/modal_miniple.py::smoke_check_gpu --git-ref main
  ```

### Passo 6 — Lancio LR-2: `CD-LRk3-s1337` (stima `~$10`, `~4.4 h` su A100-40GB)
> **Prerequisito:** approvazione scritta di Massimo con budget per la singola run e albero Git pulito. Decisione e divisione dei crediti: [`PLAN.md` §3.6](PLAN.md) (LR-2 sull'account di Massimo, LR-3 su quello del collega).

1. Creare e pushare il tag della run su `main`:
   ```bash
   git tag run/CD-LRk3-s1337
   git push origin run/CD-LRk3-s1337
   ```
2. Lanciare training + harvest automatico in `--detach`:
   - **Linux / macOS:**
     ```bash
     MINIPLE_GPU=A100-40GB modal run --detach scripts/modal_miniple.py::run_and_harvest_gpu \
       --run-id CD-LRk3-s1337 --git-ref run/CD-LRk3-s1337 --trunk-run-id CD-LRk3-s1337 \
       --lr 1.8e-3 --muon-lr 2.4e-3
     ```
   - **Windows PowerShell:**
     ```powershell
     $env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"
     $env:MINIPLE_GPU = "A100-40GB"
     modal run --detach scripts/modal_miniple.py::run_and_harvest_gpu `
       --run-id CD-LRk3-s1337 --git-ref run/CD-LRk3-s1337 --trunk-run-id CD-LRk3-s1337 `
       --lr 1.8e-3 --muon-lr 2.4e-3
     ```

### Passo 7 — Post-run e decisione LR-3
1. Scaricare le evidenze leggere nel repo, **senza i `.pt`**: la cartella `/artifacts/<ID>` intera più, da `/runs/<ID>/`, solo `metrics.jsonl`, `train.log`, `status`, `prepare.log`, `losses.png`, `losses.svg` (come per le prove brevi, vedi `experiments/runs/_launch_20261128/step5_download.ps1`). `modal volume get` con una cartella esistente come destinazione ci crea dentro la cartella remota con il suo nome:
   ```bash
   modal volume get miniple-workspace /artifacts/CD-LRk3-s1337 ./experiments/runs
   for f in metrics.jsonl train.log status prepare.log losses.png losses.svg; do
     modal volume get miniple-workspace /runs/CD-LRk3-s1337/$f ./experiments/runs/CD-LRk3-s1337
   done
   ```
2. Caricare `final_l3_mix.pt` su Google Drive (`Big_Files_MiniPLE`) con il relativo SHA256 (`checkpoint_hashes.txt`).
3. Registrare tempi, costi reali (`modal billing report --resolution h --show-resources --json`) e CE finale in [`experiments/LEDGER.md`](LEDGER.md).
4. **Soglia LR-3 ([`PLAN.md` §3.4](PLAN.md#L74-L78)):** si lancia la conferma su seed `1338` (`CD-C0-s1338` + `CD-LRk3-s1338`) **solo se** `CE(CD-LRk3-s1337) ≤ 3.0067464611` (`CE(C0-s1337) − 0.0025`).
