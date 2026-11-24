# Modal Workflow & Operational Checklist — MiniPLE

Documento operativo unificato per eseguire training, harvest e migrazione dataset su **Modal Cloud** (`NVIDIA A100-SXM4-40GB`) nel rispetto di [`AGENTS.md`](../AGENTS.md), [`docs/PROTOCOL.md`](../docs/PROTOCOL.md) e [`CONTRIBUTING.md`](../CONTRIBUTING.md).

---

## 1. Infrastruttura & Storage Persistente (`miniple-workspace`)

- **Runner ufficiale:** [`scripts/modal_miniple.py`](../scripts/modal_miniple.py) (usa l'immagine CUDA `12.4.1-devel` + `torch==2.8.0+cu128`, `flash-attn==2.8.3.post1`, `liger-kernel==0.8.4`, `datasets==5.0.1`, `lm_eval@d6de8164...`).
- **Volume persistente v2:** `miniple-workspace`, montato in `/workspace`:
  - `/workspace/data/ultrafineweb_3b/` — Corpus congelato (`metadata.json` SHA256 `72b2c7cd7bffdf2010194fbcd37c95e100f7d08161a4437647b57fbf3d88c12a`, `data_fingerprint` `2d5d8bebb022b2b7b1d29259c5c4b852140409f234f2c67b5bb5ac70982d57b3`).
  - `/workspace/hashes/` — `data_hashes.txt`, `prep_env.txt`, `prepare.log`.
  - `/workspace/runs/<Run ID>/` — Checkpoint (`*.pt`), `metrics.jsonl`, `train.log`, `status`, `losses.png`/`.svg`.
  - `/workspace/artifacts/<Run ID>/` — Output di `harvest_and_evaluate_gpu`.
- **Regola `vol.commit()` / `vol.reload()`:** le scritture su Volume diventano visibili solo dopo `vol.commit()`. `scripts/modal_miniple.py` esegue commit periodici ogni 10 minuti e nel blocco `finally:` per proteggere da preemption.

---

## 2. Regola Critica Dataset & Migrazione a Costo `$0`

**Mai rigenerare `data/ultrafineweb_3b/` (`prepare_data_cpu`).** Rigenerare il dataset altera `metadata.json` / `data_fingerprint` e invalida il confronto diretto con il controllo `CD-C0-s1337` (`CE = 3.0092464610934258`).

Per trasferire il corpus congelato verso un nuovo profilo/volume Modal (`$0` GPU):

```bash
# 1. Scarica dal volume attuale (~6 GB)
modal volume get miniple-workspace /data/ultrafineweb_3b ./data/ultrafineweb_3b
modal volume get miniple-workspace /hashes ./hashes

# 2. (Sul nuovo profilo Modal) Crea il volume v2 e carica i file identici
modal volume create miniple-workspace --version=2
modal volume put miniple-workspace ./data/ultrafineweb_3b /data/ultrafineweb_3b
modal volume put miniple-workspace ./hashes /hashes

# 3. Verifica SHA256 di metadata.json (deve essere 72b2c7cd...)
sha256sum ./data/ultrafineweb_3b/metadata.json
```

---

## 3. Comandi Operativi Standard (`scripts/modal_miniple.py`)

Prima di ogni lancio GPU: albero Git pulito, tag `run/<Run ID>` creato e pushato, verifiche CPU verdi (`check_starter.py`, `verify_artifacts.py --checkpoints none`, `unittest`), e approvazione esplicita di spesa.

1. **Smoke check GPU (~1–2 min, con log salvato):**
   ```bash
   MINIPLE_GPU=A100-40GB modal run scripts/modal_miniple.py::smoke_check_gpu --git-ref main
   ```
2. **Training + Harvest automatico in un unico job (`--detach` obbligatorio):**
   ```bash
   MINIPLE_GPU=A100-40GB modal run --detach scripts/modal_miniple.py::run_and_harvest_gpu \
     --run-id <RUN_ID> --git-ref run/<RUN_ID>
   ```
3. **Download evidenze leggere dopo `vol.commit()` (mai committare `*.pt` o `*.bin`):**
   ```bash
   modal volume get miniple-workspace /runs/<RUN_ID> ./runs/<RUN_ID>
   modal volume get miniple-workspace /artifacts/<RUN_ID> ./experiments/runs/<RUN_ID>
   ```

---

## 4. Checklist Obbligatoria Post-Run (Zero Perdite)

Prima di chiudere una run, verificare che in `experiments/runs/<RUN_ID>/` siano presenti:
- `validation_bs20.json` (metrica primaria) e `validation_bs4.json` (backup)
- `evaluation.json` (4 task zero-shot completi, senza `--limit`)
- `metrics.jsonl`, `train.log` (contiene **Peak VRAM**), `losses.png`, `losses.svg`, `window_deltas.json`, `generate_samples.json`
- `checkpoint_hashes.txt` (`sha256sum` dei `*.pt`), `data_hashes.txt`, `env_freeze_*.txt`, `gpu_info_*.txt`, `git_info_*.txt`, `launch_env.json`
- Aggiornare immediatamente [`experiments/LEDGER.md`](LEDGER.md) con durata reale (`GPU-h`), costo USD da Modal billing e decisione (anche per run fallite/abortite).
- Backup dei checkpoint `*.pt` pesanti su Google Drive (`Big_Files_MiniPLE`) con i rispettivi SHA256.
