> Piano Modal scritto dal collega (22/11, branch `first_run`). Spostato qui senza modifiche al contenuto, salvo i percorsi dello script (ora `scripts/modal_miniple.py`). Dove questo documento e `experiments/PLAN.md` differiscono, vale `experiments/PLAN.md`.

# Piano Completo di Esecuzione su Modal — MiniPLE (Aggiornato 22/11/2026)

Questo documento definisce l'architettura, le regole di conformità e la checklist operativa per eseguire **MiniPLE** su **Modal** (e/o in modalità ibrida con Runpod RTX 3090), nel pieno rispetto di `AGENTS.md`, `docs/PROTOCOL.md`, `AUDIT_RESPONSE.md`, `PLAN.md` e `REGOLE_FERREE.md`.

---

## 0. Stato Installazione Skill `modal` (Completato)

La skill ufficiale di Modal è stata installata dal repository `https://github.com/modal-labs/modal-client` (`--skill modal`) in modalità globale (`-g`) per mantenere pulito il repository Git da directory untracked locali (`.agents/` e `skills-lock.json` sono stati rimossi dal worktree dopo la verifica):

- **Percorsi installazione attivi:**
  - `~/.agents/skills/modal/SKILL.md`
  - `~/.gemini/config/skills/modal/SKILL.md`
- **Verifica CLI:** `npx -y skills ls -g` mostra `modal` associato ad Antigravity (e agli altri agent locali).
- **Documentazione ufficiale consultata:** `modal.com/docs/guide/gpu.md`, `volumes.md`, `preemption.md`, `timeouts.md`, `cuda.md`, `examples/long-training.md`, `cli/latest/run.md`, `cli/latest/volume.md`, `sdk/py/latest/Volume.md`.

---

## A. Architettura Modal e Collegamento dei Componenti

### A.1 Persistent Storage: `modal.Volume` (`miniple-workspace`)

Tutti i dati, le run e gli artefatti risiedono su un unico Volume persistente **Volumes v2** montato in `/workspace` dentro ogni container Modal:

```python
vol = modal.Volume.from_name("miniple-workspace", create_if_missing=True, version=2)
```

Struttura delle directory dentro `/workspace`:

```text
/workspace/
├── data/
│   └── ultrafineweb_3b/          # Preparato UNA SOLA VOLTA su CPU, MAI rigenerato!
│       ├── val_l2.bin            # SHA256 congelato: cd9b0e5cbf...
│       ├── tokenizer.json        # SHA256 congelato: 78025606dd...
│       ├── stage1_l2.bin
│       ├── decay_l2.bin
│       ├── decay_l3_qa.bin
│       ├── decay_l3_style.bin
│       └── metadata.json         # Determina data_fingerprint di tutte le run
├── runs/
│   ├── CD-C0-s1337/              # Trunk + controllo lineare (tag run/CD-C0-s1337 = v1.0.2)
│   │   ├── mix_start.pt          # step 9.155
│   │   ├── stage1_end.pt         # step 12.817 (punto di branch per C1, T1, T2, T3)
│   │   ├── latest.pt             # salvato ogni 1.000 step
│   │   ├── final_l3_mix.pt       # step 18.310 (2.999.910.400 token)
│   │   ├── metrics.jsonl
│   │   ├── train.log
│   │   ├── prepare.log           # solo validation --validate-data-only
│   │   ├── status
│   │   ├── losses.png
│   │   └── losses.svg
│   ├── CD-C1-s1337/              # Branch lineare (sanity check) da CD-C0-s1337/stage1_end.pt
│   ├── CD-T1-s1337/              # Branch 1-sqrt (-> 0) da CD-C0-s1337/stage1_end.pt
│   └── CD-T2-s1337/              # Branch lineare (-> 10%) da CD-C0-s1337/stage1_end.pt
├── artifacts/
│   └── <RUN_ID>/                 # Estrazione massima post-run
│       ├── checkpoint_hashes.txt # SHA256 di stage1_end.pt, final_l3_mix.pt, latest.pt
│       ├── gpu_info.txt          # nvidia-smi -q (modello, UUID, driver, mem)
│       ├── env_freeze.txt        # pip freeze completo del container GPU
│       ├── git_info.txt          # git rev-parse HEAD, tag, git status --short
│       ├── validation_bs20.json  # scripts/evaluate_loss.py --batch-size 20
│       ├── validation_bs4.json   # scripts/evaluate_loss.py --batch-size 4 (backup)
│       ├── evaluation.json       # scripts/evaluate.py sui 4 benchmark (senza --limit)
│       ├── generate_samples.json # scripts/generate.py su prompt fissi
│       └── window_deltas.json    # ΔCE su finestre 12.750->13.750 e 17.250->18.310
└── hashes/
    ├── prep_env.txt              # pip freeze dell'ambiente di preparazione dati
    ├── prepare.log               # log completo di prepare_data.py + validate-data-only
    └── data_hashes.txt           # sha256sum di metadata.json e tutti i *.bin
```

> **Regola critica Modal Volumes (`vol.commit()` / `vol.reload()`):** su Modal le scritture su Volume diventano visibili agli altri container (e al CLI `modal volume get`) **solo dopo `vol.commit()`**. I container appena avviati vedono l'ultimo stato committato; un container già attivo che voglia leggere scritture recenti di un altro container deve chiamare `vol.reload()`.

---

### A.2 Container Images (`prep_image` e `gpu_image`)

Le dipendenze rispecchiano esattamente `requirements.txt`, `scripts/install.sh` e `requirements-eval.txt` (`datasets==5.0.1`, `torch==2.8.0+cu128`, `einops==0.8.2`, `liger-kernel==0.8.4`, `flash-attn==2.8.3.post1`, `lm_eval` al commit fissato):

1. **Immagine CPU-only (`prep_image`)** — Nota: `scripts/install.sh` termina con `assert torch.cuda.is_available()` quindi **non** va eseguito su container CPU (`AUDIT_RESPONSE.md` Punto 3).
   ```python
   prep_image = (
       modal.Image.debian_slim(python_version="3.12")
       .apt_install("git")
       .pip_install_from_requirements("requirements.txt")
   )
   ```
2. **Immagine GPU (`gpu_image`)** — Usa l'immagine ufficiale NVIDIA CUDA `devel` con Python 3.12 e replica esattamente `scripts/install.sh` + `requirements-eval.txt`:
   ```python
   FLASH_ATTN_WHL = (
       "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post1/"
       "flash_attn-2.8.3.post1%2Bcu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
   )
   LM_EVAL_SPEC = (
       "lm_eval @ git+https://github.com/EleutherAI/lm-evaluation-harness.git"
       "@d6de81643928d653435c431bae19945d41d32520"
   )

   gpu_image = (
       modal.Image.from_registry(
           "nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.12"
       )
       .entrypoint([])  # rimuove banner verboso dell'immagine NVIDIA
       .apt_install("git", "tmux", "util-linux")
       .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
       .pip_install(
           "numpy>=1.26",
           "tokenizers>=0.20",
           "datasets==5.0.1",
           "tqdm>=4.66",
           "huggingface_hub>=0.24",
           "matplotlib>=3.8",
           "packaging",
           "ninja",
           "psutil",
           "einops==0.8.2",
       )
       .run_commands(
           "pip install --no-deps liger-kernel==0.8.4",
           f"pip install --no-deps '{FLASH_ATTN_WHL}'",
           f"pip install '{LM_EVAL_SPEC}'",
           "python -c 'import torch, flash_attn, lm_eval; "
           "from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss; "
           "print(torch.__version__, flash_attn.__version__)'",
       )
   )
   ```
   *(Nota: se si usa il wheel precompilato `cu12torch2.8cxx11abiTRUE` di `flash-attn`, non serve compilare da sorgente; `cuda:12.4.1-devel` è compatibile col driver CUDA 13.3 degli host GPU Modal come documentato in `modal.com/docs/guide/cuda.md`).*

---

### A.3 Component 1 — `prepare_data_cpu` (CPU-only, eseguito UNA SOLA VOLTA)

**Scopo:** preparare `/workspace/data/ultrafineweb_3b` su CPU pura senza bruciare budget GPU, bloccando fisicamente qualsiasi rigenerazione successiva per preservare `data_fingerprint` (`AUDIT_RESPONSE.md` Punto 3).

- **Specifiche Modal:** `@app.function(image=prep_image, volumes={"/workspace": vol}, cpu=8.0, memory=32768, timeout=14400)`
- **Logica di esecuzione:**
  1. **Guardia anti-rigenerazione:** controlla `Path("/workspace/data/ultrafineweb_3b/metadata.json").exists()`. Se esiste già (e non è esplicitamente passato un override di emergenza su nuovo percorso), **solleva immediatamente `RuntimeError`** e abortisce. Mai rigenerare `data/ultrafineweb_3b/`.
  2. Clona `https://github.com/MaxTheOne05/MiniPLE.git` su `/opt/MiniPLE` al tag `v1.0.2` (`ab78ea3`).
  3. Salva `pip freeze > /workspace/hashes/prep_env.txt`.
  4. Esegue con percorso **relativo** del tokenizer (obbligatorio per riproducibilità di `tokenizer.source_path` in `metadata.json`):
     ```bash
     cd /opt/MiniPLE
     python -u prepare_data.py \
       --out-dir /workspace/data/ultrafineweb_3b \
       --tokenizer-json baselines/validation/tokenizer.json \
       --validation-reference baselines/validation/val_l2.bin \
       2>&1 | tee /workspace/hashes/prepare.log
     ```
  5. Valida lo stream preparato su CPU:
     ```bash
     python -u train.py \
       --data-dir /workspace/data/ultrafineweb_3b \
       --validate-data-only \
       2>&1 | tee -a /workspace/hashes/prepare.log
     ```
  6. Calcola gli hash SHA256 e verifica i riferimenti congelati:
     ```bash
     sha256sum /workspace/data/ultrafineweb_3b/metadata.json /workspace/data/ultrafineweb_3b/*.bin \
       > /workspace/hashes/data_hashes.txt
     ```
     Controlla che `val_l2.bin` corrisponda a `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8` e `tokenizer.json` a `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272`.
  7. Nel blocco `finally:`, esegue `vol.commit()`.

---

### A.4 Component 2 — `run_training_gpu` (Training `C0` + Branch `C1, T1, T2, T3`)

**Scopo:** eseguire sia il run di controllo da zero **`C0`** (`v1.0.2`, tag `run/CD-C0-s1337`), sia i branch di cooldown **`C1, T1, T2, T3`** (su `feat/decay-shape` / tag `run/<ID>`) partendo da `/workspace/runs/CD-C0-s1337/stage1_end.pt`.

- **Specifiche Modal:** `@app.function(image=gpu_image, volumes={"/workspace": vol}, gpu=GPU_TYPE, timeout=86400)` (`timeout=86400` = 24h, massimo consentito da Modal).
- **Guardia pre-volo (nel container prima del training):**
  1. `vol.reload()` e `assert Path("/workspace/data/ultrafineweb_3b/metadata.json").exists()` — se i dati mancano, abortisce immediatamente invece di lasciare che `scripts/train.sh` li rigeneri.
  2. Checkout pulito del repository sul ref esatto:
     - **`C0`:** `git checkout v1.0.2` (o `run/CD-C0-s1337`)
     - **`C1, T1, T2, T3`:** `git checkout feat/decay-shape` (o tag `run/<ID>`)
     - Verifica `git status --short` pulito.
  3. Snapshot pre-run in `/workspace/artifacts/<RUN_ID>/`:
     - `nvidia-smi -q > /workspace/artifacts/<RUN_ID>/gpu_info.txt`
     - `pip freeze > /workspace/artifacts/<RUN_ID>/env_freeze.txt`
     - `(git rev-parse HEAD; git describe --tags --always; git status --short) > /workspace/artifacts/<RUN_ID>/git_info.txt`
- **Invocazione tramite `scripts/train.sh`:**
  Impostando `PYTHON="$(which python3)"` (poiché le librerie nel container sono installate nel Python di sistema anziché in `.venv/`), `DATA_DIR="/workspace/data/ultrafineweb_3b"`, `OUT_DIR="/workspace/runs/<RUN_ID>"`, `GPU_ID="0"`:
  - **Per `C0` (`CD-C0-s1337` su `v1.0.2`):**
    ```bash
    PYTHON="$(which python3)" GPU_ID=0 \
    DATA_DIR=/workspace/data/ultrafineweb_3b \
    OUT_DIR=/workspace/runs/CD-C0-s1337 \
    bash scripts/train.sh
    ```
    *(Esegue con i parametri congelati di `v1.0.2`: `STAGE1_TOKENS=2100000000`, `DECAY_TOKENS=900000000`, `MIX_START_TOKENS=1500000000`, `WARMUP_TOKENS=10000000`, `--micro-batch 20 --grad-accum 4 --seq-len 2048 --lr 6e-4 --muon-lr 8e-4 --attn flash --loss-backend liger --dtype bf16 --sampled-softmax pr360 --full-softmax-at-decay --compile --compile-mode max-autotune-no-cudagraphs --log-interval 10 --eval-interval 250 --eval-sequences 128 --save-interval 1000 --seed 1337`).*
  - **Per i branch `C1, T1, T2, T3` (su `feat/decay-shape`, `OUT_DIR` dedicata e nuova):**
    - `C1` (controllo lineare da `stage1_end.pt`): `DECAY_SHAPE=linear DECAY_FLOOR=0.0`
    - `T1` (`1-sqrt` fino a 0): `DECAY_SHAPE=1-sqrt DECAY_FLOOR=0.0`
    - `T2` (lineare fino al 10%): `DECAY_SHAPE=linear DECAY_FLOOR=0.1`
    - `T3` (condizionale `1-sqrt` fino al 10%): `DECAY_SHAPE=1-sqrt DECAY_FLOOR=0.1`
    ```bash
    PYTHON="$(which python3)" GPU_ID=0 \
    DATA_DIR=/workspace/data/ultrafineweb_3b \
    OUT_DIR=/workspace/runs/<RUN_ID> \
    LR=6e-4 MUON_LR=8e-4 WEIGHT_DECAY=0.1 \
    DECAY_SHAPE=<SHAPE> DECAY_FLOOR=<FLOOR> SEED=1337 \
    bash scripts/train.sh --resume /workspace/runs/CD-C0-s1337/stage1_end.pt
    ```
  - **In caso di ripresa dopo interruzione (`latest.pt`):**
    Stessa `OUT_DIR`, passando `--resume /workspace/runs/<RUN_ID>/latest.pt` (e contabilizzando i token rigiocati secondo `docs/PROTOCOL.md` e `PLAN.md`).
- **Protezione Anti-Preemption (`vol.commit()` periodico + `try/finally`):**
  Poiché le GPU su Modal sono preemptible e una run completa dura ~11h (`C0`) o ~3.7h (`C1/T1/T2`), il wrapper Python avvia un **thread daemon** che chiama `vol.commit()` ogni `600` secondi (10 minuti), più una chiamata `vol.commit()` garantita nel blocco `finally:` (e su `SIGTERM`/`SIGINT` se ricevuti). In questo modo, anche se il container viene interrotto improvvisamente, `latest.pt`, `stage1_end.pt`, `metrics.jsonl` e `train.log` restano salvati sul Volume.

---

### A.5 Component 3 — `harvest_and_evaluate_gpu` (Estrazione Massima Post-Run)

**Scopo:** eseguire in automatico subito dopo il termine di ogni run tutta la raccolta di evidenze richiesta da `REGOLE_FERREE.md` e `AUDIT_RESPONSE.md`, prima che qualsiasi file possa essere perso.

- **Specifiche Modal:** `@app.function(image=gpu_image, volumes={"/workspace": vol}, gpu=GPU_TYPE, timeout=14400)`
- **Pipeline automatica su `/workspace/runs/<RUN_ID>/`:**
  1. `vol.reload()` e verifica presenza di `final_l3_mix.pt` e `metrics.jsonl`.
  2. **Hash SHA256 dei checkpoint:** calcola `sha256sum` per `final_l3_mix.pt` e, se presenti, `stage1_end.pt`, `mix_start.pt`, `latest.pt` → `/workspace/artifacts/<RUN_ID>/checkpoint_hashes.txt`.
  3. **Ambiente e Hardware:** cattura `nvidia-smi -q` → `gpu_info.txt`, `pip freeze` → `env_freeze.txt`, `git rev-parse HEAD` + tag → `git_info.txt`.
  4. **Valutazione CE congelata (`scripts/evaluate_loss.py`):**
     - `--batch-size 20` (coerente con la geometria del trainer, `AUDIT_RESPONSE.md` Punto 5):
       ```bash
       python -u scripts/evaluate_loss.py \
         --checkpoint /workspace/runs/<RUN_ID>/final_l3_mix.pt \
         --data-dir /workspace/data/ultrafineweb_3b \
         --batch-size 20 \
         --out /workspace/artifacts/<RUN_ID>/validation_bs20.json
       ```
     - Backup `--batch-size 4`:
       ```bash
       python -u scripts/evaluate_loss.py \
         --checkpoint /workspace/runs/<RUN_ID>/final_l3_mix.pt \
         --data-dir /workspace/data/ultrafineweb_3b \
         --batch-size 4 \
         --out /workspace/artifacts/<RUN_ID>/validation_bs4.json
       ```
     *(Nota: ai fini della **metrica primaria**, `AUDIT_RESPONSE.md` richiede che tutti i checkpoint finali `C0, C1, T1, T2, ...` siano valutati sulla **stessa macchina** e con lo **stesso `--batch-size`**).*
  5. **4-Task Zero-Shot Benchmark (`scripts/evaluate.py`, SENZA `--limit`):**
     ```bash
     python -u scripts/evaluate.py \
       --checkpoint /workspace/runs/<RUN_ID>/final_l3_mix.pt \
       --data-dir /workspace/data/ultrafineweb_3b \
       --batch-size 16 \
       --out /workspace/artifacts/<RUN_ID>/evaluation.json
     ```
     *(Copre `hellaswag`, `piqa`, `arc_easy`, `arc_challenge` completi con i dataset pinned nel codice).*
  6. **Generazione qualitativa (`scripts/generate.py`):**
     Esegue 3 prompt fissi (es. enciclopedico, ragionamento/QA, codice/istruzioni) con `--seed 1337 --max-new-tokens 128` e salva l'output JSON aggregato in `/workspace/artifacts/<RUN_ID>/generate_samples.json`.
  7. **Analisi ΔCE per finestre (`AUDIT_RESPONSE.md` Punto 1):**
     Legge `/workspace/runs/<RUN_ID>/metrics.jsonl`, estrae solo gli eventi `"event": "validation"` ai punti programmati (`12750`, `13750`, `17250`, `18310`, senza interpolazioni) e calcola:
     - $\Delta\text{CE}_{\text{early}} = \text{CE}(13750) - \text{CE}(12750)$
     - $\Delta\text{CE}_{\text{tail}} = \text{CE}(18310) - \text{CE}(17250)$
     Salva in `/workspace/artifacts/<RUN_ID>/window_deltas.json` (per i branch che partono allo step `12817`, usa `12750` dal trunk `CD-C0-s1337/metrics.jsonl` se `metrics.jsonl` del branch contiene solo gli step `>= 12818`).
  8. **Grafici (`loss_plots.py`):**
     `python loss_plots.py /workspace/runs/<RUN_ID>` → genera `losses.png` e `losses.svg` dentro `/workspace/runs/<RUN_ID>/`.
  9. **Salvataggio finale:** copia una copia di `artifacts/<RUN_ID>/*` anche in `/workspace/runs/<RUN_ID>/harvest/` e chiama `vol.commit()` nel `finally:`.

---

### A.6 Script Pronto all'Uso: `scripts/modal_miniple.py`

> **Nota importante (repo privata e tag `run/*`):** `https://github.com/MaxTheOne05/MiniPLE.git` è una repo **privata** (`HTTP 404` senza credenziali) e il tag `run/CD-C0-s1337` non è ancora su `origin`. Lo script pronto all'uso **`scripts/modal_miniple.py`** (già creato e testato localmente con `modal 1.6.4`) risolve il problema montando il repository Git locale tramite `modal.Image.add_local_dir(...)` (escludendo `.idea/`, `runs/`, `data/`, `.venv*` e mantenendo `.git/`): in questo modo ogni container effettua il checkout pulito locale di `v1.0.2` (`ab78ea3`) o `origin/feat/decay-shape` (`e8e25ea`) **senza mai inserire token GitHub** nel codice o nei log.
>
> Inoltre `scripts/modal_miniple.py` include:
> - `MINIPLE_GPU` configurabile da env var (default `"A100-40GB"`, modificabile es. in `"A10G"` o `"L4"`);
> - `smoke_check_gpu`: test rapido (~1–2 min) direttamente su Modal (sostituisce il check sulla 3060 locale: verifica GPU, `torch`, `flash_attn`, `liger_kernel`, `datasets==5.0.1`, unit test e `scripts/check_cooldown_branch.py --gpu`);
> - `run_and_harvest_gpu`: esegue training + estrazione massima (`harvest_and_evaluate_gpu`) in sequenza nello stesso container, oltre al thread daemon `vol.commit()` ogni 10 minuti.

Blueprint concettuale originale di riferimento:

```python
import json
import os
import subprocess
import threading
from pathlib import Path
import modal

APP_NAME = "miniple-runner"
VOLUME_NAME = "miniple-workspace"
REPO_URL = "https://github.com/MaxTheOne05/MiniPLE.git"
REPO_DIR = Path("/opt/MiniPLE")
WORKSPACE = Path("/workspace")
DATA_DIR = WORKSPACE / "data" / "ultrafineweb_3b"

VAL_SHA256 = "cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8"
TOK_SHA256 = "78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272"

# Scegliere la GPU (vedi Sezione B per la nota di protocollo RTX 3090 vs A10G/L4)
GPU_TYPE = "A10G"

vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
app = modal.App(APP_NAME)

prep_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch>=2.5", "numpy>=1.26", "tokenizers>=0.20",
                 "datasets==5.0.1", "tqdm>=4.66", "huggingface_hub>=0.24", "matplotlib>=3.8")
)

FLASH_ATTN_WHL = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post1/"
    "flash_attn-2.8.3.post1%2Bcu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
)
LM_EVAL_SPEC = (
    "lm_eval @ git+https://github.com/EleutherAI/lm-evaluation-harness.git"
    "@d6de81643928d653435c431bae19945d41d32520"
)

gpu_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .apt_install("git", "tmux", "util-linux")
    .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install(
        "numpy>=1.26", "tokenizers>=0.20", "datasets==5.0.1",
        "tqdm>=4.66", "huggingface_hub>=0.24", "matplotlib>=3.8",
        "packaging", "ninja", "psutil", "einops==0.8.2",
    )
    .run_commands(
        "pip install --no-deps liger-kernel==0.8.4",
        f"pip install --no-deps '{FLASH_ATTN_WHL}'",
        f"pip install '{LM_EVAL_SPEC}'",
    )
)


def _checkout_repo(ref: str) -> None:
    if REPO_DIR.exists():
        subprocess.run(["rm", "-rf", str(REPO_DIR)], check=True)
    subprocess.run(["git", "clone", REPO_URL, str(REPO_DIR)], check=True)
    subprocess.run(["git", "checkout", ref], cwd=REPO_DIR, check=True)
    status = subprocess.check_output(["git", "status", "--short"], cwd=REPO_DIR, text=True)
    assert status.strip() == "", f"Working tree non pulito: {status}"


def _run_shell(cmd: str, cwd: Path = REPO_DIR, env: dict | None = None) -> None:
    merged = os.environ.copy()
    if env:
        merged.update(env)
    subprocess.run(["bash", "-euo", "pipefail", "-c", cmd], cwd=cwd, env=merged, check=True)


@app.function(image=prep_image, volumes={str(WORKSPACE): vol}, cpu=8.0, memory=32768, timeout=14400)
def prepare_data_cpu(git_ref: str = "v1.0.2") -> None:
    vol.reload()
    if (DATA_DIR / "metadata.json").exists():
        raise RuntimeError(
            f"BLOCCO PROTOCOLLO: {DATA_DIR / 'metadata.json'} esiste già! "
            "Non rigenerare i dati per non alterare data_fingerprint."
        )
    hashes_dir = WORKSPACE / "hashes"
    hashes_dir.mkdir(parents=True, exist_ok=True)
    try:
        _checkout_repo(git_ref)
        _run_shell(f"pip freeze > {hashes_dir}/prep_env.txt")
        _run_shell(
            f"python -u prepare_data.py --out-dir {DATA_DIR} "
            f"--tokenizer-json baselines/validation/tokenizer.json "
            f"--validation-reference baselines/validation/val_l2.bin "
            f"2>&1 | tee {hashes_dir}/prepare.log"
        )
        _run_shell(
            f"python -u train.py --data-dir {DATA_DIR} --validate-data-only "
            f"2>&1 | tee -a {hashes_dir}/prepare.log"
        )
        _run_shell(
            f"sha256sum {DATA_DIR}/metadata.json {DATA_DIR}/*.bin > {hashes_dir}/data_hashes.txt"
        )
        hashes_txt = (hashes_dir / "data_hashes.txt").read_text()
        assert VAL_SHA256 in hashes_txt, "SHA256 val_l2.bin non corrispondente!"
        assert TOK_SHA256 in (
            subprocess.check_output(["sha256sum", str(DATA_DIR / "tokenizer.json")], text=True)
        ), "SHA256 tokenizer.json non corrispondente!"
        print("DATA PREP COMPLETA E VERIFICATA:\n" + hashes_txt)
    finally:
        vol.commit()


@app.function(image=gpu_image, volumes={str(WORKSPACE): vol}, gpu=GPU_TYPE, timeout=86400)
def run_training_gpu(
    run_id: str,
    git_ref: str,
    resume_checkpoint: str = "",
    decay_shape: str = "linear",
    decay_floor: str = "0.0",
    seed: str = "1337",
    lr: str = "6e-4",
    muon_lr: str = "8e-4",
    weight_decay: str = "0.1",
) -> None:
    vol.reload()
    if not (DATA_DIR / "metadata.json").exists():
        raise RuntimeError(f"Manca {DATA_DIR / 'metadata.json'}. Eseguire prima prepare_data_cpu!")

    out_dir = WORKSPACE / "runs" / run_id
    art_dir = WORKSPACE / "artifacts" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    stop_event = threading.Event()

    def _periodic_commit():
        while not stop_event.wait(600):
            try:
                vol.commit()
            except Exception as exc:
                print(f"[warn] periodic vol.commit() failed: {exc}")

    committer = threading.Thread(target=_periodic_commit, daemon=True)
    committer.start()

    try:
        _checkout_repo(git_ref)
        _run_shell(f"nvidia-smi -q > {art_dir}/gpu_info.txt")
        _run_shell(f"pip freeze > {art_dir}/env_freeze.txt")
        _run_shell(
            f"(git rev-parse HEAD; git describe --tags --always; git status --short) > {art_dir}/git_info.txt"
        )

        env = {
            "PYTHON": subprocess.check_output(["which", "python3"], text=True).strip(),
            "GPU_ID": "0",
            "DATA_DIR": str(DATA_DIR),
            "OUT_DIR": str(out_dir),
            "LR": lr,
            "MUON_LR": muon_lr,
            "WEIGHT_DECAY": weight_decay,
            "DECAY_SHAPE": decay_shape,
            "DECAY_FLOOR": decay_floor,
            "SEED": seed,
        }
        resume_arg = f"--resume {resume_checkpoint}" if resume_checkpoint else ""
        _run_shell(f"bash scripts/train.sh {resume_arg}", env=env)
    finally:
        stop_event.set()
        committer.join(timeout=10)
        vol.commit()


@app.function(image=gpu_image, volumes={str(WORKSPACE): vol}, gpu=GPU_TYPE, timeout=14400)
def harvest_and_evaluate_gpu(
    run_id: str,
    git_ref: str = "v1.0.2",
    trunk_run_id: str = "CD-C0-s1337",
) -> None:
    vol.reload()
    out_dir = WORKSPACE / "runs" / run_id
    art_dir = WORKSPACE / "artifacts" / run_id
    art_dir.mkdir(parents=True, exist_ok=True)
    final_ckpt = out_dir / "final_l3_mix.pt"
    if not final_ckpt.exists():
        raise FileNotFoundError(f"Checkpoint finale assente: {final_ckpt}")

    try:
        _checkout_repo(git_ref)
        _run_shell(f"nvidia-smi -q > {art_dir}/gpu_info.txt")
        _run_shell(f"pip freeze > {art_dir}/env_freeze.txt")
        _run_shell(
            f"(git rev-parse HEAD; git describe --tags --always) > {art_dir}/git_info.txt"
        )
        _run_shell(
            f"sha256sum {out_dir}/*.pt > {art_dir}/checkpoint_hashes.txt"
        )
        # Valutazione CE congelata (bs=20 e backup bs=4)
        _run_shell(
            f"python -u scripts/evaluate_loss.py --checkpoint {final_ckpt} "
            f"--data-dir {DATA_DIR} --batch-size 20 --out {art_dir}/validation_bs20.json"
        )
        _run_shell(
            f"python -u scripts/evaluate_loss.py --checkpoint {final_ckpt} "
            f"--data-dir {DATA_DIR} --batch-size 4 --out {art_dir}/validation_bs4.json"
        )
        # 4-task zero-shot completi (NO --limit!)
        _run_shell(
            f"python -u scripts/evaluate.py --checkpoint {final_ckpt} "
            f"--data-dir {DATA_DIR} --batch-size 16 --out {art_dir}/evaluation.json"
        )
        # Generazione qualitativa
        prompts = [
            "The primary advantage of learning rate warmup in large language models is",
            "Question: Why does water expand when it freezes? Answer:",
            "def binary_search(arr, target):\n",
        ]
        samples = []
        for idx, p in enumerate(prompts):
            raw = subprocess.check_output(
                [
                    "python", "-u", "scripts/generate.py",
                    "--checkpoint", str(final_ckpt),
                    "--data-dir", str(DATA_DIR),
                    "--prompt", p,
                    "--max-new-tokens", "128",
                    "--seed", "1337",
                ],
                cwd=REPO_DIR, text=True,
            )
            samples.append({"prompt_index": idx, "output": json.loads(raw)})
        (art_dir / "generate_samples.json").write_text(json.dumps(samples, indent=2) + "\n")

        # Plot curve
        _run_shell(f"python loss_plots.py {out_dir}")

        # Analisi finestre (solo punti programmati, senza interpolazione)
        val_map = {}
        trunk_metrics = WORKSPACE / "runs" / trunk_run_id / "metrics.jsonl"
        if trunk_metrics.exists() and run_id != trunk_run_id:
            for line in trunk_metrics.read_text().splitlines():
                row = json.loads(line)
                if row.get("event") == "validation" and row["step"] <= 12817:
                    val_map[row["step"]] = row["loss"]
        for line in (out_dir / "metrics.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row.get("event") == "validation":
                val_map[row["step"]] = row["loss"]

        deltas = {
            "run_id": run_id,
            "ce_12750": val_map.get(12750),
            "ce_13750": val_map.get(13750),
            "delta_early_12750_to_13750": (
                val_map[13750] - val_map[12750]
                if 12750 in val_map and 13750 in val_map else None
            ),
            "ce_17250": val_map.get(17250),
            "ce_18310": val_map.get(18310),
            "delta_tail_17250_to_18310": (
                val_map[18310] - val_map[17250]
                if 17250 in val_map and 18310 in val_map else None
            ),
        }
        (art_dir / "window_deltas.json").write_text(json.dumps(deltas, indent=2) + "\n")

        # Copia di sicurezza anche dentro runs/<RUN_ID>/harvest/
        _run_shell(f"mkdir -p {out_dir}/harvest && cp -r {art_dir}/* {out_dir}/harvest/")
    finally:
        vol.commit()
```

---

## B. Nota Critica di Protocollo sulle GPU di Modal (`RTX 3090` vs `A10G` / `L4` / `A100`)

`docs/PROTOCOL.md` (riga 13) stabilisce:
> *"Use one allocated RTX 3090. Report CPU/RAM/storage and any preprocessing/teacher compute separately. Do not combine multiple GPUs and divide wall time to simulate one GPU."*

Modal Cloud **non fornisce GPU consumer RTX 3090**, ma offre GPU datacenter (`T4`, `L4` 24 GB, `A10` / `A10G` 24 GB, `L40S` 48 GB, `A100-40GB`, `A100-80GB`, `RTX-PRO-6000`, `H100`, `H200`, `B200`, `B300`). Questo comporta **due possibili modalità operative legittime**, da scegliere esplicitamente prima di avviare `C0`:

1. **Opzione 1 — Tutto su Modal con GPU 24 GB (`A10G` o `L4`), previa verifica/disclosure col docente:**
   - **Quando usarla:** per validazione tecnica rapida (`scripts/check_cooldown_branch.py --gpu`, smoke test di memoria/kernel), per pilot brevi, **oppure** per l'intera Track A (`C0, C1, T1, T2`) se il docente approva l'uso di una singola GPU datacenter da 24 GB al posto della `RTX 3090`.
   - **Vincolo scientifico:** tutte le run confrontate (`C0`, `C1`, `T1`, `T2`, ed eventuale `T3`) **devono** girare esattamente sulla **stessa GPU** (es. tutte `gpu="A10G"` oppure tutte `gpu="L4"`). Poiché Track A confronta la **Cross-Entropy a parità di token** (`2.999.910.400` token) e non fa claim di speed-up (Track C), la metrica resta controllata — ma la sostituzione della `RTX 3090` con `A10G`/`L4` va **dichiarata esplicitamente** nel report e in `experiments/LEDGER.md` (attenzione anche ai tempi di esecuzione: su `L4`/`A10G` il throughput BF16 può differire rispetto alla `RTX 3090`, quindi un eventuale sforamento oltre le ~11h va monitorato, restando comunque entro il cap Modal di 24h = `86400s`).
2. **Opzione 2 — Workflow Ibrido: Runpod Secure Cloud `RTX 3090` (per conformità stretta a `PROTOCOL.md:13`) + Modal per CPU Prep / Test Rapidi / Eval:**
   - **Quando usarla:** se si vuole rispettare alla lettera *"one allocated RTX 3090"* di `docs/PROTOCOL.md:13` e la decisione in `AUDIT_RESPONSE.md` Punto 3.
   - **Come si integrano:**
     - Si possono preparare i dati **una sola volta** su CPU (su pod CPU Runpod *oppure* su Modal `prepare_data_cpu`, trasferendo poi la cartella `ultrafineweb_3b/` bit-per-bit intatta sul volume Runpod senza mai rigenerarla).
     - Si eseguono `C0, C1, T1, T2` su **Runpod Secure Cloud RTX 3090** usando lo **stesso identico workflow di estrazione massima post-run** (`REGOLE_FERREE.md`: SHA256, `nvidia-smi -q`, `pip freeze`, `evaluate_loss.py`, `evaluate.py`, `generate.py`, `loss_plots.py`, `window_deltas.json`).
     - Si può usare Modal GPU (`A10G`/`L4`) per verificare velocemente `scripts/check_cooldown_branch.py --gpu` in pochi minuti prima di affittare la 3090, o per valutare checkpoint caricati sul Volume (ricordando però che per `AUDIT_RESPONSE.md` Punto 5 la **CE primaria** di tutti i checkpoint finali va calcolata su **un'unica macchina** con lo stesso `--batch-size`).

---

## C. Cosa Devi Fare Tu (Checklist Operativa Passo-Passo per Massimo)

Segui questi passaggi nell'ordine esatto. **Nessuna run GPU lunga va avviata senza la tua approvazione esplicita di spesa e scelta GPU.**

1. **Installare e autenticare Modal CLI in locale:**
   ```bash
   pip install modal   # oppure: uv tool install modal
   modal setup         # apre il browser, autentica l'account e salva ~/.modal.toml
   modal --version     # verifica installazione funzionante
   ```
   *(Assicurati di avere un metodo di pagamento valido collegato su Modal: Modal lo richiede per usare le GPU).*

2. **Verificare la skill `modal` installata:**
   ```bash
   npx -y skills ls -g
   ```
   Deve elencare `modal` in `~/.agents/skills/modal`.

3. **Creare il Volume persistente v2 su Modal (una sola volta):**
   ```bash
   modal volume create miniple-workspace --version=2
   modal volume list
   ```

4. **Eseguire le verifiche CPU preliminari locali (costo 0 $):**
   ```bash
   python3 scripts/check_starter.py
   python3 scripts/verify_artifacts.py --checkpoints none
   python -m unittest discover -s tests -v
   ```
   *(Opzionale prima di `C0`: lanciare un micro-test GPU da ~2 minuti su Modal di `scripts/check_cooldown_branch.py --gpu` su `origin/feat/decay-shape` per verificare `torch 2.8`, `flash-attn` e `liger-kernel` sull'immagine prima di pagare 11 ore).*

5. **Step 1 — Lanciare la preparazione dati su CPU pura (UNA SOLA VOLTA):**
   ```bash
   modal run --detach modal_miniple.py::prepare_data_cpu --git-ref v1.0.2
   ```
   Al termine, scaricare e controllare subito log e hash:
   ```bash
   modal volume get miniple-workspace /hashes/data_hashes.txt ./data_hashes.txt
   modal volume get miniple-workspace /hashes/prep_env.txt ./prep_env.txt
   modal volume get miniple-workspace /hashes/prepare.log ./prepare.log
   cat data_hashes.txt
   ```
   Verifica che `val_l2.bin` sia `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8`. **Da questo momento non rigenerare mai più `/workspace/data/ultrafineweb_3b/`.**

6. **Decidere e confermare l'approvazione GPU per `C0` (Opzione 1 Modal `A10G`/`L4` vs Opzione 2 Runpod `RTX 3090`):**
   - Verificare prima sulla repo che il tag `run/CD-C0-s1337` punti a `v1.0.2` (`ab78ea3`).
   - Se si procede su Modal (`--detach` obbligatorio per non interrompere la run se il PC locale si spegne o perde la connessione!):
     ```bash
     modal run --detach modal_miniple.py::run_training_gpu \
       --run-id CD-C0-s1337 \
       --git-ref run/CD-C0-s1337
     ```
   - Monitorare l'app dalla dashboard web Modal oppure via CLI (`modal app list`, `modal app logs <APP_ID>`).

7. **Step 2 — Estrazione Massima e download di `C0` (`CD-C0-s1337`):**
   Appena `C0` termina (stato `complete` in `/workspace/runs/CD-C0-s1337/status`), lanciare l'harvester automatico:
   ```bash
   modal run --detach modal_miniple.py::harvest_and_evaluate_gpu \
     --run-id CD-C0-s1337 \
     --git-ref run/CD-C0-s1337
   ```
   Poi scaricare l'intero bundle in locale prima di lanciare altri esperimenti:
   ```bash
   mkdir -p runs/CD-C0-s1337 artifacts/CD-C0-s1337
   modal volume get miniple-workspace /runs/CD-C0-s1337 ./runs/CD-C0-s1337
   modal volume get miniple-workspace /artifacts/CD-C0-s1337 ./artifacts/CD-C0-s1337
   ```
   Registrare comando, SHA256 di `stage1_end.pt` e `final_l3_mix.pt`, ore GPU e metriche in `experiments/LEDGER.md`.

8. **Step 3 — Lanciare i branch `C1, T1, T2` (su PR #2 / `feat/decay-shape`, tag `run/<ID>`):**
   Dopo aver taggato `proposal-v1` prima di leggere i risultati dei branch, lanciare un branch alla volta (o in parallelo su container GPU indipendenti, purché sullo stesso tipo di GPU, perché leggono in sola lettura `CD-C0-s1337/stage1_end.pt` e scrivono in `OUT_DIR` distinte):
   - **`C1`** (`CD-C1-s1337`): `--decay-shape linear --decay-floor 0.0`
   - **`T1`** (`CD-T1-s1337`): `--decay-shape 1-sqrt --decay-floor 0.0`
   - **`T2`** (`CD-T2-s1337`): `--decay-shape linear --decay-floor 0.1`
   Eseguire `harvest_and_evaluate_gpu` + `modal volume get` per ciascun branch, e ricalcolare infine la **CE primaria** di tutti i `final_l3_mix.pt` su un'unica macchina con lo stesso `--batch-size` (`20` oppure `4` per tutti). **Non eliminare il Volume `miniple-workspace` fino alla consegna finale del progetto.**
