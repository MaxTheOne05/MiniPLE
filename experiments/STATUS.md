# Stato del progetto MiniPLE – traccia A

Aggiornato: martedì 24/11/2026 — **Experiment 1 chiuso** (*preliminary*, seed `1337`)

## Fatto

### Chiusura Experiment 1 (`CD-C0/C1/T1/T2-s1337`, 24/11)
- **Report consolidato:** [`docs/experiments/EXP01_CURVE_SHAPE_REPORT.md`](../docs/experiments/EXP01_CURVE_SHAPE_REPORT.md) (evidenze in `experiments/runs/` e costi in `experiments/LEDGER.md`).
- **Preflight GPU verificato (`SMOKE-gpu-2`, 23/11):** eseguito su `main` (`11094bd`, `NVIDIA A100-SXM4-40GB`, `GPU-117e3e4f-13c7-01e2-dfbd-a08fcc558ab0`, `0.031 GPU-h`, `$0.0675`): `check_starter.py` PASS, `verify_artifacts.py --checkpoints none` PASS, `46/46` unit test OK, `check_cooldown_branch.py --gpu` PASS (`|ΔCE| = 0.000e+00`, `max |Δweight| = 0.000e+00`), log in `experiments/runs/SMOKE-gpu-2/smoke_check.log`.
- **Risultati finali (`evaluate_loss.py --batch-size 20`, protocollo congelato `128×2048`):**
  - `CD-C0-s1337` (`linear -> 0.0` da step `0`): **CE `3.0092464610934258`** (`PPL 20.272118`, `4.43 GPU-h`, `$9.68`, peak `19.25 GiB`).
  - `CD-C1-s1337` (`linear -> 0.0` da `stage1_end.pt`): **CE `3.0093361139297485`** (`+0.000090` nats vs `C0`, `1.56 GPU-h`, `$3.40`, peak `19.24 GiB`). Fissa il rumore BF16 di resume **`ε = 0.0000896528` nats** (`3ε = 0.000269`) e conferma la soglia **`δ = max(0.005, 3ε) = 0.005` nats**.
  - `CD-T1-s1337` (`1-sqrt -> 0.0` da `stage1_end.pt`): **CE `3.0078456923365593`** (**`-0.001401` nats** vs `C0`, `~15.62× ε`, `1.58 GPU-h`, `$3.45`, peak `19.24 GiB`). Accelera i primi `1,000` step (`-0.083744` vs `-0.054030` di `C0`), rallenta nella coda (`-0.011368` vs `-0.022021`), chiude leggermente meglio di `C0` e dello storico 3B (`3.008161`) ma **sotto `δ = 0.005`**: esito reale rispetto a `ε`, **inconcludente rispetto a `δ`**.
  - `CD-T2-s1337` (`linear -> 0.1` da `stage1_end.pt`): **CE `3.0134017392992973`** (**`+0.004155` nats** vs `C0`, `~46.35× ε`, `1.56 GPU-h`, `$3.41`, peak `19.24 GiB`). Peggiora significativamente la CE finale, confermando **H2** (decadere fino a `0.0` è essenziale).
  - Benchmark zero-shot 4-task (`evaluation.json`, senza `--limit`): tutte le differenze tra `C0`, `C1`, `T1` e `T2` restano entro `1` errore standard.
- **Estensioni non eseguite (Experiment 1 chiuso):** `CD-T3-s1337` (`1-sqrt -> 0.1`) e repliche multi-seed (`1338`, `1339`) non eseguite per assenza di segnale > `δ` su `T1` e per preservare il budget residuo; il risultato resta qualificato come *preliminary*.
- **Budget & Riuso:** totale Experiment 1 in `experiments/LEDGER.md` = `9.19 GPU-h` (`$20.0494`) + `14.91 CPU-h` (`$1.1780`) + storage (`$0.0994`) = `$21.3292` metered (`$0.00` net billed dopo crediti Modal). Il corpus congelato (`metadata.json` SHA256 `72b2c7cd...`, `data_fingerprint` `2d5d8beb...`) e `CD-C0-s1337` (`3.0092464610934258`) restano riutilizzabili a costo `$0` per Experiment 2 (`docs/ROADMAP_NEXT_STEPS.md`).

### Analisi (verificata sul codice v1.0.2 e sui log storici)
- Letti `AGENTS.md`, `docs/PROTOCOL.md`, `docs/TRACKS.md` (A), `docs/BASELINE.md`, `docs/DELIVERABLES.md`, `docs/SETUP.md`, `train.py`, `muon.py`, `scripts/train.sh`.
- `check_starter.py` e `verify_artifacts.py --checkpoints none`: **PASS** (CPU, nessun download).
- Correzioni rispetto alle ipotesi iniziali:
  - Il mini-corpus **150M/50M/100M non è valido**: i cicli del mix non si chiudono. Si usa **140M/60M/100M**, con le stesse proporzioni della run completa (70/30/50%).
  - `train.sh` accetta solo `--resume`: per cambiare LR, weight decay o cooldown va modificato il launcher.
  - Muon applica w ← w·(1 − lr·wd): alzare l'LR alza anche il weight decay effettivo. Da qui l'ablation con lr·wd costante.
  - Branch del cooldown da `stage1_end.pt`: **verificato** (PR #2, `scripts/check_cooldown_branch.py`, CPU fp32, modello reale da 146,5M su token sintetici). Run di controllo fatta con il `train.py` della v1.0.2 invariato, come sarà C0. Risultati:
    - un branch lineare dallo `stage1_end.pt` riproduce il controllo esattamente: |ΔCE| = 0 e pesi identici;
    - un branch 1−√ viene accettato da tutti i controlli e l'LR registrato segue 1−√ dal primo update del cooldown;
    - cambiare il cooldown a metà viene rifiutato (controllo nuovo);
    - un LR di picco diverso viene ancora rifiutato (dal controllo sullo stato dell'ottimizzatore Muon).
    - Su GPU (`--gpu`: bf16, FlashAttention, Liger) il collega l'ha eseguita sull'A100 il 22/11 riportando |ΔCE| = 0, ma il log non è stato salvato: va ripetuta con log prima dei branch.
  - Tempi dal log storico: ~7,3 h fino a `stage1_end.pt` + ~3,6 h di cooldown (il cooldown è più lento per step: softmax completa).
  - Errore standard dei benchmark storici: 0,5–1,3 punti. Differenze più piccole non sono risolvibili.
- Citazioni verificate (abstract): Hägele et al. 2024 (1−√ meglio di lineare), Bergsma et al. 2025 (decadimento lineare a 0), Bjorck et al. 2025 (LR ottimale cala con l'orizzonte), Wang & Aitchison 2025 (weight decay come media mobile esponenziale).

### Scoperte durante l'implementazione e i test (21/11)
- **Le varianti di LR non possono partire da un checkpoint.** Il resume le blocca già al caricamento dello stato di Muon (`Muon checkpoint mismatch for initial_lr`), prima del controllo sullo schedule. Confermato con un test: lo studio LR richiede run complete da ~11 h ciascuna.
- **Il resume è deterministico bit per bit su CPU fp32.** RNG, stato dei loader e ottimizzatore vengono ripristinati senza differenze. Quindi sulla GPU ogni differenza tra C0 e C1 viene dal non-determinismo numerico di bf16 e dei kernel, cioè proprio ciò che ε deve misurare.
- **`check_starter.py` estrae `parse_args()` da sola.** Dentro quella funzione non si possono usare costanti definite altrove in `train.py`, altrimenti il controllo fallisce.
- **Con token sintetici la CE resta ~10,47**, vicina a ln(32768) ≈ 10,40, cioè quella di un modello che non sa niente. Lo script di verifica controlla solo uguaglianze e accettazione, non la qualità.
- **Ambiente dei test:** PyTorch 2.8.0 (da PyPI) su CPU, Python 3.13. Unit test e verifica dei branch girano anche senza GPU.

### Limiti degli strumenti
- **Tag su GitHub:** la sessione di Claude non può caricarli (bloccato dal proxy). I tag `run/<ID>` e `proposal-v1` li carica il gruppo. I tag `v1.0`, `v1.0.1`, `v1.0.2` sono sulla repo dal 21/11 (hash verificati contro la repo del prof).
- **Accesso al PC:** Claude lavora in una VM Linux che vede la cartella del progetto, senza GPU, con Python 3.10 e senza credenziali GitHub. I comandi GPU li lanciate voi da WSL; commit e push li fa Claude dal cloud oppure voi dal PC.

### Decisioni del gruppo (20/11)
- **Studio principale:** forma del cooldown (1−√ contro lineare) + ablation sul punto finale (0 contro 10%), con branch da `stage1_end.pt` di C0.
- **Studio secondario:** moltiplicatore k dell'LR di picco; ablation con lr·wd costante.

### Decisioni dopo la revisione interna (22/11, dettagli in `experiments/AUDIT_RESPONSE.md`)
- **Estensioni condizionali:** impegnati solo C0 + C1 + T1 + T2 (~22 GPU-h). T3, seed 1338 o studio LR si decidono giovedì 26, dopo i risultati.
- **Dati:** preparati una volta sola su CPU, su un volume persistente, con `--tokenizer-json` relativo; mai rigenerati. (Poi realizzato su Modal invece che su Runpod, vedi 23/11.)
- **Metrica primaria:** nuovo calcolo della CE di tutti i finali con `evaluate_loss.py` su un'unica macchina e un unico batch size (20, oppure 4 per tutti); la CE di `metrics.jsonl` è secondaria.
- **PR #2:** aggiunta la variabile `SEED` in `train.sh` (predefinito 1337).
- **Soglia:** δ = max(0,005 nats; 3·ε), con ε = |CE(C0) − CE(C1)|.

### Decisioni e risultati del 22–23/11
- **Infrastruttura:** Modal invece di Runpod; una **A100-SXM4-40GB** per tutte le run al posto della RTX 3090, **approvata dal prof il 23/11**. Proposta aggiornata di conseguenza.
- **Dati** preparati una sola volta su CPU (Modal) nel volume `miniple-workspace`: `data_fingerprint` `2d5d8beb…`, SHA256 di `metadata.json` `72b2c7cd…`, validation e tokenizer congelati verificati.
- **C0 completata e verificata** (dettagli in `experiments/runs/CD-C0-s1337/`, dopo il merge della PR con le prove):
  - codice v1.0.2 invariato (tag `run/CD-C0-s1337` = `ab78ea3`), 18.310 update, 2.999.910.400 token, nessuna ripresa da checkpoint;
  - **CE finale 3,0092465** (batch 20; uguale al valore del trainer; batch 4: +0,00002); storico 3,0081612, con dati e GPU diversi;
  - benchmark completi: HellaSwag acc_norm 33,14%, PIQA acc 63,87%, ARC-E acc 54,00%, ARC-C acc_norm 25,43%;
  - 4,29 h su A100, picco di memoria 19,25 GiB;
  - `stage1_end.pt` SHA256 `3c7f0463…`, sul volume Modal e su Drive (`Big_Files_MiniPLE`, con README e hash).
- **Script Modal:** da correggere prima dei branch: blocco su cartelle già usate, verifica dell'hash di `stage1_end.pt`, salvataggio del log del test su GPU, lancio sempre da un tag.

### Repo `MaxTheOne05/MiniPLE`
- `main`: v1.0.2 del prof; vi vengono unite la PR #1 (documenti) e la PR #2 (codice del cooldown, 40 test).
- Branch `first_run` (collega): prove di C0 e script Modal, da portare in una PR pulita da `main`.
- Tag: `v1.0*`, `run/CD-C0-s1337`, `first-run-CD-C0-s1337`; da creare `proposal-v1` prima dei branch.
- Clone locale in `C:\Users\massi\Desktop\FDS\Exam\Project\MiniPLE`, collegato a Claude.

## Le run in breve

| Run | Cosa | Ruolo | Stato |
|---|---|---|---|
| C0 (`CD-C0-s1337`) | Modello v1.0.2 invariato, da zero, 2.999.910.400 token | Controllo + tronco comune (`stage1_end.pt` a 2,1B token) | ✅ CE `3.0092464610934258` |
| C1 (`CD-C1-s1337`) | Branch da `stage1_end.pt`, cooldown `linear → 0.0` | Misura del rumore `ε = 0.000090` | ✅ CE `3.0093361139297485` (`+0.000090`) |
| T1 (`CD-T1-s1337`) | Branch da `stage1_end.pt`, cooldown `1-sqrt → 0.0` | Ipotesi H1 (forma) | ✅ CE `3.0078456923365593` (`-0.001401`, < `δ=0.005`) |
| T2 (`CD-T2-s1337`) | Branch da `stage1_end.pt`, cooldown `linear → 0.1` | Ablation H2 (punto finale) | ✅ CE `3.0134017392992973` (`+0.004155`, H2 confermata) |
| T3 (`CD-T3-s1337`) | Branch, `0.1 + 0.9·(1-√t)` | Estensione condizionale 2×2 | ⏭ Non eseguita (`EXP01` chiuso) |

## Prossimi passi (post-chiusura Experiment 1, 24/11)

| # | Cosa | Riferimento | Stato |
|---|---|---|---|
| 1 | Consolidamento `main`, report `EXP01_CURVE_SHAPE_REPORT.md` e `CONTRIBUTING.md` | [`docs/experiments/EXP01_CURVE_SHAPE_REPORT.md`](../docs/experiments/EXP01_CURVE_SHAPE_REPORT.md), [`CONTRIBUTING.md`](../CONTRIBUTING.md) | In chiusura (24/11) |
| 2 | Scelta linea Experiment 2 (`Opzione 1`, `Opzione 2A`, `Opzione 2B`) su branch `exp/*` dedicato | [`docs/ROADMAP_NEXT_STEPS.md`](../docs/ROADMAP_NEXT_STEPS.md) | Da decidere / approvare |
| 3 | Compilazione `templates/REPORT.md` / `templates/result.json` finali per la consegna | [`docs/DELIVERABLES.md`](../docs/DELIVERABLES.md) | Entro Mer 2/12 |
