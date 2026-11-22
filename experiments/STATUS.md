# Stato del progetto MiniPLE – traccia A

Aggiornato: domenica 22/11/2026

## Fatto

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
    - Manca la stessa prova sulla 3060 (`--gpu`: bf16, FlashAttention, Liger), dove A e B possono differire di poco.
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
- **Dati:** preparati una volta sola su un pod Runpod solo CPU che scrive su un network volume (Secure Cloud), con `--tokenizer-json` relativo; mai rigenerati.
- **Metrica primaria:** nuovo calcolo della CE di tutti i finali con `evaluate_loss.py` su un'unica macchina e un unico batch size (20, oppure 4 per tutti); la CE di `metrics.jsonl` è secondaria.
- **PR #2:** aggiunta la variabile `SEED` in `train.sh` (predefinito 1337).
- **Soglia:** δ = max(0,005 nats; 3·ε), con ε = |CE(C0) − CE(C1)|.

### Repo `MaxTheOne05/MiniPLE`
- `main` = v1.0.2 del prof (`ab78ea3`), invariata, con la storia completa.
- [PR #1](https://github.com/MaxTheOne05/MiniPLE/pull/1) `setup/structure` (solo documenti): bozza `templates/PROPOSAL.md`, `experiments/LEDGER.md`, `experiments/README.md`, `experiments/PLAN.md`, `analysis/README.md`, questo file.
- Clone locale in `C:\Users\massi\Desktop\FDS\Exam\Project\MiniPLE`, collegato a Claude (lettura, scrittura, cancellazione).
- [PR #2](https://github.com/MaxTheOne05/MiniPLE/pull/2) `feat/decay-shape`: forma e punto finale del cooldown in `train.py`, variabili d'ambiente in `train.sh`, 11 test nuovi (40/40 OK) e il controllo end-to-end dei branch. I predefiniti riproducono la v1.0.2 bit per bit.
- **Nessuna run GPU, nessuna spesa.**

## Le run in breve

| Run | Cosa | Ruolo |
|---|---|---|
| C0 | Modello del prof invariato, da zero, sui nostri dati, 2.999.910.400 token (~11 h su 3090) | Controllo + tronco comune (`stage1_end.pt` a 2,1B token) |
| C1 | Branch da `stage1_end.pt`, cooldown lineare → 0 | Misura del rumore ε |
| T1 | Branch, cooldown 1−√ → 0 | Ipotesi H1 (forma) |
| T2 | Branch, cooldown lineare → 10% | Ablation H2 (punto finale) |
| T3 | Branch, 1−√ → 10% (opzionale) | Completa il disegno 2×2 |

## Prossimi passi

| # | Cosa | Chi | Quando |
|---|---|---|---|
| 1 | ✅ Push dei tag v1.0* (21/11) | Massimo | Fatto |
| 2 | Revisione e merge della PR #1 | Gruppo | Oggi/domani |
| 3 | ✅ PR #2 `feat/decay-shape` scritta e testata su CPU → revisione e merge | Gruppo | Oggi |
| 4 | 3060: WSL2 + Python 3.12, `bash scripts/install.sh`, `check_starter`, `verify_artifacts`, unit test | Gruppo (comandi preparati da Claude) | Oggi |
| 5 | Mini-corpus: `prepare_data.py --out-dir data/mini_200m --stage1-tokens 140000000 --decay-tokens 60000000 --mix-start-tokens 100000000` | Gruppo (CPU) | Oggi |
| 6 | Runpod: limite di spesa, chiave SSH, network volume ≥ 50 GB in un datacenter Secure Cloud con RTX 3090 | Massimo | Domenica |
| 7a | Pod **solo CPU** sul volume: `install.sh`, `prepare_data.py --out-dir data/ultrafineweb_3b --tokenizer-json baselines/validation/tokenizer.json`, `--validate-data-only`, SHA256 + `pip freeze` nel registro | Massimo | Domenica |
| 7b | ⚠ **C0**: pod 3090 sullo stesso volume, lancio da v1.0.2 in `tmux` (~11 h) | Serve l'approvazione di Massimo | Domenica sera |
| 8 | 3060: misura di velocità e memoria; `python scripts/check_cooldown_branch.py --gpu` | Gruppo + Claude | Domenica |
| 9 | Proposta finale, poi tag `proposal-v1` **prima** di qualunque risultato dei branch | Massimo + Claude | Domenica |
| 10 | Presentazione | Gruppo | Lunedì 23 |
| 11 | ⚠ Branch C1, T1, T2, ~3,7 h ciascuno; benchmark e nuovo calcolo della CE su un'unica macchina | Approvazione | Mar 24 – Mer 25 |
| 12 | Decisione sulle estensioni (T3 → seed 1338 → studio LR, al massimo una) | Gruppo | Gio 26 |
| 13 | Analisi, grafici, report, checkpoint e hash | Gruppo + Claude | Lun 30 – Mer 2/12 |

## Domande aperte
- La proposta va scritta in inglese o in italiano?
- Chi segue l'infrastruttura (affitto e lancio delle run)?
