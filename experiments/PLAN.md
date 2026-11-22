# Piano operativo (aggiornato 22/11/2026)

Obiettivo: lanciare la run di controllo **C0** il prima possibile e chiudere tutti gli esperimenti entro il **2/12**.
I tempi GPU sono stime dal log storico: vanno rimisurati. ⚠ = serve l'approvazione esplicita del gruppo prima di avviare.
Le decisioni del 22/11 sono motivate in `experiments/AUDIT_RESPONSE.md`.

## Ruoli
- **Massimo** (senza GPU): coordinamento, approvazioni di spesa, Runpod (volume, pod, run via SSH), registro, proposta e report.
- **Collega con la 3060**: ambiente locale, `check_cooldown_branch.py --gpu`, pilot di velocità e memoria, benchmark e nuovo calcolo della CE di tutti i finali.
- **Altri due**: script di analisi (`analysis/`), sezioni del report, studio dei paper per l'orale.

## Calendario

| Giorno | Runpod (Secure Cloud) | 3060 / CPU locali | Codice e documenti |
|---|---|---|---|
| Dom 22 | Network volume (≥ 50 GB) in un datacenter con RTX 3090 → pod **solo CPU**: `install.sh`, `prepare_data.py` con `--tokenizer-json` relativo, `--validate-data-only`, SHA256 + `pip freeze` → pod 3090 sullo stesso volume → ⚠ **lancio C0** (tag `run/CD-C0-s1337` = v1.0.2) | WSL2/Linux + Python 3.12, `install.sh`, unit test, `check_cooldown_branch.py --gpu` | Merge PR #1 e PR #2; proposta finale |
| Lun 23 | C0 finisce (~11 h): prove e checkpoint restano sul volume; SHA256 di `stage1_end.pt` e `final_l3_mix.pt` | Pilot di velocità e memoria; prova di `evaluate_loss.py --batch-size 20` sulla 3060 | **Presentazione**; tag `proposal-v1` *prima* dei risultati dei branch |
| Mar 24 – Mer 25 | ⚠ Branch C1, T1, T2 (~3,7 h ciascuno) sullo stesso volume | Benchmark + nuovo calcolo della CE di C0–T2 su un'unica macchina | Script di analisi |
| Gio 26 | **Decisione sulle estensioni** (vedi sotto) | — | Prima lettura dei risultati con la regola δ |
| Gio 26 – Dom 29 | ⚠ Solo l'estensione scelta (se c'è) | Benchmark dell'estensione | Bozza del report |
| Lun 30 – Mer 2/12 | Nessuna run nuova | Ultimi benchmark | Analisi, grafici, report, checkpoint, `result.json` |

## Estensioni (decise giovedì 26, non prima)
In ordine di priorità, al massimo una, solo se c'è tempo:
1. **T3** (1−√ → 10%, ~3,7 h): completa il disegno 2×2.
2. **Seed 1338** (trunk + stesso branch, ~15 h): solo se T1 o T2 differiscono dal controllo più di δ.
3. **Studio LR** (~22 h + pilot): solo se avanza tempo e c'è interesse per la seconda ipotesi.
Altrimenti ci si ferma a C0–T2, risultato etichettato *preliminary* come ammesso dal protocollo.

## Budget (stima; prezzi Secure Cloud da verificare)

| Blocco | GPU-h | Stato |
|---|---:|---|
| Preparazione dati (pod solo CPU) | da misurare | Impegnato |
| C0 (controllo, trunk condiviso) | ~11 | Impegnato |
| C1 + T1 + T2 (cooldown) | ~11 | Impegnato |
| T3 | ~3,7 | Condizionale |
| Seed 1338: trunk + branch | ~15 | Condizionale |
| Studio LR: k* + ablation | ~22 | Condizionale |

Impegnato: ≈ 22 GPU-h di 3090 + la preparazione su CPU + il volume.

## Regole operative
- **Dati preparati una sola volta e mai rigenerati.** L'impronta usata dal resume è l'hash di tutto `metadata.json`, che contiene anche il percorso del tokenizer e le versioni dei pacchetti: rigenerare i dati, anche identici, può far rifiutare `stage1_end.pt`.
- Tutte le run montano lo stesso volume e la stessa `data/ultrafineweb_3b/`.
- Ogni run valutata parte da un tag `run/<ID>` su un albero pulito; comando, hash dei dati, GPU UUID, ore e costo vanno nel registro.
- Il resume di un'istanza interrotta conta i token rigiocati e va dichiarato.
- La CE primaria è il nuovo calcolo con `evaluate_loss.py` su un'unica macchina e un unico batch size; quella di `metrics.jsonl` è secondaria e non si mescola con l'altra.
- Si salvano log e checkpoint sul volume prima di chiudere un pod.
