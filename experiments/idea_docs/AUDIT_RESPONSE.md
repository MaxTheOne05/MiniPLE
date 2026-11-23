# Risposta all'audit `PROBLEMS.md` (22/11/2026)

Documento per i membri del gruppo e per i loro agenti. Ogni punto dell'audit è stato ricontrollato sul codice (`v1.0.2` = `ab78ea3`, PR #1, PR #2), su `baselines/3b/metrics.jsonl` e sui documenti del prof. Le decisioni qui sotto sono già applicate in `templates/PROPOSAL.md`, `experiments/PLAN.md`, `experiments/STATUS.md` (PR #1) e `scripts/train.sh` (PR #2).

## Regole per gli agenti (valgono per tutti i punti)

1. Leggere prima `AGENTS.md`, `docs/PROTOCOL.md`, `templates/PROPOSAL.md`, `experiments/PLAN.md`, `experiments/STATUS.md` e questo file.
2. Non modificare mai `baselines/`, `val_l2.bin`, `tokenizer.json`, né `data/ultrafineweb_3b/metadata.json`. Non disattivare né aggirare i controlli del trainer (fingerprint, resume, hash).
3. **Non rigenerare mai `data/ultrafineweb_3b/`** dopo la prima preparazione (vedi punto 3).
4. Nessuna run GPU lunga o a pagamento senza l'approvazione esplicita di Massimo.
5. Una modifica = un branch + una PR piccola con un test. Ogni run valutata parte da un tag `run/<ID>` su un albero pulito e va nel registro `experiments/LEDGER.md`, anche se fallisce.
6. Non inventare risultati, tempi o citazioni.

## Sintesi

| # | Tema | Verdetto dell'audit | Nostra verifica | Decisione | Dove |
|---|---|---|---|---|---|
| 1 | 1−√ + transizioni allo step 12.817 | Ridimensionato | D'accordo, con una precisazione sui numeri | Nessun cambio al disegno. Ambito dichiarato nella proposta + analisi per finestre | PROPOSAL "Known risks" |
| 2 | T2, margine nella coda, T3 | Ridimensionato | D'accordo; numeri confermati | T2 invariato; H2 può risultare inconcludente; T3 condizionale | PROPOSAL tabella bracci + "Known risks" |
| 3 | Preparazione dati e fingerprint | Confermato | **Confermato, è il punto più importante.** Precisiamo il costo | Dati preparati una volta su pod solo CPU con network volume; mai rigenerati | PROPOSAL "Data", PLAN, STATUS |
| 4 | Studio LR contro seed 1338 | Ridimensionato | D'accordo | Estensioni condizionali, decise giovedì 26 | PROPOSAL "Secondary study", PLAN |
| 5 | C0 su v1.0.2 + batch size della valutazione | Confutato | D'accordo; manca però la scelta pre-registrata | Metrica primaria fissata ora: nuovo calcolo su un'unica macchina | PROPOSAL "Primary metric" |
| 4.1 | Tag v1.0* | Già su `origin` | Vero dal 21/11; `STATUS.md` era rimasto indietro | Corretto | STATUS |
| 4.3 | `SEED` non esposto in `train.sh` | Mancanza reale | Vero | Aggiunto `SEED` (default 1337) con test | PR #2 |

---

## Punto 1 — 1−√, LR di picco fisso e transizioni allo step 12.817

**Cosa è corretto nell'audit**
- Le medie del fattore LR nel cooldown sono 0,500 (lineare), 0,333 (1−√), 0,550 (lineare → 10%), 0,400 (T3). Sono già documentate nella proposta e testate in PR #2.
- Allo step 12.817 cambiano contemporaneamente tre cose: inizio del decadimento dell'LR, passaggio dalla softmax campionata (14.336 candidati) a quella completa (32.768), mix da 75/12,5/12,5 a 50/25/25. Sono uguali in tutti i bracci, quindi il confronto resta controllato. Però 1−√ abbassa l'LR proprio mentre il modello si adatta: dopo 500 update è a 0,70× il picco contro 0,91× del lineare.

**Precisazione nostra**
- Il salto della loss di training da 2,8996 (step 12.810) a 3,0351 (step 12.820) dipende soprattutto dal cambio di obiettivo. La softmax completa normalizza su tutto il vocabolario, quindi dà una loss più alta a parità di modello. `docs/BASELINE.md` dice che le loss di training prima e dopo il cambio non si confrontano.
- Anche il `grad_norm` 0,21 → 0,27 è un aumento modesto: allo step 12.800 valeva 0,62. Il rischio di interazione resta, ma è più debole di quanto suggerisca l'audit.

**Decisione**
- Nessuna modifica a T1 o all'LR di picco. Del resto un LR diverso non può partire da `stage1_end.pt`: lo blocca il controllo di Muon.
- La proposta dichiara l'ambito: risultato valido per questa ricetta, a LR di picco e divisione 70/30 fissi, non un test generale di Hägele et al.
- L'analisi riporta la variazione di CE separatamente nei primi ~1.000 update del cooldown (12.750 → 13.750) e nella coda (17.250 → 18.310).

**Per gli agenti di analisi**
Scrivere in `analysis/` uno script che, per ogni braccio, legge `experiments/runs/<ID>/metrics.jsonl` e calcola ΔCE di validazione sulle due finestre usando solo i punti programmati (multipli di 250 + 18.310), senza interpolare.

---

## Punto 2 — T2, margine di segnale, T3

**Verificato:** negli ultimi 560 update del run storico (LR ≤ 0,10× picco) la CE di validazione scende di 0,010745 nats (3,018906 → 3,008161). Negli ultimi 1.060 update scende di 0,023351.

**Decisione**
- T2 resta com'è: è l'ablation di H2. Se T2 peggiora rispetto al controllo, H2 è confermata.
- Nella proposta abbiamo aggiunto il rischio che H2 risulti inconcludente se 3·ε è dello stesso ordine (~0,01 nats). È un esito valido e va riportato.
- T3 = 0,1 + 0,9·(1−√t), cioè interpolazione e non taglio con `max`. È scritto esplicitamente nella tabella dei bracci. Si decide giovedì 26, dopo C0–T2.

---

## Punto 3 — Preparazione dati e fingerprint (problema reale)

**Verificato nel codice**
- `train.py` calcola `data_fingerprint` come SHA256 di **tutto** `metadata.json` (`json.dumps(meta, sort_keys=True)`), e il resume lo confronta con quello del checkpoint.
- `metadata.json` contiene `tokenizer.source_path`. Il valore predefinito di `prepare_data.py --tokenizer-json` è un **percorso assoluto** (`Path(__file__).resolve().parent / ...`); `train.sh` passa invece quello relativo.
- `metadata.json` contiene anche `preparation.packages` con le versioni installate. In `requirements.txt` solo `datasets==5.0.1` ha una versione fissa.
- Quindi due preparazioni con token identici possono produrre fingerprint diversi, e il resume di `stage1_end.pt` verrebbe rifiutato. Modificare a mano `metadata.json` è vietato dal protocollo.

**Precisazioni nostre**
- Il fingerprint dipende dal **contenuto** di `metadata.json`, non da dove si trova la repo. Se la cartella `data/ultrafineweb_3b/` viene conservata così com'è, funziona anche spostando la repo. Il problema nasce solo se si **rigenera**.
- Il costo di preparare sulla 3090 sarebbe piccolo (qualche ora a ~0,3 $/h, meno di 1–2 $). Il vero rischio è perdere la cartella tra un'istanza e l'altra, non la spesa.
- `install.sh` richiede CUDA (`assert torch.cuda.is_available()`), quindi su un pod solo CPU non funziona: per la preparazione si usa un ambiente separato con `requirements.txt`.

**Decisione**
Runpod, Secure Cloud, con un unico network volume (≥ 50 GB) in un datacenter che offra RTX 3090. Su Runpod i network volume funzionano solo in Secure Cloud, sono legati a un datacenter e si possono montare anche su pod solo CPU.

Procedura (su un pod **solo CPU** con il volume montato in `/workspace`, Python 3.12):
```bash
cd /workspace && git clone https://github.com/MaxTheOne05/MiniPLE.git && cd MiniPLE
git checkout v1.0.2                      # stesso codice di C0
python3.12 -m venv .venv-prep && . .venv-prep/bin/activate
pip install -r requirements.txt
pip freeze > /workspace/prep_env.txt
python -u prepare_data.py --out-dir data/ultrafineweb_3b \
  --tokenizer-json baselines/validation/tokenizer.json \
  --validation-reference baselines/validation/val_l2.bin 2>&1 | tee /workspace/prepare.log
python train.py --data-dir data/ultrafineweb_3b --validate-data-only
sha256sum data/ultrafineweb_3b/metadata.json data/ultrafineweb_3b/*.bin > /workspace/data_hashes.txt
```
Poi si spegne il pod CPU, si avvia un pod 3090 sullo **stesso volume**, si lancia `bash scripts/install.sh` (crea `.venv`, separato da `.venv-prep`) e infine C0, dopo l'approvazione di Massimo:
```bash
cd /workspace/MiniPLE && git checkout v1.0.2
tmux new -s c0
GPU_ID=0 OUT_DIR=runs/CD-C0-s1337 bash scripts/train.sh
```
Repo, dati, `runs/` e checkpoint restano tutti sul volume. Hash, `prep_env.txt` e log vanno copiati in `experiments/runs/CD-C0-s1337/` e nel registro.

Da non fare: rigenerare i dati su un'altra macchina; preparare senza `--tokenizer-json` relativo; cancellare il volume prima della fine del progetto.

---

## Punto 4 — Studio LR o seed 1338

**Verificato:** `docs/PROTOCOL.md` ammette un solo seed se etichettato *preliminary* e chiede di non spendere ore GPU non allocate per repliche non richieste. Nel codice, a dati fissi, `--seed` cambia l'inizializzazione dei pesi. L'RNG del loader si usa solo quando un file finisce e va riavvolto, cosa che nella run da 3B non succede grazie al margine di 1M token per file.

**Decisione:** impegnati solo C0 + C1 + T1 + T2 (~22 GPU-h). Giovedì 26, con i risultati in mano, si sceglie al massimo una estensione, in quest'ordine:
1. T3 (~3,7 h).
2. Seed 1338: trunk + stesso branch (~15 h), solo se T1 o T2 superano δ. Si lancia con `SEED=1338 ... bash scripts/train.sh` (PR #2).
3. Studio LR (~22 h + pilot), solo se resta tempo.

---

## Punto 5 — Compatibilità di C0 e batch size della valutazione

**Verificato:** PR #2 tratta un checkpoint v1.0.2 senza `decay_shape`/`decay_floor` come lineare fino a 0. `check_cooldown_branch.py --control-train <v1.0.2>/train.py` dà |ΔCE| = 0 e pesi identici su CPU fp32. `evaluate_loss.py` ha batch size predefinito 4; il trainer valuta con micro-batch 20.

**Decisione, fissata prima dei risultati:**
- **Metrica primaria:** nuovo calcolo della CE di **tutti** i checkpoint finali con `scripts/evaluate_loss.py` sulla stessa macchina, con `--batch-size 20`, oppure `--batch-size 4` per tutti se 20 non entra in memoria.
- La CE registrata da `train.py` allo step 18.310 si riporta come colonna secondaria e non si mescola con la primaria.
- C0 parte da v1.0.2 senza aspettare il merge della PR #2.

**Per chi ha la 3060:** provare subito se `evaluate_loss.py --batch-size 20` entra in 12 GB, per esempio sul checkpoint storico 3B scaricabile con `scripts/download_checkpoints.py --checkpoint 3b`, e scrivere il risultato in `STATUS.md`.

---

## Cosa resta aperto

| Cosa | Chi | Quando |
|---|---|---|
| Creare il network volume e il pod CPU; preparare e verificare i dati | Massimo | Dom 22 |
| `check_cooldown_branch.py --gpu` e prova di `--batch-size 20` sulla 3060 | Collega con la 3060 | Dom 22 – Lun 23 |
| Approvazione e lancio di C0 | Massimo | Appena i dati sono pronti |
| Script dell'analisi per finestre (punto 1) | Analisi | Entro Mer 25 |
| Decisione sulle estensioni | Gruppo | Gio 26 |
