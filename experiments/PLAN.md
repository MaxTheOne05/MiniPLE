# Piano operativo (aggiornato 23/11/2026)

Obiettivo: completare C1, T1, T2 e chiudere tutti gli esperimenti entro il **2/12**.
⚠ = serve l'approvazione esplicita del gruppo prima di avviare. Le decisioni del 22/11 sono motivate in `experiments/AUDIT_RESPONSE.md`.

## Infrastruttura (approvata dal prof il 23/11)
- **GPU:** una NVIDIA A100-SXM4-40GB su Modal per tutte le run e le valutazioni, al posto della RTX 3090 del protocollo.
- **Storage:** Modal Volume `miniple-workspace`: `data/ultrafineweb_3b/` (preparata una sola volta il 22/11, mai rigenerata), `runs/<ID>/` con checkpoint e log.
- **Lancio:** `scripts/modal_miniple.py`, sempre da un tag `run/<ID>`.
- **Backup dei checkpoint:** cartella Drive `Big_Files_MiniPLE` (README con SHA256).

## Ruoli
- **Massimo:** coordinamento, approvazioni di spesa, registro, proposta e report.
- **Collega Modal (autore di `first_run`):** run su Modal e raccolta delle prove.
- **Altri due:** script di analisi (`analysis/`), sezioni del report, studio dei paper per l'orale.

## Calendario

| Giorno | Modal (A100) | Codice e documenti |
|---|---|---|
| ✅ Dom 22 | Preparazione dati su CPU; test su GPU; **C0** (4,29 h) | Revisione interna |
| Lun 23 | — | Presentazione; merge PR #1 e #2; tag `proposal-v1`; PR con le prove di C0 e lo script Modal |
| Lun 23 – Mar 24 | ⚠ Test su GPU con log salvato, poi branch **C1, T1, T2** (~1,4 h ciascuno) | Script di analisi |
| Mer 25 | Benchmark e CE ricalcolata di tutti i finali (stesso script, batch 20) | Prima lettura con la regola δ |
| Gio 26 | **Decisione sulle estensioni** | — |
| Gio 26 – Dom 29 | ⚠ Solo l'estensione scelta (se c'è) | Bozza del report |
| Lun 30 – Mer 2/12 | Nessuna run nuova | Analisi, grafici, report, `result.json` |

## Estensioni (decise giovedì 26, non prima)
In ordine di priorità, al massimo una, solo se c'è tempo:
1. **T3** (1−√ → 10%, ~1,4 h): completa il disegno 2×2.
2. **Seed 1338** (trunk + stesso branch, ~5,7 h): solo se T1 o T2 differiscono dal controllo più di δ.
3. **Studio LR** (~8,6 h + pilot): solo se avanza tempo.
Altrimenti ci si ferma a C0–T2, risultato etichettato *preliminary*.

## Budget A100 (ore misurate per C0, stimate per il resto)

| Blocco | GPU-h | Stato |
|---|---:|---|
| Preparazione dati (solo CPU) | da registrare | Fatto |
| Test su GPU | da registrare | Fatto (da ripetere con log) |
| C0 | 4,29 | Fatto |
| C1 + T1 + T2 | ~4,2 + compilazione | Impegnato |
| T3 | ~1,4 | Condizionale |
| Seed 1338: trunk + branch | ~5,7 | Condizionale |
| Studio LR: k* + ablation | ~8,6 | Condizionale |

I costi in dollari vanno presi dalla dashboard di Modal e scritti in `experiments/LEDGER.md` per ogni run.

## Regole operative
- **Dati preparati una sola volta e mai rigenerati.** L'impronta usata dal resume è l'hash di tutto `metadata.json`.
- Tutte le run usano lo stesso volume, la stessa `data/ultrafineweb_3b/` e lo stesso tipo di GPU.
- Ogni run valutata parte da un tag `run/<ID>` su un albero pulito; comando, hash, GPU UUID, ore e costo vanno nel registro.
- Un branch non riusa mai la cartella di un'altra run, e prima del resume si verifica lo SHA256 di `stage1_end.pt`.
- La CE primaria è il nuovo calcolo con `evaluate_loss.py --batch-size 20` sull'A100; quella di `metrics.jsonl` è secondaria.
- Si salvano log e checkpoint sul volume prima della fine del container.
