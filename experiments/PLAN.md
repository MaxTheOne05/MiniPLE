# Piano operativo (bozza, 20/11/2026)

Obiettivo: lanciare la run di controllo **C0** entro sabato 21/11 sera e chiudere tutti gli esperimenti entro il **2/12**.
I tempi GPU sono stime dal log storico: vanno rimisurati. ⚠ = serve l'approvazione esplicita di Massimo prima di avviare.

## Ruoli (proposta)
- **Massimo**: coordinamento, approvazioni GPU, registro, proposta e report.
- **Infra**: affitto 3090, ambiente, preparazione dati, lancio e monitoraggio, copia delle prove in `experiments/runs/`.
- **Codice e test**: PR `feat/decay-shape` con i test, test di resume sulla 3060.
- **Analisi**: script dei grafici e delle tabelle, benchmark sulla 3060, pilot dell'LR (se lo facciamo).

## Calendario

| Giorno | 3090 (affitto) | 3060 / CPU locali | Codice e documenti |
|---|---|---|---|
| Ven 20 | — | Tutti leggono la guida + PROTOCOL; account Vast/Runpod con limite di spesa e chiave SSH | Import della v1.0.2 nella repo; struttura `experiments/` |
| Sab 21 | Affitto, `install.sh`, `prepare_data.py` sul disco persistente, `--validate-data-only`, hash → ⚠ **lancio C0** (tag `run/CD-C0-s1337` = v1.0.2) | 3060: WSL2 + Python 3.12, `check_starter`, `verify_artifacts`, unit test. CPU (1050 Ti): stesso `prepare_data.py` per verificare il determinismo (hash uguali?) + mini-corpus 140M/60M/100M | PR `feat/decay-shape`: flag + variabili d'ambiente in `train.sh` + test dello schedule |
| Dom 22 | C0 in corso (~7,3 h al `stage1_end.pt`, ~11 h in tutto) | 3060: pilot di throughput e memoria (pochi update), poi test di resume e branch sul mini-corpus | Bozza finale della proposta; regola di successo decisa |
| Lun 23 | C0 finito: copia delle prove; SHA256 di `stage1_end.pt` | Benchmark di C0 sulla 3060 | **Presentazione**; tag `proposal-v1` *prima* dei risultati dei branch |
| Mar 24 – Mer 25 | ⚠ Branch C1, T1, T2 (+T3), ~3,7 h ciascuno; 2 istanze in parallelo se conviene | Benchmark + nuovo calcolo della CE di tutti i finali su una sola macchina | Script di analisi su C0 |
| Gio 26 – Dom 29 | ⚠ Studio secondario (LR k*, ablation) 2 × 11 h, oppure trunk seed 1338 + T1 | Pilot LR sul mini-corpus (se lo facciamo, va anticipato a dom 22) | Bozza del report |
| Lun 30 – Mer 2/12 | Solo eventuali repliche già approvate | Ultimi benchmark | Analisi, grafici, report, checkpoint sullo storage, `result.json` |

## Budget 3090 (stima, ~0,25–0,35 $/h)

| Blocco | GPU-h | $ |
|---|---:|---:|
| Preparazione dati sul disco di affitto | da misurare | — |
| C0 (controllo, trunk condiviso) | ~11 | ~3–4 |
| C1 + T1 + T2 (cooldown) | ~11 | ~3–4 |
| T3 (fattoriale 2×2, opzionale) | ~3,7 | ~1 |
| Studio LR: k* + ablation | ~22 | ~6–8 |
| Replica: trunk seed 1338 + T1 | ~15 | ~4–5 |
| **Totale massimo** | **~63 + preparazione** | **~16–22** |

Minimo che regge la traccia A da solo: C0 + C1 + T1 + T2 ≈ 22 GPU-h (≈ 6–8 $).

## Regole operative
- Una sola preparazione dati per il confronto: stesso disco persistente per tutte le run, hash registrati.
- Ogni run valutata parte da un tag `run/<ID>` su un albero pulito; comando, hash dei dati, GPU UUID, ore e costo vanno nel registro.
- Il resume di un'istanza interrotta conta i token rigiocati e va dichiarato.
- Si esportano log e checkpoint prima di distruggere un'istanza.
