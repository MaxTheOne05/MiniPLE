# CD-LRk3-s1337-rep-massimo: prima esecuzione di LR-2 (30/11, account Modal di Massimo)

Il nome della cartella è diverso da `run_id`. Questa è la **prima** esecuzione della run pre-registrata LR-2 (`PLAN.md` §3.6).

| Campo | Valore |
|---|---|
| Tag e commit | `run/CD-LRk3-s1337` → `28f7771` |
| Account e app | account Modal di Massimo, app `ap-myfQDXYtPuIti4kRijALlh` |
| Lancio | 30/11 19:26 CET |
| GPU | `NVIDIA A100-SXM4-40GB` (`GPU-6cf48b65…`) |
| Configurazione | `--lr 1.8e-3 --muon-lr 2.4e-3`, seed 1337, corpus `ultrafineweb_3b` |
| Impronta dei dati | `data_fingerprint` `2d5d8beb…` |

Lo stesso tag, con la stessa configurazione e lo stesso seed, è stato rieseguito il 01/12 su un altro account (`logozzi-2109096`, app `ap-LpSVorQy90oY89hSdgLmAB`). Le evidenze di quella esecuzione sono in [`../CD-LRk3-s1337/`](../CD-LRk3-s1337/). Dentro i file di questa cartella `run_id` resta `CD-LRk3-s1337`, perché sono le evidenze originali non modificate. Solo nei log del client il nome del workspace è sostituito da `<workspace>`.

| Esecuzione | CE finale (bs 20) | CE (bs 4) | SHA256 `final_l3_mix.pt` | Training |
|---|---:|---:|---|---:|
| 30/11, Massimo (questa) | 2.9914886504 | 2.9914965108 | `4cbdc719ac62eadd906bb2fd2c8c7b81d0bf689301968170fd5bfefe30710fe7` | 4.253 h |
| 01/12, collega | 2.9897610620 | — | `6cf597ce…` | 4.224 h |

**Differenza tra due esecuzioni identiche:** |Δ| = **0.0017276 nats**. Codice, configurazione, seed e dati sono gli stessi; cambiano solo l'host e la GPU. È il non-determinismo da GPU e kernel accumulato su 18.310 update. Il dato serve come rumore minimo tra run da zero: ogni differenza tra singole run più piccola di questo valore non è risolvibile.

Costo: **$9.5807** (`billing_report_hourly.json` in [`../_launch_20261130/`](../_launch_20261130/)): A100 $9.2202, CPU $0.2212, memoria $0.1392.
