> Analisi di C0 scritta dal collega che ha eseguito la run (23/11, branch `first_run`, commit `55bb607`). Spostata qui senza modifiche al contenuto, salvo i link. Aggiornamento del 23/11: le PR #1 e #2 sono unite in `main`, quindi i branch partono da un tag `run/<ID>` su `main`, non da `origin/feat/decay-shape`.

# Prima Analisi Risultati — `CD-C0-s1337` (Control Run `C0`)

**Data analisi:** 23/11/2026  
**Run ID:** `CD-C0-s1337` (braccio `C0`, controllo lineare invariato su `v1.0.2` + trunk comune `stage1_end.pt`)  
**Stato:** `complete` (`18.310` step, `2.999.910.400` token predetti)  
**Hardware:** `NVIDIA A100-SXM4-40GB` (`GPU-ea8a7372-4f5a-3994-3b2b-c1f785e24ddb`) su Modal Cloud  

---

## 1. Executive Summary & Tabella di Provenienza

La prima run completa a budget esatto 3B (`CD-C0-s1337`) è stata completata senza interruzioni, riprese o errori di integrità in **`4,285 h` wall-clock** (`15.425,48 s`), confermando la piena validità della pipeline dati su CPU, dell'ambiente CUDA su Modal (`flash-attn` + `liger-kernel` + `torch.compile`) e del comportamento numerico rispetto al riferimento storico del corso.

- **Cross-Entropy (CE) finale congelata (`--batch-size 20`, metrica primaria):** **`3.0092464610934258`** (`Perplexity = 20.272118338442233`), identica bit-a-bit alla validazione online registrata da `train.py` allo step `18.310`.
- **Confronto con il riferimento storico 3B (`3.0081611946225166`, `ppl 20.2501`):** scarto di soli **`+0.001085` nats** (`+0.0220` ppl, `+0.036%` relativo), dovuto alle diverse slice di training ricostruite rispetto al vecchio corpus da 6B (`baselines/3b/data_metadata_original.json`) e all'esecuzione su `A100-SXM4-40GB` vs `RTX 3090`.
- **Benchmark zero-shot 4-task (15.428 esempi totali, nessun `--limit`):** HellaSwag `acc_norm = 33.14% ± 0.47%`, PIQA `acc = 63.87% ± 1.12%`, ARC-Easy `acc = 54.00% ± 1.02%`, ARC-Challenge `acc_norm = 25.43% ± 1.27%` — tutti statisticamente indistinguibili (entro `1` errore standard combinato) dal riferimento storico 3B.
- **Trunk comune salvato:** `stage1_end.pt` allo step `12.817` (`2.099.937.280` token) con SHA256 `3c7f04632ae8d3e1f6f9c78db83ec989560a4ba2257d4d5dbddd152aca2e01d8`, pronto per il branching di `C1`, `T1`, `T2` (ed eventuale `T3`).

### Tabella di Provenienza Completa (`CD-C0-s1337`)

| Campo | Valore verificato |
|---|---|
| **Codice / Tag Git** | `v1.0.2` (`ab78ea34b49edc000e8dc05128857ce6b036c721`), albero pulito |
| **Parametri modello** | `146.496.016` unici (`87.736.320` Muon + `58.759.696` AdamW), architettura v2 invariata (`18L`, `d=640`, `PLE=64`, `GGLLLG...`) |
| **Schedule & Iperparametri** | `LR=6e-4`, `MUON_LR=8e-4`, `WEIGHT_DECAY=0.1`, `DECAY_SHAPE=linear`, `DECAY_FLOOR=0.0`, `SEED=1337`, `20×2048×4 = 163.840` tok/step |
| **GPU (Training & Eval)** | `NVIDIA A100-SXM4-40GB` (`GPU-ea8a7372-4f5a-3994-3b2b-c1f785e24ddb`), Driver `610.57.04`, CUDA `13.3` *(sostituzione di `RTX 3090` di `PROTOCOL.md:13` da dichiarare esplicitamente)* |
| **Stack Software** | `torch==2.8.0+cu128`, `flash_attn==2.8.3.post1`, `liger_kernel==0.8.4`, `datasets==5.0.1`, `lm_eval==0.4.14.dev0` (`d6de8164...`), `triton==3.4.0`, `bf16`, `max-autotune-no-cudagraphs` |
| **Inizio / Fine (UTC)** | `2026-11-22T13:50:45.675860+00:00` → `2026-11-22T18:07:51.159025+00:00` |
| **Durata Wall-Clock** | **`15.425,483 s` (`4,2849 h` = `4h 17m 05s`)** fino a `complete` (`15.419,538 s` alla validazione finale; Stage 1 `2,8923 h` + Cooldown `1,3925 h`) |
| **Peak VRAM** | **`19,25 GiB`** (in Cooldown `P=32.768`; `19,17 GiB` in Stage 1) |
| **`data_fingerprint`** | `2d5d8bebb022b2b7b1d29259c5c4b852140409f234f2c67b5bb5ac70982d57b3` |
| **SHA256 `metadata.json`** | `72b2c7cd7bffdf2010194fbcd37c95e100f7d08161a4437647b57fbf3d88c12a` |
| **SHA256 `val_l2.bin` (congelato)** | `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8` (match esatto) |
| **SHA256 `tokenizer.json` (congelato)** | `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272` (match esatto) |
| **SHA256 `.bin` di training** | `stage1_l2.bin`: `9f00d14a...dde454` · `decay_l2.bin`: `138786ab...3fe007` · `decay_l3_qa.bin`: `1c50faae...52f5b4c` · `decay_l3_style.bin`: `4781f76e...cd510de` |
| **SHA256 `stage1_end.pt`** | `3c7f04632ae8d3e1f6f9c78db83ec989560a4ba2257d4d5dbddd152aca2e01d8` |
| **SHA256 `final_l3_mix.pt`** | `e2a570f34dc05556f616cd6fa9bbe131f66ca2e6aa76098020efbed0b9fd0a58` |
| **SHA256 `mix_start.pt`** | `b499f248b0c0cd784b1096a45b0b666ceb3c8f5b9826933fc36cafdac7a743aa` |
| **SHA256 `latest.pt`** | `2dcf93f38baaf90bde47aab7751183c2ddf887e0f8a81f940669e4c52fc59530` |

---

## 2. Validazione Cross-Entropy & Perplexity (Frozen `128×2048` Protocol)

Tutte le misure seguenti sono calcolate sui primi `128 × 2048 = 262.144` target di `baselines/validation/val_l2.bin` a vocabolario completo (`V = 32.768`), in `torch.bfloat16` con backend `flash` e `liger`.

| Misura / Riferimento | Batch Size | Cross-Entropy (nats) | Perplexity (`exp(CE)`) | Scarto vs `C0 (bs=20)` | Scarto vs Storico 3B |
|---|---:|---:|---:|---:|---:|
| **`CD-C0-s1337` (`validation_bs20.json`) — Primaria** | `20` | **`3.0092464610934258`** | **`20.272118338442233`** | `0.000000` | `+0.001085` |
| **`CD-C0-s1337` (`metrics.jsonl` step `18.310`)** | `20` | `3.0092464610934258` | `20.272118338442233` | `0.000000` *(bit-identica)* | `+0.001085` |
| **`CD-C0-s1337` (`validation_bs4.json`) — Backup** | `4` | `3.0092674717307090` | `20.272544273042172` | `+0.000021` (`+2.10×10⁻⁵`) | `+0.001106` |
| **Riferimento Storico 3B (`baselines/3b`)** | `20` | `3.0081611946225166` | `20.250129622081722` | `-0.001085` | `0.000000` |

### Interpretazione scientifica dello scarto rispetto al riferimento storico (`+0.001085` nats)
1. **Perché differiscono (`docs/PROTOCOL.md:64`):** come documentato in `baselines/3b/data_metadata_original.json`, la run storica 3B riutilizzava stream pre-costruiti derivati da una preparazione da 6B (`/media/nvme/spindro/miniple_6b/...`, `data_fingerprint = d4bd6c20...`), mentre la nostra `data/ultrafineweb_3b` (`data_fingerprint = 2d5d8beb...`) è ricostruita da zero tramite `prepare_data.py` con slice di training distinte (pur con identico `val_l2.bin` e `tokenizer.json`), oltre a girare su `A100-SXM4-40GB` invece che su `RTX 3090`.
2. **Validazione empirica dell'obbligo di eseguire `C0`:** uno scarto di `+0.001085` nats è piccolissimo in valore assoluto (`0,036%`), ma rappresenta già il **21,7% della soglia minima di significatività $\delta_{\min} = 0.005$ nats**, e lungo la curva del cooldown gli scarti puntuali arrivano fino a `-0.009046` nats (step `14.000`) e `+0.003525` nats (step `12.750`). Se avessimo confrontato direttamente `T1`/`T2` contro il numero storico `3.008161`, avremmo introdotto un bias di corpus/macchina non controllato. Con `CD-C0-s1337` e il suo `stage1_end.pt`, invece, `C0`, `C1`, `T1`, `T2` (ed eventuale `T3`) condividono esattamente gli stessi byte di training, la stessa inizializzazione e lo stesso hardware.

---

## 3. Curva di Validazione Completa (24 punti di Cooldown) & Analisi per Finestre

### 3.1 Tracciato Stage 1 (punti chiave `250 → 12.750`)
In Stage 1 (`LR` costante a picco dopo 62 step di warmup), `CD-C0-s1337` replica fedelmente l'andamento storico entro una banda di `[-0.0056, +0.0036]` nats:

| Step | Token | `C0` CE | Storico 3B CE | `C0 − Hist` |
|---:|---:|---:|---:|---:|
| `250` | `40.960.000` | `5.437583` | `5.438214` | `-0.000631` |
| `500` | `81.920.000` | `4.406496` | `4.409733` | `-0.003237` |
| `1.000` | `163.840.000` | `3.869780` | `3.871051` | `-0.001271` |
| `3.000` | `491.520.000` | `3.469671` | `3.473416` | `-0.003745` |
| `6.000` | `983.040.000` | `3.336614` | `3.334823` | `+0.001791` |
| `9.000` | `1.474.560.000` | `3.258573` | `3.260209` | `-0.001636` |
| `9.250` | `1.515.520.000` | `3.255202` | `3.260778` | `-0.005577` |
| `10.250` | `1.679.360.000` | `3.252756` | `3.249112` | `+0.003644` |
| `10.500` | `1.720.320.000` | `3.208185` | `3.211870` | `-0.003684` |
| `12.500` | `2.048.000.000` | `3.186857` | `3.190118` | `-0.003261` |
| `12.750` | `2.088.960.000` | `3.190139` | `3.186613` | `+0.003525` |

### 3.2 Tutti i 24 punti programmati di Cooldown (`12.750 → 18.310`)

| Step | Token predetti | `C0` CE (nats) | `C0` PPL | Storico 3B CE | Storico PPL | `C0 − Hist` |
|---:|---:|---:|---:|---:|---:|---:|
| **`12.750`** *(pre-cooldown)* | `2.088.960.000` | `3.190139` | `24.2918` | `3.186613` | `24.2063` | `+0.003525` |
| `13.000` | `2.129.920.000` | `3.156706` | `23.4931` | `3.162768` | `23.6359` | `-0.006063` |
| `13.250` | `2.170.880.000` | `3.154805` | `23.4485` | `3.158771` | `23.5417` | `-0.003966` |
| `13.500` | `2.211.840.000` | `3.146791` | `23.2613` | `3.151377` | `23.3682` | `-0.004586` |
| **`13.750`** *(fine finestra early)* | `2.252.800.000` | `3.136109` | `23.0141` | `3.140487` | `23.1151` | `-0.004378` |
| `14.000` | `2.293.760.000` | `3.127464` | `22.8160` | `3.136509` | `23.0234` | `-0.009046` |
| `14.250` | `2.334.720.000` | `3.126363` | `22.7909` | `3.128991` | `22.8509` | `-0.002628` |
| `14.500` | `2.375.680.000` | `3.118421` | `22.6106` | `3.122429` | `22.7015` | `-0.004009` |
| `14.750` | `2.416.640.000` | `3.108847` | `22.3952` | `3.114526` | `22.5228` | `-0.005680` |
| `15.000` | `2.457.600.000` | `3.099651` | `22.1902` | `3.106776` | `22.3489` | `-0.007126` |
| `15.250` | `2.498.560.000` | `3.091232` | `22.0042` | `3.099501` | `22.1869` | `-0.008269` |
| **`15.500`** *(midpoint)* | `2.539.520.000` | `3.084392` | `21.8542` | `3.088955` | `21.9541` | `-0.004563` |
| `15.750` | `2.580.480.000` | `3.075927` | `21.6700` | `3.082322` | `21.8090` | `-0.006395` |
| `16.000` | `2.621.440.000` | `3.068309` | `21.5055` | `3.074674` | `21.6428` | `-0.006365` |
| `16.250` | `2.662.400.000` | `3.060159` | `21.3309` | `3.061370` | `21.3568` | `-0.001211` |
| `16.500` | `2.703.360.000` | `3.053779` | `21.1953` | `3.054469` | `21.2099` | `-0.000690` |
| `16.750` | `2.744.320.000` | `3.045518` | `21.0209` | `3.046688` | `21.0455` | `-0.001170` |
| `17.000` | `2.785.280.000` | `3.036925` | `20.8411` | `3.039848` | `20.9021` | `-0.002923` |
| **`17.250`** *(inizio finestra tail)* | `2.826.240.000` | `3.031268` | `20.7235` | `3.031512` | `20.7286` | `-0.000244` |
| `17.500` | `2.867.200.000` | `3.024562` | `20.5850` | `3.025798` | `20.6104` | `-0.001236` |
| **`17.750`** *(ultimi 560 step)* | `2.908.160.000` | `3.018985` | `20.4705` | `3.018906` | `20.4689` | `+0.000078` |
| `18.000` | `2.949.120.000` | `3.013265` | `20.3538` | `3.012547` | `20.3391` | `+0.000718` |
| `18.250` | `2.990.080.000` | `3.009470` | `20.2767` | `3.008453` | `20.2560` | `+0.001017` |
| **`18.310`** *(finale)* | `2.999.910.400` | **`3.009246`** | **`20.2721`** | **`3.008161`** | **`20.2501`** | **`+0.001085`** |

### 3.3 Analisi per Finestre (`window_deltas.json`, senza interpolazione)

| Finestra | Intervallo step | `CD-C0-s1337` ($\Delta\text{CE}$) | Storico 3B ($\Delta\text{CE}$) | Nota protocollare |
|---|---|---:|---:|---|
| **Cooldown completo** | `12.750 → 18.310` | **`-0.180892`** | `-0.178452` | Guadagno totale di validazione in cooldown |
| **Adattamento iniziale** *(Audit Punto 1)* | `12.750 → 13.750` | **`-0.054030`** | `-0.046127` | Primi ~1.000 step dopo il cambio mix + full softmax |
| **Prima metà cooldown** | `12.750 → 15.500` | `-0.105747` | `-0.097659` | `58,5%` del drop totale di `C0` |
| **Seconda metà cooldown** | `15.500 → 18.310` | `-0.075146` | `-0.080794` | `41,5%` del drop totale di `C0` |
| **Coda finale (`1.060` step)** *(Audit Punto 1)* | `17.250 → 18.310` | **`-0.022021`** | `-0.023351` | Registra la discesa nell'ultimo ~19% del cooldown |
| **Ultimi `560` step (`LR ≤ 0.10×`)** | `17.750 → 18.310` | **`-0.009738`** | `-0.010745` | Margine diretto nella regione di taglio di `T2` |

---

## 4. Benchmark Zero-Shot a 4 Task (`evaluation.json`)

Valutazione completa eseguita con `scripts/evaluate.py` (`zero_shot=true`, `limit=null`, **`truncated_requests=0`**, `batch_size=16`, commit harness `d6de81643928d653435c431bae19945d41d32520`, revisioni dataset identiche: `Rowan/hellaswag@218ec52e...`, `baber/piqa@142f6d73...`, `allenai/ai2_arc@210d026f...`).

| Task | `sample_len` | Metrica | `CD-C0-s1337` | Storico 3B | Diff (`C0 − Hist`) | Note |
|---|---:|---|---:|---:|---:|---|
| **HellaSwag** | `10.042` | `acc` (raw) | `29.64% ± 0.46%` (`0.296355 ± 0.004557`) | `29.61% ± 0.46%` (`0.296057 ± 0.004556`) | `+0.03 pp` | — |
| **HellaSwag** | `10.042` | **`acc_norm`** *(canonica)* | **`33.14% ± 0.47%`** (`0.331408 ± 0.004698`) | `32.95% ± 0.47%` (`0.329516 ± 0.004691`) | **`+0.19 pp`** | Entro `0,3` SE combinato |
| **PIQA** | `1.838` | **`acc` (raw)** *(canonica)* | **`63.87% ± 1.12%`** (`0.638738 ± 0.011208`) | `64.15% ± 1.12%` (`0.641458 ± 0.011189`) | **`-0.27 pp`** | Entro `0,2` SE combinato |
| **PIQA** | `1.838` | `acc_norm` | `63.93% ± 1.12%` (`0.639282 ± 0.011204`) | `63.17% ± 1.13%` (`0.631665 ± 0.011254`) | `+0.76 pp` | — |
| **ARC-Easy** | `2.376` | **`acc` (raw)** *(canonica)* | **`54.00% ± 1.02%`** (`0.539983 ± 0.010227`) | `54.59% ± 1.02%` (`0.545875 ± 0.010217`) | **`-0.59 pp`** | Entro `0,4` SE combinato |
| **ARC-Easy** | `2.376` | `acc_norm` | `47.39% ± 1.02%` (`0.473906 ± 0.010246`) | `47.60% ± 1.02%` (`0.476010 ± 0.010248`) | `-0.21 pp` | — |
| **ARC-Challenge** | `1.172` | `acc` (raw) | `22.87% ± 1.23%` (`0.228669 ± 0.012273`) | `22.35% ± 1.22%` (`0.223549 ± 0.012175`) | `+0.51 pp` | — |
| **ARC-Challenge** | `1.172` | **`acc_norm`** *(canonica)* | **`25.43% ± 1.27%`** (`0.254266 ± 0.012725`) | `26.88% ± 1.30%` (`0.268771 ± 0.012955`) | **`-1.45 pp`** | Entro `0,8` SE combinato (`√(1.27²+1.30²)=1.82 pp`) |

---

## 5. Dinamica di Training, Profilo Sistemi su `A100-SXM4-40GB` & Generazione

### 5.1 Throughput (`tok/s`), Ricompilazione `torch.compile` e Memoria
| Fase | Step | Candidati Softmax (`P`) | Steady-state Median `tok/s` (`C0` A100) | Steady-state Mean `tok/s` (`C0` A100) | Storico 3B Median `tok/s` | Speedup A100 vs Storico | Peak VRAM (`train.log`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Stage 1 (`P=10,240`)** | `1–10.437` | `10.240` | `213.719` | `211.796` | `84.676` | `~2,52×` | `19,17 GiB` |
| **Stage 1 (`P=14,336`)** | `10.438–12.817` | `14.336` | `209.508` | `207.678` | `74.040` | `~2,83×` | `19,17 GiB` |
| **Cooldown (`P=32,768`)** | `12.818–18.310` | `32.768` *(full)* | `189.513` | `187.850` | `70.629` | `~2,68×` | **`19,25 GiB`** |

- **Eventi di compilazione e checkpoint osservati in `metrics.jsonl` / `train.log`:**
  - Step `1`: autotuning iniziale `torch.compile(mode='max-autotune-no-cudagraphs')` (`524 tok/s`).
  - Step `9.155 → 9.160`: salvataggio `mix_start.pt` (finestra a `117.260 tok/s`).
  - Step `10.430 → 10.440` (`P=10.240 → 14.336`): la ricompilazione per la nuova forma softmax richiede `120,51 s` (throughput finestra riportato `13.596 tok/s`), poi torna immediatamente a `212.200 tok/s` allo step `10.450`.
  - Step `12.810 → 12.820` (`stage1_end.pt` + `P=14.336 → 32.768` full softmax): richiede **`196,53 s`** (`8.337 tok/s`), quindi si stabilizza immediatamente a `192.694 tok/s` allo step `12.830`.
- **Ripartizione temporale totale (`15.425,48 s` = `4,285 h`):** Stage 1 (`start → 12.810`) = `10.412,3 s` (`2,892 h`), Cooldown (`12.810 → complete`) = **`5.013,2 s` (`1,393 h`, ~83,5 min)** — contro `11,010 h` complessive (`39.635,23 s`) della run storica su RTX 3090.

### 5.2 Stabilità Ottimizzazione (`grad_norm`, `muon_update_rms`, `muon_weight_rms`)
- **`grad_norm`:** decresce in modo pulito e senza divergenze: media `0.2534` in `P=10.240` (picco iniziale `1.2911` allo step `1`), `0.2274` in `P=14.336`, `0.2167` in Cooldown (`0.2002` allo step finale `18.310`). Allo step di transizione `12.810 → 12.820` sale brevemente da `0.2446` a `0.2692` e rientra subito a `0.2259` allo step `12.830`.
- **Training loss alla transizione `12.810 → 12.830`:** la finestra media `12.820` registra `2.9166` (7 step pre-switch + 3 post-switch), `12.830` registra `2.9654` (prima finestra pura a `P=32.768`), per poi scendere regolarmente fino a **`2.7112`** allo step `18.310`. *(Come da protocollo `docs/BASELINE.md`, le loss di training a `P` diverso non si confrontano tra loro).*
- **`muon_update_rms` e `muon_weight_rms`:** grazie all'ortogonalizzazione di Muon, `muon_update_rms` resta costante attorno a `0.180` in tutte le fasi (medie `0.1799`, `0.1802`, `0.1804`; ultimo step `0.1794`), mentre `muon_weight_rms` cresce durante Stage 1 (`0.01455 → 0.05861`) e si contrae lievemente durante il Cooldown (`0.05861 → 0.05606`) per effetto del weight decay (`0.1`) al calare dell'LR.

### 5.3 Generazione Qualitativa (`generate_samples.json`, `--seed 1337`, `128` token)
I campioni di generazione (`341–400 tok/s`) confermano il comportamento atteso da un modello da `146,5M` parametri preaddestrato su 3B token con `10%` di mix QA/style:
- **Prompt 0 (testo enciclopedico/ML su LR warmup):** inglese sintatticamente fluente e coerente sul dominio ML, pur con contenuto concettuale generico/allucinato (*"memory capacity of 3 to 20 times larger..."*).
- **Prompt 1 (`Question: Why does water expand when it freezes? Answer:`):** adotta correttamente il formato `Question:/Answer:`, rimane in tema acqua/ebollizione/congelamento, ma mostra ripetizioni e confusione fattuale tipiche della scala 146M/3B.
- **Prompt 2 (`def binary_search(arr, target):`):** mostra degenerazione ripetitiva su liste di interi e dichiarazioni pseudo-C (`int search_type`), coerente con una piccola quota di codice nel corpus generale.

---

## 6. Come questi risultati ci guidano per gli esperimenti e le implementazioni future

1. **Margine di segnale reale per `T1` (`1−√ → 0`) e `T2` (`linear → 10%`):**
   - Su `CD-C0-s1337`, la discesa nella seconda metà del cooldown (`15.500 → 18.310`) vale **`-0.075146` nats**, e negli ultimi **`560` step (`17.750 → 18.310`, dove `LR ≤ 0.10×` picco)** la CE scende ancora di **`-0.009738` nats** (`-0.022021` negli ultimi `1.060` step).
   - Questo conferma direttamente sui nostri dati quanto stimato sul log storico (`-0.010745` nats): nella regione sotto il `10%` dell'LR di picco esiste un segnale misurabile di **`~0.010` nats** (`~2×` la soglia minima `δ_min = 0.005`), ma **stretto** rispetto a eventuale rumore GPU se `3ε` dovesse avvicinarsi a `0.01` nats. Pertanto la scelta in [`AUDIT_RESPONSE.md`](../../AUDIT_RESPONSE.md) di mantenere `T2` invariato e accettare un eventuale esito `inconclusive` è pienamente validata.
   - Inoltre, `C0` guadagna `-0.054030` nats già nei primi `1.000` step (`12.750 → 13.750`, vs `-0.046127` storico): questo rende fondamentale il confronto tra `T1` e `C0/C1` proprio sulla finestra `12.750 → 13.750` e sul recupero/coda `17.250 → 18.310`, senza mai interrompere `T1` prematuramente.

2. **Perché `C1` (`linear → 0` da `stage1_end.pt`) è la prossima run critica:**
   - Avendo eseguito `C0` su `NVIDIA A100-SXM4-40GB` anziché `RTX 3090`, non abbiamo ancora il valore empirico di $\varepsilon = |\text{CE}(C_0) - \text{CE}(C_1)|$ su questo hardware in `bf16` con resume e ricompilazione a step `12.818`.
   - Lanciare `CD-C1-s1337` da `/workspace/runs/CD-C0-s1337/stage1_end.pt` (`SHA256 3c7f04632ae...`) è il passo che **fissa $\varepsilon$ e $\delta = \max(0.005,\; 3\varepsilon)$**, verificando la resume-equivalence reale end-to-end e stabilendo la barra di significatività effettiva per `T1` e `T2`.

3. **Impatto pratico di `validation_bs20.json` vs `validation_bs4.json` vs `metrics.jsonl` step `18.310`:**
   - Su `A100-SXM4-40GB`, `evaluate_loss.py --batch-size 20` produce **`3.0092464610934258`**, identico **alla 16ª cifra decimale** (`Δ = 0`) all'evento `validation` di `train.py` allo step `18.310`.
   - `--batch-size 4` produce `3.0092674717307090`: uno scarto di appena **`+2.10 × 10⁻⁵` nats**, cioè **`238×` più piccolo** del pavimento minimo `0.005` nats di $\delta$.
   - Poiché sulla `A100-SXM4-40GB` (40 GB VRAM) `--batch-size 20` non ha alcun vincolo di memoria e coincide esattamente con il `micro_batch=20` del trainer, raccomandiamo di fissare **`--batch-size 20` su `A100-SXM4-40GB`** come metrica primaria unificata per tutti i bracci (`C0`, `C1`, `T1`, `T2`, eventuale `T3`), mantenendo `--batch-size 4` solo come controllo secondario.

4. **Raccomandazioni operative per `C1`, `T1`, `T2` (ed estensioni) da `/workspace/runs/CD-C0-s1337/stage1_end.pt`:**
   - **Budget temporale molto più leggero su `A100-40GB`:** il cooldown completo di `C0` (`5.493` step) è durato solo **`1,39 h` (`~83,5 min`)** incluse le validazioni periodiche e la ricompilazione iniziale. Di conseguenza, i tre branch `C1 + T1 + T2` richiederanno complessivamente **`~4,2–4,5 h` GPU** di training (più `~15–20 min` di harvest ciascuno), liberando ampio margine per l'eventuale decisione di giovedì 26 (`T3` ~`1,4 h`, oppure `Seed 1338` ~`5,7 h` trunk+branch).
   - **Coerenza hardware e riproducibilità:** tutti i branch **devono** girare con `MINIPLE_GPU=A100-40GB` sullo stesso volume `miniple-workspace`, montando `/workspace/data/ultrafineweb_3b` intatto (`data_fingerprint = 2d5d8bebb...`) e partendo da `/workspace/runs/CD-C0-s1337/stage1_end.pt` su `origin/feat/decay-shape` (PR #2) dopo aver apposto il tag `proposal-v1`.
   - **Chiusura completezza artefatti:** ricordarsi di generare anche `evaluation_metadata.json` e `run.json` (oltre alla riga in `experiments/LEDGER.md`) per `CD-C0-s1337` e per ogni branch successivo come previsto da [`REGOLE_FERREE.md`](../../infra/REGOLE_FERREE.md).
