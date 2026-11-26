# Experiment 1 — WSD Cooldown Curve Shape & Decay Floor (`EXP01_CURVE_SHAPE_REPORT`)

**Data chiusura:** 2026-11-24  
**Traccia:** Track A — Quality at equal tokens (`2,999,910,400` token)  
**Stato:** Chiuso (*preliminary*, singolo seed `1337` su `NVIDIA A100-SXM4-40GB`; **H1 e H2 entrambe inconcludenti** rispetto a `δ = 0.005`)  
**Proposta Pre-Registrata:** [`experiments/PROPOSAL_EXP1.md`](../../experiments/PROPOSAL_EXP1.md) (tag Git `proposal-v1`, identico a `proposal-v1:templates/PROPOSAL.md`)  
**Registro & Evidenze:** [`experiments/LEDGER.md`](../../experiments/LEDGER.md), [`experiments/runs/`](../../experiments/runs/), [`experiments/MODAL_WORKFLOW.md`](../../experiments/MODAL_WORKFLOW.md)

---

## 1. Setup & Metodologia

### 1.1 Protocollo Track A & Architettura
- **Budget token esatto:** `2,999,910,400` token predetti in `18,310` step di ottimizzazione da `163,840` token/step (`micro_batch = 20 × seq_len = 2048 × grad_accum = 4`).
  - **Warmup:** `62` step (`10,158,080` token; richiesti `10,000,000`) fino al picco LR `6.00e-04` (AdamW) e `8.00e-04` (Muon).
  - **Stage 1 (LR stabile):** `12,817` step (`2,099,937,280` token; richiesti `2,100,000,000`); il data mix inizia allo step `9,155` (`1,499,955,200` token: `75%` Ultra-FineWeb L2, `12.5%` L3 QA, `12.5%` L3 Multi-Style).
  - **Cooldown (Decay):** `5,493` step (`899,973,120` token; richiesti `900,000,000`), con data mix `50%` L2, `25%` L3 QA, `25%` L3 Multi-Style e passaggio alla softmax a vocabolario completo (`P = 32,768`; in precedenza schedule PR #360 con `P = 10,240` allo step `0` e `P = 14,336` allo step `10,437`).
- **Parametri modello (`model.py`):** **`146,496,016`** parametri unici addestrabili (**`87,736,320`** ottimizzati con Muon, `weight_decay = 0.1` + **`58,759,696`** ottimizzati con AdamW, `weight_decay = 0.0`). Architettura MiniPLE v2 invariata: `18` layer, `d_model = 640`, `d_ff = 3072`, `n_heads = 8`, `n_kv_heads = 2`, `head_dim = 64`, `local_window = 256`, pattern `GGLLLGLLLGLLLGLLLG` (`global_nope = true`), `ple_dim = 64`, `144` attention sink appresi, `token_embedding` condivisa (*tied*) con l'head di output.
- **Riferimento di validazione e tokenizer congelato (`baselines/validation/`):**
  - Protocollo di validazione: primi `128 × 2048 = 262,144` target di `baselines/validation/val_l2.bin` a vocabolario completo (`V = 32,768`).
  - `baselines/validation/val_l2.bin` (`10,000,002` byte, `5,000,001` token `uint16`): SHA256 `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8`.
  - `baselines/validation/tokenizer.json` (`3,865,175` byte, vocabolario `32,768`, delimitatore `<|bos|>` ID `32759`): SHA256 `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272`.
  - `baselines/validation/metadata.json` (`996` byte): SHA256 `5d1f25d2b20cf5a19b46e688ab3bee26ada94eefbba0dd62b30aa330a7c41aae`.

### 1.2 Infrastruttura Modal, Stack Software & Preparazione Dati
- **Infrastruttura approvata:** esecuzione su **`NVIDIA A100-SXM4-40GB`** (`40,960 MiB`) su Modal Cloud (volume persistente `miniple-workspace`), approvata dal docente il 2026-11-23 in sostituzione della singola `RTX 3090` prevista da [`docs/PROTOCOL.md`](../PROTOCOL.md) (deviazione dichiarata esplicitamente).
- **Stack software verificato (`env_freeze_train.txt`, `gpu_info_train.txt`):** `torch==2.8.0+cu128`, `flash_attn==2.8.3.post1`, `liger_kernel==0.8.4`, `triton==3.4.0`, `datasets==5.0.1`, `tokenizers==0.23.3`, `huggingface_hub==1.33.0`, `numpy==2.5.5`, `pyarrow==26.0.1`, `lm_eval==0.4.14.dev0` (commit `d6de81643928d653435c431bae19945d41d32520`), `torch.bfloat16`, `torch.compile(mode='max-autotune-no-cudagraphs')`. Driver/CUDA: `610.57.04` / `13.3` su `CD-C0-s1337`; `620.70.06` / `13.5` su `SMOKE-gpu-2`, `CD-C1-s1337`, `CD-T1-s1337`, `CD-T2-s1337`.
- **Preparazione dati singola su CPU (`PREP-data`):** corpus ricostruito una sola volta da `v1.0.2` (`ab78ea34b49edc000e8dc05128857ce6b036c721`) nel secondo container CPU-only (`8 CPU, 32 GB`, `~7.9 CPU-h`, parte dell'app `ap-grAsdvg9m8DTkQUq24He62` da `14.91 CPU-h` / `$1.1780` totali inclusa `PREP-data-a1`) e mai rigenerato:
  - SHA256 `data/ultrafineweb_3b/metadata.json`: `72b2c7cd7bffdf2010194fbcd37c95e100f7d08161a4437647b57fbf3d88c12a`
  - `data_fingerprint`: `2d5d8bebb022b2b7b1d29259c5c4b852140409f234f2c67b5bb5ac70982d57b3`
  - File di training verificati (`data_hashes.txt`): `stage1_l2.bin` (`9f00d14ab300ca87c502f5f7ac5a74b2a17c2acab62f82e9f8513501cbdde454`), `decay_l2.bin` (`138786abc20a07f3e162b815ac71029fe65dbfd07cec06ea013499b0323fe007`), `decay_l3_qa.bin` (`1c50faaeecd7f1b4dfbe3633c2482328336eab3125944c5cfde99382252f5b4c`), `decay_l3_style.bin` (`4781f76e372668310009b5f67578fb6393856212ac2853c3bf6554df4cd510de`), identici in tutti i 4 bracci.

### 1.3 Disegno Trunk-and-Branch, Preflight `SMOKE-gpu-2` & Soglia `δ`
- **Trunk comune:** `CD-C0-s1337` (tag `v1.0.2`, commit `ab78ea34b49edc000e8dc05128857ce6b036c721`) ha eseguito l'intera corsa da zero fino a `18,310` step salvando il checkpoint di fine Stage 1 `CD-C0-s1337/stage1_end.pt` allo step **`12,817`** (**`2,099,937,280`** token) con SHA256 **`3c7f04632ae8d3e1f6f9c78db83ec989560a4ba2257d4d5dbddd152aca2e01d8`**.
- **Preflight verificato (`SMOKE-gpu-2`):** eseguito su `main` (`11094bdd6f28f7afb9a1fc94c3ec7b70fd16d9c3`, `NVIDIA A100-SXM4-40GB`, `GPU-117e3e4f-13c7-01e2-dfbd-a08fcc558ab0`, `0.031 GPU-h` / `112.8 s`, `$0.0675`, log salvato in [`experiments/runs/SMOKE-gpu-2/smoke_check.log`](../../experiments/runs/SMOKE-gpu-2/smoke_check.log)):
  - `check_starter.py`: **PASS** (`19` file Python)
  - `verify_artifacts.py --checkpoints none`: **PASS** (`baselines/validation/manifest.json`, `3` file)
  - `unittest`: **46/46 OK** in `22.812 s`
  - `check_cooldown_branch.py --gpu`: **PASS** con **`|ΔCE| = 0.000e+00`** e **`max |Δweight| = 0.000e+00`** per il re-branch lineare vs controllo, e accettazione/blocco corretti per `1-sqrt` e guard di resume.
- **Branch di cooldown:** da `CD-C0-s1337/stage1_end.pt` (commit `11094bdd6f28f7afb9a1fc94c3ec7b70fd16d9c3`, tag `run/CD-C1-s1337`, `run/CD-T1-s1337`, `run/CD-T2-s1337`) per i restanti `5,493` step (`899,973,120` token):
  - `CD-C1-s1337`: `--decay-shape linear --decay-floor 0.0` (misura del rumore GPU `ε`)
  - `CD-T1-s1337`: `--decay-shape 1-sqrt --decay-floor 0.0` (ipotesi H1: forma del cooldown)
  - `CD-T2-s1337`: `--decay-shape linear --decay-floor 0.1` (ablation H2: importanza del floor a `0.0`)
- **Regola decisionale pre-registrata (tag `proposal-v1`, [`experiments/PROPOSAL_EXP1.md`](../../experiments/PROPOSAL_EXP1.md)):** metrica primaria fissata su `scripts/evaluate_loss.py --batch-size 20` (`validation_bs20.json`) e soglia di significatività:
  $$\delta = \max(0.005,\; 3\varepsilon), \qquad \varepsilon = |\text{CE}(C_0) - \text{CE}(C_1)|$$
  - **H1 (`T1`, forma `1-sqrt`):** confermata solo con `CE(T1) ≤ min(C0, C1) − δ = 3.004246`; misurato `3.007846` → **inconcludente**.
  - **H2 (`T2`, floor `0.1`):** confermata solo con `CE(T2) ≥ max(C0, C1) + δ = 3.014336`; misurato `3.013402` → **inconcludente**.

---

## 2. Risultati Quantitativi (`C0`, `C1`, `T1`, `T2`, `T3`)

### 2.1 Cross-Entropy Finale, Finestre di Cooldown, Risorse & Provenienza
Valori estratti da `validation_bs20.json`, `validation_bs4.json`, `window_deltas.json` (punti programmati senza interpolazione), `gpu_info_train.txt`, `train.log`, `checkpoint_hashes.txt` ed [`experiments/LEDGER.md`](../../experiments/LEDGER.md). Riferimento storico 3B (`baselines/3b/evaluation_metadata.json`, `metrics.jsonl`): CE `3.0081611946225166`, Perplexity `20.250129622081722`, `final_l3_mix.pt` SHA256 `3b9c1ed9daff59f26beb115bb4631aa0ec802171832a6d44493609d40d766e4a`.

| Braccio / Run ID | Config Cooldown | CE `bs=20` (Primaria) | PPL (`bs=20`) | CE `bs=4` (Backup) | `Δ` vs `C0` (`bs=20`) | `Δ` vs Storico 3B | `ce_12750` | `ce_13750` | `Δ_early` (`12750→13750`) | `ce_17250` | `ce_18310` | `Δ_tail` (`17250→18310`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Storico 3B** | `linear -> 0.0` (RTX 3090, corpus 6B) | `3.0081611946225166` | `20.250129622081722` | `[DATO MANCANTE]` | `-0.001085` | `0.000000` | `3.186613` | `3.140487` | `-0.046127` | `3.031512` | `3.008161` | `-0.023351` |
| **`CD-C0-s1337`** | `linear -> 0.0` (da step `0`) | `3.0092464610934258` | `20.272118338442233` | `3.0092674717307091` | `0.000000` | `+0.001085` | `3.190139` | `3.136109` | `-0.054030` | `3.031268` | `3.009246` | `-0.022021` |
| **`CD-C1-s1337`** | `linear -> 0.0` (da `stage1_end`) | `3.0093361139297485` | `20.273935872821884` | `3.0093358755111694` | `+0.000090` | `+0.001175` | `3.190139` | `3.136283` | `-0.053856` | `3.031364` | `3.009336` | `-0.022028` |
| **`CD-T1-s1337`** | `1-sqrt -> 0.0` (da `stage1_end`) | `3.0078456923365593` | `20.243741667655122` | `3.0078413933515549` | **`-0.001401`** | `-0.000316` | `3.190139` | `3.106395` | **`-0.083744`** | `3.019213` | `3.007846` | `-0.011368` |
| **`CD-T2-s1337`** | `linear -> 0.1` (da `stage1_end`) | `3.0134017392992973` | `20.356529885234686` | `3.0133778229355812` | **`+0.004155`** | `+0.005241` | `3.190139` | `3.138173` | `-0.051966` | `3.040734` | `3.013402` | `-0.027332` |
| **`CD-T3-s1337`** | `1-sqrt -> 0.1` (condizionale) | `[DATO MANCANTE]` | `[DATO MANCANTE]` | `[DATO MANCANTE]` | `[DATO MANCANTE]` | `[DATO MANCANTE]` | `[DATO MANCANTE]` | `[DATO MANCANTE]` | `[DATO MANCANTE]` | `[DATO MANCANTE]` | `[DATO MANCANTE]` | `[DATO MANCANTE]` |

**Dettaglio hardware, tempi, VRAM, costi e hash dei checkpoint finali (`final_l3_mix.pt`):**

| Run ID | GPU UUID (`gpu_info_train.txt` & `eval`) | GPU-h (train + harvest) | Peak VRAM (`train.log`) | Costo USD (`LEDGER.md`) | SHA256 `final_l3_mix.pt` |
|---|---|---:|---:|---:|---|
| **`CD-C0-s1337`** | `GPU-ea8a7372-4f5a-3994-3b2b-c1f785e24ddb` | `4.43` (`4.29 + 0.14`) | `19.25 GiB` | `$9.68` (`$9.6779`) | `e2a570f34dc05556f616cd6fa9bbe131f66ca2e6aa76098020efbed0b9fd0a58` |
| **`CD-C1-s1337`** | `GPU-83853140-7464-e53d-8bde-07d38c6d5de2` | `1.56` (`1.401 + 0.157`) | `19.24 GiB` | `$3.40` (`$3.3962`) | `a53f28e57a4c00cc0569cafdeb2654b2c49a33e0761afb218e4d138895685e94` |
| **`CD-T1-s1337`** | `GPU-523dc005-7a4a-4f1f-27ae-0400ba9b5f1a` | `1.58` (`1.410 + 0.170`) | `19.24 GiB` | `$3.45` (`$3.4457`) | `95096c4b8186835a80663ee165ddcdc058837c31722769eca2a3d245f50ead16` |
| **`CD-T2-s1337`** | `GPU-abfe8376-9ee5-7caf-1951-686eda47b4a3` | `1.56` (`1.426 + 0.138`) | `19.24 GiB` | `$3.41` (`$3.4117`) | `2f8dcb7a15b31355817249c44bc81d75f0cafb1e0f21c5ffd10bc3109a05425c` |
| **`CD-T3-s1337`** | `[DATO MANCANTE]` | `[DATO MANCANTE]` | `[DATO MANCANTE]` | `[DATO MANCANTE]` | `[DATO MANCANTE]` |

- **Calcolo soglia pre-registrata:**
  - $\varepsilon = |3.0092464610934258 - 3.0093361139297485| = 0.0000896528\text{ nats}$ (`~0.000090` nats).
  - $3\varepsilon = 0.0002689585\text{ nats}$.
  - $\delta = \max(0.005,\; 3\varepsilon) = 0.005000\text{ nats}$.
- **Totali complessivi di Esperimento 1 (`experiments/LEDGER.md`):** `9.19` (`9.1878`) GPU-h (`$20.0494` inclusi `SMOKE-gpu-1/2` e 2 lanci duplicati bloccati dal guard da `$0.0012` ciascuno) + `14.91` CPU-h (`$1.1780`) + storage volume (`$0.0994`) = **`$21.3292` metered** (**`$0.00` net billed** dopo crediti/free allowance Modal).

### 2.2 Benchmark Zero-Shot a 4 Task (`evaluation.json`, senza `--limit`)
Tutti i 4 bracci completati sono stati valutati con `zero_shot = true`, `limit = null`, `truncated_requests = 0` sulle stesse revisioni dataset di `baselines/3b/evaluation.json` (`Rowan/hellaswag@218ec52e...`, `baber/piqa@142f6d73...`, `allenai/ai2_arc@210d026f...`). Le metriche canoniche sono `acc_norm` per HellaSwag e ARC-Challenge, e `acc` per PIQA e ARC-Easy; entrambi i valori (`acc` e `acc_norm`) sono riportati integralmente di seguito.

| Task (`sample_len`) | Metrica | Storico 3B | `CD-C0-s1337` | `CD-C1-s1337` | `CD-T1-s1337` | `CD-T2-s1337` | `CD-T3-s1337` |
|---|---|---:|---:|---:|---:|---:|---:|
| **HellaSwag** (`10,042`) | `acc ± stderr` | `29.61% ± 0.46%` (`0.296057 ± 0.004556`) | `29.64% ± 0.46%` (`0.296355 ± 0.004557`) | `29.67% ± 0.46%` (`0.296654 ± 0.004558`) | `29.83% ± 0.46%` (`0.298347 ± 0.004566`) | `29.88% ± 0.46%` (`0.298845 ± 0.004568`) | `[DATO MANCANTE]` |
| **HellaSwag** (`10,042`) | **`acc_norm ± stderr`** | `32.95% ± 0.47%` (`0.329516 ± 0.004691`) | `33.14% ± 0.47%` (`0.331408 ± 0.004698`) | `33.05% ± 0.47%` (`0.330512 ± 0.004694`) | `32.93% ± 0.47%` (`0.329317 ± 0.004690`) | `33.10% ± 0.47%` (`0.331010 ± 0.004696`) | `[DATO MANCANTE]` |
| **PIQA** (`1,838`) | **`acc ± stderr`** | `64.15% ± 1.12%` (`0.641458 ± 0.011189`) | `63.87% ± 1.12%` (`0.638738 ± 0.011208`) | `63.98% ± 1.12%` (`0.639826 ± 0.011200`) | `63.60% ± 1.12%` (`0.636017 ± 0.011226`) | `63.33% ± 1.12%` (`0.633297 ± 0.011244`) | `[DATO MANCANTE]` |
| **PIQA** (`1,838`) | `acc_norm ± stderr` | `63.17% ± 1.13%` (`0.631665 ± 0.011254`) | `63.93% ± 1.12%` (`0.639282 ± 0.011204`) | `64.15% ± 1.12%` (`0.641458 ± 0.011189`) | `64.25% ± 1.12%` (`0.642546 ± 0.011182`) | `64.31% ± 1.12%` (`0.643090 ± 0.011178`) | `[DATO MANCANTE]` |
| **ARC-Easy** (`2,376`) | **`acc ± stderr`** | `54.59% ± 1.02%` (`0.545875 ± 0.010217`) | `54.00% ± 1.02%` (`0.539983 ± 0.010227`) | `54.21% ± 1.02%` (`0.542088 ± 0.010223`) | `53.75% ± 1.02%` (`0.537458 ± 0.010231`) | `53.58% ± 1.02%` (`0.535774 ± 0.010233`) | `[DATO MANCANTE]` |
| **ARC-Easy** (`2,376`) | `acc_norm ± stderr` | `47.60% ± 1.02%` (`0.476010 ± 0.010248`) | `47.39% ± 1.02%` (`0.473906 ± 0.010246`) | `47.26% ± 1.02%` (`0.472643 ± 0.010244`) | `47.10% ± 1.02%` (`0.470960 ± 0.010242`) | `46.84% ± 1.02%` (`0.468434 ± 0.010239`) | `[DATO MANCANTE]` |
| **ARC-Challenge** (`1,172`) | `acc ± stderr` | `22.35% ± 1.22%` (`0.223549 ± 0.012175`) | `22.87% ± 1.23%` (`0.228669 ± 0.012273`) | `22.61% ± 1.22%` (`0.226109 ± 0.012224`) | `23.29% ± 1.24%` (`0.232935 ± 0.012353`) | `22.53% ± 1.22%` (`0.225256 ± 0.012208`) | `[DATO MANCANTE]` |
| **ARC-Challenge** (`1,172`) | **`acc_norm ± stderr`** | `26.88% ± 1.30%` (`0.268771 ± 0.012955`) | `25.43% ± 1.27%` (`0.254266 ± 0.012725`) | `25.51% ± 1.27%` (`0.255119 ± 0.012739`) | `25.51% ± 1.27%` (`0.255119 ± 0.012739`) | `25.51% ± 1.27%` (`0.255119 ± 0.012739`) | `[DATO MANCANTE]` |

### 2.3 `[DATO MANCANTE]` & Limiti di Osservazione
1. **`CD-T3-s1337` (`1-sqrt -> 0.1`):** `[DATO MANCANTE]` — run non eseguita; l'estensione condizionale è stata scartata dopo aver osservato che entrambi gli effetti rispetto a `C0` restano sotto la soglia `δ = 0.005` (`T1`: `-0.001401` nats; `T2`: `+0.004155` nats).
2. **`PREP-data-a1`:** causa esatta del fallimento del primo container CPU-only (app `ap-grAsdvg9m8DTkQUq24He62`, `≈7.0 CPU-h`, `≈$0.55`) `[DATO MANCANTE]` nei file del repository (non salvata localmente; recuperabile solo dai log dell'app Modal).
3. **`SMOKE-gpu-1`:** file di log grezzo `[DATO MANCANTE]` (non salvato per l'app `ap-xAVh9EpCLVs13rEBnJlPpU`, `0.022 GPU-h`, `$0.0480`); preflight ripetuto con salvataggio completo in [`experiments/runs/SMOKE-gpu-2/smoke_check.log`](../../experiments/runs/SMOKE-gpu-2/smoke_check.log).
4. **Repliche multi-seed (`seed 1338`, `seed 1339`):** `[DATO MANCANTE]` — non eseguite sia per l'assenza di un effetto > `δ` su `T1`, sia per preservare il budget GPU residuo per le linee di ricerca di Experiment 2; il risultato è pertanto qualificato come *preliminary* ai sensi di [`docs/PROTOCOL.md`](../PROTOCOL.md).

---

## 3. Takeaway Tecnici

1. **Rumore di non-determinismo BF16 sullo stesso tronco (`ε`) — NON variabilità tra seed:**
   - Il confronto diretto tra il controllo continuo `CD-C0-s1337` (`3.0092464610934258`) e il re-branch lineare da `stage1_end.pt` `CD-C1-s1337` (`3.0093361139297485`) fissa **`ε = 0.0000896528` nats** (`~0.0000897` nats), `55.8×` più piccolo di `δ = 0.005` nats (`3ε = 0.000269` nats).
   - **Precisazione metodologica:** `ε` misura **esclusivamente il non-determinismo GPU BF16 sugli stessi pesi di tronco (`stage1_end.pt`)**, **NON** la variabilità tra seed indipendenti da zero (tuttora non misurata in Experiment 1, che usa un solo seed `1337`).
   - Anche la discrepanza fra `--batch-size 20` e `--batch-size 4` (`validation_bs20.json` vs `validation_bs4.json`) resta compresa tra `2.4×10⁻⁷` (`C1`) e `2.39×10⁻⁵` nats (`T2`), confermando la coerenza di valutazione su Modal A100.
2. **Dinamica di `1-sqrt` (`T1`) — effetto descrittivo nella direzione attesa, inconcludente rispetto a `δ`:**
   - Nei primi `1,000` step di cooldown (`12,750 → 13,750`), `T1` accelera la discesa della CE del **`55.0%`** rispetto al lineare (`-0.083744` nats contro `-0.054030` di `C0` e `-0.053856` di `C1`).
   - Nella coda (`17,250 → 18,310`), però, avendo già abbattuto l'LR molto prima, `T1` rallenta a **`-0.011368` nats** (quasi la metà di `C0`, `-0.022021`, e `C1`, `-0.022028`; negli ultimi `560` step `17,750 → 18,310` scende di soli `-0.004623` nats contro `-0.009738` di `C0`).
   - La CE finale (`3.0078456923365593`) mostra un effetto descrittivo di **`-0.001401` nats** rispetto a `C0` (nella direzione attesa da Hägele et al. 2024 e al di sopra del rumore numerico sullo stesso tronco `ε = 0.0000897`), ma resta al di sotto della soglia decisionale pre-registrata `δ = 0.005` nats (`3.007846 > 3.004246`). Sotto la regola pre-registrata, **H1 è inconcludente** e il risultato è **preliminare** (singolo seed `1337`, senza misura della variabilità cross-seed).
3. **Effetto descrittivo del floor a `0.1` (`T2`) — inconcludente rispetto a `δ`:**
   - Mantenere un floor `0.1 × peak_LR` (`T2`, `linear -> 0.1`) non offre vantaggi all'avvio (`Δ_early = -0.051966` vs `-0.054030` di `C0`), accumula un ritardo di `+0.009466` nats allo step `17,250` (`3.040734` vs `3.031268`), e pur recuperando parzialmente nella coda (`-0.027332` nats su `17,250 → 18,310`) chiude a `3.0134017392992973`: **`+0.004155` nats** (`+0.0042` arrotondato) rispetto a `C0` (`+0.004066` rispetto a `C1`).
   - Sotto la regola pre-registrata (`CE(T2) ≥ max(C0, C1) + δ = 3.014336`), **anche H2 è inconcludente** (`3.013402 < 3.014336`): l'incremento di `+0.0042` nats è un **effetto descrittivo nella direzione attesa** da Bergsma et al. 2025 su un **singolo seed** (risultato preliminare sotto `δ`), che ha comunque motivato la chiusura di Experiment 1 senza spendere budget su `T3`. Sui 4 benchmark zero-shot tutte le differenze tra `C0`, `C1`, `T1` e `T2` restano entro `1` errore standard.
4. **Headroom VRAM su `A100-SXM4-40GB` & riuso a costo `$0` per Experiment 2:**
   - Il picco VRAM registrato nei `train.log` è **`19.25 GiB`** su `CD-C0-s1337` e **`19.24 GiB`** su `CD-C1/T1/T2-s1337` su `40.00 GiB` disponibili (`40,960 MiB`), lasciando **`~20.75 GiB`** di margine libero per esperimenti successivi su A100 (es. aumento del micro-batch fisico o attivazione della full-softmax Liger dallo step `0`).
   - Il corpus congelato `data/ultrafineweb_3b` (`metadata.json` SHA256 `72b2c7cd...`, `data_fingerprint` `2d5d8beb...`) e la run di controllo `CD-C0-s1337` (`CE = 3.0092464610934258`) restano interamente riutilizzabili a **`$0`** come riferimento comune per le proposte di Experiment 2 in [`docs/ROADMAP_NEXT_STEPS.md`](../ROADMAP_NEXT_STEPS.md).
