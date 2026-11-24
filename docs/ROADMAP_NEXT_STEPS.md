# Roadmap Tecnica e Schede Sperimentali — Prossimi Passi MiniPLE (Traccia A)

> **Stato del documento**: Piano tecnico-scientifico di Fase 2 (24/11/2026) redatto su `main` dopo il merge di `origin/results/branches`.
> **Politica epistemica**: Tutti i numeri di codice, parametri, hash e metriche passate sono verificati direttamente sui file del repository. Nessuna esecuzione GPU futura è stata ancora lanciata: ogni stima di costo/VRAM/tempo o esito futuro non misurato è etichettata esplicitamente come **`[DATO MANCANTE - Da misurare]`** (distinguendo nettamente tra **fatti verificati**, **ipotesi progettuali** e **dati da misurare**).
> **Politica di implementazione**: Questo documento definisce il design sperimentale; **nessun file di codice (`.py`, `.sh`) è stato modificato su `main`**. Ogni implementazione dovrà avvenire esclusivamente su un branch `exp/*` dedicato, secondo [CONTRIBUTING.md](file:///home/matt/Uni/MiniPLE/CONTRIBUTING.md).

---

## 1. Contesto Tecnico Verificato & Vincoli di Partenza

### 1.1 Regole fisse di Traccia A (`docs/PROTOCOL.md` & `docs/TRACKS.md`)
- **Obiettivo primario**: Ridurre la *full-vocabulary next-token cross-entropy* (CE, in nats) sul protocollo congelato `128 × 2048 = 262.144` target in [val_l2.bin](file:///home/matt/Uni/MiniPLE/baselines/validation/val_l2.bin) (SHA256 `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8`) con il tokenizer congelato [tokenizer.json](file:///home/matt/Uni/MiniPLE/baselines/validation/tokenizer.json) (SHA256 `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272`).
- **Budget esatto di token**: **`2.999.910.400`** token predetti (`18.310` optimizer update × `163.840` token/update), partendo da pesi inizializzati casualmente.
- **Banda parametri consentita (±10%)**: **`131.846.415 – 161.145.617`** parametri unici inclusi (riferimento: `146.496.016`). Contano tutti i parametri presenti durante il training (inclusi eventuali expert MoE, lookup table, teste ausiliarie MTP); i pesi legati (`token_embedding` / `lm_head`) contano una sola volta ([docs/PROTOCOL.md](file:///home/matt/Uni/MiniPLE/docs/PROTOCOL.md#L7-L9)).
- **Riferimento storico 3B (`baselines/3b`)**: `CE = 3.0081611946225166` (su `RTX 3090`, con slice di training diverse dal corpus ricostruito).

### 1.2 Inventario esatto dei parametri della baseline (`model.py`)
Dalla definizione di `MiniPLEConfig` ([model.py](file:///home/matt/Uni/MiniPLE/model.py#L27-L66)) e `MiniPLE` ([model.py](file:///home/matt/Uni/MiniPLE/model.py#L277-L323)) con i parametri di default (`vocab_size=32.768`, `n_layers=18`, `d_model=640`, `d_ff=3.072`, `n_heads=8`, `n_kv_heads=2`, `head_dim=64`, `ple_dim=64`, `attention_pattern="GGLLLGLLLGLLLGLLLG"`):

| Componente (`model.py`) | Formula / Dimensioni | Parametri esatti | % sul totale | Gruppo ottimizzatore (`muon.py`) |
|---|---|---:|---:|---|
| `token_embedding` (legato a `lm_head`) | `32.768 × 640` | `20.971.520` | `14.32%` | AdamW (`lr=6e-4`, `wd=0.0`) |
| `ple_embedding` | `32.768 × 18 × 64` | **`37.748.736`** | **`25.77%`** | AdamW (`lr=6e-4`, `wd=0.0`) |
| `ple_context_norm` + `ple_context_proj` | `640 + (640 × 1.152)` | `737.920` | `0.50%` | AdamW (`640`) / Muon (`737.280`) |
| `GQAAttention` (18 layer) | `18 × (640 + 640×768 + 64 + 64 + 8 + 512×640)` | `14.759.568` | `10.08%` | Muon + AdamW (norme/sink) |
| `ReLU2MLP` (18 layer, `d_ff=3.072`) | `18 × (640 + 640×3.072 + 3.072×640)` | `70.790.400` | `48.32%` | Muon + AdamW (norme) |
| `PLEInjection` (18 layer) | `18 × (64 + 640×64 + 64×640 + 640)` | `1.487.232` | `1.02%` | Muon + AdamW (norme) |
| `final_norm` | `640` | `640` | `<0.01%` | AdamW |
| **Totale** | — | **`146.496.016`** | **100.00%** | **Muon `87.736.320` / AdamW `58.759.696`** |

- **Verifica incrociata**: La suddivisione Muon/AdamW (`87.736.320` / `58.759.696`) coincide al singolo parametro con l'output registrato in [CD-C0-s1337/train.log](file:///home/matt/Uni/MiniPLE/experiments/runs/CD-C0-s1337/train.log#L7-L8).
- **Margine residuo in banda ±10%**: `+14.649.601` parametri fino al tetto massimo di `161.145.617`.

### 1.3 Controllo di riferimento verificato (`CD-C0-s1337` e studio cooldown)
I risultati verificati sul corpus congelato su `NVIDIA A100-SXM4-40GB` (Modal, [LEDGER.md](file:///home/matt/Uni/MiniPLE/experiments/LEDGER.md), [validation_bs20.json](file:///home/matt/Uni/MiniPLE/experiments/runs/CD-C0-s1337/validation_bs20.json)) sono:

| Run ID | Configurazione | GPU-h | Costo USD | CE finale (`bs=20`) | $\Delta$ vs `C0` | Peak VRAM (`train.log`) |
|---|---|---:|---:|---:|---:|---:|
| **`CD-C0-s1337`** | Baseline v1.0.2 (`linear → 0.0`) | `4.43` | `$9.68` | **`3.0092464610934258`** | `0.000000` | `19.17 GiB` (Stage 1) / **`19.25 GiB`** (Cooldown) |
| **`CD-C1-s1337`** | Branch da `stage1_end.pt` (`linear → 0.0`) | `1.56` | `$3.40` | `3.0093361139297485` | `+0.000090` | — |
| **`CD-T1-s1337`** | Branch da `stage1_end.pt` (`1-sqrt → 0.0`) | `1.58` | `$3.45` | `3.0078456923365593` | `-0.001401` | — |
| **`CD-T2-s1337`** | Branch da `stage1_end.pt` (`linear → 0.1`) | `1.56` | `$3.41` | `3.0134017392992973` | `+0.004155` | — |

- **Rumore di riproducibilità e soglia**: $\varepsilon = |\text{CE}(C0) - \text{CE}(C1)| = 0.00008965$ nats; soglia pre-registrata $\delta = \max(0.005,\; 3\varepsilon) = 0.0050$ nats.
- **Throughput osservato su A100-40GB (`CD-C0-s1337/train.log`)**: `~209.000–215.000 tok/s` durante Stage 1 con `pr360`, `~189.000–190.000 tok/s` durante il cooldown full-softmax (e ~`166–167k tok/s` nei blocchi da 10 step che includono validazione o checkpoint).
- **Benchmark zero-shot `CD-C0-s1337`** ([evaluation.json](file:///home/matt/Uni/MiniPLE/experiments/runs/CD-C0-s1337/evaluation.json)): HellaSwag `acc_norm = 33.14% ± 0.47%`, PIQA `acc = 63.87% ± 1.12%`, ARC-Easy `acc = 54.00% ± 1.02%`, ARC-Challenge `acc_norm = 25.43% ± 1.27%`.

### 1.4 Regola ferrea di preservazione del dataset
- Il corpus ricostruito in `data/ultrafineweb_3b/` è congelato con:
  - **`metadata.json` SHA256**: `72b2c7cd7bffdf2010194fbcd37c95e100f7d08161a4437647b57fbf3d88c12a` ([data_hashes.txt](file:///home/matt/Uni/MiniPLE/experiments/runs/CD-C0-s1337/data_hashes.txt#L1))
  - **`data_fingerprint`**: `2d5d8bebb022b2b7b1d29259c5c4b852140409f234f2c67b5bb5ac70982d57b3`
- **Divieto assoluto di rigenerazione**: non rilanciare `prepare_data_cpu`. In caso di migrazione verso un nuovo volume Modal (`miniple-workspace`), trasferire `data/ultrafineweb_3b/` e `hashes/` dal volume esistente tramite `modal volume get` e `modal volume put`, verificando lo SHA256 esatto di `metadata.json` (`72b2c7cd...`) e di tutti i `.bin`. Solo così `CD-C0-s1337` (`3.0092464610934258`) resta valido come controllo diretto.

---

## 2. Rettifiche Critiche Verificate sul Codice

Prima di progettare le tre opzioni, l'audit diretto del codice su `main` corregge quattro ipotesi preliminari errate:

1. **`compile_ns` di Muon è già attivo di default**:
   In [train.py](file:///home/matt/Uni/MiniPLE/train.py#L275), `make_optimizer` istanzia già `MuonAdamW(..., compile_ns=args.compile and device.type == "cuda")`, e [scripts/train.sh](file:///home/matt/Uni/MiniPLE/scripts/train.sh#L77) passa sempre `--compile`. In [muon.py](file:///home/matt/Uni/MiniPLE/muon.py#L106-L108), `update_bucket` è dunque **già compilato** (`torch.compile(update_bucket, fullgraph=True, dynamic=False)`). Non esiste alcun guadagno residuo da "attivare `compile_ns`".
2. **`torch.compile` end-to-end del modello è già attivo di default**:
   In [train.py](file:///home/matt/Uni/MiniPLE/train.py#L381-L382) e [train.py](file:///home/matt/Uni/MiniPLE/train.py#L823-L825), `compile_training_model` esegue già `torch.compile(raw_model, mode=args.compile_mode, dynamic=False)` con `mode="max-autotune-no-cudagraphs"` ([scripts/train.sh](file:///home/matt/Uni/MiniPLE/scripts/train.sh#L77)). Solo `_liger_linear_ce` ([model.py](file:///home/matt/Uni/MiniPLE/model.py#L483-L487)) usa `@torch.compiler.disable` perché Liger esegue già un kernel CUDA fuso.
3. **Dimensionamento reale della VRAM su A100-40GB (`40×2` vs `80×1`)**:
   A `micro_batch=20`, il picco misurato è **`19.17 GiB`** in Stage 1 e **`19.25 GiB`** in cooldown full-softmax ([CD-C0-s1337/train.log](file:///home/matt/Uni/MiniPLE/experiments/runs/CD-C0-s1337/train.log#L314)). Poiché i pesi, i gradienti e gli stati di Muon+AdamW occupano ~`2–3 GiB` fissi mentre le attivazioni dei 18 layer scalano linearmente con `micro_batch`:
   - **`40×2` (`micro_batch=40, grad_accum=2`)**: occupa stimati **`~34–37 GiB`** (`[DATO MANCANTE - Da misurare]` su A100-40GB, e leggermente di più con `A2` `d_ff=4096`), restando dentro i `40 GiB` della A100-SXM4-40GB.
   - **`80×1` (`micro_batch=80, grad_accum=1`)**: richiederebbe **`> 65 GiB`** di attivazioni + stati → **OOM garantito su A100-40GB**. Pertanto `80×1` è escluso a priori; la configurazione massima ammissibile su A100-40GB è `40×2` (a `20` sequenze logiche impaccate per coppia).
4. **`DecayMixtureLoader` e vincoli aritmetici dei cicli (`train.py:106-127` & `629-633`)**:
   - In [train.py](file:///home/matt/Uni/MiniPLE/train.py#L124-L127), `DecayMixtureLoader.next_batch()` estrae **una sola sorgente** (`l2`, `qa`, oppure `style`) per ogni microbatch fisico secondo `stable_pattern` (lunghezza 8) e `cooldown_pattern` (lunghezza 4).
   - Inoltre, [train.py](file:///home/matt/Uni/MiniPLE/train.py#L629-L633) impone che `stable_mix_steps * grad_accum % 8 == 0` e `decay_steps * grad_accum % 4 == 0`. Con `stage1_steps=12.817`, `mix_start_steps=9.155` (`stable_mix_steps=3.662`) e `decay_steps=5.493`: con `grad_accum=2` ingenuo si avrebbe `3.662 × 2 = 7.324 ≡ 4 (mod 8)` e `5.493 × 2 = 10.986 ≡ 2 (mod 4)`, che **fallisce esplicitamente il controllo dei cicli**!
   - **Soluzione obbligata per B5**: implementare un **Logical-Batch-Preserving Packing (`40×2`)** mantenendo la geometria logica `20×4` a livello di `MemmapTokenLoader`/`DecayMixtureLoader`: ciascuno dei 2 passi fisici di accumulazione estrae **2 microbatch logici consecutivi da 20 sequenze** (`next_batch()` chiamato 2 volte) e li concatena lungo la dimensione batch in un tensore fisico `[40, 2048]` (e con `pr360` attivo, costruisce `sampled_candidates` preservando i due sub-batch da 20 o documentando l'equivalenza/scarto sul campionamento negativo — v. Opzione 1 §3.3). In questo modo:
     1. I cicli `8` e `4` e i contatori `source_microbatches` restano **identici al token** a `C0`.
     2. Ogni optimizer step vede esattamente la stessa sequenza di esempi `L2`/`QA`/`Style` di `C0`, evitando qualsiasi deriva in Traccia D ([docs/PROTOCOL.md](file:///home/matt/Uni/MiniPLE/docs/PROTOCOL.md#L23), [docs/CODE_GUIDE.md](file:///home/matt/Uni/MiniPLE/docs/CODE_GUIDE.md#L33)).

> **Nota tecnica su `scripts/check_starter.py`**: [check_starter.py](file:///home/matt/Uni/MiniPLE/scripts/check_starter.py#L17-L30) estrae `parse_args()` da `train.py` tramite AST in isolamento (non usare costanti di modulo dentro `parse_args()`) e verifica che `scripts/train.sh` senza override invochi `train.py` con i default `20×4`, `--sampled-softmax pr360` e `--full-softmax-at-decay` ([check_starter.py](file:///home/matt/Uni/MiniPLE/scripts/check_starter.py#L95-L103)). Ogni modifica a `train.py` e `scripts/train.sh` sui futuri branch `exp/*` dovrà mantenere intatti questi default quando non sovrascritti da variabili d'ambiente.

---

## 3. Schede Modulari e Indipendenti per le 3 Opzioni

---

### Opzione 1 — `A2 (PLE → Backbone)` + `B5 (Logical-Batch-Preserving 40×2)` + `A2-Headroom`

#### 1.1 Branch dedicato proposto
- **Nome branch**: `exp/ple-rebalance-b5` (creato da `main` pulito e verificato, come definito in [CONTRIBUTING.md](file:///home/matt/Uni/MiniPLE/CONTRIBUTING.md#L25)).
- **Tag immutabili previsti per le run**: `run/PLE-A2W-s1337`, `run/PLE-A2H-s1337`, ed eventuale `run/PLE-A2D-s1337` o `run/PLE-A2W-s1338` / `run/PLE-A2W-1sqrt-s1337`.

#### 1.2 Ipotesi tecnica e meccanismo sottostante
- **Ipotesi principale (`A2-Width`)**: Nella configurazione di default, `ple_embedding` immobilizza **`37.748.736` parametri (`25.77%`)** in una lookup table sparsa dimensionata per un orizzonte da 50B token. A **2,9999B token**, la frequenza media per token è troppo bassa per saturare `18 × 64 = 1.152` dimensioni PLE per voce di vocabolario, mentre i blocchi densi `ReLU2MLP` (`70.790.400` parametri, `48.32%`) limitano la capacità computazionale per token. Dimezzando `ple_dim` da `64 → 32` si liberano **`18.874.368`** parametri in `ple_embedding` (più `368.640` in `ple_context_proj` e `737.856` in `PLEInjection`), consentendo di espandere `d_ff` da `3.072 → 4.096` (`+23.592.960` parametri MLP densi) per un totale di **`150.108.112` parametri** (`+2.47%` rispetto a `C0`, pienamente dentro la banda ±10%).
- **Ipotesi causale (`A2-Headroom`)**: Poiché `A2-Width` (`150,11M`) ha `3,61M` parametri in più rispetto a `C0` (`146,50M`), l'ablation `A2-Headroom` (`ple_dim=64, d_ff=3.584`, **`158.292.496` parametri**, `+11,80M` vs `C0`, dentro la banda `161,15M`) isola l'effetto del puro aumento di capacità MLP mantenendo `ple_dim=64`.
  - *Criterio di falsificazione*: Se `A2-Width` (`150,11M`) batte `C0` di oltre `δ = 0.005` nats **e** supera o eguaglia `A2-Headroom` (`158,29M`, che ha `8,18M` parametri in più), il guadagno è causalmente attribuito al **ribilanciamento `PLE → Backbone`**. Se invece `A2-Headroom` batte nettamente `A2-Width`, il driver è la pura ampiezza MLP/capacità residua in banda. Se nessuna delle due supera `C0` di `δ = 0.005`, l'ipotesi di ribilanciamento a 3B è falsificata.
- **Ipotesi systems (`B5 Logical-Batch-Preserving 40×2`)**: Impaccare 2 microbatch logici da 20 sequenze in 1 microbatch fisico `[40, 2048]` (con `grad_accum=2`) su A100-40GB satura meglio i Tensor Core BF16 nelle GEMM (`M = 81.920` invece di `40.960`) e dimezza il numero di iterazioni di accumulo/dispatch per step, riducendo il tempo/costo per run a parità di ordine logico dei dati.
  - *Vincolo sulla verifica `B5`*: Poiché `B5` con `pr360` potrebbe alterare la granularità del set di candidati (v. sotto), è obbligatorio un test di equivalenza numerica pre-run su un sotto-insieme di step (`B5` vs `20×4`) prima di usarlo come vettore di accelerazione per `A2`.

#### 1.3 Modifiche architetturali e di codice richieste (da implementare solo sul branch `exp/ple-rebalance-b5`)
1. **`train.py`**:
   - Esporre in `parse_args()` (senza referenziare costanti globali esterne, per rispettare `check_starter.py`) gli argomenti architetturali opzionali con default uguali a `MiniPLEConfig`: `--ple-dim` (default `64`), `--d-ff` (default `3072`), `--n-layers` (default `18`), `--attention-pattern` (default `"GGLLLGLLLGLLLGLLLG"`).
   - Passarli a `MiniPLEConfig(...)` in `train.py:567` e verificare che `raw_model.num_parameters()` rispetti la banda Track A (avviso/log esplicito + check in `model_config` su resume).
   - Implementare `--logical-pack-factor` (default `1`, `2` per `40×2`):
     - Il `DecayMixtureLoader` e i `MemmapTokenLoader` continuano a operare con `logical_micro_batch=20` e `logical_grad_accum=4` per il calcolo di `tokens_per_step`, dei cicli `8`/`4` (`train.py:629-633`) e di `source_microbatches` (`train.py:652-662`).
     - Nel loop di accumulazione (`train.py:881`), si eseguono `args.grad_accum // pack` step fisici; in ciascuno si estraggono `pack` batch logici consecutivi da `active_loader.next_batch(...)` e li si concatena lungo `dim=0` (`[40, 2048]`).
     - **Gestione critica di `pr360` con `pack=2`**: in `C0`, `CandidateBuilder.build(requested_p, cpu_targets)` viene invocato per ogni microbatch da `20×2048` (`40.960` token). Con `pack=2`, esistono due scelte da testare nei test CPU/GPU:
       - *Opzione B5-strict*: mantenere `CandidateBuilder` per ciascuna metà da `20` sequenze e, in `model.py`, eseguire due chiamate `_linear_ce` da `40.960` righe sul finale `hidden` (`hidden[:20]` e `hidden[20:]`) — la parte pesante (i 18/22 blocchi Transformer) gira a `bs=40`, mentre la loss `pr360` mantiene l'esatta semantica statistica e il medesimo `sweep_offset` di `20×4`.
       - *Opzione B5-union*: concatenare `cpu_targets` di entrambe le metà in un unico `CandidateBuilder.build` (`81.920` token) — più semplice, ma altera leggermente la densità di target distinti e dimezza gli avanzamenti di `sweep_offset`. **Raccomandazione**: implementare *B5-strict* se si vuole equivalenza statistica totale con `C0`, previa verifica di overhead minimo (`~1–2%`).
2. **`scripts/train.sh` e `scripts/modal_miniple.py`**:
   - Aggiungere variabili d'ambiente opzionali (`PLE_DIM`, `D_FF`, `N_LAYERS`, `ATTENTION_PATTERN`, `LOGICAL_PACK`) con default baseline (`64`, `3072`, `18`, `GGLLLGLLLGLLLGLLLG`, `1`) in modo che `scripts/check_starter.py` continui a superare il contratto di lancio di default senza variazioni.
   - Aggiungere `eval_batch_size` / `ple_dim` / `d_ff` ai parametri di `run_and_harvest_gpu` in `scripts/modal_miniple.py`.
3. **`scripts/evaluate_loss.py`, `scripts/evaluate.py`, `inference.py`**:
   - Verifica già positiva sul codice: tutti e tre ricostruiscono `MiniPLEConfig.from_checkpoint(state["model_config"])`, quindi supportano nativamente `ple_dim=32`, `d_ff=4096`, `d_ff=3584` e `n_layers=22` senza cambi di API, purché `state["model_config"]` contenga i valori corretti salvati da `train.py`.
4. **Unit test obbligatori sul branch prima del lancio GPU**:
   - Test conteggio parametri esatto di `A2-Width`, `A2-Headroom`, `A2-Depth` rispetto alla banda `131.846.415 – 161.145.617`.
   - Test di equivalenza `40×2` (`pack=2`) vs `20×4` (`pack=1`): identico ordine di byte estratti da `DecayMixtureLoader`, identica `source_microbatches` table, e (su modello tiny CPU FP32) gradiente accumulato equivalente entro tolleranza numerica (`rtol=1e-5`).
   - Verifica `check_starter.py` + `verify_artifacts.py --checkpoints none` + `unittest`.

#### 1.4 Piano delle run e ablation causali

| Slot / Run ID | Configurazione (`MiniPLEConfig` + Batching) | Parametri esatti (`model.py`) | Seed / Token | Scopo causale |
|---|---|---|---|---|
| **Preflight** `SMOKE-ple-b5` | Tiny test + 50 step A100-40GB (`A2-Width` `40×2`) | `150.108.112` | `1337` / `tiny` | Misura **reale** Peak VRAM `40×2` (target `< 38 GiB`) e speedup `tok/s` vs `20×4` |
| **Controllo** `CD-C0-s1337` | Baseline `ple=64, d_ff=3072, L=18`, `20×4` | `146.496.016` | `1337` / `3B` | **Già eseguita** (`CE = 3.0092464610934258`) |
| **Run 1** `PLE-A2W-s1337` | **`A2-Width`**: `ple_dim=32, d_ff=4096, L=18` (+ `B5 40×2` se smoke OK, altrimenti `20×4`) | **`150.108.112`** | `1337` / `2.999.910.400` | Test ipotesi principale (`PLE → MLP denso`), salva `stage1_end.pt` |
| **Run 2** `PLE-A2H-s1337` | **`A2-Headroom`** (ablation): `ple_dim=64, d_ff=3584, L=18` | **`158.292.496`** | `1337` / `2.999.910.400` | Isola effetto puro `d_ff` / parametri extra (`158,3M`) vs ribilanciamento `PLE=32` |
| **Slot 3 (Condizionale)** | Scelta post-Run 1/2: **(a)** `PLE-A2D-s1337` (`ple_dim=32, n_layers=22`, `149.969.008` param); oppure **(b)** `PLE-A2W-1sqrt-s1337` (cooldown branch `1-sqrt → 0` da `A2W/stage1_end.pt`); oppure **(c)** `PLE-A2W-s1338` (replica seed) | `149.969.008` (A2D) / `150.108.112` (A2W) | `1337` o `1338` | Profondità vs larghezza, combinazione con `1-sqrt`, o replica multi-seed |
| **Verifica 3090 (Livello 1)** | `evaluate_loss.py --batch-size 20` + 50 step profiling su RTX 3090 (24 GB) a `20×4` | — | — | Cross-check numerico SM80 vs SM86 su `C0` e `A2-Width`, verifica `< 24 GiB` a `20×4` |

*(Nota su configurazioni da evitare: `ple_dim=32, d_ff=4608` totalizza `161.904.592` parametri ed è **fuori banda** di `758.975` parametri sopra il limite `161.145.617`.)*

#### 1.5 Metriche di successo attese

| Metrica | Baseline `CD-C0-s1337` (verificata) | `PLE-A2W-s1337` (Ipotesi / Attesa) | `PLE-A2H-s1337` (Attesa) |
|---|---|---|---|
| **CE congelata (`bs=20`)** | **`3.0092464610934258`** | `[DATO MANCANTE - Da misurare]` *(ipotesi: `-0.015 ÷ -0.035` nats vs `C0`, cioè `~2.974–2.994`)* | `[DATO MANCANTE - Da misurare]` *(attesa intermedia se il driver è il ribilanciamento)* |
| **Soglia di successo (`δ = 0.005`)** | Riferimento (`0.0000`) | **Successo se `CE ≤ 3.004246`** (`Δ ≤ -0.005` nats) | Confronto causale vs `A2W` |
| **Target storico 3B (`3.0081612`)** | Non raggiunto (`+0.001085`) | `[DATO MANCANTE - Da misurare]` *(attesa: superamento netto)* | `[DATO MANCANTE - Da misurare]` |
| **Benchmark 4-task (HS / PIQA / ARC-E / ARC-C)** | `33.14 / 63.87 / 54.00 / 25.43` | `[DATO MANCANTE - Da misurare]` | `[DATO MANCANTE - Da misurare]` |
| **Peak VRAM A100-40GB** | `19.25 GiB` (`20×4`) | `[DATO MANCANTE - Da misurare]` *(stima `~35–38 GiB` a `40×2`; `~20.5–21.5 GiB` a `20×4`)* | `[DATO MANCANTE - Da misurare]` *(stima `~36–39 GiB` a `40×2` → possibile fallback a `20×4` se vicino a 40 GiB)* |
| **Throughput A100 (`tok/s`)** | `~214k` (`pr360`) / `~190k` (full) | `[DATO MANCANTE - Da misurare]` *(atteso `+3% ÷ +10%` da `B5` compensato in parte dai `+33%` FLOPs MLP di `d_ff=4096`)* | `[DATO MANCANTE - Da misurare]` |

#### 1.6 Trade-off, rischi, budget Modal stimato e compatibilità RTX 3090 (24 GB)
- **Rischi tecnici e mitigazione**:
  1. *Rischio VRAM `40×2` con `d_ff=4096` / `A2-Headroom`*: `A2-Width` (`d_ff=4096`) e `A2-Headroom` (`ple=64, d_ff=3584`) allocano attivazioni MLP più grandi rispetto a `C0`. Se lo smoke test `50-step` supera `38.5 GiB` su A100-40GB, eseguire immediatamente fallback a `20×4` (`~20.5–21.5 GiB` stimati) senza sprecare una run.
  2. *Rischio disallineamento `pr360`*: mitigato adottando *B5-strict* o verificando in smoke che *B5-union* non introduca deriva di loss.
- **Budget Modal stimato (A100-40GB a `~$2.18/h` effettivi)**:
  - Smoke `40×2` (50 step): `~$0.15` (`[DATO MANCANTE - Da misurare]`)
  - Run 1 `PLE-A2W-s1337` (3B completa + harvest): `~$10.00–$11.00` *(leggermente più FLOPs MLP di `C0`, compensati in parte da `B5`)*
  - Run 2 `PLE-A2H-s1337` (3B completa + harvest): `~$10.20–$11.00`
  - Slot 3 condizionale: `~$3.50` (branch `1-sqrt`) oppure `~$10.50` (run 3B completa `A2-Depth` o `seed=1338`).
  - **Totale Opzione 1 (2 run principali + smoke + branch `1-sqrt`)**: **`~$24–25`** (entro il budget da `$30`), oppure **`~$31`** se Slot 3 è una terza run completa da 3B.
- **Compatibilità RTX 3090 (24 GB)**:
  - **`B5 (40×2)`**: **NO** (OOM su 24 GB). È una leva esclusiva A100-40GB.
  - **`A2-Width` (`ple_dim=32, d_ff=4096`) a `20×4`**: **SÌ** — stima `~20.5–21.5 GiB` (`[DATO MANCANTE - Da misurare]`), dentro i `24 GB` della RTX 3090 grazie al risparmio di memoria di `ple_dim=32` e al margine attuale di `4.75 GiB` (`24 - 19.25`). Questo permette sia il **Livello 1** (`evaluate_loss.py` + 50 step profiling a `20×4`) sia un eventuale Livello 2 completo su 3090 senza `grad_checkpointing`.

#### 1.7 Guida Operativa Completa: Step 1 (`A2`) + Step 2 (`Opzione A / B5`) + Ablation `2×2` con `1-sqrt`

Per eseguire l'esperimento in modo modulare e scientificamente inattaccabile sul branch `exp/ple-rebalance-b5`, il piano si articola in **2 step tecnici** e **3 gate di verifica**.

##### A. Architettura in 2 Step (separazione netta tra modello e 40 GB)
1. **Step 1 — Ridisegno Backbone (`A2`, a batching `20×4` invariato):**
   - Espone solo i parametri architetturali (`--ple-dim 32 --d-ff 4096` per `A2-Width` = `150.11M`; `--ple-dim 64 --d-ff 3584` per `A2-Headroom` = `158.29M`).
   - Mantiene `logical_pack_factor=1` (`20×4`): VRAM stimata `~20.5–21.5 GiB`, 100% eseguibile e confrontabile anche su **RTX 3090 (24 GB)**.
2. **Step 2 — Sfruttamento dei 40 GB A100 (`Opzione A / B5`, `--logical-pack-factor 2`):**
   - Mantiene identico l'ordine dei dati di `C0` (`DecayMixtureLoader` estrae sempre micro-batch logici da `20` sequenze), ma li impacca a coppie in un tensore fisico `[40, 2048]` (`grad_accum=2`), portando la VRAM stimata a `~35–38 GiB` e compensando i `+33%` di FLOPs MLP di `d_ff=4096`.
   - Con *B5-strict*, `_linear_ce` (`pr360`) viene calcolato sulle due metà da `20` sequenze per preservare la semantica esatta del campionamento negativo di `C0`.

##### B. Matrice di Ablation Completa & Perfetta (con `1-sqrt` di Experiment 1)
Combinando Experiment 1 (`C0`, `T1`) con il nuovo studio si ottiene un'ablation completa su **4 assi ortogonali** entro `~$24–25` (sotto il tetto `$30`):

| # | Run ID | Architettura | Batching | Cooldown | Costo stimato | Cosa isola causalmente |
|---|---|---|---|---|---:|---|
| `0a` | `CD-C0-s1337` | Baseline (`146.50M`) | `20×4` | `linear → 0.0` | **`$0`** *(fatta)* | Controllo base (`CE = 3.0092465`) |
| `0b` | `CD-T1-s1337` | Baseline (`146.50M`) | `20×4` | `1-sqrt → 0.0` | **`$0`** *(fatta)* | Effetto puro `1-sqrt` su baseline (`-0.001401`) |
| `1` | `PLE-A2W-s1337` | **`A2-Width`** (`150.11M`) | `40×2` *(o `20×4`)* | `linear → 0.0` | `~$10.0–10.5` | **Effetto puro `A2` (`PLE→MLP`)** vs `C0` + salva `stage1_end.pt` |
| `2` | `PLE-A2H-s1337` | **`A2-Headroom`** (`158.29M`) | `40×2` *(o `20×4`)* | `linear → 0.0` | `~$10.2–10.8` | **Ablation parametri:** isola `ple_dim=32` da puro `+d_ff` |
| `3` | `PLE-A2W-1sqrt-s1337` | **`A2-Width`** (`150.11M`) | `40×2` *(o `20×4`)* | **`1-sqrt → 0.0`** | **`~$3.5`** *(branch)* | **Disegno `2×2` completo (`A2 × 1-sqrt`)** da `PLE-A2W/stage1_end.pt` |

*(Lettura del `2×2` perfetto: `C0` vs `T1` misura `1-sqrt` su baseline; `C0` vs `PLE-A2W` misura `A2` con `linear`; `PLE-A2W` vs `PLE-A2W-1sqrt` misura `1-sqrt` su `A2`; `C0` vs `PLE-A2W-1sqrt` misura il guadagno cumulato; `PLE-A2W` vs `PLE-A2H` esclude l'effetto spurio dei `+3.61M` parametri.)*

##### C. Sequenza dei Test Obbligatori (prima e durante l'esecuzione)
1. **Gate 1 — Unit Test CPU (`$0`, bloccanti prima di qualsiasi GPU):**
   - *Test Parametri:* verifica che `A2-Width` (`150,108,112`) e `A2-Headroom` (`158,292,496`) siano in banda `131,846,415 – 161,145,617`.
   - *Test Ordine Dati `B5`:* `DecayMixtureLoader` con `pack=2` deve produrre gli stessi identici byte/sorgenti di `pack=1`, superando il controllo cicli `8`/`4` (`train.py:629-633`).
   - *Test Equivalenza Numerica `B5`:* su modello tiny CPU FP32, `pack=2` (*B5-strict*) vs `pack=1` (`20×4`) deve restituire loss e gradienti accumulati equivalenti (`rtol=1e-5`).
   - *Test Resume & Evaluators:* salvataggio/caricamento checkpoint con `ple_dim=32, d_ff=4096` + compatibilità `evaluate_loss.py` e `evaluate.py`.
   - *Contract Check:* `python3 scripts/check_starter.py`, `python3 scripts/verify_artifacts.py --checkpoints none`, `python -m unittest discover -s tests -v`.
2. **Gate 2 — Smoke Test GPU su A100-40GB (`SMOKE-ple-b5`, 50 step, `~$0.15`):**
   - Misura **Peak VRAM** reale e **`tok/s`** di `A2-Width` e `A2-Headroom` con `pack=2 (40×2)` vs `pack=1 (20×4)`.
   - **Regola di sicurezza:** se Peak VRAM `40×2` supera **`38.5 GiB`**, si esegue fallback immediato a `20×4` (`pack=1`).
3. **Gate 3 — Esecuzione & Verifica Cross-Hardware RTX 3090:**
   - Migrazione corpus a `$0` sul volume Modal (`metadata.json` SHA256 `72b2c7cd...`).
   - Lancio da tag `run/<Run ID>` puliti di `PLE-A2W-s1337` → `PLE-A2H-s1337` → `PLE-A2W-1sqrt-s1337`, con `harvest_and_evaluate_gpu` per ciascuna run.
   - **Livello 1 su RTX 3090 (~15 min):** `evaluate_loss.py --batch-size 20` sui checkpoint finali (`C0`, `T1`, `A2W`, `A2H`, `A2W-1sqrt`) + 50 step profiling a `20×4` per confermare `< 24 GiB` e coerenza numerica SM80 vs SM86.

---

### Opzione 2A — `A3 (Soft-MTP / Hard-MTP)` + `B1 (Full-Softmax Liger dall'inizio)`

#### 2A.1 Branch dedicato proposto
- **Nome branch**: `exp/soft-mtp-fullce` (creato da `main` pulito e verificato, [CONTRIBUTING.md](file:///home/matt/Uni/MiniPLE/CONTRIBUTING.md#L26)).
- **Tag immutabili previsti per le run**: `run/MTP-B1-s1337` (controllo intermedio `B1-only`), `run/MTP-SOFT-s1337` (`B1 + Soft-MTP`), ed eventuale `run/MTP-HARD-s1337` (`B1 + Hard-MTP` ablation).

#### 2A.2 Ipotesi tecnica e meccanismo sottostante
- **Perché l'interleaving `A3 + B1` è tecnicamente sinergico e necessario**:
  - Come avvertito esplicitamente in [docs/READING.md §3](file:///home/matt/Uni/MiniPLE/docs/READING.md#L49), l'integrazione di Soft-MTP con `sampled_softmax` (`pr360`) **non è stabilita dal paper** (richiederebbe supporto condiviso dei candidati tra target `t+1` e `t+2`, correzione del bias su distribuzioni congiunte e identità KL su sotto-vocabolario).
  - Inoltre, in `C0` i primi `12.817` step (`70%` del budget, `2.1B` token) usano `pr360` (`P=10.240 → 14.336`). Eliminare `pr360` (`B1`: `--sampled-softmax off`) e usare `LigerFusedLinearCrossEntropyLoss` su tutto il vocabolario fin dallo step 0:
    1. Rimuove il bias/varianza del campionamento negativo per il 70% del training;
    2. Fornisce i log-prob / gradienti esatti sull'intero vocabolario `V=32.768` richiesti da **Soft-MTP** (*straight-through gradient routing*, [arXiv:2610.38331v1](https://arxiv.org/abs/2610.38331v1)) senza distorsioni di campionamento.
- **Ipotesi causale a due stadi**:
  - **Controllo intermedio (`B1-only`)**: Misura quanto vale da sola l'eliminazione di `pr360` (full-vocabulary Liger CE fin dallo step 0) a parità esatta di architettura (`146.496.016` parametri).
  - **Trattamento (`B1 + Soft-MTP`, 1 testa ausiliaria)**: Aggiungere una testa ausiliaria MTP che predice `y[t+1]` (`t+2` rispetto a `x[t]`) condividendo `lm_head` (`token_embedding.weight`), e routando il segnale di auto-distillazione *straight-through* verso il backbone, fornisce una supervisione densa sui token futuri che migliora le rappresentazioni interne per la predizione next-token standard.
  - *Criterio di falsificazione*: (i) se `B1 + Soft-MTP` non migliora `B1-only` di oltre `δ = 0.005` (o di un margine chiaro sopra il rumore `ε`), l'ipotesi Soft-MTP a 3B è falsificata; (ii) se `B1-only` è già indistinguibile da `C0` (`|Δ| < δ`), si prova che `pr360` nei primi 2.1B token non lasciava bias residuo dopo i 900M token di cooldown full-softmax.

#### 2A.3 Modifiche architetturali e di codice richieste (da implementare solo sul branch `exp/soft-mtp-fullce`)
1. **`model.py` (Testa MTP + conteggio parametri onesto)**:
   - Aggiungere a `MiniPLEConfig` i campi opzionali con default disattivati: `mtp_heads: int = 0` (`0` per `C0`/`B1`, `1` per `Soft-MTP`/`Hard-MTP`), `mtp_mode: str = "off"` (`"off"`, `"hard"`, `"soft"`), `mtp_weight: float = 0.3` (o valore calibrato dal riferimento ufficiale Soft-MTP).
   - **Architettura della singola testa MTP (`mtp_heads=1`) con `lm_head` condivisa (`token_embedding.weight`)**:
     - Design DeepSeek-V3 / Soft-MTP compatibile con MiniPLE: `2 × RMSNorm(d_model)` + `Linear(2 * d_model, d_model, bias=False)` (`821.120` param) + 1 blocco Transformer leggero `GQAAttention + ReLU2MLP` (`4.752.776` param) = **`+5.573.896` parametri**, totale **`152.069.912` parametri** (`+3.80%` vs `C0`, dentro il tetto `161.145.617`).
     - *(Alternativa ultra-leggera se serve più margine VRAM: proiezione + blocco MLP o `Linear(d_model, d_model) + RMSNorm` = `+410.240` param → `146.906.256` param, ma con minore capacità di condizionamento su `emb(y[t])`.)*
   - **Nota per `muon.py`**: `MuonAdamW` ([muon.py](file:///home/matt/Uni/MiniPLE/muon.py#L64-L85)) assegnerà automaticamente tutte le nuove matrici `Linear` 2D della testa MTP a **Muon** (con scaling `0.2 * sqrt(max(shape))`) e le `RMSNorm` ad **AdamW** senza modificare `muon.py`, tranne verificare `mtp_proj` se ha forma `[d_model, 2*d_model]` (`max=1280`, compatibile con `qkv_proj` split `[p.shape[0]]`).
   - **Allineamento causale, mascheramento di coda e separazione delle loss ([docs/CODE_GUIDE.md](file:///home/matt/Uni/MiniPLE/docs/CODE_GUIDE.md#L35))**:
     - Per un chunk `[x_0, ..., x_{T-1}]` e target `[y_0, ..., y_{T-1}]` (`y_t = x_{t+1}`): la testa `k=1` predice `y[t+1]` usando la rappresentazione causale fino a `x[t]` combinata con l'embedding di `y[t]` (shifted di 1 posizione, **solo** durante il training e **mai** visibile al ramo `k=0` next-token!).
     - L'ultima posizione `t = T - 1` (o qualsiasi posizione senza target `t+1` valido, dato che `next_batch` legge `B*T + 1` token) deve essere **mascherata** nella loss MTP (`ignore_index=-100`, con attenzione che la riduzione divida per il numero effettivo di posizioni valide, non per `B*T`).
     - **Percorso di validazione pulito**: `model(x, y)` in modalità `eval()` (o con flag `return_aux=False`) deve calcolare ed esporre **esclusivamente** la ordinary next-token full-vocabulary CE sulla testa `k=0`, così che `scripts/evaluate_loss.py` e `scripts/evaluate.py` restino esenti da qualsiasi contaminazione ausiliaria.
     - **Contabilizzazione token ([docs/PROTOCOL.md](file:///home/matt/Uni/MiniPLE/docs/PROTOCOL.md#L21))**: I token di input consumati restano esattamente `2.999.910.400` (`18.310 × 163.840`). I target ausiliari supervisionati (`18.310 × grad_accum × B × (T-1)`) e la `loss_mtp` devono essere loggati in campi separati di `metrics.jsonl` (`loss_ntp`, `loss_mtp`, `aux_targets`).
2. **`train.py`, `scripts/train.sh`, `scripts/modal_miniple.py`**:
   - Esporre `--mtp-heads`, `--mtp-mode`, `--mtp-weight` in `train.py` (default `0`, `"off"`, `0.0`) e variabile d'ambiente `SAMPLED_SOFTMAX` in `scripts/train.sh` (default `pr360` per preservare `check_starter.py`; impostabile a `off` da `modal_miniple.py`).
   - Impostare `sampled_builder = None` quando `--sampled-softmax off` (già supportato nativamente in `train.py:612` e `train.py:724-736`!).
3. **Suite di unit test obbligatoria (PRIMA di qualsiasi run GPU, [docs/READING.md §3](file:///home/matt/Uni/MiniPLE/docs/READING.md#L42-L49))**:
   - **Test 1 (No-leakage / Causalità)**: alterare i token futuri `x[:, t+1:]` e verificare che i logits next-token `k=0` fino alla posizione `t` restino **identici bit-a-bit** (a meno della tolleranza floating-point zero su SDPA/CPU).
   - **Test 2 (Allineamento & Tail Masking)**: verificare che la posizione `T-1` non contribuisca al gradiente della testa MTP (`ignore_index=-100`) e che la riduzione con lunghezze valide diverse mantenga esattamente il peso relativo `mtp_weight`.
   - **Test 3 (Identità di gradiente Soft-MTP vs KL esplicito)**: su modello tiny (`vocab=64, B=2, T=8`), confrontare il gradiente prodotto dallo *straight-through routing* Soft-MTP (usando la stessa formula scalata di [JaydenTeoh/Soft-MTP](https://github.com/JaydenTeoh/Soft-MTP)) contro un calcolo analitico esplicito della KL / target soft (`torch.allclose` con tolleranza giustificata).
   - **Test 4 (Conteggio parametri + Evaluators)**: verificare che `evaluate_loss.py` ed `evaluate.py` usino solo la testa `k=0` e che `num_parameters()` includa tutti i pesi della testa MTP.

#### 2A.4 Piano delle run e ablation causali

| Run ID | Configurazione | Parametri esatti | Seed / Token | Scopo causale |
|---|---|---|---|---|
| **Unit Tests CPU** | Test causalità, tail-mask, gradiente KL Soft-MTP, `check_starter.py` | — | — | Gate obbligatorio pre-GPU (`$0`) |
| **Preflight** `SMOKE-mtp-s1337` | 50 step A100-40GB (`B1 + Soft-MTP`, Liger full-CE) | `152.069.912` *(o variant)* | `1337` / `tiny` | Verifica Peak VRAM (`< 40 GiB`), assenza OOM senza `pr360`, throughput `tok/s` |
| **Controllo** `CD-C0-s1337` | Baseline `pr360` (`P=10.240 → 14.336 → full`) | `146.496.016` | `1337` / `3B` | **Già eseguita** (`CE = 3.0092464610934258`) |
| **Run 1 (Controllo B1)** `MTP-B1-s1337` | **`B1-only`**: architettura identica a `C0`, `--sampled-softmax off` (Liger full-CE da step 0) | **`146.496.016`** | `1337` / `2.999.910.400` | Isola il contributo puro della rimozione di `pr360` su A100-40GB |
| **Run 2 (Trattamento)** `MTP-SOFT-s1337` | **`B1 + Soft-MTP`**: `1` testa ausiliaria, `--sampled-softmax off`, Liger full-CE su `k=0` e `k=1` | **`152.069.912`** *(con testa DeepSeek-style)* | `1337` / `2.999.910.400` | Misura guadagno netto di Soft-MTP sopra `B1-only` e `C0` |
| **Run 3 (Ablation opzionale)** `MTP-HARD-s1337` | **`B1 + Hard-MTP`**: identici pesi/parametri di Run 2, ma gradiente Hard-MTP standard | `152.069.912` | `1337` / `2.999.910.400` | Isola *Soft-MTP routing* vs *Hard-MTP* (se il budget `$30` lo consente o con estensione) |

#### 2A.5 Metriche di successo attese

| Metrica | `CD-C0-s1337` (verificata) | `MTP-B1-s1337` (`B1-only`) | `MTP-SOFT-s1337` (`B1 + Soft-MTP`) |
|---|---|---|---|
| **CE congelata (`bs=20`, testa `k=0`)** | **`3.0092464610934258`** | `[DATO MANCANTE - Da misurare]` *(stima `-0.003 ÷ -0.012` nats vs `C0`)* | `[DATO MANCANTE - Da misurare]` *(ipotesi combinata: `-0.015 ÷ -0.040` nats vs `C0`, ossia `~2.969–2.994`)* |
| **Soglia di successo (`δ = 0.005`)** | Riferimento (`0.0000`) | Successo B1 se `Δ vs C0 ≤ -0.005` | Successo Soft-MTP se `Δ vs B1 ≤ -0.005` **e** `Δ vs C0 ≤ -0.005` |
| **Peak VRAM A100-40GB** | `19.25 GiB` | `[DATO MANCANTE - Da misurare]` *(attesa `~19.25 GiB` identica al cooldown di `C0`)* | `[DATO MANCANTE - Da misurare]` *(stima `~22–26 GiB` con Liger Fused CE su entrambe le teste; OOM se materializzasse logits `[B,T,V]`)* |
| **Throughput A100 (`tok/s`)** | `~214k` (Stage 1) / `~190k` (Cooldown) | `[DATO MANCANTE - Da misurare]` *(atteso `~188–190k tok/s` su tutta la run, ~12–15% più lento di `C0` in Stage 1)* | `[DATO MANCANTE - Da misurare]` *(atteso ~20–30% più lento di `C0` per la testa extra + doppia Liger CE)* |

#### 2A.6 Trade-off, rischi, budget Modal stimato e compatibilità RTX 3090 (24 GB)
- **Rischi tecnici e mitigazione**:
  1. *Complessità di implementazione e bug silenziosi (difficoltà `7.5/10`)*: il straight-through routing di Soft-MTP e il mascheramento di coda possono causare *future leakage* o riduzione errata della loss. Mitigato rendendo bloccanti i 4 unit test su CPU prima di compilare per GPU.
  2. *Overhead memoria in Soft-MTP*: la materializzazione dei logits `[B, T, 32768]` (`20 × 2048 × 32768 × 2 byte ≈ 2.5 GiB` per tensore, più softmax/gradienti) eroderebbe il margine su 3090 e rallenterebbe l'A100. È quindi obbligatorio usare **Liger Fused Linear CE** (o un kernel/chunking equivalente) compatibile con il routing *straight-through* dei gradienti, verificando in smoke test che il picco VRAM resti sotto `26 GiB` su A100 e `< 23 GiB` su 3090.
- **Budget Modal stimato (A100-40GB a `~$2.18/h`)**:
  - `MTP-B1-s1337` (`B1-only`, `~189k tok/s` × `3B` ≈ `4.4h` + `0.15h` harvest): **`~$10.00–$11.00`**
  - `MTP-SOFT-s1337` (`B1 + Soft-MTP`, `~150–160k tok/s` ≈ `5.2–5.5h` + harvest): **`~$11.50–$12.50`**
  - `MTP-HARD-s1337` (ablation opzionale): **`~$11.50–$12.50`**
  - **Totale con 2 run (`B1-only` + `B1 + Soft-MTP` + smoke)**: **`~$22–$24`** (dentro i `$30`); aggiungere `Hard-MTP` porta il totale a `~$34–36` (richiede taglio/estensione o scelta di `B1-only` + `Soft-MTP` come coppia minima).
- **Compatibilità RTX 3090 (24 GB)**:
  - **`B1-only`**: **SÌ** (`~19.25 GiB`, identica al cooldown di `C0`, ma ~15% più lenta su 3090 rispetto a `pr360`: `~12.5–13 h` stimate).
  - **`B1 + Soft-MTP`**: **Al limite (`~21–23.5 GiB` stimati)** — richiede obbligatoriamente Liger Fused CE e nessun tensore di logits completo in BF16/FP32; se il blocco extra + doppia attivazione supera `23.5 GiB` a `micro_batch=20`, richiede `micro_batch=10, grad_accum=8` con **Logical-Batch-Preserving (`20` logico splittato in `2×10`)** su 3090 per restare in Traccia A senza alterare il loader.

---

### Opzione 2B — `A2 (PLE → Backbone)` + `B1 (Full-Softmax Liger dall'inizio)` — Disegno Fattoriale `2×2`

#### 2B.1 Branch dedicato proposto
- **Nome branch**: `exp/ple-rebalance-fullce` (creato da `main` pulito e verificato, [CONTRIBUTING.md](file:///home/matt/Uni/MiniPLE/CONTRIBUTING.md#L27)).
- **Tag immutabili previsti per le run**: `run/F2X2-B1-s1337`, `run/F2X2-A2-s1337`, `run/F2X2-A2B1-s1337` (con `CD-C0-s1337` già completata come cella `(0,0)`).

#### 2B.2 Ipotesi tecnica e meccanismo sottostante
- **Perché questo interleaving è a basso rischio implementativo e ad alto rendimento scientifico**:
  - Unisce le due leve con il miglior rapporto impatto/semplicità di Traccia A:
    1. **Fattore `A2` (`PLE → Backbone`)**: riduce `ple_dim` (`64 → 32`) e aumenta `d_ff` (`3.072 → 4.096`, `150.108.112` parametri), spostando ~`18.9M` parametri sottoutilizzati a 3B dalla lookup table `ple_embedding` al backbone denso `ReLU2MLP`.
    2. **Fattore `B1` (Full-Vocabulary Liger CE da step 0)**: elimina l'approssimazione `pr360` (`P=10.240 → 14.336`) nei primi `2.1B` token (`70%` del training), allineando fin dall'inizio i gradienti di training — **inclusi quelli delle righe di `token_embedding` legate alla `lm_head`** — alla CE esatta su tutto il vocabolario.
  - **Ipotesi di interazione (`A2 × B1`)**: Con `ple_dim=32`, la qualità del `token_embedding` e del backbone denso diventa ancora più centrale; inoltre l'assenza di campionamento negativo su `token_embedding` nei primi `2.1B` token può interagire positivamente con l'extra-capacità di `d_ff=4096`. Un **disegno fattoriale `2×2` completo con `CD-C0-s1337`** separa matematicamente:
    - Effetto principale `B1` (`Run 1 − C0`)
    - Effetto principale `A2` (`Run 2 − C0`)
    - Effetto combinato `A2+B1` (`Run 3 − C0`) e termine di interazione `(Run 3 − Run 2) − (Run 1 − C0)`.
  - **Vantaggio chiave rispetto a Opzione 1 e 2A**: Mantiene **`micro_batch=20, grad_accum=4`** inalterato (`DecayMixtureLoader` intatto, nessuna modifica al batching, nessun rischio OOM su A100-40GB, e **100% compatibile con RTX 3090 24 GB**!).

#### 2B.3 Modifiche architetturali e di codice richieste (da implementare solo sul branch `exp/ple-rebalance-fullce`)
1. **`train.py`**:
   - Aggiungere solo `--ple-dim` (default `64`), `--d-ff` (default `3072`), `--n-layers` (default `18`), `--attention-pattern` (default `"GGLLLGLLLGLLLGLLLG"`) in `parse_args()` e inoltrarli a `MiniPLEConfig(...)` (`train.py:567`).
   - Nessuna modifica al loader (`MemmapTokenLoader`, `DecayMixtureLoader`), all'ottimizzatore (`MuonAdamW`), a `model.py` (`MiniPLEConfig` supporta già `ple_dim` e `d_ff`!), né a `--sampled-softmax off` (già implementato in `train.py:214-218, 612`).
2. **`scripts/train.sh` e `scripts/modal_miniple.py`**:
   - Esporre le variabili d'ambiente `PLE_DIM` (default `64`), `D_FF` (default `3072`), `SAMPLED_SOFTMAX` (default `pr360`) in `scripts/train.sh`, preservando rigorosamente i default baseline per `scripts/check_starter.py`.
   - In `scripts/modal_miniple.py`, inoltrare tali variabili in `_execute_training` / `run_and_harvest_gpu`.
3. **Unit test obbligatori sul branch prima del lancio GPU**:
   - Test di conteggio parametri (`150.108.112` dentro la banda `131.846.415 – 161.145.617`), save/resume checkpoint con `ple_dim=32, d_ff=4096` e compatibility check con `scripts/evaluate_loss.py` e `scripts/evaluate.py`.
   - `python3 scripts/check_starter.py`, `python3 scripts/verify_artifacts.py --checkpoints none`, `python -m unittest discover -s tests -v`.

#### 2B.4 Piano delle run e ablation causali (Disegno Fattoriale `2×2`)

| Cella `2×2` | Run ID | Architettura (`ple_dim, d_ff`) | Loss Stage 1 (`0 → 2.1B`) | Parametri esatti | Seed / Token | Stato |
|---|---|---|---|---:|---|---|
| `(0, 0)` Controllo | **`CD-C0-s1337`** | `PLE64 + FF3072` (baseline) | `pr360` (`P=10240→14336→full`) | `146.496.016` | `1337` / `3B` | **Completata** (`CE = 3.0092464610934258`) |
| `(0, 1)` Solo `B1` | **`F2X2-B1-s1337`** | `PLE64 + FF3072` (baseline) | **Full-CE Liger** (`--sampled-softmax off`) | `146.496.016` | `1337` / `3B` | Da eseguire |
| `(1, 0)` Solo `A2` | **`F2X2-A2-s1337`** | **`PLE32 + FF4096`** | `pr360` (`P=10240→14336→full`) | `150.108.112` | `1337` / `3B` | Da eseguire |
| `(1, 1)` `A2 + B1` | **`F2X2-A2B1-s1337`** | **`PLE32 + FF4096`** | **Full-CE Liger** (`--sampled-softmax off`) | `150.108.112` | `1337` / `3B` | Da eseguire |

*(Nota metodologica: grazie al corpus congelato `metadata.json = 72b2c7cd...`, `CD-C0-s1337` fornisce gratuitamente la cella `(0,0)` senza doverla rieseguire, permettendo di completare l'intero quadrato `2×2` con sole 3 nuove run.)*

#### 2B.5 Metriche di successo attese

| Metrica | `CD-C0-s1337` `(0,0)` (verificata) | `F2X2-B1-s1337` `(0,1)` | `F2X2-A2-s1337` `(1,0)` | `F2X2-A2B1-s1337` `(1,1)` |
|---|---|---|---|---|
| **CE congelata (`bs=20`)** | **`3.0092464610934258`** | `[DATO MANCANTE - Da misurare]` *(stima `-0.003 ÷ -0.012`)* | `[DATO MANCANTE - Da misurare]` *(stima `-0.015 ÷ -0.035`)* | `[DATO MANCANTE - Da misurare]` *(ipotesi `-0.018 ÷ -0.045`)* |
| **Soglia di successo (`δ = 0.005`)** | Riferimento (`0.0000`) | Successo B1 se `CE ≤ 3.004246` | Successo A2 se `CE ≤ 3.004246` | Successo combinato se `Δ vs C0 ≤ -0.005` e migliora il migliore dei singoli |
| **Peak VRAM A100-40GB** | `19.25 GiB` | `[DATO MANCANTE - Da misurare]` *(stima `~19.25 GiB`)* | `[DATO MANCANTE - Da misurare]` *(stima `~20.5–21.5 GiB`)* | `[DATO MANCANTE - Da misurare]` *(stima `~20.5–21.5 GiB`)* |
| **Throughput A100 (`tok/s`)** | `~214k` (S1) / `~190k` (Cool) | `[DATO MANCANTE - Da misurare]` *(stima `~190k` costante)* | `[DATO MANCANTE - Da misurare]` *(stima `~195–205k` S1 / `~175–182k` Cool)* | `[DATO MANCANTE - Da misurare]` *(stima `~175–182k` costante)* |

#### 2B.6 Trade-off, rischi, budget Modal stimato e compatibilità RTX 3090 (24 GB)
- **Trade-off e rischi**:
  1. *Rispetto a Opzione 1*: Non include l'accelerazione systems `B5` (`40×2`), quindi ogni run dura ~5–10% in più, e sostituisce l'ablation `A2-Headroom` con la scomposizione fattoriale `A2 × B1` (quindi se `A2` migliora, distingue `A2` da `B1`, ma non isola `ple_dim=32` da `+3.61M` param extra di `d_ff=4096` senza un'eventuale `A2-Headroom` aggiuntiva).
  2. *Rischio implementativo quasi nullo (`~2.5 / 10`)*: `MiniPLEConfig` e `--sampled-softmax off` esistono già nel codebase; si espongono solo i flag CLI in `train.py` / `train.sh` / `modal_miniple.py`.
- **Budget Modal stimato (A100-40GB a `~$2.18/h`)**:
  - `F2X2-B1-s1337` (`PLE64 + Full-CE`): `~$10.00–$10.50`
  - `F2X2-A2-s1337` (`PLE32-FF4096 + pr360`): `~$10.20–$10.80`
  - `F2X2-A2B1-s1337` (`PLE32-FF4096 + Full-CE`): `~$10.80–$11.50`
  - **Totale 3 run del quadrato `2×2`**: **`~$31.00–$32.80`** *(se il tetto rigido è `$30.00`, si può eseguire prima `F2X2-A2` + `F2X2-A2B1` a `~$21.50` e lanciare `F2X2-B1` o `A2-Headroom` nello slot finale, oppure monitorare il costo effettivo di `F2X2-B1`/`A2` dopo la prima run)*.
- **Compatibilità RTX 3090 (24 GB)**:
  - **100% compatibile su tutte e 3 le run**: nessuna modifica a `micro_batch=20`, stima VRAM `~19.25 GiB` per `B1` e `~20.5–21.5 GiB` per `A2` (`[DATO MANCANTE - Da misurare]`), entrambe sotto i `24 GiB` della RTX 3090. Tutto il disegno `2×2` è direttamente replicabile o verificabile su una singola 3090.

---

## 4. Matrice Comparativa Decisionale (Opzione 1 vs 2A vs 2B)

| Criterio | Opzione 1 (`exp/ple-rebalance-b5`) | Opzione 2A (`exp/soft-mtp-fullce`) | Opzione 2B (`exp/ple-rebalance-fullce`) |
|---|---|---|---|
| **Leve testate** | `A2` (`PLE32+FF4096`) + `B5` (`40×2` pack) + `A2-Headroom` | `A3` (`Soft-MTP`) + `B1` (`Full-CE Liger`) | `A2` (`PLE32+FF4096`) × `B1` (`Full-CE Liger`) in `2×2` |
| **Parametri modello candidato** | `150.108.112` (`A2W`) / `158.292.496` (`A2H`) | `146.496.016` (`B1`) / `152.069.912` (`Soft-MTP`) | `146.496.016` (`B1`) / `150.108.112` (`A2`) |
| **Complessità / Rischio bug codice** | Bassa-Media (`~4.0 / 10`, packing `2×20` nel loop) | **Alta (`~7.5 / 10`, causalità + KL gradient check)** | **Molto Bassa (`~2.5 / 10`, solo flag `MiniPLEConfig`)** |
| **Rigore causale interno** | Alto (isola `PLE→Backbone` da `Headroom` a `158,3M`) | Alto (isola `B1` da `Soft-MTP`, ma richiede `Hard-MTP` extra per isolare Soft vs Hard) | **Altissimo (`2×2` completo con `C0`, zero variabili confuse)** |
| **Rischio VRAM su A100-40GB** | Medio (`40×2` vicino a `~35–38 GiB`, richiede smoke test) | Medio (`~22–26 GiB` se tutto Liger fused) | **Minimo (`~19.3–21.5 GiB`, margine `>18 GiB`)** |
| **Compatibilità nativa RTX 3090 (24 GB)** | `A2` sì (`~21 GiB` a `20×4`), **`B5 (40×2)` NO (OOM)** | Al limite (`~21–23.5 GiB`, o `2×10` pack su 3090) | **100% nativa su tutte le run (`20×4`, `<22 GiB`)** |
| **Budget Modal stimato (vs `$30`)** | `~$24–25` (`A2W + A2H + 1-sqrt` o smoke) / `~$31` (3 run 3B) | `~$22–24` (`B1 + Soft-MTP`) / `~$34–36` (+ `Hard-MTP`) | `~$31–33` (tutte e 3 le nuove celle `2×2`) |

### Raccomandazione operativa per la scelta del primo branch `exp/*`
1. Se la priorità è **massima pulizia scientifica, minimo rischio di bug e 100% trasferibilità su RTX 3090** entro il budget disponibile, partire da **Opzione 2B (`exp/ple-rebalance-fullce`)** (oppure eseguire prima `F2X2-A2` e `F2X2-A2B1`, valutando `F2X2-B1` vs `A2-Headroom` al terzo slot).
2. Se la priorità è **dimostrare specificamente che il guadagno deriva dal dimezzamento di `ple_embedding` (`64 → 32`) e non dai `+3.61M` parametri extra**, insieme allo sfruttamento della VRAM da 40 GB della A100, partire da **Opzione 1 (`exp/ple-rebalance-b5`)** validando `40×2` sullo smoke test da 50 step prima di `Run 1`.
3. Se la priorità è **un contributo algoritmico sull'obiettivo di training** (*Soft-MTP*, [docs/READING.md §3](file:///home/matt/Uni/MiniPLE/docs/READING.md#L36-L51)), attivare **Opzione 2A (`exp/soft-mtp-fullce`)** solo dopo aver superato tutti e 4 gli unit test CPU su causalità, tail-masking e identità del gradiente KL.
