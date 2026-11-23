# Proposte Aperte da Valutare — MiniPLE (Traccia A, estensioni Kernel/A100-40GB e ri-test RTX 3090)

> Documento di lavoro per il team (stato al 24/11/2026, dopo il completamento e la raccolta evidenze di `CD-C0-s1337`, `CD-C1-s1337`, `CD-T1-s1337`, `CD-T2-s1337`).
> **Nota**: tutti i conteggi dei parametri, i costi, le CE e i dettagli architetturali riportati qui sono stati verificati direttamente sul codice del repository (`model.py`, `train.py`, `attention_sinks.py`, `muon.py`, `experiments/LEDGER.md`, `experiments/runs/CD-*/`).

---

## 0. Contesto e dati verificati dello studio concluso (`C0`, `C1`, `T1`, `T2`)

### 0.1 Protocollo Traccia A (vincoli fissi)
- **Obiettivo**: ridurre la *full-vocabulary next-token cross-entropy* (CE, in nats) sulla validazione congelata (`128 × 2048 = 262.144` target in `baselines/validation/val_l2.bin`, SHA256 `cd9b0e5c…`, tokenizer `78025606…`) a budget esatto di **2.999.910.400 token** (`18.310` update × `163.840` token/update), partendo da pesi casuali.
- **Banda parametri consentita (±10%)**: **`131.846.415 – 161.145.617`** parametri totali (riferimento: `146.496.016`). Contano tutti i parametri presenti in training (inclusi eventuali expert MoE, lookup table, teste ausiliarie MTP).
- **Riferimento storico 3B (su RTX 3090, slice dati diverse)**: `CE = 3.0081611946225166`.

### 0.2 Inventario esatto dei parametri di MiniPLE (`v1.0.2`, verificato da `model.py`)
| Componente | Parametri | % sul totale | Ottimizzatore |
|---|---:|---:|---|
| `token_embedding` (`32.768 × 640`, legato alla `lm_head`) | `20.971.520` | `14.32%` | AdamW (`lr=6e-4, wd=0.0`) |
| `ple_embedding` (`32.768 × 18 × 64`) | `37.748.736` | **`25.77%`** | AdamW (`lr=6e-4, wd=0.0`) |
| `ple_context_proj` + `ple_context_norm` | `737.920` | `0.50%` | Muon / AdamW |
| `GQAAttention` (18 layer: `GGLLLGLLLGLLLGLLLG`, `H=8`, `KV=2`, `D=64`, `sink_logits=144`) | `14.759.568` | `10.08%` | Muon / AdamW |
| `ReLU2MLP` (18 layer: `d_model=640`, `d_ff=3072`) | `70.790.400` | `48.32%` | Muon / AdamW |
| `PLEInjection` (18 layer: gate + out_proj + norms) | `1.487.232` | `1.02%` | Muon / AdamW |
| `final_norm` | `640` | `<0.01%` | AdamW |
| **Totale** | **`146.496.016`** | **100.00%** | **Muon `87.74M` / AdamW `58.76M`** |

> **Osservazione chiave**: **58,76M parametri (40,1% del modello)** sono tabelle di embedding, di cui **37,75M (25,8%)** nella sola tabella `ple_embedding`. Inoltre, in banda ±10% restano **`+14.649.601` parametri inutilizzati** fino al tetto di `161.145.617`.

### 0.3 Risultati verificati del primo studio (cooldown WSD, `A100-SXM4-40GB`)
| Run | Cooldown | GPU-h | Costo `$` | CE finale (`bs=20`) | $\Delta$ vs `C0` | Early (`12750→13750`) | Tail (`17250→18310`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`CD-C0-s1337`** | `linear → 0.0` (intera) | `4.43` | `$9.68` | `3.0092465` | `0.00000` | `-0.05403` | `-0.02202` |
| **`CD-C1-s1337`** | `linear → 0.0` (branch) | `1.56` | `$3.40` | `3.0093361` | `+0.00009` | `-0.05386` | `-0.02203` |
| **`CD-T1-s1337`** | `1-sqrt → 0.0` (branch) | `1.58` | `$3.45` | **`3.0078457`** | **`-0.00140`** | **`-0.08374`** | `-0.01137` |
| **`CD-T2-s1337`** | `linear → 0.1` (branch) | `1.56` | `$3.41` | `3.0134017` | `+0.00416` | `-0.05197` | `-0.02733` |

- **Rumore di riproducibilità**: $\varepsilon = |\text{CE}(C0) - \text{CE}(C1)| = 0.0000897$ nats; soglia pre-registrata $\delta = \max(0.005, 3\varepsilon) = 0.0050$ nats.
- **Esito**: `T1` (`1-sqrt`) migliora di `-0.00140` nats (`~15×` sopra $\varepsilon$), ma resta **inconclusivo** rispetto a $\delta = 0.005$; `T2` (`floor 0.1`) peggiora di `+0.00416` nats (`~46×` sopra $\varepsilon$).
- **Peak VRAM misurato su A100-40GB**: **`19.24 GiB`** (rimangono **`~20.7 GiB` liberi** su A100-40GB e **`~4.7 GiB` liberi** su RTX 3090 24 GB).
- **Throughput misurato su A100-40GB**: `~190.000–193.000 tok/s` in full-softmax (fase cooldown).

---

## 1. Gestione operativa di un nuovo profilo Modal da `$30` (senza perdere `C0`)

Con `$30` freschi su Modal (`A100-40GB` a `$2.10/h` + CPU/RAM ≈ `$2.18/h` effettivi):
- **1 run completa da 3B token** (train + harvest) costa **`~$9.68`** → `$30` coprono **3 run complete da 3B token** (oppure **2 run complete + 2–3 branch/pilot**).
- **REGOLA CRITICA — Non rilanciare `prepare_data_cpu`**:
  - Rigenerare il dataset costerebbe `~$1.18` e rischierebbe di alterare `metadata.json` / `data_fingerprint`, invalidando il confronto diretto con `CD-C0-s1337` (costringendoti a spendere altri `$9.68` per rifare `C0`).
  - **Procedura corretta (`$0` GPU)**: scaricare dal volume attuale `data/ultrafineweb_3b/` (`~6 GB`) e `hashes/`, e caricarli identici sul nuovo volume `miniple-workspace` con `modal volume put`, verificando che lo SHA256 di `metadata.json` sia esattamente `72b2c7cd…`. In questo modo **`CD-C0-s1337` (`3.0092465`) resta valido come controllo**.
- **Nota ToS**: utilizzare un nuovo profilo Modal solo se legittimo (es. account di un altro membro del gruppo), evitando profili multipli personali per aggirare i limiti dei crediti gratuiti.

---

## 2. Sezione A — 3 Proposte a kernel invariati (FlashAttention-2 + Liger intatti)

Queste tre proposte **non toccano alcun kernel CUDA/Triton**: funzionano subito con l'immagine Modal attuale (`torch 2.8.0`, `flash-attn 2.8.3.post1`, `liger-kernel 0.8.4`).

### Proposta A1 — Peak-LR Scaling + Decoupled Weight Decay (EMA) + `1-sqrt` Cooldown
- **Cosa facciamo**:
  - Teniamo l'architettura identica (`146.496.016` parametri) e aumentiamo il peak LR di entrambi gli ottimizzatori (mantenendo fisso il rapporto Muon:AdamW = `8:6`) di un fattore $k \in \{1.5, 2.0\}$ (es. `k=1.5`: Muon `1.2e-3`, AdamW `9e-4`; `k=2.0`: Muon `1.6e-3`, AdamW `1.2e-3`), usando `--decay-shape 1-sqrt --decay-floor 0.0`.
  - **Ablation causale (meccanismo)**: in [muon.py](file:///home/matt/.gemini/antigravity/worktrees/MiniPLE/run_modal_c1_t1_t2/muon.py#L41), Muon applica decoupled weight decay come `w *= (1 - lr * wd)`. Moltiplicare `lr` per $k$ aumenta quindi anche il decadimento effettivo per step. L'ablation corre lo stesso $k^*$ con `--weight-decay 0.1/k*` (mantenendo costante la scala temporale EMA `lr * wd` di Wang & Aitchison, ICML 2025): se il guadagno resta, viene dal passo più grande; se sparisce, viene dal weight decay più forte.
- **Ipotesi falsificabile**: a 3B token (orizzonte molto più corto di 50B), il peak LR ottimale è più alto di quello della ricetta stock (Bjorck et al., ICLR 2025) e riduce la CE finale di almeno `δ = 0.005` nats rispetto a `C0`.
- **Budget stimato**: 1 pilot corto (`200M` token su `L4` o `A100` per scegliere $k^*$, `~$0.60`) + 2 run complete da 3B (`k*` con `wd=0.1` e `k*` con `wd=0.1/k*`, `~$19.40`) = **`~$20`**.
- **Valutazione**:
  - **Guadagno CE atteso**: **`-0.010` ÷ `-0.025` nats**
  - **Confidence performance**: **`7.0 / 10`**
  - **Difficoltà implementativa**: **`2.0 / 10`** *(zero modifiche al codice: tutti i flag esistono già in `train.sh` e `modal_miniple.py`)*
  - **Compatibilità RTX 3090**: **100% nativa** (`19.24 GiB`, identica a `C0`).

---

### Proposta A2 — Ribilanciamento Architetturale: spostare parametri da `ple_embedding` al Backbone Denso
- **Cosa facciamo**:
  - Oggi `ple_embedding` occupa **`37.748.736` parametri (`25.77%`)**, una scelta pensata per addestramenti lunghi (50B token) dove ogni token appare molte volte. A **3B token**, la maggior parte dei token rari non vede abbastanza gradienti per saturare 1.152 dimensioni PLE per token, mentre il backbone denso (`87,7M`) è il vero collo di bottiglia.
  - Dimezzando **`ple_dim` da `64 → 32`** si liberano **`18.874.368` parametri** (più `~1,1M` tra `ple_context_proj` e `PLEInjection`), che reinvestiamo nel backbone restando **strettamente dentro la banda ±10% (`131,8M – 161,1M`)**.
  - **Configurazioni esatte verificate con `MiniPLEConfig`**:
    1. **Variante A2-Width (consigliata)**: `ple_dim=32`, `d_ff=4096` (18 layer invariati) → **`150.108.112` parametri** (`+3,61M` vs baseline, `mlp` sale dal `48.32%` al **`62.88%`** del modello, `ple_emb` scende al `12.57%`).
    2. **Variante A2-Depth (alternativa)**: `ple_dim=32`, `n_layers=22` (`attention_pattern="GGLLLGLLLGLLLGLLLGLLLG"`) → **`149.969.008` parametri** (`+3,47M` vs baseline, `mlp` `57.69%`, `attn` `12.03%`).
    3. **Ablation pulita (Headroom-only)**: `ple_dim=64`, `d_ff=3584` → **`158.292.496` parametri** (`+11,80M`, in banda): permette di distinguere quanto del guadagno viene dal **ribilanciamento di PLE** rispetto al semplice aumento dei parametri totali.
    *(Attenzione: `ple_dim=32, d_ff=4608` fa `161.904.592` parametri ed è **fuori banda** di `758.975` parametri — verificato via script).*
- **Ipotesi falsificabile**: a parità di 3B token e quasi a parità di parametri (`~150M` vs `146.5M`), spostare ~19M parametri dalla tabella lookup `ple_embedding` ai blocchi densi `ReLU2MLP` aumenta i FLOPs utili per token e riduce la CE finale di ben oltre `δ = 0.005` nats.
- **Budget stimato**: 1 run principale (`A2-Width`, `~$10.50` per leggermente più FLOPs) + 1 ablation (`A2-Depth` o `Headroom-only`, `~$10.50`) = **`~$21`**.
- **Valutazione**:
  - **Guadagno CE atteso**: **`-0.015` ÷ `-0.035` nats**
  - **Confidence performance**: **`8.5 / 10`** *(è la leva a più alta probabilità di successo netto su 3B token)*
  - **Difficoltà implementativa**: **`3.5 / 10`** *(i parametri esistono già in `MiniPLEConfig`; serve solo esporre `--ple-dim`, `--d-ff`, `--n-layers` in `train.py`/`train.sh` e aggiungere un test sul conteggio parametri e su `evaluate_loss.py`/`generate.py`)*
  - **Compatibilità RTX 3090**: **Alta** (`A2-Width` con `d_ff=4096` aggiunge ~`1.5–2.0 GiB` di attivazioni rispetto ai `19.24 GiB` attuali → `~21 GiB`, ancora dentro i `24 GiB` della 3090).

---

### Proposta A3 — Multi-Token Prediction (`Hard-MTP` vs `Soft-MTP`, `docs/READING.md §3`)
- **Cosa facciamo**:
  - Aggiungiamo `1` (o `2`) teste leggere MTP che condividono la `lm_head` legata a `token_embedding` (`+3–6M` parametri, totale `~150–152M`, dentro la banda `161.1M`) per predire `y[t+1]` (`t+2` rispetto a `x[t]`) insieme al target standard `y[t]`.
  - Confrontiamo **Soft-MTP** (gradient routing *straight-through* stile arXiv:2610.38331v1) contro **Hard-MTP** (ablation) durante il training, valutando sulla validation congelata **esclusivamente la testa next-token standard** e contando ogni token di input **una sola volta** nel budget da `2.999.910.400` token.
- **Ipotesi falsificabile**: la supervisione densa su più token futuri migliora le rappresentazioni interne del backbone e riduce la next-token CE finale di `> 0.005` nats rispetto a `C0`.
- **Budget stimato**: 2 run da 3B (`Hard-MTP` + `Soft-MTP`, ~20% più lente per la testa/loss extra → `~$11.50` l'una) = **`~$23`**.
- **Valutazione**:
  - **Guadagno CE atteso**: **`-0.015` ÷ `-0.040` nats**
  - **Confidence performance**: **`7.5 / 10`**
  - **Difficoltà implementativa**: **`7.5 / 10`** *(richiede test rigorosi di causalità/no-leakage, maschere di coda, gestione corretta con `sampled_softmax` `pr360` o Liger full-CE, e verifica esplicita dell'identità del gradiente Soft-MTP)*
  - **Compatibilità RTX 3090**: **Media** (usando Liger Fused CE anche sulla testa MTP si evita di materializzare i logits `[B, T, 32768]`, tenendo la VRAM attorno a `~21–22 GiB`; senza Liger esploderebbe oltre i `24 GiB`).

---

## 3. Sezione B — Proposte "Oltre i 24 GB" (A100-40GB) e Modifiche sui Kernel

Poiché sulla A100-40GB abbiamo **`~20,7 GiB` di VRAM libera** e il corso (`docs/TRACKS.md`, `docs/READING.md`, `docs/CODE_GUIDE.md`) incoraggia esplorazioni su **kernel, fused ops, attention e memoria**, ecco le 5 direttrici più concrete ordinate per rapporto impatto/fattibilità.

### Proposta B1 — Eliminare `sampled_softmax` (`pr360`) → Full-Vocabulary Liger Fused CE dall'inizio
- **Cosa fa oggi il codice**: per 2,1B token (`step 0 → 12.817`), `train.py` usa `--sampled-softmax pr360` (`P=10.240` → `P=14.336` candidati su `32.768`) per risparmiare tempo/VRAM su RTX 3090, passando al full-softmax solo al cooldown (`--full-softmax-at-decay`).
- **Modifica**: disattivare `sampled_softmax` (`--sampled-softmax off`) e usare **Liger `LigerFusedLinearCrossEntropyLoss` su tutto il vocabolario fin dallo step 0**.
- **Perché è rilevante per Traccia A**: elimina completamente il bias/varianza del campionamento negativo nei primi 2,1B token (70% del training!) e allinea l'obiettivo di training a quello di validazione fin dall'inizio. Su A100-40GB entra senza problemi in VRAM (`19.24 GiB` già misurati in full-softmax!).
- **Costi / trade-off**: il training diventa ~15–20% più lento rispetto a `pr360` nella fase 1 (`~$11–11.50` per run completa).
- **Confidence performance**: **`6.5 / 10`** *(da verificare se il bias di `pr360` lascia un residuo dopo 900M token di full-softmax nel cooldown, ma è un esperimento pulitissimo a singolo flag!)*.
- **Difficoltà**: **`1.5 / 10`** *(il flag `--sampled-softmax off` esiste già in `train.py`)*.

### Proposta B2 — Fused Kernels su `RMSNorm`, `RoPE`, `ReLU² MLP` e `compile_ns` di Muon
- **Cosa fa oggi il codice**:
  - `model.py` usa `nn.RMSNorm` standard di PyTorch, `RotaryEmbedding` in Python/PyTorch (`torch.stack` + `flatten`), `ReLU2MLP` (`F.relu(h).square()`), e `Liger` **solo** per la cross-entropy finale (`_liger_ce`).
  - `muon.py` ha già un parametro `compile_ns: bool = False` in `MuonAdamW` ([muon.py](file:///home/matt/.gemini/antigravity/worktrees/MiniPLE/run_modal_c1_t1_t2/muon.py#L53)) per compilare `update_bucket` (Newton-Schulz quintico in BF16).
- **Modifica**: sostituire `RMSNorm` e `RoPE` con i kernel fusi di `liger-kernel` (`LigerRMSNorm`, `liger_rotary_pos_emb`), scrivere un kernel Triton fuso per `ReLU²` (o SwiGLU fuso Liger `LigerSwiGLUMLP` come alternativa architetturale), e testare `compile_ns=True` / `torch.compile` end-to-end.
- **Impatto atteso**: riguarda soprattutto **velocità (Traccia C)** — stima `+8% ÷ +18%` throughput (`tok/s`) e `-1 ÷ -2 GiB` VRAM — **non** cambia da solo la CE a parità di token (tranne se si passa da `ReLU²` a `SwiGLU`, che cambia anche la qualità in Traccia A).
- **Confidence**: **`8.0 / 10`** *(su velocità/memoria; **`5.0 / 10`** su guadagno CE se limitato a fused ops equivalenti)*.
- **Difficoltà**: **`5.0 / 10`** *(richiede test numerici forward/backward contro il riferimento non fuso come da `docs/CODE_GUIDE.md`)*.

### Proposta B3 — Kernel Attention Custom (`FlexAttention` o Triton) con Sink Nativi + Value Residuals / Causal N-grams
- **Cosa fa oggi il codice**: [attention_sinks.py](file:///home/matt/.gemini/antigravity/worktrees/MiniPLE/run_modal_c1_t1_t2/attention_sinks.py#L27-L65) avvolge `_wrapped_flash_attn_forward/backward` di FlashAttention-2 e applica un **post-rescaling manuale in FP32** fuori dal kernel (`logaddexp`, `exp`, `out.float() * mass`), che introduce allocazioni extra e traffico HBM ad ogni layer.
- **Modifica**:
  1. Un kernel Triton custom (o PyTorch `FlexAttention` compilato su A100 SM80) che integra lo *zero-value sink* direttamente nel loop online-softmax del tile (eliminando il rescaling FP32 esterno).
  2. Su questo stesso kernel/blocco, abilitare **Value Residuals** (mescolare `v` del layer $l$ con `v_0` del primo layer, tecnica chiave di *Modded-NanoGPT*) o **Causal N-gram Embeddings** (`docs/READING.md §5`, stile N-Grammer) con un lookup causale fuso.
- **Impatto atteso**:
  - Sink nativo in Triton: miglioramento puramente di **velocità/VRAM** (`+5% ÷ +12%` su attention).
  - Value Residuals / Causal Bigram (entro `161.1M` param): **`-0.008` ÷ `-0.020` nats** in Traccia A.
- **Confidence**: **`6.5 / 10`** *(sulla qualità con Value Residuals; **`7.0 / 10`** sulla fattibilità tecnica su A100)*.
- **Difficoltà**: **`8.5 / 10`** *(scrivere e validare il backward di un kernel Triton per GQA + sliding window + sink richiede test rigorosi di gradienti e causalità)*.

### Proposta B4 — Sparse MoE Fine-Grained con Kernel *Grouped-GEMM* / Triton (dentro il tetto `161.1M`)
- **Cosa facciamo**: sostituire alcuni layer `ReLU2MLP` (es. 1 layer su 2) con piccoli expert sparsi (es. 8 expert con top-2 routing), mantenendo **tutti gli expert + router + embedding** sotto `161.145.617` parametri (riducendo `d_ff` per expert e/o `ple_dim`). Usare un kernel **grouped-GEMM** (Triton / MegaBlocks-style) per evitare il collo di bottiglia dei loop Python su token sparsi.
- **Impatto atteso**: in letteratura i benefici MoE diventano grandi quando i parametri totali crescono molto rispetto agli attivi; **sotto il vincolo stretto di Traccia A (`≤ 161.1M` totali)**, ridurre i parametri attivi per token spesso *non* batte un modello denso di pari dimensione totale a 3B token (come avverte `docs/TRACKS.md`).
- **Confidence performance (CE Traccia A)**: **`4.5 / 10`** *(alta valenza didattica/ricerca, ma rischiosa per battere un denso iso-parametrico a 3B token)*.
- **Difficoltà**: **`9.0 / 10`** *(routing, load balancing loss separata, kernel grouped-GEMM, test no-dropped-tokens)*.

### Proposta B5 — Sfruttare i 40 GB della A100 per Micro-Batch grande (`40×2` o `80×1` invece di `20×4`)
- **Cosa facciamo**: raddoppiare (`micro_batch=40, grad_accum=2`) o quadruplicare (`micro_batch=80, grad_accum=1`) il micro-batch fisico sulla A100-40GB, mantenendo identico il batch effettivo (`163.840` token/update).
- **Attenzione critica al protocollo (`docs/PROTOCOL.md` e `docs/CODE_GUIDE.md`)**:
  - `DecayMixtureLoader` seleziona una sorgente dati **per singolo microbatch fisico**. Passare da `20×4` a `40×2` o `80×1` **cambia quali sorgenti (`L2`, `QA`, `Style`) condividono lo stesso optimizer step**!
  - Per un confronto scientifico pulito (senza trasformarlo in un cambio di ordine dei dati di Traccia D), bisogna mantenere invariati i batch logici a livello di loader (es. aggregando 2 o 4 microbatch logici in un tensore fisico solo dopo il campionamento del loader).
- **Impatto atteso**: principalmente **velocità (`+5% ÷ +10%`)** grazie a GEMM più grandi e meno step di accumulazione; **impatto CE ≈ 0** se l'ordine logico è preservato.
- **Confidence**: **`7.5 / 10`** *(su velocità A100)* | **Difficoltà**: **`3.0 / 10`**.

---

## 4. Sezione C — Analisi del ri-test e porting su NVIDIA RTX 3090 (24 GB)

Il professore ha osservato giustamente che sarebbe molto interessante **ritestare su una RTX 3090 (24 GB)** i risultati ottenuti sulle modifiche (sia quelle a kernel invariati sia quelle su kernel/A100). Ecco l'analisi tecnica completa di cosa significa e come farlo bene.

### 4.1 Differenze hardware: A100-SXM4-40GB vs RTX 3090 (24 GB)
| Caratteristica | NVIDIA A100-SXM4-40GB (Modal) | NVIDIA RTX 3090 (Protocollo base) | Implicazione pratica |
|---|---|---|---|
| **Architettura** | Ampere **SM80** | Ampere **SM86** | Stesso supporto BF16 e FlashAttention-2, ma kernel autotuning Triton diverso |
| **VRAM** | **40 GB** HBM2e | **24 GB** GDDR6X | Il tetto dei 24 GB è il vincolo principale (oggi `C0` usa `19.24 GiB`, margine ~`4.7 GiB`) |
| **Banda memoria** | `~1.55 TB/s` | `~936 GB/s` | Operazioni memory-bound (`RMSNorm`, `RoPE`, `PLE`, `sink rescaling`) pesano ~1.6× di più su 3090 |
| **Compute BF16 (Tensor)** | `~312 TFLOPS` | `~71 TFLOPS` (FP32 accum) / `~142` (FP16 accum) | Training 3B: **`~4.3 h`** su A100 vs **`~11.0 h`** su 3090 (`~2.5×` più lento) |
| **Numerica BF16** | SM80 | SM86 | Possibili micro-differenze di `~1e-4` nats su `evaluate_loss.py` tra SM80 e SM86 |

### 4.2 Matrice di compatibilità su RTX 3090 (24 GB)
| Proposta | Entra nei 24 GB della 3090? | Note tecniche per il porting su 3090 |
|---|---|---|
| **C0 / C1 / T1 / T2 (già fatte)** | **Sì (`19.24 GiB`)** | 100% compatibile senza alcuna modifica |
| **A1 (Peak-LR + WD + `1-sqrt`)** | **Sì (`19.24 GiB`)** | Identica memoria di `C0`, zero rischi |
| **A2 (`ple_dim=32, d_ff=4096`)** | **Sì (`~21 GiB` stimati)** | Resta sotto i 24 GB a `micro_batch=20`; se `n_layers=22` sfiora i 24 GB, attivare `gradient_checkpointing` o ridurre microbatch preservando l'ordine logico |
| **A3 (`Soft-MTP` con Liger)** | **Al limite (`~21–23 GiB`)** | Obbligatorio usare Liger Fused CE anche sulla testa MTP; senza Liger fa OOM su 3090 |
| **B1 (`sampled_softmax off`, Liger full)** | **Sì (`~19.24 GiB`)** | Entra in 24 GB (è la stessa memoria del cooldown), ma rallenta la 3090 di ~15–25% (`~13 h` invece di `11 h`) |
| **B2 (Liger RMSNorm/RoPE + Fused ReLU²)** | **Sì (riduce la VRAM!)** | **Rende ancora più utile la 3090**: su GDDR6X (`936 GB/s`) i kernel fusi guadagnano *più* in percentuale che su A100! |
| **B3 (Triton Sink + Value Residuals)** | **Sì (se ben compilato per SM86)** | Verificare shared memory per blocco (SM86 ha meno SRAM per SM rispetto a SM80: `100 KB` vs `164 KB`) |
| **B5 (`micro_batch=40` o `80`)** | **No (OOM su 3090)** | Esclusiva A100-40GB; su 3090 serve restare a `20×4` (o `10×8`) |

### 4.3 Strategia consigliata per il ri-test su RTX 3090 (massimo valore scientifico, minimo costo)
1. **Livello 1 — Verifica cross-hardware (costo quasi zero, ~15 minuti su una 3090)**:
   - Prendere i checkpoint finali `final_l3_mix.pt` (di `C0`, `C1`, `T1`, `T2` e della futura proposta vincente) e rilanciare sulla **3090**:
     - `scripts/evaluate_loss.py --batch-size 20` (per quantificare esattamente lo scarto numerico SM80 vs SM86 e confermare che l'ordinamento dei modelli è invariato);
     - `scripts/check_cooldown_branch.py --gpu` + 50 step di profiling di training (`peak VRAM`, `tok/s`) per misurare se le modifiche ai kernel (es. **B2** o **B3**) danno uno speedup reale anche sulla 3090 (dove la banda GDDR6X è più stretta e i kernel fusi brillano di più!).
2. **Livello 2 — Run completa su 3090 (~11 ore, solo se la modifica supera nettamente `δ = 0.005`)**:
   - Se una delle proposte (es. **A2** o **A1**) porta un miglioramento netto su A100 (`≥ -0.015` nats), ha senso confermare la coppia **(controllo + candidato migliore)** su 3090 solo se si vuole chiudere il cerchio del protocollo originale senza hardware departure (o per un claim di **Traccia C** sul tempo-a-target con i kernel fusi **B2**).

---

## 5. Tabella riassuntiva comparativa di tutte le proposte

| ID | Proposta | Tipo | Guadagno CE atteso (Traccia A) | Speedup atteso (Traccia C) | Confidence | Difficoltà | Costo Modal (su `$30`) | Compatibile 3090 (24 GB) |
|---|---|---|---:|---:|---:|---:|---:|---|
| **A2** | **Ribilanciamento `PLE → Backbone` (`ple_dim=32, d_ff=4096`)** | Architettura (kernel invariati) | **`-0.015` ÷ `-0.035`** | `~0%` / `-5%` | **8.5 / 10** | **3.5 / 10** | `~$21` (2 run) | **Sì** (`~21 GiB`) |
| **A1** | **Peak-LR Scaling + WD/EMA + `1-sqrt`** | Ottimizzazione (kernel invariati) | **`-0.010` ÷ `-0.025`** | `0%` | **7.0 / 10** | **2.0 / 10** | `~$20` (pilot + 2 run) | **Sì** (`19.24 GiB`) |
| **A3** | **Soft-MTP / Hard-MTP (1–2 teste)** | Obiettivo (kernel invariati) | **`-0.015` ÷ `-0.040`** | `-20%` | **7.5 / 10** | **7.5 / 10** | `~$23` (2 run) | **Al limite** (con Liger) |
| **B1** | **Full-Softmax Liger dall'inizio (`pr360` off)** | Loss / VRAM A100 | `-0.003` ÷ `-0.012` | `-15%` | **6.5 / 10** | **1.5 / 10** | `~$11` (1 run) | **Sì** (più lenta) |
| **B2** | **Fused Liger `RMSNorm`/`RoPE` + Triton `ReLU²` + `compile_ns`** | Kernel (speed + VRAM) | `~0` *(o `-0.005` se SwiGLU)* | **`+8%` ÷ `+18%`** | **8.0 / 10** *(speed)* | **5.0 / 10** | `~$10` (1 run) | **Sì (ottima su 3090!)** |
| **B3** | **Triton/FlexAttention Sink + Value Residuals / N-gram** | Kernel + Architettura | `-0.008` ÷ `-0.020` | `+5%` ÷ `+12%` | **6.5 / 10** | **8.5 / 10** | `~$20` (2 run) | **Sì** *(check SRAM SM86)* |
| **B4** | **Sparse MoE fine-grained (grouped-GEMM, `≤161M`)** | Kernel + Architettura | `-0.005` ÷ `+0.005` | `-10%` ÷ `-25%` | **4.5 / 10** | **9.0 / 10** | `~$22` (2 run) | **Dipende da routing** |
| **B5** | **Micro-batch grande su A100 (`40×2` / `80×1`)** | Systems / VRAM A100 | `~0` *(a ordine logico fisso)* | `+5%` ÷ `+10%` | **7.5 / 10** *(speed)* | **3.0 / 10** | `~$10` (1 run) | **No (OOM su 3090)** |

### Raccomandazione operativa in 2 fasi
1. **Fase 1 (Traccia A, massima probabilità di battere nettamente `δ = 0.005`, kernel invariati)**: eseguire **Proposta A2** (`ple_dim=32, d_ff=4096`, `150.1M` parametri + ablation) sul budget da `$30`, riciclando via `modal volume put` l'identico dataset `data/ultrafineweb_3b/` di `C0`.
2. **Fase 2 (Kernel + verifica 3090)**: combinare i kernel fusi **B2** (Liger `RMSNorm`/`RoPE` + `compile_ns` + eventuale Triton `ReLU²`) e fare il **Livello 1 di ri-test su RTX 3090** (re-score CE + profiling VRAM/throughput) per dimostrare sia la qualità (Traccia A) sia la trasferibilità reale sulla 3090 da 24 GB.
