# Piano Operativo & Scientifico — MiniPLE Esperimento 2 (Traccia A)

> **Stato:** Proposta operativa consolidata per approvazione del team (aggiornata al **24/11/2026**, dopo la chiusura di Experiment 1).  
> **Branch di sviluppo dedicato:** `exp/ple-rebalance-b5` (creato da `main` consolidato; nessuna modifica di codice applicata prima dell'approvazione).  
> **Obiettivo finale:** Ottenere un miglioramento netto, causale e riproducibile della *full-vocabulary next-token cross-entropy* (CE) oltre la soglia pre-registrata **`δ = 0.005` nats** (`CE ≤ 3.004246`) entro il budget di **`$30`** su Modal (`A100-SXM4-40GB`) e validare la trasferibilità su **NVIDIA RTX 3090 (24 GB)** prima della consegna del **2/12/2026**.

---

## 1. Dati Verificati di Partenza (Esperimento 1 Chiuso — Riuso a `$0`)

Tutti i numeri seguenti sono estratti direttamente da [`experiments/LEDGER.md`](LEDGER.md), [`docs/experiments/EXP01_CURVE_SHAPE_REPORT.md`](../docs/experiments/EXP01_CURVE_SHAPE_REPORT.md) e dai file JSON/log in `experiments/runs/CD-*/`.

### 1.1 Risultati congelati di Experiment 1 (`NVIDIA A100-SXM4-40GB`, `2,999,910,400` token)
| Run ID | Configurazione | Cooldown | CE `bs=20` (Primaria) | PPL (`bs=20`) | `Δ` vs `C0` | Peak VRAM | GPU-h | Costo USD |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Storico 3B** *(ref)* | Baseline (`3090`, corpus 6B) | `linear → 0.0` | `3.0081611946225166` | `20.250130` | `-0.001085` | `[DATO MANCANTE]` | — | — |
| **`CD-C0-s1337`** | Baseline (`146.50M`, `20×4`) | `linear → 0.0` | **`3.0092464610934258`** | `20.272118` | `0.000000` | `19.17 / 19.25 GiB` | `4.43` | `$9.68` |
| **`CD-C1-s1337`** | Branch da `stage1_end.pt` | `linear → 0.0` | `3.0093361139297485` | `20.273936` | `+0.000090` | `19.24 GiB` | `1.56` | `$3.40` |
| **`CD-T1-s1337`** | Branch da `stage1_end.pt` | `1-sqrt → 0.0` | **`3.0078456923365593`** | `20.243742` | **`-0.001401`** | `19.24 GiB` | `1.58` | `$3.45` |
| **`CD-T2-s1337`** | Branch da `stage1_end.pt` | `linear → 0.1` | `3.0134017392992973` | `20.356530` | **`+0.004155`** | `19.24 GiB` | `1.56` | `$3.41` |
| **`CD-T3-s1337`** | Condizionale | `1-sqrt → 0.1` | `[DATO MANCANTE]` | `[DATO MANCANTE]` | `[DATO MANCANTE]` | `[DATO MANCANTE]` | — | — |

- **Rumore di riproducibilità GPU BF16:** **`ε = |CE(C0) − CE(C1)| = 0.0000896528` nats** (`3ε = 0.000269`).
- **Soglia pre-registrata:** **`δ = max(0.005, 3ε) = 0.0050` nats** → per battere `C0` in modo conclusivo serve **`CE ≤ 3.004246`**.
- **Hash congelati obbligatori:**
  - `data/ultrafineweb_3b/metadata.json` SHA256: `72b2c7cd7bffdf2010194fbcd37c95e100f7d08161a4437647b57fbf3d88c12a`
  - `data_fingerprint`: `2d5d8bebb022b2b7b1d29259c5c4b852140409f234f2c67b5bb5ac70982d57b3`
  - `baselines/validation/val_l2.bin` SHA256: `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8`
  - `baselines/validation/tokenizer.json` SHA256: `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272`
- **Valore economico del riuso:** migrando `data/ultrafineweb_3b/` identico sul volume Modal (`$0` GPU), **`CD-C0-s1337` e `CD-T1-s1337` restano controlli pienamente validi a costo `$0`** (risparmio di `~$14.3` tra prep, `C0` e `T1`).

---

## 2. Fondamento Teorico & Scelte Tecniche (Ordine Teorico)

### 2.1 Leva 1 — Riconfigurazione dei Parametri del Backbone (`A2: PLE → Backbone`)
Nel modello baseline (`146,496,016` parametri, [`model.py`](../model.py)), la tabella lookup `ple_embedding` (`32,768 × 18 × 64`) blocca **`37,748,736` parametri (`25.77%`)** dimensionati per un orizzonte da 50B token. A **3B token**, gran parte del vocabolario riceve pochi aggiornamenti sparsi (`AdamW`, `wd=0.0`), mentre i blocchi densi `ReLU2MLP` (`70.79M`, `48.32%`) sono il vero collo di bottiglia.

Dimezzando **`ple_dim: 64 → 32`** liberiamo `18,874,368` parametri da `ple_embedding` (più `1.11M` dalle proiezioni PLE) e li reinvestiamo in `ReLU2MLP` (`d_ff: 3072 → 4096`), rimanendo dentro la banda Traccia A ±10% (**`131,846,415 – 161,145,617`**):

| Configurazione | `ple_dim` / `d_ff` / `L` | Totale Parametri | Muon (`wd=0.1`) | AdamW (`wd=0.0`) | Stati Statici VRAM | In banda ±10% |
|---|---|---:|---:|---:|---:|---|
| **`C0` Baseline** | `64` / `3072` / `18` | `146,496,016` | `87,736,320` (`59.89%`) | `58,759,696` (`40.11%`) | `1.856 GiB` | Sì |
| **`A2-Width`** *(candidato)* | **`32` / `4096` / `18`** | **`150,108,112`** (`+2.47%`) | **`110,223,360`** (`73.43%`) | **`39,884,752`** (`26.57%`) | **`1.826 GiB`** (`-30 MiB`!) | **Sì** (`-11.04M`) |
| **`A2-Headroom`** *(ablation)* | **`64` / `3584` / `18`** | **`158,292,496`** (`+8.05%`) | `99,532,800` (`62.88%`) | `58,759,696` (`37.12%`) | `1.988 GiB` | **Sì** (`-2.85M`) |
| **`A2-Depth`** *(alternativa)* | `32` / `3072` / `22` | `149,969,008` (`+2.37%`) | `105,881,600` (`70.60%`) | `44,087,408` (`29.40%`) | `1.836 GiB` | Sì (`-11.18M`) |

- **Interazione con Muon e cooldown `1-sqrt`:** in `A2-Width` i parametri densi ottimizzati da Muon salgono al `73.43%` e il Moonlight scaling (`0.2 * sqrt(max(shape))`, [`muon.py:40`](../muon.py#L40)) su `fc1`/`fc2` cresce del `+15.47%` (`11.0851 → 12.8000`). Salvare `stage1_end.pt` allo step `12,817` su `A2-Width` permette di testare sia `linear → 0.0` sia il branch `1-sqrt → 0.0` (`~$3.5`) sugli **stessi pesi Stage 1**, completando un disegno fattoriale `2×2` con `C0` e `T1`.

### 2.2 Leva 2 — Adattamento Kernel & 40 GB della A100 (`SM80`, strettamente *Loss-Neutral*)
Per sfruttare i `~20.75 GiB` di VRAM libera della `A100-SXM4-40GB` **senza confondere la causalità della CE in Traccia A**, tutte le modifiche systems/kernel di questo piano sono **matematicamente equivalenti (loss-neutral)** e vengono validate prima delle run da 3B:

1. **`B5` — *Logical-Batch-Preserving `40×2`* (`--logical-pack-factor 2`):**
   - Invece di `4` giri da `20` sequenze, la GPU fa `2` giri da `40` sequenze (`[40, 2048] = 81,920` token) impaccando 2 batch logici estratti da `DecayMixtureLoader` ([`train.py:106-127`](../train.py#L106-L127)).
   - Preserva esattamente i cicli `8`/`4` ([`train.py:629-633`](../train.py#L629-L633)), l'ordine dei byte di `C0` e — con *B5-strict* (split `[:20]`/`[20:]` solo sulla head `pr360`) — la medesima semantica di `CandidateBuilder`.
   - **Avvertenza VRAM verificata analiticamente:** `d_ff=4096` aggiunge `+1.41 ÷ +2.81 GiB` di attivazioni a `bs=20` (`~20.3–21.8 GiB` totali), quindi a `40×2` `A2-Width` è stimato a **`~38.2–41.0 GiB` `[DA MISURARE su GPU]`**. Nel Gate 2 (50 step su A100) vige una regola ferrea: se `Peak VRAM ≥ 38.5 GiB`, **fallback immediato a `20×4` (`pack=1`)**.
2. **Kernel Triton Fuso per Attention Sink ([`attention_sinks.py:27-65`](../attention_sinks.py#L27-L65)) — *opzionale condizionato al Gate 2*:**
   - Poiché `compile_ns=True` ([`train.py:275`](../train.py#L275)) e `torch.compile(mode="max-autotune-no-cudagraphs")` ([`train.py:382`](../train.py#L382)) fondono già `RMSNorm`, `RoPE` e `ReLU²`, l'unico collo di bottiglia eager fuori da Dynamo nel backbone è `_FlashAttentionWithSink` (che alloca temporanei FP32 fino a `~160 MiB` a `bs=20` e `~320 MiB` a `bs=40` per layer nel backward).
   - Un kernel Triton fuso per sink-rescaling (forward + `dsink` backward) risparmia fino a `320 MiB` di picco a `40×2` senza nuovi graph break. **Regola Gate 2:** si mantiene solo se garantisce `allclose` numerico esatto **e** almeno **`+2%`** di speedup `tok/s` end-to-end senza superare il limite di `100 KB` SRAM/SM sulla RTX 3090 (`SM86`).
3. **Perché NON mescoliamo `B1` (`--sampled-softmax off`) in questo piano:**
   - `B1` (Liger Full-CE dallo step 0) altera i gradienti nei primi `2.1B` token (**non è loss-neutral**) e richiederebbe una run 3B dedicata (`+$10.5`). Resta isolato sul branch `exp/ple-rebalance-fullce` per eventuali estensioni future.

---

## 3. Disegno di Ablation Perfetta & Criteri di Successo / Fallimento

Ogni braccio cambia **un solo fattore causale** rispetto al controllo di riferimento.

| # | Run ID | Architettura | Batching / Kernel | Cooldown | Parametri | Costo est. | Fattore isolato |
|---|---|---|---|---|---:|---:|---|
| `0a` | **`CD-C0-s1337`** | Baseline (`ple=64, ff=3072`) | `20×4`, `pr360` | `linear → 0.0` | `146.50M` | **`$0`** *(fatta)* | Controllo base (`3.0092465`) |
| `0b` | **`CD-T1-s1337`** | Baseline (`ple=64, ff=3072`) | `20×4`, `pr360` | `1-sqrt → 0.0` | `146.50M` | **`$0`** *(fatta)* | Effetto puro `1-sqrt` (`-0.001401`) |
| `1` | **`PLE-A2W-s1337`** | **`A2-Width`** (`ple=32, ff=4096`) | `40×2` *(o `20×4`)* + eventuale Triton Sink | `linear → 0.0` | **`150.11M`** | `~$10.0–10.5` | **Effetto puro `A2`** vs `C0` + salva `stage1_end.pt` |
| `2` | **`PLE-A2H-s1337`** | **`A2-Headroom`** (`ple=64, ff=3584`) | `40×2` *(o `20×4`)* | `linear → 0.0` | **`158.29M`** | `~$10.2–10.8` | **Ablation parametri:** isola `ple=32` da puro `+d_ff` |
| `3` | **`PLE-A2W-1sqrt-s1337`** | **`A2-Width`** (`ple=32, ff=4096`) | branch da `PLE-A2W/stage1_end.pt` | **`1-sqrt → 0.0`** | `150.11M` | **`~$3.5`** | **Disegno `2×2` (`A2 × 1-sqrt`)** |

### Regole Pre-Registrate di Verdetto (Successo / Inconcludente / Fallimento)
Tutte le CE finali sono misurate con `scripts/evaluate_loss.py --batch-size 20` sulla stessa architettura GPU (`δ = 0.005` nats):
1. **Successo Pieno dell'Ipotesi `A2` (Ribilanciamento `PLE → Backbone`):**
   - `CE(PLE-A2W) ≤ CE(CD-C0) − 0.005` (cioè **`CE ≤ 3.004246`**) **E** `CE(PLE-A2W) ≤ CE(PLE-A2H)` (dimostrando che `150.11M` con `ple=32` batte o eguaglia `158.29M` con `ple=64`, escludendo che il guadagno venga dai `+3.61M` parametri extra).
2. **Successo Parziale / Effetto Capacità MLP (`A2-Headroom`):**
   - `CE(PLE-A2H) ≤ 3.004246` e `CE(PLE-A2H) < CE(PLE-A2W) − 0.001`: il miglioramento è reale ma guidato dalla pura espansione MLP (`d_ff`) piuttosto che dal taglio di `ple_embedding`.
3. **Sinergia `2×2` con `1-sqrt`:**
   - Confronto `CE(PLE-A2W-1sqrt) − CE(PLE-A2W)` rispetto a `CE(CD-T1) − CE(CD-C0) = −0.001401`: verifica se sul backbone denso `1-sqrt` amplifica, mantiene o annulla il beneficio osservato in Experiment 1.
4. **Inconcludente / Fallimento (Risultato Negativo Valido):**
   - Se `|CE(PLE-A2W) − CE(CD-C0)| < 0.005` (e idem per `PLE-A2H`), l'ipotesi è dichiarata **inconcludente**; se `CE > CE(CD-C0) + 0.005`, è **falsificata**. In entrambi i casi si riporta fedelmente l'esito nel report finale senza ritoccare soglie o dati.

---

## 4. Piano Cronologico Operativo (`Gate 0 → Gate 4`, 24/11 → 2/12)

### Gate 0 — Approvazione Team & Migrazione Dati (`Mar 24/11`, Costo `$0`)
1. Conferma del piano da parte di tutto il team e approvazione budget (`~$24–25` su `$30`) da parte del gruppo.
2. *(Se si usa il nuovo profilo Modal da `$30`)* Trasferimento del corpus congelato seguendo [`experiments/MODAL_WORKFLOW.md`](MODAL_WORKFLOW.md):
   - `modal volume get` di `/data/ultrafineweb_3b` e `/hashes` → `modal volume put` sul nuovo volume `miniple-workspace`.
   - Verifica obbligatoria `sha256sum metadata.json` = `72b2c7cd7bffdf2010194fbcd37c95e100f7d08161a4437647b57fbf3d88c12a`.
3. Compilazione di `templates/PROPOSAL.md` per Experiment 2 e tag `proposal-v2` prima di qualsiasi lancio da 3B.

### Gate 1 — Implementazione su `exp/ple-rebalance-b5` & Test CPU (`Mar 24 – Mer 25/11`, Costo `$0`)
1. `git checkout exp/ple-rebalance-b5` (nessuna modifica su `main`).
2. Implementazione chirurgica:
   - Flag `--ple-dim`, `--d-ff`, `--n-layers`, `--attention-pattern`, `--logical-pack-factor` in `train.py`, `scripts/train.sh`, `scripts/modal_miniple.py` (default `C0` intatti).
   - *B5-strict* per `pack=2` + eventuale kernel Triton sink-rescaling in `attention_sinks.py` dietro flag esplicito.
3. **5 Test CPU Bloccanti (tutti devono passare prima di toccare la GPU):**
   - Conteggio esatto parametri (`150,108,112` e `158,292,496`) e split Muon/AdamW in banda ±10%.
   - Identità sequenza byte e cicli `8`/`4` di `DecayMixtureLoader` tra `pack=2` e `pack=1`.
   - Equivalenza numerica loss e gradienti accumulati su modello tiny CPU FP32 (`rtol=1e-5`) tra `pack=2` (*B5-strict*) e `pack=1` (e per eventuale Triton Sink vs riferimento).
   - Roundtrip checkpoint `stage1_end.pt` + branch `1-sqrt` (`check_cooldown_branch.py`) + `evaluate_loss.py`/`evaluate.py`.
   - `python3 scripts/check_starter.py`, `python3 scripts/verify_artifacts.py --checkpoints none`, `python -m unittest discover -s tests -v`.

### Gate 2 — Smoke Test GPU su A100-40GB (`Mer 25/11`, `SMOKE-ple-b5`, `~$0.15–0.30`)
1. Tag immutabile `run/SMOKE-ple-b5` su albero pulito e lancio su Modal A100-40GB con log salvato.
2. Verifica `check_cooldown_branch.py --gpu` (`|ΔCE| = 0`) + **50 step di profiling** (`TORCH_LOGS="graph_breaks"`):
   - Confronto `Peak VRAM` e `tok/s` tra `A2-Width (20×4)`, `A2-Width (40×2)`, `A2-Headroom (40×2)` ed eventuale Triton Sink Kernel.
3. **Decisione automatica:** se `40×2` resta `< 38.5 GiB` e accelera `tok/s`, si usa `pack=2`; se `≥ 38.5 GiB`, si fissa `pack=1 (20×4)` per tutte le run del Gate 3.

### Gate 3 — Esecuzione Controllata delle 3 Run 3B (`Gio 26 – Sab 28/11`, `~$24–25`)
Ogni run parte da un tag `run/<Run ID>` dedicato su albero pulito tramite `run_and_harvest_gpu --detach`, con approvazione esplicita del gruppo:
1. **Run 1 — `PLE-A2W-s1337`** (`~$10.0–10.5`, ~4.5h): `A2-Width` (`linear → 0.0`), harvest completo, verifica `stage1_end.pt` e backup su Drive.
2. **Run 2 — `PLE-A2H-s1337`** (`~$10.2–10.8`, ~4.6h): `A2-Headroom` (`linear → 0.0`), harvest completo, verifica confronto causale `A2W` vs `A2H`.
3. **Branch 3 — `PLE-A2W-1sqrt-s1337`** (`~$3.5`, ~1.5h): `--resume` da `PLE-A2W-s1337/stage1_end.pt` (SHA256 verificato) con `--decay-shape 1-sqrt --decay-floor 0.0`, harvest completo.

### Gate 4 — Verifica & Porting su RTX 3090 (24 GB, `SM86`) (`Dom 29/11`, ~15 min)
1. **Livello 1 (obbligatorio se 3090 disponibile, costo quasi zero):**
   - `scripts/evaluate_loss.py --batch-size 20` su tutti i `final_l3_mix.pt` (`C0`, `T1`, `A2W`, `A2H`, `A2W-1sqrt`) per quantificare lo scarto numerico BF16 `SM80 vs SM86` e confermare l'invarianza della classifica.
   - **50 step di profiling training a `20×4` (`pack=1`)** su RTX 3090: verificare `Peak VRAM < 24 GiB` (atteso `~20.3–21.8 GiB`), compilazione Triton dentro `100 KB` SRAM/SM (`SM86`), e misurare `tok/s` reale.
2. **Livello 2 (opzionale):** run completa da 3B su 3090 solo se richiesta per chiusura protocollo hardware e budget disponibile.

### Chiusura & Consegna (`Lun 30/11 – Mer 2/12`)
- Analisi, grafici comparativi in `analysis/`, report finale in `templates/REPORT.md`, `templates/result.json`, merge finale su `main` solo a esperimento chiuso e verificato.

---

## 5. Conferma delle Regole Ferree (Non Negoziabili)

1. **Zero rigenerazione dati:** `data/ultrafineweb_3b/` non viene mai rigenerato; si trasferisce bit-a-bit con verifica SHA256 di `metadata.json` (`72b2c7cd...`).
2. **Immutabilità riferimenti e controlli:** mai toccare `baselines/`, `val_l2.bin`, `tokenizer.json`; mai aggirare `data_fingerprint`, `check_decay_branch` o hash di resume.
3. **Pre-flight locale obbligatorio:** nessun lancio GPU a pagamento senza Gate 1 verde (`check_starter.py`, `verify_artifacts.py --checkpoints none`, `unittest`) e approvazione esplicita del gruppo.
4. **Tag immutabili & zero sovrascritture:** ogni run valutata usa una cartella `runs/<Run ID>` nuova e un tag Git `run/<Run ID>` su albero pulito; ogni tentativo (anche fallito/smoke) entra in [`experiments/LEDGER.md`](LEDGER.md) con ore GPU e costo USD reali da Modal billing.
5. **Persistenza totale & zero file pesanti su Git:** `vol.commit()` periodico ogni 10 min e nel blocco `finally:`; estrazione completa in `experiments/runs/<Run ID>/` (`validation_bs20.json`, `validation_bs4.json`, `evaluation.json`, `metrics.jsonl`, `train.log` con Peak VRAM, `losses.png`/`.svg`, `window_deltas.json`, `generate_samples.json`, `checkpoint_hashes.txt`, `data_hashes.txt`, `env_freeze_*.txt`, `gpu_info_*.txt`, `git_info_*.txt`, `launch_env.json`); i `*.pt` pesanti vanno solo su Modal Volume e Google Drive (`Big_Files_MiniPLE`).
6. **Onestà scientifica:** nessun numero inventato; dati non eseguiti/assenti etichettati `[DATO MANCANTE]`; risultati negativi o inconcludenti preservati integralmente.
