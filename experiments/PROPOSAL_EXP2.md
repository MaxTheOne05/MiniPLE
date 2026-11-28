# Experiment Proposal — Experiment 2 (`A2-Width`: PLE → MLP Rebalance)

> **STATO: ACCANTONATA il 28/11/2026** (vedi [`PLAN.md`](PLAN.md) §2–3): P2 ha smentito l'ipotesi originale e la priorità è passata allo studio LR. Il tag `proposal-v2` si riferisce ora alle regole dello studio LR in `PLAN.md` §3, **non** a questa bozza. Testo sotto conservato invariato.  
> **STATO precedente: DRAFT — NON TAGGATO / NON APPROVATO PER LANCIO.**  
> **P2 (conteggio frequenza token su CPU) COMPLETATA il 26/11/2026** (dati grezzi in [`analysis/token_freq_3b.json`](analysis/token_freq_3b.json) e [`analysis/token_freq_3b.log`](analysis/token_freq_3b.log)).  
> Questa bozza sarà finalizzata e taggata `proposal-v2` solo dopo: (1) completamento di **P1** (misura di `CE(C0-s1338)` e variabilità cross-seed), (2) rivalutazione nel gruppo della motivazione di A2 alla luce dei dati P2 (sez. 2.1), e (3) approvazione scritta del gruppo su budget e soglia `δ₂` (`[DA DECIDERE]`).

---

## 1. Domanda Scientifica (Track A — Quality at Equal Tokens)

A parità di budget di token (`2,999,910,400` token, batch `20×4`, Track A) e restando nella banda di parametri consentita (`131,846,415 – 161,145,617`, ±10% rispetto a `146,496,016`), **riallocare capacità dalla tabella lookup `ple_embedding` (`ple_dim: 64 → 32`) ai blocchi densi `ReLU2MLP` (`d_ff: 3072 → 4096`) migliora la full-vocabulary next-token cross-entropy (CE) rispetto al controllo `C0` oltre la soglia decisionale `δ₂`?**

---

## 2. Singola Variabile Sperimentale & Dichiarazione sul Calcolo

- **Variabile unica modificata:** configurazione architetturale del backbone (`--ple-dim 32 --d-ff 4096` invece dei default `C0` `--ple-dim 64 --d-ff 3072`), mantenendo invariati:
  - `n_layers = 18`, `d_model = 640`, `n_heads = 8`, `n_kv_heads = 2`, `head_dim = 64`, `attention_pattern = "GGLLLGLLLGLLLGLLLG"`;
  - corpus congelato `data/ultrafineweb_3b/` (`metadata.json` SHA256 `72b2c7cd7bffdf2010194fbcd37c95e100f7d08161a4437647b57fbf3d88c12a`);
  - batching **`20×4`** (`micro_batch=20`, `seq_len=2048`, `grad_accum=4`, `18,310` step, `2,999,910,400` token);
  - schedule WSD `linear → 0.0`, `sampled-softmax pr360` in Stage 1 + `full-softmax` nel cooldown, e stessi iperparametri di ottimizzazione.
- **Conteggio parametri verificato (`model.py`):**
  - **`C0` (controllo):** `146,496,016` totali (`87,736,320` Muon + `58,759,696` AdamW).
  - **`A2-Width` (trattamento):** `150,108,112` totali (`+2.47%`, in banda ±10%), suddivisi in **`110,223,360` Muon** e **`39,884,752` AdamW**.
- **Dichiarazione esplicita sull'aumento di calcolo (`+26%` Muon):**
  - Le matrici dense ottimizzate da Muon passano da `87.74M` a `110.22M` (**`+25.63%` ≈ `+26%`**), e lo scaling Moonlight (`0.2 * sqrt(max(shape))`) su `fc1`/`fc2` cresce del `+15.47%`.
  - A parità di token, un eventuale guadagno di CE mescola **migliore allocazione dei parametri** e **maggiore calcolo per token**; questo fattore verrà dichiarato esplicitamente nel report finale e misurato in GPU-h reali (tempo stimato `~5–5.5 h` contro `4.43 h` di `C0`).

### 2.1 Evidenza Empirica Pre-Lancio — P2 (Frequenza Token su `data/ultrafineweb_3b`)

Eseguita il **26/11/2026** su container Modal solo CPU (`2 vCPU / 4 GiB`, app `ap-70j6yqZJAYOkYcR8bgsFKT`, commit `470d4fb`, costo `< $0.01`) in sola lettura sul corpus congelato. File grezzi completi: [`analysis/token_freq_3b.json`](analysis/token_freq_3b.json) e [`analysis/token_freq_3b.log`](analysis/token_freq_3b.log).

- **Totale token analizzati:** `3,003,000,004` (`vocab_size = 32,768`):
  - `stage1_l2.bin`: `1,500,000,001`
  - `decay_l2.bin`: `901,000,001`
  - `decay_l3_qa.bin`: `301,000,001`
  - `decay_l3_style.bin`: `301,000,001`

| Soglia `< N` | Righe vocabolario `< N` | Frazione del vocabolario |
|---|---:|---:|
| `< 1` (mai visti) | `69` | `0.2106%` (`0.002105712890625`) |
| `< 5` | `79` | `0.2411%` (`0.002410888671875`) |
| `< 10` | `88` | `0.2686%` (`0.002685546875`) |
| `< 50` | `145` | `0.4425%` (`0.004425048828125`) |
| `< 100` | `189` | `0.5768%` (`0.005767822265625`) |
| `< 500` | `402` | `1.2268%` (`0.01226806640625`) |
| `< 1000` | `636` | `1.9409%` (`0.0194091796875`) |

- **Quantili di occorrenze per token:** `min = 0`, `p10 = 4,164.7`, `median = 16,435.5`, `p90 = 113,718.9`, `p99 = 883,661.82`, `max = 115,369,986`.
- **Concentrazione & Tail mass (`Gini = 0.8302347114217516`):**
  - `bottom 10%` vocabolario → **`0.2522%`** dei token totali (`0.0025216949683360707`)
  - `bottom 25%` vocabolario → **`1.2708%`** dei token totali (`0.012707778204851444`)
  - `bottom 50%` vocabolario → **`4.5350%`** dei token totali (`0.04535001425860804`)
  - `top 100` token → **`40.2630%`** dei token totali (`0.40262999679969363`)
  - `top 1000` token → **`63.0116%`** dei token totali (`0.6301163344920195`)

**Impatto sull'ipotesi scientifica di A2:**
1. **Ipotesi originale falsificata:** la formulazione *"a 3B token molte righe della PLE ricevono pochissimi aggiornamenti"* **non è supportata dai dati** — solo lo `0.58%` delle righe compare `< 100` volte e solo l'`1.94%` `< 1,000` volte; il `90%` del vocabolario compare oltre `4,165` volte (mediana `16,436`).
2. **Motivazione riformulata (da confermare nel gruppo `[DA DECIDERE]`):** resta una forte asimmetria di utilizzo (`Gini = 0.830`): la metà meno frequente del vocabolario occupa il `50%` dei parametri della tabella lookup PLE pur coprendo solo il `4.54%` dei token visti in training, mentre i pesi densi `ReLU2MLP` partecipano al `100%` dei token. L'esperimento P3 testa quindi se spostare parametri da una tabella lookup fortemente sbilanciata verso strati MLP densi migliori la CE a 3B token (riconoscendo esplicitamente il `+26%` di parametri Muon / FLOPs per token).

---

## 3. Controlli & Metrica Primaria

- **Controlli da zero (stessa architettura hardware `NVIDIA A100-SXM4-40GB`, `20×4`, `linear → 0.0`):**
  1. **`CD-C0-s1337`** (già eseguito): `CE = 3.0092464611` (`4.43` GPU-h, `$9.68` metered).
  2. **`CD-C0-s1338`** (pianificato in P1): `CE = [DA MISURARE IN P1]`.
- **Run sperimentale principale (P3):**
  - **`PLE-A2W-s1337`** (seed `1337`, `20×4`, `linear → 0.0`), con salvataggio di `stage1_end.pt` allo step `12,817`.
  - Nota: `A2-Width` non può riprendere da `CD-C0-s1337/stage1_end.pt` (architettura diversa), quindi parte da pesi casuali (step `0`).
- **Metrica primaria:** full-vocabulary next-token CE calcolata con `scripts/evaluate_loss.py --batch-size 20` su `baselines/validation/val_l2.bin` (`128 × 2048 = 262,144` target) su **`NVIDIA A100-SXM4-40GB`**.
  - Metriche secondarie (non usate per il verdetto): `validation_bs4.json`, benchmark zero-shot (`HellaSwag`, `PIQA`, `ARC-Easy`, `ARC-Challenge` senza `--limit`), `Peak VRAM`, `tok/s` e GPU-h.

---

## 4. Soglia Decisionale Proposta & Regole di Stop

### Soglia `δ₂` — `[DA DECIDERE]`
- **Proposta:**
  $$\delta_2 = \max\Big(0.005,\;\; 2 \cdot |\text{CE}(\text{CD-C0-s1337}) - \text{CE}(\text{CD-C0-s1338})|\Big)$$
  dove `|CE(CD-C0-s1337) − CE(CD-C0-s1338)|` è la variabilità cross-seed misurata in **P1** (a differenza di `ε = 0.0000897`, che misura solo il non-determinismo sullo stesso tronco).
- **Conferma finale di `δ₂`:** **`[DA DECIDERE]`** da parte del gruppo dopo i risultati di P1 e prima del tag `proposal-v2`.

### Regole di Verdetto & Stop Rule
1. **Conferma:** `CE(PLE-A2W-s1337) ≤ mean(C0-s1337, C0-s1338) − δ₂` (verificando anche la distanza rispetto a entrambi i controlli singoli).
2. **Falsificazione:** `CE(PLE-A2W-s1337) ≥ mean(C0-s1337, C0-s1338) + δ₂`.
3. **Inconcludente:** `|CE(PLE-A2W-s1337) − mean(C0-s1337, C0-s1338)| < δ₂` (esito scientifico valido da riportare integralmente senza modificare soglie o dati).
4. **Regola di stop:**
   - **Check P2 completato (26/11):** i dati grezzi (`< 100` = `0.58%`, `p10 = 4,165`, `Gini = 0.830`, `bottom 50%` = `4.54%` token) smentiscono l'ipotesi di "righe PLE quasi mai aggiornate" ma confermano forte asimmetria lookup vs MLP denso (sez. 2.1). **Decisione di procedere comunque con P3: `[DA DECIDERE]` da parte del gruppo.**
   - Se `PLE-A2W-s1337` fallisce su GPU (errore/OOM/crash), **non rilanciare automaticamente**: registrare l'evento in `experiments/LEDGER.md` e attendere una decisione del gruppo.
   - Nessuna run aggiuntiva oltre P3 senza esito positivo/approvazione esplicita (P4 `1-sqrt` su `A2-Width`, `~$3.5`, solo se P3 è completata e approvata; nessuna nuova run dopo il **4/12/2026**).

---

## 5. Budget — `[DA DECIDERE]`

- **Stima P3 (`PLE-A2W-s1337`, `~5–5.5 h` su A100-40GB a `~$2.18/h`):** **`~$11–12` metered** **`[DA DECIDERE]`**.
- **Estensione opzionale P4 (`PLE-A2W-1sqrt-s1337`, `~1.5 h` da `stage1_end.pt`):** **`~$3.5` metered** **`[DA DECIDERE]`** (solo dopo completamento e valutazione di P3).
- **Controllo descrittivo opzionale P5 (`A2-Headroom`):** **`~$11–12` metered** **`[DA DECIDERE]`** (solo con budget extra; non è una ablation causale).
- **Conto Modal / Volume:** **`[DA DECIDERE]`** da parte del gruppo.

---

## 6. Rischi Dichiarati (da Revisione Piano, Sez. 3.1–3.3)

1. **Rischio 3.1 — Esito P2 (ipotesi rarità smentita), più calcolo e probabilità di esito inconcludente:**
   - **P2 ha smentito la rarità estrema** (`0.58%` delle righe `< 100`, `1.94%` `< 1,000`, `p10 = 4,165`, mediana `16,436`; vedi sez. 2.1). La motivazione residua è l'asimmetria di utilizzo (`Gini = 0.830`: metà della PLE copre solo il `4.54%` dei token), che è più debole rispetto all'ipotesi iniziale di righe sotto-addestrate.
   - L'aumento del `+26%` dei parametri Muon aumenta sia il costo per token sia il tempo di run (`~$11–12` invece di `~$10`) e confonde "allocazione migliore" con "più FLOPs per token" (da dichiarare nel report).
   - Come in Esperimento 1 (effetti `0.001–0.004` nats), un altro risultato sotto soglia (`inconcludente`) è plausibile e va accettato come esito valido.
2. **Rischio 3.2 — Impossibilità di una ablation pulita entro la banda ±10% (`A2-Headroom`):**
   - `A2-Headroom` (`ple_dim=64, d_ff=3584`, `158.29M`) ha un MLP più piccolo di `A2-Width` (`d_ff=4096`), quindi non isola il taglio di `ple_embedding` dall'espansione MLP; d'altra parte tagliare solo la PLE scende a `~126.5M`, sotto il minimo `131.85M`. Per questo `A2-Headroom` è declassata a **P5** (solo controllo descrittivo con budget extra).
3. **Rischio 3.3 — Dipendenza di P4 da P3:**
   - Il branch `1-sqrt` su `A2-Width` (`~$3.5`, disegno `2×2`) ha senso **solo se** P3 viene approvata ed eseguita; resta a bassa priorità.
