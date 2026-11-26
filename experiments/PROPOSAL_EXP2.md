# Experiment Proposal — Experiment 2 (`A2-Width`: PLE → MLP Rebalance)

> **STATO: DRAFT (pre-`proposal-v2`) — NON ANCORA TAGGANTE / NON APPROVATO PER LANCIO.**  
> Questa bozza sarà finalizzata e taggata `proposal-v2` solo dopo: (1) completamento di **P1** (misura di `CE(C0-s1338)` e variabilità cross-seed), (2) completamento di **P2** (conteggio frequenza token su CPU), e (3) approvazione scritta del gruppo su budget e soglia `δ₂` (`[DA DECIDERE]`).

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
   - Se **P2** (conteggio frequenza token su CPU) mostra che la quota di righe rare del vocabolario in 3B token è trascurabile, riesaminare nel gruppo prima di lanciare P3.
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

1. **Rischio 3.1 — Ipotesi non ancora verificata, più calcolo e probabilità di esito inconcludente:**
   - L'ipotesi che a 3B token molte righe `ple_embedding` ricevano pochi aggiornamenti non è ancora misurata (**mitigazione:** eseguire prima **P2**, conteggio frequenze token su CPU a `< $0.50`).
   - L'aumento del `+26%` dei parametri Muon aumenta sia il costo per token sia il tempo di run (`~$11–12` invece di `~$10`) e confonde "allocazione migliore" con "più FLOPs per token" (da dichiarare nel report).
   - Come in Esperimento 1 (effetti `0.001–0.004` nats), un altro risultato sotto soglia (`inconcludente`) è plausibile e va accettato come esito valido.
2. **Rischio 3.2 — Impossibilità di una ablation pulita entro la banda ±10% (`A2-Headroom`):**
   - `A2-Headroom` (`ple_dim=64, d_ff=3584`, `158.29M`) ha un MLP più piccolo di `A2-Width` (`d_ff=4096`), quindi non isola il taglio di `ple_embedding` dall'espansione MLP; d'altra parte tagliare solo la PLE scende a `~126.5M`, sotto il minimo `131.85M`. Per questo `A2-Headroom` è declassata a **P5** (solo controllo descrittivo con budget extra).
3. **Rischio 3.3 — Dipendenza di P4 da P3:**
   - Il branch `1-sqrt` su `A2-Width` (`~$3.5`, disegno `2×2`) ha senso **solo se** P3 viene approvata ed eseguita; resta a bassa priorità.
