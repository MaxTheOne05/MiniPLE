# Review Tecnico-Scientifica per Massimo — Studio LR (`proposal-v2`) & Scelta Pre-Lancio `LR-2`

> **Data:** 2026-11-29  
> **Scopo:** Documento di valutazione per decidere il lancio di **`LR-2`** (finestra `1/12/2026`, budget stimato `~$10`) prima di spendere ulteriore compute.  
> **Fonti verificate nel repository:** [`experiments/PLAN.md`](PLAN.md), [`experiments/LEDGER.md`](LEDGER.md), [`docs/experiments/EXP01_CURVE_SHAPE_REPORT.md`](../docs/experiments/EXP01_CURVE_SHAPE_REPORT.md), [`experiments/analysis/token_freq_3b.json`](analysis/token_freq_3b.json), [`muon.py`](../muon.py), [`sampled_softmax.py`](../sampled_softmax.py), [`baselines/50b/metrics.jsonl`](../baselines/50b/metrics.jsonl) e `metrics.jsonl` / `window_deltas.json` delle run `CD-C0-s1337` e `PILOT-LR-k*-s1337`.

---

## 1. Sintesi Esecutiva (Decisione Richiesta)

1. **Il cambio di rotta verso lo Studio LR (`proposal-v2`) è fondato:** nei log di `baselines/50b` e `CD-C0-s1337` emerge che la run da `3B` usa esattamente gli stessi peak LR della run da `50B` (`lr=6e-4`, `muon_lr=8e-4`, `wd=0.1`), entrando in cooldown dopo appena `1.025` costanti di tempo EMA di Muon (`muon_weight_rms = 0.0586` contro `0.0641–0.0643` a regime nella `50B`).
2. **Il punto critico su `LR-2` (`k = 3` vs `k = 2`):** il pilot su `mini_200m` (`1,220` step, `15.01×` più corto della `3B`) ha selezionato l'estremo superiore **`k* = 3`** (`lr=1.8e-3`, `muon_lr=2.4e-3`). Applicando lo scaling d'orizzonte di Bjorck et al. (2025), l'ottimo proiettato a `3B` cade però in **`k ≈ 1.4–2.5`**, e nei log dei pilot si osserva già a `k=3` un aumento del `+53%` di `muon_weight_rms` a pari integrale del LR rispetto a `C0`, oltre al fatto che AdamW (`40.1%` dei parametri, `wd = 0.0`) viene spinto a `1.8e-3` senza decay per `18,310` step.
3. **Scelta pre-lancio proposta a Massimo:**
   - **Opzione A (rigore `proposal-v2` invariato):** lanciare **`CD-LRk3-s1337`** (`k = 3`, `~$10`). Zero deviazioni dalla pre-registrazione; rischio moderato (`~15–20%`) di overshooting / deriva tardiva.
   - **Opzione B (emendamento trasparente `proposal-v2.1` prima del lancio):** lanciare **`CD-LRk2-s1337`** (`k = 2`, `lr=1.2e-3`, `muon_lr=1.6e-3`, `~$10`). Profilo rischio/rendimento più equilibrato, maggiore probabilità stimata di attivare `LR-3` (`~75–80%` vs `~65%`) e di conferma su 2 seed (`~60–70%` vs `~50–60%`).

---

## 2. Riepilogo Quantitativo dei Mini-Esperimenti Completati

### 2.1 Esperimento 1 (`3B`, seed `1337`, `$21.33` metered)
- `CD-C0-s1337` (`linear → 0.0`): `CE = 3.009246` (`4.43` GPU-h, `$9.68`)
- `CD-C1-s1337` (`linear → 0.0` da `stage1_end.pt`): `CE = 3.009336` (`Δ = +0.000090`, rumore stesso tronco `ε = 0.0000897`)
- `CD-T1-s1337` (`1-sqrt → 0.0`): `CE = 3.007846` (`Δ = -0.001401` — **inconcludente** rispetto a `δ = 0.005`)
- `CD-T2-s1337` (`linear → 0.1`): `CE = 3.013402` (`Δ = +0.004155` — **inconcludente** rispetto a `δ = 0.005`)
- **Motivazione chiusura:** entrambi gli effetti sono sotto soglia e tutti i 4 benchmark zero-shot restano entro `1 stderr`; investire `~$20` su `seed 1338` per un effetto di `-0.0014` nats aveva potenza statistica insufficiente.

### 2.2 `P2` — Analisi Frequenza Token su `data/ultrafineweb_3b/` (CPU, `< $0.01`)
Su `3,003,000,004` token (`V = 32,768`):
- Righe viste `< 100` volte: **`0.58%`** (`189`); `< 1,000` volte: **`1.94%`** (`636`).
- Quantili: `p10 = 4,165`, `mediana = 16,436`, `p90 = 113,719`; `Gini = 0.830` (`bottom 50%` vocabolario = `4.54%` dei token).
- **Esito:** ha falsificato l'ipotesi iniziale di `A2-Width` (righe PLE quasi mai aggiornate). La bozza `PROPOSAL_EXP2.md` avrebbe anche comportato `+26%` di parametri/FLOPs Muon e nessuna ablation pulita in banda `±10%`.

### 2.3 `LR-1` — Sweep su `mini_200m` (`199,884,800` token, `1,220` step, `$6.11` metered)
Dati estratti da `window_deltas.json` e `metrics.jsonl` (`20×4`, A100-40GB):

| Run | `lr` / `muon_lr` | CE `s250` | CE `s750` | CE finale (`s1220`) | $\Delta$ vs prec. | `w_rms` finale | `max gn` (>100) |
|---|---|---:|---:|---:|---:|---:|---:|
| `k = 0.5` | `3e-4` / `4e-4` | `6.0331` | `4.5367` | `4.0141` | — | `0.0212` | `0.643` |
| `k = 1.0` | `6e-4` / `8e-4` | `5.4317` | `3.9889` | `3.6756` | `-0.3385` | `0.0286` | `0.498` |
| `k = 1.5` | `9e-4` / `1.2e-3` | `5.0844` | `3.8702` | `3.5846` | `-0.0910` | `0.0370` | `0.472` |
| `k = 2.0` | `1.2e-3` / `1.6e-3` | `4.8652` | `3.8330` | `3.5491` | `-0.0355` | `0.0456` | `0.408` |
| **`k = 3.0`** | **`1.8e-3` / `2.4e-3`** | **`4.5648`** | **`3.8089`** | **`3.5174`** | **`-0.0317`** | **`0.0625`** | **`0.467`** |

---

## 3. Validazione Teorica & Analisi Critica dei Rischi

### 3.1 Perché `k > 1` funziona fisicamente
1. **Orizzonte `50B` vs `3B`:** `baselines/50b` usa gli stessi peak LR di `3B` su un orizzonte `16.67×` più lungo (`305,175` vs `18,310` step). Per Bjorck et al. (2025, $\eta_{\text{opt}} \propto D^{-\alpha}$ con $\alpha \in [0.25, 0.40]$), l'LR ottimale a `3B` è teoricamente `2.0×–3.1×` più alto che a `50B`.
2. **Equilibrazione Muon:** in `muon.py` (`W ← (1 - η_M λ)W - η_M s U`), a `k = 1` la costante di tempo EMA è $\tau = 1/(\eta_M \lambda) = 12,500$ step. Lo Stage 1 di `C0` (`12,817` step = `1.025 τ`) lascia `muon_weight_rms` ancora sotto il valore di regime della `50B` (`0.0586` vs `0.0641–0.0643`).

### 3.2 Tre punti deboli del piano attuale (`k = 3` diretto su `3B`)
1. **Salto d'orizzonte `15.01×` senza sconto:** `PLAN.md §3.3` accetta `k* = 3` (estremo destro della griglia) senza espandere a `k = 4` citando Bjorck et al. ($k^*_{3\text{B}} < k^*_{200\text{M}}$), ma poi applica su `3B` proprio `k = 3` senza sconto. Con $15.01^{-\alpha}$ ($\alpha \in [0.25, 0.40]$), anche se l'ottimo reale a `200M` fosse `3.5–5.0`, l'ottimo proiettato a `3B` cade in **`k ≈ 1.4–2.5`**.
2. **Crescita della norma dei pesi (`w_rms`):** a parità di integrale cumulato del LR ($k \cdot t = 2,550$), nei log si osserva `w_rms = 0.0390` per `C0` (`k=1`, step `2,550`) contro **`0.0597` (`+53%`)** per `PILOT-LR-k3` (step `850`). Su `12,817` step stabili a `k=3`, il sistema coprirà `3.73 τ` con contributo diffusivo più alto e rischio di saturazione sopra il regime della `50B`.
3. **AdamW senza weight decay (`wd = 0.0`):** in `muon.py`, `token_embedding`/`lm_head` (`20.97M`), `ple_embedding` (`37.75M`), `RMSNorm` e `attention_sinks` (`40.1%` totale del modello) hanno **`wd = 0.0`**. Spingere Muon a `2.4e-3` trascina AdamW a **`1.8e-3` senza decay per `18,310` step**, con possibile deriva delle norme embedding non visibile in un pilot da `1,220` step.

---

## 4. Stime Quantitative Conservative (Modellistiche, non Dati Misurati)

*(Stime basate su `PILOT-LR`, `CD-C0-s1337` e `baselines/50b` rispetto al controllo `C0 = 3.009246`):*

| Metrica / Esito | `k = 3` (attuale `proposal-v2`) | `k = 2` (alternativa scontata) |
|---|---:|---:|
| **Intervallo conservativo `ΔCE` (80% CI)** | **`-0.025` a `+0.005` nats** | **`-0.022` a `-0.004` nats** |
| **Guadagno mediano atteso (`ΔCE`)** | **`-0.010` / `-0.014` nats** | **`-0.012` / `-0.016` nats** |
| **P(battere storico `3.008161`, `Δ < -0.0011`)** | **`~70%`** | **`~80–85%`** |
| **P(attivare `LR-3`, `CE ≤ 3.006746`, `Δ ≤ -0.0025`)** | **`~65%`** | **`~75–80%`** |
| **P(conferma su 2 seed `LR-3`, media `≤ -δ₂`)** | **`~50–60%`** | **`~60–70%`** |
| **P(peggioramento / overshooting tardivo)** | **`~15–20%`** | **`< 5%`** |

---

## 5. Strategia Budget & Consigli Operativi per le Prossime Run

- **Budget speso (`LR-1`):** `$6.11`. **Residuo approvato:** `~$9–10` per `LR-2`, fino a `~$29` totali residui con `LR-3` (`$20`). **Freeze run:** **4/12/2026**.
- **Non fare altri pilot intermedi (`600M`):** eroderebbero metà del budget di una run completa senza dare evidenza finale a `3B`.
- **Check a `$0` opzionale prima di `LR-2`:** se i checkpoint finali dei pilot `k1/k2/k3` sono sul volume Modal di Massimo, verificare la norma RMS di `token_embedding` e `ple_embedding` (gruppo AdamW `wd=0`) tra `k=2` e `k=3`.
- **Albero decisionale post-`LR-2`:**
  1. Se `ΔCE(LR-2) ≤ -0.0025`: lanciare **`LR-3`** (`CD-C0-s1338` + `CD-LRk*-s1338` in parallelo, `~$20`), misurando finalmente $\sigma_{\text{seed}}$ reale.
  2. Se `ΔCE(LR-2) ≤ -0.015` e avanza budget/tempo (`+$10` entro il `4/12`): eseguire **`LR-4`** (`--weight-decay 0.1/k*`) per isolare *step size* da *EMA weight-decay timescale*.
  3. Se `k = 3` peggiora (`ΔCE > 0`) per overshooting/drift: usare `$10` residui per una singola run diagnostica `k = 2` (dichiarata come *post-hoc / exploratory*) anziché spendere `$20` su `LR-3`.

---

## 6. Confronto con le Direzioni Alternative

- **`A2-Width` (`ple_dim=32, d_ff=4096`):** scartata correttamente (ipotesi falsificata da `P2`, `+26%` FLOPs Muon, nessuna ablation pulita).
- **Full-softmax dallo step `0` (`--sampled-softmax off`):** guadagno finale atteso modesto (`-0.002` a `-0.008` nats, perché i `5,493` step finali di cooldown già usano full-softmax) a fronte di `~$10.6` e `~10%` di tempo in più. Secondaria rispetto allo Studio LR.
- **Nuove architetture (`MTP`, `MoE`, `n-gram`):** fuori tempo massimo rispetto al freeze del `4/12`.
- **LR disaccoppiato (`muon_lr` alto, `adamw_lr` moderato):** teoricamente più pulito (evita `wd=0` su AdamW a `1.8e-3`), ma introduce 2 iperparametri e invalida i `$6.11` già spesi su `LR-1`.

**Conclusione:** lo **Studio LR** resta nettamente la scelta migliore per il tempo e budget residui; l'unica decisione da prendere ora con Massimo è tra **Opzione A (`k = 3`, fedeltà stretta a `proposal-v2`)** e **Opzione B (`k = 2`, emendamento `proposal-v2.1` pre-lancio con profilo rischio/rendimento superiore)**.
