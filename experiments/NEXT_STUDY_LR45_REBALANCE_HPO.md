# Studio Prospettico — `k = 4 / 5`, Ribilanciamento Estremo, Calibrazione HPO (Optuna) & Piano di Ablation

> **Data:** 2026-12-02  
> **Stato:** **BOZZA TECNICA PER REVISIONE** (nessuna run lanciata senza approvazione scritta di budget e pre-registrazione).  
> **Base empirica:** [`docs/experiments/EXP02_HYBRID_PLE_LRK3_REPORT.md`](../docs/experiments/EXP02_HYBRID_PLE_LRK3_REPORT.md) (`CD-C0 = 3.009246`, `A2H = 2.988081`, `A2W = 2.979916`, `CD-LRk3 = 2.989761`, `A2W-LRk3 = 2.965695`).  
> **Vincolo Track A:** `2,999,910,400` token, banda parametri ±10% rispetto a `C0` (`131,846,415 – 161,145,617`), validazione congelata `val_l2.bin` (`128 × 2048`).

---

## 1. Studio su `k = 4` e `k = 5` (Estensione dello Studio LR)

### 1.1 Evidenza empirica raccolta finora
Nei dati misurati finora, aumentare il moltiplicatore `k` (`lr = 6e-4 · k`, `muon_lr = 8e-4 · k`) non ha ancora mostrato il punto di inversione né sul corpus ridotto `mini_200m` (`k = 0.5 → 3.0`) né a 3B (`k = 1 → 3`, dove `CD-LRk3` guadagna `-0.0195` nats e `A2W-LRk3` guadagna `-0.0142` nats su `A2W`):

| Regime | `k = 1` (`6e-4 / 8e-4`) | `k = 3` (`1.8e-3 / 2.4e-3`) | `k = 4` (`2.4e-3 / 3.2e-3`, *proiezione*) | `k = 5` (`3.0e-3 / 4.0e-3`, *proiezione*) |
|---|---:|---:|---:|---:|
| Costante di tempo EMA Muon $\tau = 1/(\eta_M \lambda)$ | `12,500` step | `4,167` step | `3,125` step | `2,500` step |
| Durata Stage 1 in unità di $\tau$ (`12,817` step) | `1.03 τ` | `3.08 τ` | `4.10 τ` | `5.13 τ` |
| `muon_weight_rms` a fine Stage 1 | `0.0586` (base) / `0.0590` (`A2W`) | `0.1052` (base) / `0.1060` (`A2W`) | `~0.121–0.125` *(stimato $\propto k^{0.53}$)* | `~0.135–0.145` *(stimato)* |
| `max grad_norm` (`>100`) | `0.566` / `0.539` | `0.452` / `0.451` | rischio spike tardivi moderato | rischio spike / divergenza alto |
| `ΔCE` atteso rispetto a `k = 3` *(ipotesi non misurata)* | — | rif. (`2.9657` su `A2W`) | **`-0.004` a `-0.010` nats** *(o piatto)* | **`-0.002` a `+0.015` nats** *(rischio overshooting)* |

### 1.2 Perché `k = 4` è plausibile, mentre `k = 5` accoppiato è rischioso
1. **Rendimento decrescente del guadagno LR:** già sul pilot `mini_200m` il salto marginale per unità di `k` si riduce rapidamente (`k=1→2`: `-0.1265` nats; `k=2→3`: `-0.0317` nats). A 3B (`15×` più lungo), per lo scaling d'orizzonte (Bjorck et al., 2025), l'ottimo tende a cadere più in basso che a 200M. Il fatto che `k = 3` abbia guadagnato `-0.0195` nats senza alcun sintomo di instabilità indica che il minimo della curva a 3B è verosimilmente nell'intorno **`k ∈ [2.5, 4.5]`**.
2. **Collo di bottiglia vero a `k ≥ 4` — AdamW con `wd = 0.0`:** in [`muon.py`](../muon.py), il gruppo AdamW (`token_embedding` / `lm_head` legato, `ple_embedding`, `RMSNorm`, `attention_sinks`) ha **`weight_decay = 0.0`**. Spingere `k = 4` o `5` in modo accoppiato porta `adamw_lr` a `2.4e-3` / `3.0e-3` senza decay per `18,310` step, aumentando il rischio di crescita incontrollata dei logit/embedding (specialmente con `lm_head` legato) e di plateau Stage-1 troppo rumoroso per essere riassorbito nei `5,493` step di cooldown.
3. **Interazione con `muon_weight_rms`:** passando da `k = 1` a `k = 3`, `muon_weight_rms` è quasi raddoppiato (`0.0586 → 0.1052`, ben sopra il regime `0.0642` della run da `50B`). A `k = 4–5` conviene testare il **disaccoppiamento**:
   - **LR disaccoppiato (`k_M ≠ k_A`):** mantenere `adamw_lr` moderato (`1.2e-3`–`1.8e-3`, cioè `k_A = 2–3`) mentre si spinge solo `muon_lr` a `3.2e-3` (`k_M = 4`) o `4.0e-3` (`k_M = 5`).
   - **Ablation `lr · wd` costante (`LR-4`):** a `k = 3` o `k = 4`, testare `wd = 0.1 / k` vs `wd = 0.1` fisso, oppure `wd = 0.15` per controllare `muon_weight_rms` durante Stage 1.
4. **Protocollo sicuro prima di spendere `$10` a 3B:** eseguire prima **2–3 pilot brevi su `mini_200m`** (`~$1.15` ciascuno, totale `~$3.5`):
   - `PILOT-LR-k4-s1337` (`lr=2.4e-3`, `muon_lr=3.2e-3`)
   - `PILOT-LR-k5-s1337` (`lr=3.0e-3`, `muon_lr=4.0e-3`)
   - `PILOT-LR-kM4-kA2-s1337` (`lr=1.2e-3`, `muon_lr=3.2e-3`, disaccoppiato)
   Solo se `k = 4` o `kM4-kA2` batte `PILOT-LR-k3` (`3.5174`) con margine netto (`≥ 0.015` nats su `mini_200m`) e `grad_norm` pulito, promuovere il migliore a 3B.

---

## 2. Ribilanciamento Parametri più Estremo (in Banda Track A ±10%)

I conteggi seguenti sono **esatti al singolo parametro**, derivati analiticamente da [`model.py`](../model.py) e verificati con errore `0` su `C0` (`146,496,016`), `A2H` (`158,292,496`) e `A2W` (`150,108,112`). Tutte le configurazioni elencate rispettano rigorosamente la banda Track A ±10% (`131,846,415 – 161,145,617`):

| Candidato | `ple_dim` | `d_ff` | `L` | `d_model` | Totale Parametri (vs `C0`) | Muon Parametri (vs `C0`) | AdamW Parametri | Nota operativa / codice |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`C0` (baseline)** | `64` | `3072` | `18` | `640` | `146,496,016` (`+0.00%`) | `87,736,320` (`+0.00%`) | `58,759,696` | Già eseguito (`3.0092`) |
| **`A2W` (testato)** | `32` | `4096` | `18` | `640` | `150,108,112` (`+2.47%`) | `110,223,360` (`+25.63%`) | `39,884,752` | Già eseguito (`2.9799` / `2.9657`) |
| **`A2W-max`** | `32` | `4544` | `18` | `640` | `160,430,032` (`+9.51%`) | `120,545,280` (`+37.39%`) | `39,884,752` | **Zero modifiche codice** (usa `--ple-dim`/`--d-ff`) |
| **`A2X-16a`** *(iso-param `A2W`)* | **`16`** | **`4608`** | `18` | `640` | `151,914,160` (`+3.70%`) | `121,466,880` (`+38.45%`) | `30,447,280` | **Zero modifiche codice** (`d_ff` multiplo di 512) |
| **`A2X-16max`** *(estremo +10%)* | **`16`** | **`4992`** | `18` | `640` | `160,761,520` (`+9.74%`) | `130,314,240` (`+48.53%`) | `30,447,280` | **Zero modifiche codice** (`+48.5%` Muon!) |
| **`A2X-8max`** | `8` | `5120` | `18` | `640` | `158,715,424` (`+8.34%`) | `132,986,880` (`+51.58%`) | `25,728,544` | **Zero modifiche codice** (PLE quasi simbolica) |
| **`A2X-0max`** *(no-PLE)* | `0` | `5376` | `18` | `640` | `159,606,288` (`+8.95%`) | `138,608,640` (`+57.98%`) | `20,997,648` | Richiede modifica chirurgica a `model.py` (`ple_dim=0`) |
| **`A2D-16`** *(più profondo)* | `16` | `3072` | **`26`** | `640` | `158,992,240` (`+8.53%`) | `124,334,080` (`+41.71%`) | `34,658,160` | Richiede flag `--n-layers` + nuovo `attention_pattern` |
| **`A2M-16`** *(più largo)* | `16` | `3584` | `18` | **`768`** | `160,944,888` (`+9.86%`) | `126,296,064` (`+43.95%`) | `34,648,824` | Richiede flag `--d-model`/`--n-heads`/`--n-kv-heads` |

### Valutazione critica del ribilanciamento estremo
1. **Perché `A2X-16max` (`ple_dim=16, d_ff=4992`) è il candidato migliore a zero codice:**
   - Riduce la lookup table PLE da `37.75M` (`C0`) → `18.87M` (`A2W`) → **`9.44M`** (`A2X-16max`), liberando altri `9.44M` parametri + sfruttando il margine `+9.74%` della banda Track A per portare i parametri densi Muon a **`130.31M` (`+48.53%` su `C0`, `+18.2%` su `A2W`)**.
   - A differenza di `ple_dim = 0`, conserva comunque la capacità di memoria per-token della PLE (evitando di perdere il suo contributo sui token frequenti) senza toccare `model.py`.
   - **Tradeoff atteso:** tempo di training stimato `~5.1–5.3 h` (`~$11.5–12.0` su A100-40GB); guadagno stimato rispetto ad `A2W-LRk3` (`2.9657`): **`-0.010` a `-0.020` nats** (potenzialmente **`CE ≈ 2.945–2.955`**), con rendimenti decrescenti rispetto al salto `C0 → A2W` (`-0.0293` nats) perché `ple_dim` passa da `32` a `16` (taglio di `9.4M` invece di `18.9M`) e la larghezza MLP (`4992 / 640 = 7.8×`) entra in zona di espansione molto alta.
2. **Perché `A2M-16` (`d_model=768`) è strutturalmente molto interessante (se si modifica il codice):**
   - In `A2X-16max` tutto il budget denso va nell'MLP (`d_ff / d_model = 7.8`), lasciando attenzione e residual stream fermi a `d_model = 640`.
   - In `A2M-16` (`d_model=768, n_heads=12, n_kv_heads=3, d_ff=3584, ple_dim=16`), il rapporto `d_ff / d_model = 4.67` resta bilanciato (identico a `C0 = 4.8`), potenziando contemporaneamente **attenzione, residual stream, embedding (`25.17M`) e MLP**.
3. **Avvertenza scientifica (Track A):** spingere verso il limite `+9.7%` della banda aumenta sia i parametri totali sia i FLOPs/token (`+48.5%` Muon). Nel report finale va sempre distinta chiaramente la componente **iso-parametri (`A2X-16a`, `+3.7%`)** da quella che sfrutta il **margine `+10%` (`A2X-16max`, `+9.7%`)**.

---

## 3. Altre Combinazioni Promettenti a Parità di Parametri & Token

1. **`1-sqrt` Cooldown su `A2W-LRk3-s1337` (rapporto costo/beneficio #1 — `~$3.5`, `1.5 h`):**
   - Abbiamo già `A2W-LRk3-s1337/stage1_end.pt` sul volume Modal (e in `runs/drive_upload/`).
   - In `A2W-LRk3`, la discesa negli ultimi `1,060` step (`17,250 → 18,310`) è **`-0.0369` nats** (contro `-0.0220` di `C0`): la loss scende ancora molto velocemente alla fine del cooldown lineare.
   - Con `1-sqrt` (Hägele et al., 2024), il modello spende più tempo a LR bassi nella parte finale del cooldown; dove a `k = 1` aveva dato `-0.0014` nats (`CD-T1`), a `k = 3` (dove il cooldown vale `-0.236` nats anziché `-0.181`) l'effetto atteso è più ampio (**`-0.003` a `-0.006` nats**) a costo quasi trascurabile (`$3.5`, zero parametri extra, zero compute extra).
2. **LR disaccoppiato (`muon_lr` alto, `adamw_lr` moderato) + eventuale `embedding_weight_decay`:**
   - Permette di spingere `muon_lr` a `3.2e-3` (`k_M = 4`) mantenendo `adamw_lr` a `1.5e-3`–`1.8e-3` (evitando deriva su `token_embedding` e `ple_embedding`).
3. **Full-softmax dallo step `0` (`--sampled-softmax off`):**
   - Elimina il bias del sampled-softmax `pr360` nei primi `12,817` step. Beneficio atteso moderato (`-0.002` a `-0.006` nats, perché il cooldown usa già full-softmax) a fronte di `+10%` di tempo GPU (`~$11.5`). Priorità inferiore rispetto a `1-sqrt` e `k_M=4`.
4. **Leve dati / curriculum (con vincolo di trasparenza Track A):**
   - Il protocollo ([`AGENTS.md`](../AGENTS.md), `docs/PROTOCOL.md`) permette di studiare cambi di *data-mixture* o *curriculum* **solo se etichettati esplicitamente come cambi di data-mixture**, con verifica di assenza di leakage rispetto a `val_l2.bin` e nuova directory di corpus dedicata (senza mai mescolarli con confronti puramente architetturali sullo stesso corpus).
   - Esempio controllabile **senza cambiare il corpus** (solo schedule di mixing): anticipare o modulare il rapporto L2/L3 nel `mix_start_tokens` (`1.5B → 1.0B` o `2.0B`) o la frazione di cooldown (`30%` vs `20%` vs `40%` di `decay_tokens`, dato che a `k=3` il cooldown genera un guadagno enorme di `-0.236` nats!). Variare `decay_tokens` (`900M → 1.2B`, cioè `40%` cooldown su `3B`) usa **esattamente lo stesso corpus congelato** (verificando la disponibilità di token nei `.bin` di decay!) e costa zero parametri.

---

## 4. Calibrazione degli Iperparametri (Optuna / Multi-Fidelity HPO)

### 4.1 Si può usare Optuna? Sì, ma NON in modo ingenuo su 3B
- Una singola run da 3B costa **`~$10–11` e `4.5 h`**. Una ricerca Optuna standard (TPE su 30–50 trial) costerebbe `$300–550`, del tutto fuori budget.
- **Approccio corretto — Multi-Fidelity Optuna su proxy `mini_200m` (`~$1.15/trial`, `25 min`):**
  1. **Spazio di ricerca compatto (3–4 dimensioni):**
     - `muon_lr`: log-uniform `[1.2e-3, 4.8e-3]`
     - `adamw_lr`: log-uniform `[6e-4, 2.4e-3]`
     - `weight_decay`: log-uniform `[0.03, 0.20]`
     - *(opzionale)* `ple_dim ∈ {16, 32}` con `d_ff` calcolato automaticamente per saturare `+3%` o `+9.5%` della banda Track A.
  2. **Algoritmo:** `optuna.samplers.TPESampler(n_startup_trials=6, multivariate=True)` (TPE multivariato cattura le correlazioni tra `muon_lr` e `weight_decay`!).
  3. **TRAPPOLA CRITICA DEL PRUNING CON WSD (da evitare assolutamente!):**
     - **NON usare `MedianPruner` o `HyperbandPruner` sulla validation CE di Stage 1!**
     - Come dimostrato dai nostri log di `CD-LRk3` e `A2W-LRk3`, un LR più alto ha **validation CE peggiore in Stage 1** (`+0.026` / `+0.036` nats allo step `12,750`) e **migliore solo dopo il cooldown** (`-0.0195` nats a `18,310`). Un pruner basato su Stage 1 ucciderebbe sistematicamente i candidati migliori!
     - **Soluzione:** ogni trial Optuna su `mini_200m` deve eseguire il **ciclo WSD completo** (`1,220` step = `~25 min`, `~$1.15`), applicando un pruning di emergenza *solo* su `NaN/inf` o divergenza (`val_loss > 6.5` dopo step `300`).
  4. **Trasferimento a 3B (Horizon Scaling):**
     - Con `12–15` trial su `mini_200m` (`~$14–17` totali, eseguibili in parallelo su 3–4 GPU Modal in ~2 ore), Optuna identifica la regione ottima `(muon_lr*, adamw_lr*, wd*)` a 200M.
     - Prima del lancio a 3B, si applica un **fattore di sconto conservativo** sull'LR (es. `0.75×–0.85×` dell'ottimo 200M se l'ottimo è molto alto, in linea con Bjorck et al. 2025) e si verifica la coppia top-1 (e opzionalmente top-2) su 3B.
  5. **Alternative leggere a Optuna per 2D/3D:** se il budget residuo è `< $15`, un **disegno fattoriale mirato / coordinate search** (`3–4` pilot su `mini_200m`, `~$4–5`) è più trasparente e difendibile scientificamente di un Optuna con soli 6 trial (dove TPE è ancora in fase random startup). Optuna diventa davvero superiore da **`≥ 12` trial** in su.

---

## 5. Piano Completo di Ablation — Run Necessarie

Per trasformare i risultati eccellenti ottenuti finora (`CE = 2.9657`, `-0.0436` nats) in una **tesi / consegna scientificamente inattaccabile**, ecco le run necessarie ordinate per priorità:

### Tier 1 — Obbligatorie per la Chiusura Scientifica (Conferma Multi-Seed)
Senza almeno 2 seed (`1337` + `1338`), ogni risultato a 3B resta "preliminare a singolo seed" e non misura la variabilità cross-seed $\sigma_{\text{seed}}$ richiesta da `PLAN.md` §3.5:

| # | Run ID | Configurazione | Scopo nell'ablation | Tempo est. | Costo est. |
|---|---|---|---|---:|---:|
| **1** | **`CD-C0-s1338`** | Baseline (`ple=64, d_ff=3072, k=1`), seed `1338` | Misura $\sigma_{\text{seed}}$ del controllo (`|C0_1337 − C0_1338|`) e fissa $\delta_2$ | `4.3 h` | `~$9.6` |
| **2** | **`CD-LRk3-s1338`** | Baseline + `k=3`, seed `1338` | Chiude formalmente **`LR-3`** pre-registrato (`PLAN.md` §3.5) | `4.3 h` | `~$9.6` |
| **3** | **`A2W-LRk3-s1338`** | `A2-Width` (`ple=32, d_ff=4096`) + `k=3`, seed `1338` | Conferma su 2 seed il nostro miglior modello assoluto (`2.9657`) | `4.7 h` | `~$10.7` |

*(Se il budget consente solo 2 run del Tier 1, la coppia minima obbligatoria per `proposal-v2` è **#1 + #2** (`~$19.2`), oppure **#1 + #3** (`~$20.3`) se si decide di confermare il modello ibrido finale — ma per rispettare la pre-registrazione `LR-3` va tenuta **#2**.)*

### Tier 2 — Ablation Meccanicistiche ad Alto Valore / Basso Costo
| # | Run ID | Configurazione | Scopo nell'ablation | Tempo est. | Costo est. |
|---|---|---|---|---:|---:|
| **4** | **`A2W-LRk3-1sqrt-s1337`** | Branch da `A2W-LRk3-s1337/stage1_end.pt`, `--decay-shape 1-sqrt` | **Miglior rapporto costo/valore:** testa se `1-sqrt` amplifica il guadagno sul cooldown profondo (`-0.236` nats) a costo minimo | `1.5 h` | **`~$3.5`** |
| **5** | **`CD-LRk3-wd033-s1337`** *(LR-4)* | `CD-LRk3` con `--weight-decay 0.0333` (`lr·wd` costante) | Isola l'effetto *step size* dall'effetto *EMA weight-decay timescale* ($\tau$) | `4.3 h` | `~$9.6` |
| **6** | **`A2W-3b-s1338`** *(opzionale)* | `A2-Width` + `k=1`, seed `1338` | Completa la replica `2×2` completa su 2 seed (solo se avanza budget) | `4.7 h` | `~$10.7` |

### Tier 3 — Esplorazione di Frontiera (`k = 4/5` e Ribilanciamento Estremo)
**Regola d'oro:** testare sempre prima su `mini_200m` (`~$1.15/run`) prima di spendere `$11` su 3B!

| # | Run ID | Corpus / Configurazione | Scopo | Tempo est. | Costo est. |
|---|---|---|---|---:|---:|
| **7** | `PILOT-LR-k4-s1337` & `PILOT-LR-k5-s1337` | `mini_200m`, `k = 4` e `k = 5` (su `A2W`) | Verifica se la curva LR continua a scendere oltre `k = 3` o va in overshooting | `2 × 0.45 h` | **`~$2.3`** |
| **8** | `PILOT-A2X16-k3-s1337` & `PILOT-LR-kM4kA2-s1337` | `mini_200m`, `ple=16, d_ff=4992` e LR disaccoppiato (`k_M=4, k_A=2`) | Screening rapido di ribilanciamento estremo + disaccoppiamento AdamW/Muon | `2 × 0.5 h` | **`~$2.5`** |
| **9** | **`A2X16-LRbest-s1337`** *(solo se #7–#8 promossi)* | 3B, miglior combinazione emersa dai pilot #7–#8 (`ple=16, d_ff=4992`, `k*`) | Test a 3B per puntare a **`CE < 2.95`** entro Track A ±10% | `~5.2 h` | `~$11.8` |

### Riepilogo dei Pacchetti Budget
- **Pacchetto Minimo Scientifico (Tier 1 #1+#2 + Tier 2 #4):** `CD-C0-s1338` + `CD-LRk3-s1338` + `A2W-LRk3-1sqrt-s1337` → **`~$22.7`** (chiude `LR-3` con rigore + testa `1-sqrt` gratis sul tronco ibrido).
- **Pacchetto Completo Conferma Ibrida (Tier 1 #1+#2+#3 + Tier 2 #4):** **`~$33.4`** (conferma su 2 seed sia `CD-LRk3` sia `A2W-LRk3` + branch `1-sqrt`).
- **Pacchetto Esplorazione + Frontiera (Tier 3 #7+#8 → #9):** **`~$4.8`** per i 4 pilot su `mini_200m`, più **`~$11.8`** solo se i pilot mostrano un guadagno netto.
