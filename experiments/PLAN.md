# Piano Operativo & Scientifico — MiniPLE (Revisione P0–P5, Traccia A)

> **Stato:** Piano revisionato il 28/11/2026 (sostituisce la revisione del 25–26/11): **P1 annullata**, **studio LR** promosso a priorità, **A2-Width accantonato**. Le regole di decisione della sezione 3 sono fissate **prima** di qualunque run dello studio LR e taggate `proposal-v2`.  
> **Scadenza del progetto:** **10/12/2026** (nessuna nuova run dopo il **4/12/2026**, salvo rilanci già approvati).  
> **Regola operativa:** Nessuna run a pagamento senza approvazione scritta del gruppo con budget per singola run. Le voci marcate **`[DA DECIDERE]`** vanno decise dal gruppo.

---

## 1. Dati Verificati di Partenza (Esperimento 1 — Preliminare, Singolo Seed `1337`)

Valori verificati sui file grezzi in [`experiments/runs/`](runs/), [`experiments/LEDGER.md`](LEDGER.md) e [`docs/experiments/EXP01_CURVE_SHAPE_REPORT.md`](../docs/experiments/EXP01_CURVE_SHAPE_REPORT.md) (`NVIDIA A100-SXM4-40GB`, `2,999,910,400` token):

| Run ID | Cooldown | CE `bs=20` (Primaria) | `Δ` vs `C0` | GPU-h | Costo metered |
|---|---|---:|---:|---:|---:|
| **`CD-C0-s1337`** | `linear → 0.0` (da step `0`) | `3.0092464611` | — | `4.43` | `$9.68` |
| **`CD-C1-s1337`** | `linear → 0.0` (da `stage1_end.pt`) | `3.0093361139` | `+0.0000897` | `1.56` | `$3.40` |
| **`CD-T1-s1337`** | `1-sqrt → 0.0` (da `stage1_end.pt`) | `3.0078456923` | `-0.0014008` | `1.58` | `$3.45` |
| **`CD-T2-s1337`** | `linear → 0.1` (da `stage1_end.pt`) | `3.0134017393` | `+0.0041553` | `1.56` | `$3.41` |

- **Rumore sullo stesso tronco:** `ε = |CE(C0) − CE(C1)| = 0.0000897` nats. `ε` misura **solo il non-determinismo GPU BF16 sullo stesso `stage1_end.pt`**, **NON** la variabilità tra seed indipendenti da zero.
- **Verdetti sotto `proposal-v1` (`δ = max(0.005, 3ε) = 0.005`):**
  - **H1 (`T1`, forma `1-sqrt`):** **inconcludente** (`3.007846 > 3.004246`). Effetto descrittivo `-0.0014` nella direzione attesa, singolo seed (preliminare).
  - **H2 (`T2`, floor `0.1`):** **inconcludente** (`3.013402 < 3.014336`). Effetto descrittivo `+0.0042` nella direzione attesa, singolo seed (preliminare).
- **Corpus congelato e riuso:** `data/ultrafineweb_3b/metadata.json` SHA256 `72b2c7cd7bffdf2010194fbcd37c95e100f7d08161a4437647b57fbf3d88c12a`, `data_fingerprint` `2d5d8bebb022b2b7b1d29259c5c4b852140409f234f2c67b5bb5ac70982d57b3`.
- **Tariffa misurata A100-40GB su Modal:** `~$2.18/h` (`$21.33` metered per Exp 1; `$0` net billed con crediti Modal).

---

## 2. Priorità Operative (revisione del 28/11)

| Priorità | Attività | Costo stimato | Stato / motivazione |
|---|---|---:|---|
| **P0** | Correzioni documentali R1–R7 | `$0` | **Completata** (PR #5) |
| **P2** | Conteggio frequenza token su `data/ultrafineweb_3b/` (solo CPU) | `< $0.01` | **Completata (26/11)** (`470d4fb`): `<100` = `0.58%`, `p10 = 4,165`, `Gini = 0.830`. Dati in [`analysis/token_freq_3b.json`](analysis/token_freq_3b.json). Ha smentito l'ipotesi originale di A2 |
| **LR-0** | Supporto al corpus ridotto in `scripts/modal_miniple.py` (`--data-subdir`, budget, `--skip-benchmarks`) | `$0` | **Completata** (PR #7, `2dc3974`) |
| **LR-1** | **Prova breve dell'LR** su `mini_200m` (A100): `PILOT-LR-k{0.5,1,1.5,2,3}-s1337` | `$6.11` (misurato) | **Completata (28/11):** CE 4.0141 / 3.6756 / 3.5846 / 3.5491 / 3.5174 per k = 0.5 / 1 / 1.5 / 2 / 3 → **k\* = 3** (estremo alto, accettato per la regola 3.3). Evidenze in `runs/PILOT-LR-k*-s1337/`, costi in [`LEDGER.md`](LEDGER.md) |
| **LR-2** | **Run completa `CD-LRk*-s1337`** da zero, solo se k\* ≠ 1 | `~$10` | Test confermativo a singolo seed contro `CD-C0-s1337` |
| **LR-3** | **Conferma seed `1338`**: `CD-C0-s1338` + `CD-LRk*-s1338` in parallelo, **solo se attivata** (regola 3.4) | `~$20` | Misura la variabilità tra seed e conferma l'effetto |
| LR-4 | Ablation `lr·wd` costante (`--weight-decay 0.1/k*`) | `~$10` | Solo con budget extra e approvazione |
| — | ~~**P1** replica seed `1338` dell'Esperimento 1~~ | — | **Annullata il 28/11** (sezione 3.1) |
| — | P3/P4 (`A2-Width`), P5 (`A2-Headroom`) | `~$11–15` | **Accantonate**: solo se avanzano tempo e budget, dichiarate come esplorative (`[DA DECIDERE]`) |

### Elementi eliminati dal piano
- **Leva 2 — Batch `40×2` (`--logical-pack-factor 2`):** **eliminata.** Non cambia la CE, rischia di confondere il confronto (composizione update / `pr360` / cicli `8`/`4`) ed è al limite VRAM (`38–41 GiB`). Tutte le run restano a **`20×4`**.
- **Kernel Triton fuso per attention sink:** **eliminato.** Nessun effetto sulla CE, rischio numerico e test di equivalenza superflui a `20×4`.
- **Gate 4 — Porting su RTX 3090:** **eliminato.** Il docente ha approvato l'esecuzione su A100 il 23/11 e il gruppo non dispone di una 3090.
- **Esclusione di `B1` (full-softmax dallo step 0):** confermata (altera i gradienti, resta fuori).

---

## 3. Plan Changes (28/11/2026) — da taggare `proposal-v2` prima di qualunque run dello studio LR

Riferimento: sezione *Secondary study* di [`PROPOSAL_EXP1.md`](PROPOSAL_EXP1.md) (tag `proposal-v1`). Ogni deviazione da quel testo è elencata qui, con il motivo, **prima** di vedere qualunque risultato dello studio LR.

### 3.1 Esperimento 1: nessuna replica con seed `1338`
- La revisione del 25–26/11 annotava l'esecuzione di P1 come modifica del piano. **P1 non è mai stata lanciata** e viene **annullata**: `proposal-v1` legava il secondo seed al superamento di `δ` da parte di `T1` o `T2`, condizione non verificata.
- **Verdetto finale dell'Esperimento 1:** H1 e H2 **inconcludenti** su un solo seed (`1337`), risultato preliminare come ammesso da `docs/PROTOCOL.md`. Gli effetti descrittivi (`T1` `−0.0014`, `T2` `+0.0042`) si riportano senza ulteriori conclusioni.

### 3.2 Studio LR promosso a estensione scelta
- Al posto di A2-Width: P2 ha smentito l'ipotesi di A2, mentre l'LR di picco della ricetta non è mai stato ottimizzato.
- **Candidato invariato** rispetto a `proposal-v1`: moltiplicatore k su entrambi gli ottimizzatori (`LR = 6e-4·k`, `MUON_LR = 8e-4·k`, rapporto 8:6), run completa da 3B contro `C0`, cooldown lineare invariato, `--weight-decay 0.1`.
- **Prova breve, deviazioni da `proposal-v1`:**
  - gira sull'**A100 (Modal)** invece che sulla RTX 3060, con la **stessa geometria della run completa** (`20×4`, `pr360`, BF16), tramite `scripts/modal_miniple.py --data-subdir mini_200m`;
  - **griglia `k ∈ {0.5, 1, 1.5, 2, 3}`** (5 run) invece di `{0.5, 1, 2, 3}`: aggiunto `1.5` per avere un punto tra `1` e `2`;
  - corpus invariato: `140M / 60M / 100M` token (`854 + 366 = 1,220` update, mix dal `610`);
  - **warmup `62` update** come nella run completa (`WARMUP_TOKENS` predefinito, `10M`): le instabilità iniziali dipendono dal numero assoluto di passi, e un warmup proporzionale (`~4` update) penalizzerebbe i k alti per un motivo assente nella run da 3B;
  - seed `1337`, senza benchmark (`--skip-benchmarks`); metrica: CE finale con `bs=20` sulla validazione congelata. **Le CE della prova breve non si confrontano mai con le run da 3B.**

### 3.3 Scelta di k\*
- **k\* = il k con la CE finale più bassa** nella prova breve.
- **Se k\* = 1: lo studio LR si ferma** e si registra il risultato negativo ("l'LR della ricetta è il migliore della griglia"). Nessuna run completa. *Deviazione da `proposal-v1`, che prevedeva comunque il miglior k ≠ 1 come verifica di robustezza: si risparmiano `~$10` per una run senza un'ipotesi da testare.*
- **Estremi della griglia (regola asimmetrica):** se k\* = `3` si accetta così; se k\* = `0.5` si aggiunge **una** prova breve con k = `0.25` (`~$1`) e k\* diventa il k con la CE più bassa fra i 6 valori. Motivo: l'LR ottimale scende con l'orizzonte (Bjorck et al., 2025), quindi l'ottimo per la run da 3B è probabilmente ≤ quello della prova breve.

### 3.4 Soglia di attivazione della conferma (dopo `CD-LRk*-s1337`)
Si lancia la conferma con seed `1338` **solo se**
`CE(LRk*-s1337) ≤ CE(C0-s1337) − 0.0025 = 3.0092464611 − 0.0025 = 3.0067464611`.
Altrimenti lo studio LR è **inconcludente su un seed** e si passa ad altro (LR-4 o A2, solo se approvati). *Deviazione da `proposal-v1` ("same δ rule as the primary study"): `ε` misura solo il non-determinismo sullo stesso tronco e non si applica a run da zero; serve la variabilità tra seed.*

### 3.5 Regola di conferma (dopo `CD-C0-s1338` e `CD-LRk*-s1338`)
Con `Δ_s = CE(LRk*-s) − CE(C0-s)` per `s ∈ {1337, 1338}` e
`δ₂ = max(0.005, 2 · |CE(C0-s1337) − CE(C0-s1338)|)`:
- **confermato** solo se `(Δ_1337 + Δ_1338) / 2 ≤ −δ₂` **e** `Δ_1337 < 0` **e** `Δ_1338 < 0`;
- **peggiorativo** se la media `≥ +δ₂`;
- **inconcludente** in ogni altro caso.
N = 2 seed: anche un effetto confermato resta un risultato a due seed, non la media/spread a tre seed del protocollo.

### 3.6 Decisione del 29/11 su LR-2 (dopo la prova breve, prima di qualunque run da 3B)
- **LR-2 si esegue con k\* = 3, come da regola 3.3** (`CD-LRk3-s1337`: `--lr 1.8e-3 --muon-lr 2.4e-3`). Nessuna modifica alla regola.
- Valutata e respinta la proposta di passare a k = 2 prima del lancio (`LR_STUDY_REVIEW.md`, Opzione B): la proiezione con Bjorck et al. (2025) usa β ≈ 0.25–0.40, valido per modelli ≥ 350M; per modelli piccoli il paper riporta β ≈ 0.65 (125M) e 0.70 (50M), e la sua ricetta (Adam + cosine) è diversa dalla nostra (Muon + WSD). L'orizzonte non permette quindi di fissare un k migliore di quello scelto dalla regola. Le probabilità della sezione 4 di quel documento sono stime non misurate e non si usano come evidenza.
- **Eventuale `CD-LRk2-s1337` (k = 2):** **non pre-registrata**. Si decide solo dopo aver visto `CD-LRk3-s1337`, con il gruppo; se eseguita è **esplorativa** (scelta del braccio fatta dopo un risultato) e va riportata come tale, insieme al risultato di k = 3, qualunque esso sia.
- **Conferma LR-3:** regole 3.4–3.5 invariate. Se attivata da `CD-LRk3-s1337`, si conferma k = 3. Una conferma di k = 2 è possibile solo se la si decide esplicitamente dopo la run esplorativa, e resta etichettata come conferma di un braccio esplorativo.
- **Crediti:** LR-2 (ed eventuale k = 2) sull'account Modal di Massimo (`~$23.9` residui della promozione da `$30`, dopo `$6.11` di LR-1), dopo la copia verificata del corpus da 3B ([`DRIVE_AND_MODAL_MIGRATION.md`](DRIVE_AND_MODAL_MIGRATION.md)); LR-3 sull'account del collega (`$30` di crediti, corpus da 3B già presente).

### 3.7 Regole che non cambiano
Criteri di stop di `proposal-v1` (NaN/inf, controlli falliti, divergenza `≥ 0.05` nats sopra il minimo); la CE della fase stabile non si usa per fermare o giudicare (con WSD un LR più alto alza il plateau); valutazione finale con `scripts/evaluate_loss.py`; benchmark completi senza `--limit` sulle run da 3B; ogni run da un tag `run/<ID>` su albero pulito, registrata in [`LEDGER.md`](LEDGER.md) anche se fallita.

---

### 3.8 EXP11: stessa griglia di LR per il controllo C0 (08/12, da taggare `proposal-v3` prima delle run)
**Motivo.** Le architetture A2 sono state tarate con prove brevi su `mini_200m` fino a k = 5:
- A2W: k ∈ {3; 3.5; 4; 5};
- A2M32-VRX0: k ∈ {3; 4; 5};
- A2M32-v2: k ∈ {4; 5}.

C0 si è fermato a k = 3, che era l'estremo della griglia di LR-1. Per avvicinare il budget di taratura del controllo a quello delle architetture (`docs/PROTOCOL.md`: *"Match the tuning budget when comparing methods"*), si estende a C0 la stessa griglia.

**Run.** Tre prove brevi di C0, identiche a LR-1 (`mini_200m`, 140M / 60M / 100M, warmup 62, seed 1337, `--skip-benchmarks`), sull'account Modal di Massimo:

| Run | `--lr` / `--muon-lr` |
|---|---|
| `PILOT-LR-k3.5-s1337` | 2.1e-3 / 2.8e-3 |
| `PILOT-LR-k4-s1337` | 2.4e-3 / 3.2e-3 |
| `PILOT-LR-k5-s1337` | 3.0e-3 / 4.0e-3 |

**Regola di decisione** (fissata prima di vedere qualunque risultato):
1. **Scelta di k\*_C0:** il k con la CE finale (bs 20) più bassa tra k = 3 (`PILOT-LR-k3-s1337`, già misurato: 3.5173922), 3.5, 4 e 5.
2. **Quando lanciare la run da 3B:** una sola, `CD-LRk{k*}-s1337`, **solo se** k\*_C0 ≠ 3 **e** CE_pilota(k\*_C0) ≤ 3.5173922 − 0.005. La soglia di 0.005 assorbe il rumore delle prove brevi, che non è misurato.
   - Altrimenti nessuna run da 3B. Nel report: "C0 tarato sulla stessa griglia delle architetture A2: ottimo a k = 3, o entro 0.005 da k = 3".
3. **Confronto a 3B**, rispetto a `CD-LRk3-s1337` (due esecuzioni identiche: 2.9897611 e 2.9914887; media 2.9906249):
   - **miglioramento** se Δ ≤ −0.005;
   - **peggioramento** se Δ ≥ +0.005;
   - **inconcludente** altrimenti (rumore tra esecuzioni misurato: 0.0017).

   Un seed, quindi preliminare. Nel report si riporta come C0 "tarato", accanto a C0 originale, senza sostituirlo.
4. **Budget** (approvato dal gruppo l'08/12): circa 3.5 $ per le prove brevi; circa 9.6 $ per l'eventuale run da 3B, se i crediti residui lo consentono. Ogni run viene registrata in `LEDGER.md`, anche se fallisce.

**Esito (08/12; regole sopra applicate senza modifiche).**
- **Prove brevi:** k = 3 → 3.5174, k = 3.5 → 3.5110, **k = 4 → 3.5065**, k = 5 → 3.5078. k\*_C0 = 4, cioè −0.0109 rispetto a k = 3, oltre la soglia di 0.005: si lancia la run da 3B.
- **Run da 3B:** `CD-LRk4-s1337` → **2.9945882**. Rispetto a `CD-LRk3-s1337` (media 2.9906249): **Δ = +0.0040 → inconcludente** (\|Δ\| < 0.005), con il segno di un leggero peggioramento.
- **Lettura:** l'ottimo della prova breve (k = 4) **non si trasferisce** a 3B. È coerente con la dipendenza dell'LR ottimale dall'orizzonte (Bjorck et al. 2025). Il miglior C0 noto a 3B resta k = 3.
- Evidenze in `runs/{PILOT-LR-k3.5,PILOT-LR-k4,PILOT-LR-k5,CD-LRk4}-s1337/`; costi in `LEDGER.md`.

### 3.9 EXP12: terzo seed per il confronto principale (14/12, da taggare `proposal-v4` prima delle run)
**Motivo.** `docs/PROTOCOL.md` (sezione Seeds): se il budget lo permette, il confronto finale riferimento/candidato va ripetuto con due seed aggiuntivi (ad esempio 1338 e 1339), riportando tutte le run, la media e la dispersione. Il seed 1338 c'è già (EXP09). Manca il 1339.

**Run.** Due run da 3B, identiche a quelle con seed 1338 tranne `--seed 1339` (flag da `runs/*-s1338/launch_env.json`). Corpus `ultrafineweb_3b` invariato, su un nuovo account Modal di Massimo:

| Run | Configurazione | Riferimento con seed 1338 |
|---|---|---|
| `CD-C0-s1339` | C0 invariato (`146.50M`) | `CD-C0-s1338` |
| `A2M32v2-40lin-fullce-LRk4-s1339` | modello finale (`160.43M`, `--lr-decay-start-step 10986`, `--sampled-softmax off`, k = 4) | `A2M32v2-40lin-fullce-LRk4-s1338` |

**Dati sul nuovo account.** Prima delle run, il corpus va caricato dai file locali. Controlli richiesti:
- SHA256 locale di tutti e 7 i file, confrontato con `runs/CD-C0-s1338/data_hashes.txt`;
- dimensione sul volume uguale a quella locale;
- SHA256 di `metadata.json`, `val_l2.bin` e `tokenizer.json` riscaricati dal volume.

La verifica viene registrata in `LEDGER.md`. Il corpus non viene rigenerato.

**Analisi** (fissata prima di vedere qualunque risultato):
1. **Valori da riportare:** per ogni seed s ∈ {1337, 1338, 1339}, Δ_s = CE(finale, s) − CE(C0, s), con CE a batch 20. Si riportano i tre Δ_s, la loro media, la deviazione standard campionaria (n − 1) e il range. Lo stesso vale per le CE di C0 e del modello finale e per i 4 benchmark.
2. **Regola**, con δ₂ = 0.007135 (sezione 3.5: 2 · |CE(C0-s1337) − CE(C0-s1338)|, fissato prima di vedere il seed 1339):
   - **confermato su 3 seed** se Δ_1339 ≤ −δ₂;
   - **stesso segno ma sotto soglia** se −δ₂ < Δ_1339 < 0: nel report, "2 seed su 3 oltre la soglia";
   - **non robusto** se Δ_1339 ≥ 0: nel report va detto esplicitamente, senza escludere il seed.
3. **Limiti dichiarati in anticipo:**
   - il confronto con il controllo tarato (C0 + LR ×3, −0.077) resta su 2 seed, perché `CD-LRk3-s1339` è escluso per budget;
   - l'ablation del cooldown 30% → 40% resta su un seed solo.
4. **Budget:** circa 24 $ (≈10.1 $ + ≈13.8 $, dai costi registrati delle run con seed 1338), entro i 30 $ di crediti promozionali del nuovo account, con il limite di spesa del workspace impostato a 30 $. Se una run fallisce, non si rilancia senza l'approvazione del gruppo. Ogni tentativo va nel `LEDGER.md`.

**Esito (18/12).** Entrambe le run sono complete, da `cebd20f`, con flag identici alle run con seed 1338 salvo il seed e con hash dei dati invariati. Evidenze in `runs/CD-C0-s1339/`, `runs/A2M32v2-40lin-fullce-LRk4-s1339/` e `runs/_launch_20261214/`.

| Seed | C0 | Modello finale | Δ_s |
|---|---:|---:|---:|
| 1337 | 3.0092465 | 2.9099342 | −0.0993122 |
| 1338 | 3.0056789 | 2.9109076 | −0.0947713 |
| **1339** | **3.0052113** | **2.9085627** | **−0.0966486** |
| Media ± SD (n − 1) | 3.006712 ± 0.002207 | 2.909802 ± 0.001178 | −0.096911 ± 0.002282 |
| Range | 0.004035 | 0.002345 | 0.004541 |

- **Verdetto:** Δ_1339 = −0.0966 ≤ −δ₂ = −0.007135, quindi il risultato è **confermato su 3 seed**.
- **Benchmark, medie su 3 seed** (C0 → finale): HellaSwag acc_norm 33.12 → 35.66, PIQA acc 63.84 → 65.07, ARC-E acc 53.61 → 56.37, ARC-C acc_norm 25.14 → 26.79. Tutti e quattro migliorano su ogni seed.
- **Soglia storica:** il modello finale con seed 1339 la supera a 2.580B token (s15750), come gli altri due seed.
- **Costo:** 23.66 $ (14/12, crediti promozionali).

### 3.10 EXP13: modello finale con LR ×3 a 3B (20/12, da taggare `proposal-v5` prima della run)
**Motivo.** Il modello finale usa k = 4, scelto dalle prove brevi (sulla sua architettura la migliore era k = 5, e a 3B si è scelto un passo sotto). Nessuna altra LR è stata provata a 3B su questa architettura, mentre C0 ne ha avute due (k = 3 e k = 4, EXP03 ed EXP11). In EXP11 l'ottimo delle prove brevi di C0 (k = 4) non si è confermato a 3B, in linea con Bjorck et al. 2025 (arXiv:2409.19913: l'LR ottimale scende con l'orizzonte). È il "next experiment" indicato nel report e nella presentazione.

**Run.** `A2M32v2-40lin-fullce-LRk3-s1337`: identica a `A2M32v2-40lin-fullce-LRk4-s1337` (flag in `runs/A2M32v2-40lin-fullce-LRk4-s1337/launch_env.json`), tranne `--lr 1.8e-3 --muon-lr 2.4e-3` (k = 3). Seed 1337, corpus `ultrafineweb_3b` invariato, un solo seed. Codice di training identico a quello delle run del modello finale.

**Analisi** (fissata prima di vedere il risultato). Sia Δ = CE(k = 3, s1337) − CE(k = 4, s1337) = CE − 2.9099342, con CE a batch 20, e la stessa soglia δ = 0.005 di §3.8:
- **Δ ≤ −0.005:** k = 3 è migliore a 3B, ma su un seed solo e scelto dopo aver visto il dato, quindi è un risultato preliminare. Il risultato principale resta quello con k = 4 su 3 seed (EXP12).
- **|Δ| < 0.005:** inconclusivo (il rumore tra esecuzioni identiche è 0.0017, §5b di EXP03). La scelta di k = 4 resta.
- **Δ ≥ +0.005:** k = 4 è confermato migliore di k = 3 a 3B.

In ogni caso si riportano anche i 4 benchmark e il punto in cui la run supera la soglia storica (3.0081612).

**Budget.** Circa 14 $ e circa 6.3 h su A100, dai costi registrati delle run del modello finale. La run usa l'account Modal con crediti residui, con il limite di spesa del workspace impostato. Se la run fallisce, non si rilancia senza l'approvazione del gruppo. Ogni tentativo va nel `LEDGER.md`.

**Esito (20/12).** La run è completa, da `8fbe215`, con flag identici a `A2M32v2-40lin-fullce-LRk4-s1337` salvo `--lr 1.8e-3 --muon-lr 2.4e-3`, e con hash dei dati invariati. Evidenze in `runs/A2M32v2-40lin-fullce-LRk3-s1337/` e `runs/_launch_20261220/`.
- **CE:** 2.9075725 contro 2.9099342 per k = 4. **Δ = −0.0024: inconclusivo** (\|Δ\| < 0.005), e k = 4 resta. Il segno è quello atteso da Bjorck et al. ed EXP11, ma è dentro il rumore: 0.0017 tra esecuzioni identiche, 0.0023 di range tra i 3 seed di k = 4.
- **Soglia storica:** superata a 2.499B token (s15250), contro 2.580B (s15750) per k = 4.
- **Benchmark** (k = 4 → k = 3, seed 1337): HellaSwag 35.69 → 35.79, PIQA 64.47 → 65.18, ARC-E 56.94 → 56.02, ARC-C 28.16 → 26.11. Differenze miste e tutte dentro l'errore standard di una singola valutazione.
- **Taratura:** ora anche il modello finale ha due LR provate a 3B, come C0.
- **Costo:** 13.79 $.

## 4. Analisi Parametri & Rischi per Esperimento 2 (`A2-Width`) — accantonato il 28/11

Conteggi verificati istanziando `model.py` (banda Traccia A ±10%: `131,846,415 – 161,145,617`):

| Configurazione | `ple_dim` / `d_ff` / `L` | Totale Parametri | Muon (`wd=0.1`) | AdamW (`wd=0.0`) | Note |
|---|---|---:|---:|---:|---|
| **`C0` Baseline** | `64` / `3072` / `18` | `146,496,016` | `87,736,320` | `58,759,696` | Controllo (`s1337` e `s1338`) |
| **`A2-Width`** *(P3)* | **`32` / `4096` / `18`** | **`150,108,112`** | **`110,223,360`** (`+26%`) | **`39,884,752`** | `+26%` calcolo Muon per token: va dichiarato nel report (stima `~$11–12`/run) |
| **`A2-Headroom`** *(P5)* | `64` / `3584` / `18` | `158,292,496` | `99,532,800` | `58,759,696` | Non isola il meccanismo (`d_ff` `3584 < 4096`); solo controllo descrittivo con budget extra |

I dettagli completi di Esperimento 2 (domanda, variabile, controlli, metrica, soglia proposta `δ₂`, stop rule, budget e rischi 3.1–3.3) sono nella bozza [`PROPOSAL_EXP2.md`](PROPOSAL_EXP2.md), da finalizzare e pre-registrare con un tag dedicato (es. `proposal-v3`) solo se A2 viene ripreso. Il tag `proposal-v2` si riferisce ora alle regole dello studio LR (sezione 3).

---

## 5. Gate Tecnici & Decisioni Aperte (`[DA DECIDERE]`)

### Decisioni prese dal gruppo (28–29/11)
1. **Budget:** approvato `~$15` sicuri (LR-1 + LR-2), fino a `~$35` se si attiva la conferma (LR-3), `+~$1` se serve k = `0.25`. Ogni singola run richiede comunque approvazione prima del lancio.
2. **Soglie:** attivazione `0.0025` nats, conferma con `δ₂` e stesso segno, stop se k\* = 1 (sezione 3).
3. **Warmup della prova breve:** `62` update. **Estremi della griglia:** regola asimmetrica (sezione 3.3).
4. **LR-2 con k = 3** e divisione dei crediti tra i due account (sezione 3.6, 29/11). Budget per account: Massimo al massimo i `$30` della promozione Modal, senza addebiti.

### Ancora aperte (`[DA DECIDERE]`)
1. **Account Modal:** se si utilizza un nuovo profilo Modal per crediti aggiuntivi, verificare la conformità ai ToS Modal; se possibile, restare sul volume esistente (`miniple-workspace`). In caso di migrazione, verificare SHA256 di `metadata.json` (`72b2c7cd...`) **e** di ogni file `.bin`, registrando la verifica in [`LEDGER.md`](LEDGER.md).
2. **Ripresa di A2-Width o ablation LR-4:** solo se avanzano tempo e budget dopo LR-1–LR-3.

### Gate di codice & verifica pre-lancio per A2 (già soddisfatti dalla PR #6, `exp/ple-rebalance`)
- Opzioni `--ple-dim` e `--d-ff` in `train.py`, `scripts/train.sh`, `scripts/modal_miniple.py` con default di `C0` (`64`, `3072`) invariati.
- Test CPU obbligatori:
  - Conteggio esatto parametri (`C0 = 146,496,016`, `A2-Width = 150,108,112`) e test che fallisce fuori banda ±10%.
  - `python3 scripts/check_starter.py`, `python3 scripts/verify_artifacts.py --checkpoints none`, `python -m unittest discover -s tests -v`.
  - Ripresa di `A2-Width` da un suo `stage1_end.pt` verificata con `check_cooldown_branch.py` (CPU e `--gpu`).
- Test breve su GPU per `A2-Width` (memoria, `tok/s`, log salvato) prima del lancio da 3B.

---

## 6. Calendario Operativo

| Finestra | Attività | Costo est. |
|---|---|---:|
| **Sab 28/11** | PR #7 (corpus ridotto, unita); questa revisione del piano e tag **`proposal-v2`** | `$0` |
| **Sab 28/11 (sera)** | Preparazione `mini_200m` su CPU; **LR-1** (5 prove brevi) → k\* = 3 — **fatto** | `$6.11` |
| **Dom 29 – Lun 30/11** | Copia verificata del corpus da 3B sull'account di Massimo; ⚠ **LR-2** `CD-LRk3-s1337` (`~4.4 h`, account Massimo) | `~$10` |
| **Mar 1 – Mer 2/12** | ⚠ **LR-3** se attivata (`CD-C0-s1338` + `CD-LRk3-s1338` in parallelo, account del collega); altrimenti eventuale `CD-LRk2-s1337` esplorativa, se decisa dal gruppo (account Massimo) | `~$10–20` |
| **Gio 3 – Ven 4/12** | Margine per rilanci approvati; script in `analysis/`. **Ultime run entro il 4/12** | `$0` |
| **Sab 5 – Mer 9/12** | `templates/REPORT.md`, `templates/result.json`, checkpoint su Google Drive con SHA256, demo | `$0` |
| **Gio 10/12** | Consegna | — |
