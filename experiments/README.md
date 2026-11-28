# Experiments — Navigation, Layout & Rules

## Group Navigation

- **Experiment 1 Report (Preliminary, Single Seed `1337`):** [Experiment 1 — WSD Cooldown Curve Shape & Decay Floor](../docs/experiments/EXP01_CURVE_SHAPE_REPORT.md) (`CD-C0/C1/T1/T2-s1337` on Modal `NVIDIA A100-SXM4-40GB`; inconclusive under pre-registered `δ = 0.005`).
- **Experiment 1 Pre-Registered Proposal:** [PROPOSAL_EXP1.md](PROPOSAL_EXP1.md) (byte-identical to Git tag `proposal-v1:templates/PROPOSAL.md`).
- **Active Revised Plan (28/11):** [PLAN.md](PLAN.md) (peak-LR study: pilot on `mini_200m`, full run, conditional seed-`1338` confirmation; decision rules in §3, tagged `proposal-v2`; Exp 1 seed-`1338` replication cancelled; `A2-Width` shelved).
- **`A2-Width` Proposal (Shelved Draft):** [PROPOSAL_EXP2.md](PROPOSAL_EXP2.md) (shelved on 28/11; not covered by `proposal-v2`).
- **Next-Step Technical Roadmap:** [ROADMAP_NEXT_STEPS.md](../docs/ROADMAP_NEXT_STEPS.md) (historical/technical reference for `exp/*` branches).
- **Repository & Artifact Policy:** [CONTRIBUTING.md](../CONTRIBUTING.md) (`main` stability rules, `exp/*` branches, `run/<Run ID>` tags, and off-Git heavy file storage).
- **Modal Execution Workflow:** [MODAL_WORKFLOW.md](MODAL_WORKFLOW.md) (volume `miniple-workspace`, `$0` corpus migration, `scripts/modal_miniple.py` commands).
- **Experiment Ledger:** [LEDGER.md](LEDGER.md) (complete run log, GPU-hours, metered/billed costs, data/checkpoint hashes, and decisions).
- **P2 Raw Token Frequency Data (3B corpus):** [analysis/token_freq_3b.json](analysis/token_freq_3b.json) & [analysis/token_freq_3b.log](analysis/token_freq_3b.log) (CPU-only count across `3,003,000,004` tokens: `<100` = `0.58%`, `p10 = 4,165`, `median = 16,436`, `Gini = 0.830`, `bottom 50%` = `4.54%`).
- **Historical Archive:** [archive/](archive/) (restored decision history from commit `ec30834`: `AUDIT.md`, `AUDIT_RESPONSE.md`, `STATUS.md`, `README.md`, `infra/`, `runs/CD-C0-s1337/ANALYSIS.md`).

## Layout

```text
experiments/
  LEDGER.md               # one row per attempt (authoritative)
  PLAN.md                 # active plan; §3 = LR-study decision rules (proposal-v2)
  PROPOSAL_EXP1.md        # byte-identical copy of proposal-v1:templates/PROPOSAL.md
  PROPOSAL_EXP2.md        # shelved A2-Width draft
  MODAL_WORKFLOW.md       # Modal Cloud execution & volume migration workflow
  analysis/               # raw pre-launch & post-hoc analysis artifacts (e.g. P2 token_freq_3b)
  archive/                # historical decision docs restored from ec30834
  runs/<Run ID>/          # harvested evidence per run (logs, json, hashes, plots)
```

## Rules (from `AGENTS.md`, `docs/PROTOCOL.md`, and `CONTRIBUTING.md`)

- Never edit `baselines/`, `data/ultrafineweb_3b/`, validation, or tokenizer. Never bypass trainer checks (`data_fingerprint`, resume SHA256, `check_decay_branch`).
- No direct commits to `main`: use feature/fix branches + PR + review; Massimo merges.
- One Git tag per evaluated run, on a clean working tree: `git tag run/<Run ID> && git push origin run/<Run ID>`.
- Checkpoints (`*.pt`) and data (`*.bin`) are never committed; store hashes in `experiments/runs/<Run ID>/` and heavy files on Modal Volume / Google Drive.
- Long or paid GPU runs require explicit written approval from Massimo with per-run budget.
