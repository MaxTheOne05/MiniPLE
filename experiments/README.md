# Experiments: layout and rules

```
experiments/
  LEDGER.md               # one row per attempt (authoritative)
  runs/<Run ID>/
    run.json              # filled copy of templates/result.json
    command.sh            # exact command(s), env vars included
    env.txt               # pip freeze, nvidia-smi -q (GPU UUID, driver), CUDA/torch/flash/liger versions
    data_hashes.txt       # sha256 of data/<dir>/metadata.json and every .bin used
    metrics.jsonl         # copied from runs/<dir>/ (runs/ is git-ignored)
    train.log             # idem
    eval_loss.json        # scripts/evaluate_loss.py output (re-scored on the common machine)
    evaluation.json       # scripts/evaluate.py full suite, no --limit
    checkpoint_sha256.txt # final_l3_mix.pt (and stage1_end.pt for trunks); files live off-Git
analysis/
  *.py / *.ipynb          # plots and tables, read only from experiments/runs/*
  figures/
```

Rules (from `AGENTS.md` and `docs/PROTOCOL.md`):
- Never edit `baselines/`, validation or tokenizer. Never bypass trainer checks.
- One Git tag per evaluated run, on a clean working tree: `git tag run/<Run ID> && git push origin run/<Run ID>`.
- Checkpoints (`*.pt`) and data (`*.bin`) are never committed; store hashes here and files on the shared storage.
- Long or paid GPU runs require explicit approval from the team lead (Massimo).
