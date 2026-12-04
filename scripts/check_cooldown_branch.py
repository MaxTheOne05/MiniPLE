#!/usr/bin/env python3
"""End-to-end check that cooldown branches from stage1_end.pt are valid.

Runs the real trainer (full 146.5M model) for a tiny budget on synthetic training
tokens, using copies of the frozen validation file and tokenizer, then checks:

  A  control: full run with linear-to-zero cooldown (optionally with another
     train.py, e.g. an unmodified v1.0.2 checkout, as for the real control C0)
  B  resume A/stage1_end.pt with the same cooldown -> same final loss/weights as A
  C  resume A/stage1_end.pt with a 1-sqrt cooldown -> accepted by every resume
     check, logged LRs follow 1-sqrt from the first cooldown step, result differs
  D  resume A/latest.pt (already inside the cooldown) with 1-sqrt -> rejected
  E  resume A/stage1_end.pt with a different peak LR -> still rejected

Synthetic tokens make the losses meaningless; only equality and acceptance are
tested. Defaults run on CPU in fp32 (deterministic). Nothing is downloaded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]

SEQ, MICRO, ACCUM = 64, 2, 4
TPS = SEQ * MICRO * ACCUM  # 512 tokens per update
STAGE1_STEPS, DECAY_STEPS, MIX_STEPS = 8, 4, 4
SAVE_INTERVAL = 10  # latest.pt lands at update 10, inside the cooldown (updates 9-12)


def make_data(directory: Path, seed: int = 0) -> None:
    ref = ROOT / "baselines/validation"
    shutil.copy2(ref / "val_l2.bin", directory / "val_l2.bin")
    shutil.copy2(ref / "tokenizer.json", directory / "tokenizer.json")
    rng = np.random.default_rng(seed)
    files = {"val_l2.bin": (directory / "val_l2.bin").stat().st_size // 2}
    for name in ("stage1_l2.bin", "decay_l2.bin", "decay_l3_qa.bin", "decay_l3_style.bin"):
        tokens = rng.integers(0, 32768, size=20_000, dtype=np.uint16)
        tokens.tofile(directory / name)
        files[name] = int(tokens.size)
    tok_sha = hashlib.sha256((directory / "tokenizer.json").read_bytes()).hexdigest()
    meta = {
        "format_version": 2,
        "packing": {"split_documents_across_output_files": False},
        "vocab_size": 32768,
        "tokenizer": {"local_file": "tokenizer.json", "sha256": tok_sha},
        "stage1_tokens": STAGE1_STEPS * TPS,
        "decay_tokens": DECAY_STEPS * TPS,
        "mix_start_tokens": MIX_STEPS * TPS,
        "curriculum": {
            "stable_l3_mix": {"Ultra-FineWeb L2": 0.75,
                              "Ultra-FineWeb-L3 English QA Synthetic": 0.125,
                              "Ultra-FineWeb-L3 English Multi-Style Synthetic": 0.125},
            "decay_l3_mix": {"Ultra-FineWeb L2": 0.5,
                             "Ultra-FineWeb-L3 English QA Synthetic": 0.25,
                             "Ultra-FineWeb-L3 English Multi-Style Synthetic": 0.25},
        },
        "files": files,
        "note": "SYNTHETIC test corpus for scripts/check_cooldown_branch.py; not training data",
    }
    (directory / "metadata.json").write_text(json.dumps(meta, indent=1))


def train(train_py: Path, data: Path, out: Path, backend: list[str], *extra: str):
    cmd = [sys.executable, "-u", str(train_py), "--data-dir", str(data), "--out-dir", str(out),
           "--stage1-tokens", str(STAGE1_STEPS * TPS), "--decay-tokens", str(DECAY_STEPS * TPS),
           "--mix-start-tokens", str(MIX_STEPS * TPS), "--warmup-tokens", str(2 * TPS),
           "--micro-batch", str(MICRO), "--grad-accum", str(ACCUM), "--seq-len", str(SEQ),
           "--lr", "6e-4", "--muon-lr", "8e-4",
           "--sampled-softmax", "pr360", "--full-softmax-at-decay",
           "--log-interval", "1", "--eval-interval", "4", "--eval-sequences", "2",
           "--save-interval", str(SAVE_INTERVAL), "--seed", "1337", *backend, *extra]
    result = subprocess.run(cmd, cwd=train_py.parent, capture_output=True, text=True)
    (out.parent / f"{out.name}.log").write_text(result.stdout + result.stderr)
    return result


def records(out: Path, event: str):
    rows = [json.loads(l) for l in (out / "metrics.jsonl").read_text().splitlines()]
    return [r for r in rows if r["event"] == event]


def final_val(out: Path) -> float:
    return records(out, "validation")[-1]["loss"]


def max_weight_diff(a: Path, b: Path) -> float:
    sa = torch.load(a, map_location="cpu", weights_only=False)["model"]
    sb = torch.load(b, map_location="cpu", weights_only=False)["model"]
    assert sa.keys() == sb.keys()
    return max(float((sa[k].float() - sb[k].float()).abs().max()) for k in sa)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--control-train", type=Path, default=ROOT / "train.py",
                   help="train.py for run A (e.g. an unmodified v1.0.2 checkout)")
    p.add_argument("--workdir", type=Path, default=None, help="keep outputs here (default: temp dir)")
    p.add_argument("--gpu", action="store_true", help="CUDA/bf16/flash/liger instead of CPU/fp32")
    p.add_argument("--tol", type=float, default=None,
                   help="max allowed |CE_A - CE_B| (default 0 on CPU, 1e-2 on GPU)")
    p.add_argument("--ple-dim", type=int, default=64, help="PLE embedding dimension (default 64)")
    p.add_argument("--d-ff", type=int, default=3072, help="FFN hidden dimension (default 3072)")
    p.add_argument("--d-model", type=int, default=640, help="Model width (default 640)")
    p.add_argument("--n-heads", type=int, default=8, help="Query head count (default 8)")
    p.add_argument("--n-kv-heads", type=int, default=2, help="KV head count (default 2)")
    p.add_argument("--n-layers", type=int, default=18, help="Decoder layer count (default 18)")
    p.add_argument("--attention-pattern", default="", help="L/G layout (empty uses default)")
    p.add_argument("--value-residual", action="store_true", help="Enable layer-0 V residual mixing")
    p.add_argument("--value-residual-per-head", action="store_true", help="Per-KV-head alpha for V residual")
    p.add_argument("--x0-residual", action="store_true", help="Enable x0 embedding residual mixing")
    p.add_argument("--unet-skip", action="store_true", help="Enable U-Net encoder-to-decoder skips")
    p.add_argument("--branch-scale", action="store_true", help="Enable per-layer branch residual scales")
    args = p.parse_args()
    arch_args: list[str] = []
    if args.ple_dim != 64:
        arch_args.extend(["--ple-dim", str(args.ple_dim)])
    if args.d_ff != 3072:
        arch_args.extend(["--d-ff", str(args.d_ff)])
    if args.d_model != 640:
        arch_args.extend(["--d-model", str(args.d_model)])
    if args.n_heads != 8:
        arch_args.extend(["--n-heads", str(args.n_heads)])
    if args.n_kv_heads != 2:
        arch_args.extend(["--n-kv-heads", str(args.n_kv_heads)])
    if args.n_layers != 18:
        arch_args.extend(["--n-layers", str(args.n_layers)])
    if args.attention_pattern:
        arch_args.extend(["--attention-pattern", args.attention_pattern])
    if args.value_residual:
        arch_args.append("--value-residual")
    if args.value_residual_per_head:
        arch_args.append("--value-residual-per-head")
    if args.x0_residual:
        arch_args.append("--x0-residual")
    if args.unet_skip:
        arch_args.append("--unet-skip")
    if args.branch_scale:
        arch_args.append("--branch-scale")
    backend = (["--device", "cuda", "--dtype", "bf16", "--attn", "flash", "--loss-backend", "liger"]
               if args.gpu else
               ["--device", "cpu", "--dtype", "fp32", "--attn", "sdpa", "--loss-backend", "auto"])
    tol = args.tol if args.tol is not None else (1e-2 if args.gpu else 0.0)
    new_train = ROOT / "train.py"

    tmp = None
    if args.workdir is None:
        tmp = tempfile.TemporaryDirectory()
        work = Path(tmp.name)
    else:
        work = args.workdir
        work.mkdir(parents=True, exist_ok=False)
    data = work / "data"
    data.mkdir()
    make_data(data)
    failures = []

    def check(ok: bool, label: str, detail: str = ""):
        print(f"{'PASS' if ok else 'FAIL'}: {label}{' — ' + detail if detail else ''}", flush=True)
        if not ok:
            failures.append(label)

    a, b, c, d, e = (work / n for n in ("A_control", "B_linear", "C_1sqrt", "D_midcool", "E_lr"))
    ra = train(args.control_train.resolve(), data, a, backend, *arch_args)
    check(ra.returncode == 0, f"A control run ({args.control_train})", f"exit {ra.returncode}")
    if ra.returncode:
        print((ra.stdout + ra.stderr)[-3000:])
        return 1
    branch = a / "stage1_end.pt"
    ckpt_step = torch.load(branch, map_location="cpu", weights_only=False)["step"]
    check(ckpt_step == STAGE1_STEPS - 1, "stage1_end.pt saved at the last stable update",
          f"step index {ckpt_step}")

    rb = train(new_train, data, b, backend, *arch_args, "--resume", str(branch),
               "--decay-shape", "linear", "--decay-floor", "0.0")
    check(rb.returncode == 0, "B linear re-branch accepted", f"exit {rb.returncode}")
    if rb.returncode == 0:
        diff = abs(final_val(a) - final_val(b))
        check(diff <= tol, "B final validation CE equals A", f"|ΔCE| = {diff:.3e} (tol {tol:g})")
        wdiff = max_weight_diff(a / "final_l3_mix.pt", b / "final_l3_mix.pt")
        print(f"INFO: max |Δweight| A vs B = {wdiff:.3e}")
        lr_a = {r["step"]: r["lr"] for r in records(a, "train")}
        lr_b = {r["step"]: r["lr"] for r in records(b, "train")}
        check(all(lr_a[s] == lr_b[s] for s in lr_b), "B logged LRs equal A in the cooldown")

    rc = train(new_train, data, c, backend, *arch_args, "--resume", str(branch), "--decay-shape", "1-sqrt")
    check(rc.returncode == 0, "C 1-sqrt branch accepted by all resume checks", f"exit {rc.returncode}")
    if rc.returncode == 0:
        check("cooldown branch:" in rc.stdout, "C branch is announced in the log")
        start = records(c, "start")[-1]
        check(start["schedule"].get("decay_shape") == "1-sqrt", "C start record stores decay_shape")
        n = DECAY_STEPS
        expected = {STAGE1_STEPS + i + 1: 6e-4 * (1 - math.sqrt(i / (n - 1))) for i in range(n)}
        got = {r["step"]: r["lr"] for r in records(c, "train")}
        check(sorted(got) == sorted(expected), "C logs exactly the cooldown updates",
              f"steps {sorted(got)}")
        check(all(math.isclose(got[s], expected[s], rel_tol=1e-12, abs_tol=1e-15) for s in expected),
              "C logged LR follows 1-sqrt from the first cooldown update",
              ", ".join(f"{got.get(s, float('nan')):.3e}" for s in sorted(expected)))
        check(abs(final_val(c) - final_val(a)) > 0, "C result differs from A",
              f"CE_A={final_val(a):.6f}, CE_C={final_val(c):.6f}")

    rd = train(new_train, data, d, backend, *arch_args, "--resume", str(a / "latest.pt"), "--decay-shape", "1-sqrt")
    check(rd.returncode != 0 and "cooldown mismatch" in rd.stdout + rd.stderr,
          "D changing the cooldown mid-cooldown is rejected")

    re_ = train(new_train, data, e, backend, *arch_args, "--resume", str(branch), "--lr", "1.2e-3")
    # The optimizer state check (initial_lr) fires before the schedule peak-LR check.
    log_e = re_.stdout + re_.stderr
    check(re_.returncode != 0 and ("peak-LR mismatch" in log_e
                                   or "checkpoint mismatch for initial_lr" in log_e),
          "E existing resume checks still reject a different peak LR",
          next((l for l in log_e.splitlines() if "mismatch" in l), ""))

    print("RESULT:", "PASS" if not failures else f"FAIL ({len(failures)}): {failures}")
    if tmp is not None:
        tmp.cleanup()
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
