#!/usr/bin/env python3
"""CPU-only streaming/mmap token frequency and rarity analysis for uint16 shards.

Measures vocabulary coverage, rare-row counts (< N occurrences), Gini coefficient,
and tail token mass across training .bin shards without modifying data_dir.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np

DEFAULT_THRESHOLDS = (1, 5, 10, 50, 100, 500, 1000)
TRAIN_SHARD_ORDER = (
    "stage1_l2.bin",
    "decay_l2.bin",
    "decay_l3_qa.bin",
    "decay_l3_style.bin",
)


def discover_shards(
    data_dir: Path,
    pattern: str | None = None,
    include_val: bool = False,
) -> list[Path]:
    """Return ordered list of uint16 token shard files to analyze."""
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    if pattern is not None:
        shards = sorted(p for p in data_dir.glob(pattern) if p.is_file())
    else:
        known = [data_dir / name for name in TRAIN_SHARD_ORDER if (data_dir / name).is_file()]
        train_glob = sorted(p for p in data_dir.glob("train_*.bin") if p.is_file())
        if known or train_glob:
            seen: set[Path] = set()
            shards = []
            for p in [*known, *train_glob]:
                if p not in seen:
                    seen.add(p)
                    shards.append(p)
        else:
            shards = sorted(
                p for p in data_dir.glob("*.bin")
                if p.is_file() and (include_val or not p.name.startswith("val_"))
            )
    if not shards:
        raise FileNotFoundError(f"No matching .bin shards found in {data_dir}")
    return shards


def resolve_vocab_size(data_dir: Path, explicit_vocab_size: int | None) -> int:
    """Resolve vocabulary size from CLI override or metadata.json (default 32768)."""
    if explicit_vocab_size is not None:
        if explicit_vocab_size <= 0:
            raise ValueError("--vocab-size must be positive")
        return explicit_vocab_size
    meta_path = data_dir / "metadata.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if "vocab_size" in meta:
            return int(meta["vocab_size"])
    return 32_768


def count_shard_tokens(
    shards: Iterable[Path],
    vocab_size: int,
    chunk_tokens: int = 4_000_000,
) -> tuple[np.ndarray, dict[str, int]]:
    """Stream uint16 shards via memmap in bounded RAM and accumulate bincounts."""
    if chunk_tokens <= 0:
        raise ValueError("chunk_tokens must be positive")
    counts = np.zeros(vocab_size, dtype=np.int64)
    per_file: dict[str, int] = {}
    for path in shards:
        n_bytes = path.stat().st_size
        if n_bytes % 2 != 0:
            raise ValueError(f"Shard {path} has odd byte length ({n_bytes}); expected uint16")
        n_tokens = n_bytes // 2
        per_file[path.name] = n_tokens
        if n_tokens == 0:
            continue
        # Read the shard in chunks through a memory map to keep RAM bounded.
        mm = np.memmap(path, dtype=np.uint16, mode="r", shape=(n_tokens,))
        for start in range(0, n_tokens, chunk_tokens):
            chunk = mm[start : start + chunk_tokens]
            chunk_max = int(chunk.max())
            if chunk_max >= vocab_size:
                raise ValueError(
                    f"Shard {path} contains token id {chunk_max} >= vocab_size {vocab_size}"
                )
            counts += np.bincount(chunk, minlength=vocab_size)
        del mm
    return counts, per_file


def compute_frequency_stats(
    counts: np.ndarray,
    per_file_tokens: dict[str, int],
    thresholds: tuple[int, ...] = DEFAULT_THRESHOLDS,
) -> dict:
    """Compute rarity thresholds, Gini coefficient, and tail mass from token counts."""
    vocab_size = int(counts.shape[0])
    total_tokens = int(counts.sum())
    sorted_counts = np.sort(counts).astype(np.float64)

    # Gini coefficient of token usage: 0 = every token equally frequent,
    # close to 1 = a few tokens dominate the corpus.
    if total_tokens > 0:
        idx = np.arange(1, vocab_size + 1, dtype=np.float64)
        gini = float((2.0 * np.sum(idx * sorted_counts) / (vocab_size * total_tokens)) - (vocab_size + 1.0) / vocab_size)
    else:
        gini = 0.0

    def _share(num_tokens: float) -> float:
        return float(num_tokens / total_tokens) if total_tokens > 0 else 0.0

    # Vocabulary rows (tokens) seen fewer than n times in the whole corpus.
    rarity = {}
    for n in thresholds:
        below = int(np.sum(counts < n))
        rarity[str(n)] = {
            "threshold": int(n),
            "vocab_rows_below": below,
            "vocab_fraction_below": float(below / vocab_size),
        }

    # Share of corpus tokens covered by the rarest / most frequent vocabulary rows.
    tail_mass = {
        "bottom_10pct_vocab_token_share": _share(float(sorted_counts[: max(1, vocab_size // 10)].sum())),
        "bottom_25pct_vocab_token_share": _share(float(sorted_counts[: max(1, vocab_size // 4)].sum())),
        "bottom_50pct_vocab_token_share": _share(float(sorted_counts[: max(1, vocab_size // 2)].sum())),
        "top_100_vocab_token_share": _share(float(sorted_counts[-min(100, vocab_size) :].sum())),
        "top_1000_vocab_token_share": _share(float(sorted_counts[-min(1000, vocab_size) :].sum())),
    }

    quantiles = {
        "min": int(sorted_counts[0]),
        "p10": float(np.percentile(sorted_counts, 10)),
        "median": float(np.percentile(sorted_counts, 50)),
        "p90": float(np.percentile(sorted_counts, 90)),
        "p99": float(np.percentile(sorted_counts, 99)),
        "max": int(sorted_counts[-1]),
    }

    return {
        "vocab_size": vocab_size,
        "total_tokens": total_tokens,
        "per_file_tokens": per_file_tokens,
        "gini": gini,
        "rarity_below_n": rarity,
        "tail_mass": tail_mass,
        "quantiles": quantiles,
    }


def format_report(stats: dict) -> str:
    """Format a concise human-readable frequency and rarity summary."""
    lines = [
        f"vocab_size={stats['vocab_size']:,} total_tokens={stats['total_tokens']:,} gini={stats['gini']:.6f}",
        "files:",
    ]
    for name, n_tok in stats["per_file_tokens"].items():
        lines.append(f"  {name}: {n_tok:,} tokens")
    lines.append("rarity (vocab rows with count < N):")
    for entry in stats["rarity_below_n"].values():
        lines.append(
            f"  < {entry['threshold']:>4d}: {entry['vocab_rows_below']:>6,d} "
            f"({entry['vocab_fraction_below'] * 100:6.2f}%)"
        )
    tm = stats["tail_mass"]
    lines.append("tail_mass:")
    lines.append(f"  bottom 10% vocab token share: {tm['bottom_10pct_vocab_token_share'] * 100:.4f}%")
    lines.append(f"  bottom 25% vocab token share: {tm['bottom_25pct_vocab_token_share'] * 100:.4f}%")
    lines.append(f"  bottom 50% vocab token share: {tm['bottom_50pct_vocab_token_share'] * 100:.4f}%")
    lines.append(f"  top 100 vocab token share:    {tm['top_100_vocab_token_share'] * 100:.2f}%")
    lines.append(f"  top 1000 vocab token share:   {tm['top_1000_vocab_token_share'] * 100:.2f}%")
    q = stats["quantiles"]
    lines.append(
        f"quantiles: min={q['min']:,} p10={q['p10']:.1f} median={q['median']:.1f} "
        f"p90={q['p90']:.1f} p99={q['p99']:.1f} max={q['max']:,}"
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data/ultrafineweb_3b"))
    p.add_argument("--pattern", type=str, default=None,
                   help="Optional glob pattern inside --data-dir (e.g. 'train_*.bin')")
    p.add_argument("--include-val", action="store_true",
                   help="Include val_*.bin when auto-discovering *.bin shards")
    p.add_argument("--vocab-size", type=int, default=None,
                   help="Vocabulary size override (defaults to metadata.json or 32768)")
    p.add_argument("--chunk-tokens", type=int, default=4_000_000,
                   help="Number of uint16 tokens per mmap chunk")
    p.add_argument("--out", type=Path, default=None,
                   help="Optional JSON output path")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    shards = discover_shards(args.data_dir, pattern=args.pattern, include_val=args.include_val)
    vocab_size = resolve_vocab_size(args.data_dir, args.vocab_size)
    counts, per_file = count_shard_tokens(shards, vocab_size=vocab_size, chunk_tokens=args.chunk_tokens)
    stats = compute_frequency_stats(counts, per_file)
    print(format_report(stats))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
