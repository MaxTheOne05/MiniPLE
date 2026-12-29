"""Final-report figure: full-vocabulary validation CE vs consumed tokens (3B runs, both seeds).

Reads experiments/runs/<ID>/metrics.jsonl (validation events) and writes
docs/figures/final_ce_vs_tokens.{png,svg,csv}. Pure reader: no training, no GPU.
Usage: python analysis/plot_final_ce.py
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TOKENS_PER_STEP = 163_840
TARGET = 3.0081611946225166
SERIES = [  # (label, color, run ids by seed)
    ("C0 (control)", "#257de0", {"1337": "CD-C0-s1337", "1338": "CD-C0-s1338"}),
    ("C0 + LR ×3", "#f47230", {"1337": "CD-LRk3-s1337", "1338": "CD-LRk3-s1338"}),
    ("A2M32-v2 + 40% lin + full CE + LR ×4", "#00b894",
     {"1337": "A2M32v2-40lin-fullce-LRk4-s1337", "1338": "A2M32v2-40lin-fullce-LRk4-s1338"}),
]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def validation(run_id):
    # Sorted (step, validation CE) pairs from the run's metrics log.
    pts = {}
    for line in (ROOT / "experiments/runs" / run_id / "metrics.jsonl").open():
        e = json.loads(line)
        if e.get("event") == "validation":
            pts[int(e["step"])] = float(e["loss"])
    return sorted(pts.items())


def main():
    out = ROOT / "docs/figures"
    out.mkdir(parents=True, exist_ok=True)
    rows, data = [], {}
    for label, _, seeds in SERIES:
        for seed, rid in seeds.items():
            data[(label, seed)] = validation(rid)
            rows += [(rid, label, seed, s, s * TOKENS_PER_STEP, l) for s, l in data[(label, seed)]]
    with (out / "final_ce_vs_tokens.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "configuration", "seed", "step", "consumed_tokens", "validation_ce"])
        w.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})
    for ax, (x0, x1, y0, y1, title) in zip(axes, [
        (0.0, 3.05, 2.85, 3.80, "Whole run"),
        (1.75, 3.02, 2.89, 3.22, "Cooldown (zoom)"),
    ]):
        for label, color, seeds in SERIES:
            for seed in seeds:
                pts = [(s * TOKENS_PER_STEP / 1e9, l) for s, l in data[(label, seed)]]
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, lw=2,
                        ls="-" if seed == "1337" else (0, (4, 2.5)), solid_capstyle="round",
                        label=f"{label}, seed {seed}")
        ax.axhline(TARGET, color=INK2, lw=1, ls=(0, (2, 2)))
        ax.text(x0 + 0.02 * (x1 - x0) if title == "Whole run" else x0 + 0.70 * (x1 - x0),
                TARGET + 0.01 * (y1 - y0), "historical reference 3.00816", color=INK2, fontsize=8.5, va="bottom")
        for x, txt in [(1.5, "L3 mix starts"), (1.8, "final model: LR decay starts"), (2.1, "C0 / LR×3: LR decay + 50/25/25 mix")]:
            if x0 < x < x1:
                ax.axvline(x, color=GRID, lw=1, zorder=0)
                if title == "Whole run": ax.text(x + 0.01, y1 - 0.02 * (y1 - y0), txt, rotation=90, va="top", ha="left", fontsize=7.5, color=INK2)
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        ax.set_xlabel("Consumed training tokens (billions)", color=INK2, fontsize=9.5)
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"): ax.spines[sp].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=8.5)
    axes[0].set_ylabel("Validation CE, full vocabulary (nats)", color=INK2, fontsize=9.5)
    # Direct labels at the end of the zoom panel (final CE of the seed-1337 run and seed mean)
    for label, color, seeds in SERIES:
        finals = [data[(label, s)][-1][1] for s in seeds]
        axes[1].annotate(f"{sum(finals)/len(finals):.4f}", xy=(3.0, finals[0]), xytext=(3.008, finals[0]),
                         fontsize=8.5, color=INK, va="center")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8.5, labelcolor=INK)
    fig.suptitle("MiniPLE track A — validation CE vs tokens (2,999,910,400-token budget; solid = seed 1337, dashed = seed 1338)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    for ext in ("png", "svg"):
        fig.savefig(out / f"final_ce_vs_tokens.{ext}", dpi=160)
    print("wrote", out / "final_ce_vs_tokens.png", len(rows), "points")


if __name__ == "__main__":
    main()
