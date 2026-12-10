"""Charts from the result files: what each recipe changed, with intervals, and per held-out speaker."""

from __future__ import annotations

import json
from pathlib import Path

COLORS = {"base": "#9aa0a6", "naive": "#d93025", "gentle": "#f29900", "replay": "#1a73e8"}


def plot(results: Path = Path("results"), out: Path = Path("docs/results.png")) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    comp = json.loads((results / "comparison.json").read_text())
    runs = {t: json.loads((results / f"{t}.json").read_text()) for t in ["base", *comp]}
    subsets = list(runs["base"]["subsets"])
    target = subsets[0]

    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})
    y = np.arange(len(subsets))
    offsets = np.linspace(-0.22, 0.22, len(comp))
    for off, (tag, c) in zip(offsets, comp.items()):
        d = np.array([c[s]["delta"] for s in subsets]) * 100
        lo = np.array([c[s]["ci95"][0] for s in subsets]) * 100
        hi = np.array([c[s]["ci95"][1] for s in subsets]) * 100
        a.errorbar(d, y + off, xerr=[d - lo, hi - d], fmt="o", color=COLORS.get(tag), capsize=3, lw=1.5, label=tag)
    a.axvline(0, color="#444", lw=1)
    a.set_yticks(y, [s.replace("_", " ") for s in subsets])
    a.invert_yaxis()
    a.set_xlabel("change in WER vs base model (percentage points, 95% CI)   ← better | worse →")
    a.set_title("Change against the base model, per accent")
    a.legend(frameon=False, fontsize=9, loc="lower right")

    speakers = list(runs["base"]["subsets"][target]["per_speaker_wer"])
    x = np.arange(len(speakers))
    w = 0.8 / len(runs)
    for i, (tag, r) in enumerate(runs.items()):
        vals = [r["subsets"][target]["per_speaker_wer"][s] * 100 for s in speakers]
        bars = b.bar(x + (i - (len(runs) - 1) / 2) * w, vals, w, color=COLORS.get(tag), label=tag)
        b.bar_label(bars, fmt="%.1f", fontsize=7, padding=1)
    b.set_xticks(x, [f"speaker {s}" for s in speakers])
    b.set_ylabel("WER (%)")
    b.set_title("Irish WER per held-out speaker")
    b.legend(frameon=False, fontsize=9)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25, axis="x" if ax is a else "y")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
