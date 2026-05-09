"""
Analyze attention distribution across input segments (visual / question /
guidance / post-prompt) extracted by extract_logits_attention.py.

Quantifies whether the model shifts attention toward language tokens under
misleading guidance — the structural mechanism of Evidence Override.

Usage:
    python analyze_attention.py --input analysis_attn_conf/extracted.jsonl \
        --output analysis_attn_conf/

Outputs:
  - attention_summary.json : per-condition mean attention per segment
  - attention_bars.png : grouped bar chart of segment attention by condition
  - attention_swing.png : per-task delta (gminus − gplus) on guidance attention
"""

import argparse
import json
import os
from collections import defaultdict

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_PLT = True
except ImportError:
    HAS_PLT = False

SEGMENTS = ["visual", "question", "guidance", "post"]


def load_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="analysis_attention/")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    records = load_jsonl(args.input)
    print(f"Loaded {len(records)} records")

    # Filter to records with attention data
    records = [r for r in records if "attention_per_segment_norm" in r]
    print(f"  with attention: {len(records)}")
    if not records:
        print("No attention data found.")
        return

    # ── Group by condition ───────────────────────────────────────────────
    by_cond = defaultdict(list)
    for r in records:
        by_cond[r["condition"]].append(r)

    summary = {}

    print("\n" + "=" * 75)
    print(f"  Mean attention fraction per segment, by condition")
    print("=" * 75)
    print(f"  {'Condition':<10} " + " ".join(f"{s:>11}" for s in SEGMENTS) + f" {'n':>6}")
    print("-" * 75)

    for cond, recs in sorted(by_cond.items()):
        seg_means = {}
        for seg in SEGMENTS:
            vals = [r["attention_per_segment_norm"].get(seg, 0.0) for r in recs]
            seg_means[seg] = float(np.mean(vals)) if vals else 0.0
        summary[cond] = {"n": len(recs), "mean_per_segment": seg_means}
        print(f"  {cond:<10} " + " ".join(f"{seg_means[s]:>10.3f}" for s in SEGMENTS) + f" {len(recs):>6}")

    print("=" * 75)

    # Compute swings — how much attention shifts toward guidance under g- vs g+
    if "gplus" in by_cond and "gminus" in by_cond:
        gp = summary["gplus"]["mean_per_segment"]
        gm = summary["gminus"]["mean_per_segment"]
        print("\n  Δ (g- − g+) per segment:")
        for s in SEGMENTS:
            d = gm[s] - gp[s]
            print(f"    {s:<10}  {d:+.3f}")
        summary["delta_minus_plus"] = {s: gm[s] - gp[s] for s in SEGMENTS}

    # ── Save summary ─────────────────────────────────────────────────────
    with open(os.path.join(args.output, "attention_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # ── Plots ────────────────────────────────────────────────────────────
    if HAS_PLT:
        # Grouped bar chart
        conds = sorted(by_cond.keys())
        x = np.arange(len(SEGMENTS))
        width = 0.8 / len(conds)
        fig, ax = plt.subplots(figsize=(8, 5))
        for i, cond in enumerate(conds):
            vals = [summary[cond]["mean_per_segment"][s] for s in SEGMENTS]
            ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=cond)
        ax.set_xticks(x)
        ax.set_xticklabels(SEGMENTS)
        ax.set_ylabel("Mean attention fraction")
        ax.set_title("Attention to input segments by guidance condition")
        ax.legend()
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        fig.tight_layout()
        fig.savefig(os.path.join(args.output, "attention_bars.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)

        # Per-task swing on guidance attention (g- − g+)
        if "gplus" in by_cond and "gminus" in by_cond:
            gp_by_task = defaultdict(list)
            gm_by_task = defaultdict(list)
            for r in by_cond["gplus"]:
                gp_by_task[r["question_type"]].append(r["attention_per_segment_norm"].get("guidance", 0))
            for r in by_cond["gminus"]:
                gm_by_task[r["question_type"]].append(r["attention_per_segment_norm"].get("guidance", 0))

            tasks = sorted(set(gp_by_task) | set(gm_by_task))
            swings = []
            for t in tasks:
                gp_mean = np.mean(gp_by_task.get(t, [0]))
                gm_mean = np.mean(gm_by_task.get(t, [0]))
                swings.append(gm_mean - gp_mean)

            fig, ax = plt.subplots(figsize=(10, 5))
            colors = ["#c62828" if s > 0 else "#1565c0" for s in swings]
            ax.barh(tasks, swings, color=colors)
            ax.axvline(0, color="black", linewidth=0.5)
            ax.set_xlabel("Δ guidance attention (g- − g+)")
            ax.set_title("Per-task shift in guidance-token attention\n(positive = model attends more under misleading guidance)")
            fig.tight_layout()
            fig.savefig(os.path.join(args.output, "attention_swing.png"), dpi=150, bbox_inches="tight")
            plt.close(fig)

        print(f"\nPlots saved to {args.output}")
    else:
        print("\n(matplotlib not installed — plots skipped)")

    print(f"Summary JSON: {os.path.join(args.output, 'attention_summary.json')}")


if __name__ == "__main__":
    main()
