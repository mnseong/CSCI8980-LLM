"""
Analyze per-sample confidence extracted by extract_logits_attention.py.

Quantifies confidence miscalibration:
  - Are wrong predictions made with high confidence under g-?
  - Does correct guidance (g+) shift the confidence distribution?
  - Expected Calibration Error (ECE) across conditions.

Usage:
    python analyze_confidence.py --input analysis_attn_conf/extracted.jsonl \
        --output analysis_attn_conf/

Outputs:
  - confidence_summary.json : per-condition stats (mean confidence, ECE, etc.)
  - confidence_hist.png : confidence histograms split by correctness
  - calibration_curve.png : reliability diagram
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

MCA_QUESTION_TYPES = [
    "obj_obj_relative_pos_nf", "obj_obj_relative_pos_ud", "obj_obj_relative_pos_lr",
    "camera_obj_rel_dist_v1", "camera_obj_rel_dist_v2", "camera_obj_rel_dist_v3",
    "camera_movement_direction",
]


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


def expected_calibration_error(confidences, correctness, n_bins=10):
    """Compute ECE — weighted gap between confidence and accuracy in bins."""
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n_total = len(confidences)
    if n_total == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confidences >= lo) & (confidences < hi if i < n_bins - 1 else confidences <= hi)
        if not mask.any():
            continue
        bin_acc = correctness[mask].mean()
        bin_conf = confidences[mask].mean()
        bin_w = mask.sum() / n_total
        ece += bin_w * abs(bin_acc - bin_conf)
    return float(ece)


def determine_correct(rec, mc_answers_by_id=None):
    """Heuristic correctness check.

    For MCA tasks where we know the mc_answer letter, exact match.
    For NA tasks, treated as None (no per-sample ground-truth here without
    extra metadata) — we rely on the eval logs for rigorous accuracy.
    """
    qtype = rec.get("question_type")
    if qtype not in MCA_QUESTION_TYPES:
        return None  # confidence still meaningful, accuracy unknown here
    if not mc_answers_by_id:
        return None
    mc = mc_answers_by_id.get(rec["doc_id"])
    if not mc:
        return None
    pred = (rec.get("first_token_pred") or "").strip().lower()
    return pred == mc.strip().lower()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="JSONL from extract_logits_attention.py")
    parser.add_argument("--mc_answers", default=None,
                        help="Optional JSON {doc_id: mc_answer} to enable correctness analysis")
    parser.add_argument("--output", default="analysis_confidence/")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    records = load_jsonl(args.input)
    print(f"Loaded {len(records)} records")

    mc_answers_by_id = {}
    if args.mc_answers and os.path.exists(args.mc_answers):
        with open(args.mc_answers) as f:
            raw = json.load(f)
        # Allow either {"doc_id": "A"} or list of dicts with id/mc_answer
        if isinstance(raw, dict):
            mc_answers_by_id = {int(k): v for k, v in raw.items()}
        else:
            for item in raw:
                mc_answers_by_id[item["doc_id"]] = item["mc_answer"]
        print(f"Loaded {len(mc_answers_by_id)} ground-truth letters")

    by_cond = defaultdict(list)
    for r in records:
        by_cond[r["condition"]].append(r)

    summary = {}

    print("\n" + "=" * 70)
    print(f"  {'Condition':<10} {'n':>6} {'mean_conf':>11} {'corr_conf':>11} {'wrong_conf':>11} {'ECE':>8}")
    print("-" * 70)

    for cond, recs in sorted(by_cond.items()):
        confs = np.array([r["first_token_confidence"] for r in recs])
        correct_arr = np.array([determine_correct(r, mc_answers_by_id) for r in recs], dtype=object)

        mean_conf = float(confs.mean())
        cond_summary = {
            "n": len(recs),
            "mean_confidence": mean_conf,
        }

        # Correctness-based stats (only for MCA samples with ground truth)
        is_known = np.array([c is not None for c in correct_arr])
        if is_known.any():
            mask_correct = np.array([c is True for c in correct_arr])
            mask_wrong = np.array([c is False for c in correct_arr])
            corr_conf = float(confs[mask_correct].mean()) if mask_correct.any() else float("nan")
            wrong_conf = float(confs[mask_wrong].mean()) if mask_wrong.any() else float("nan")

            # ECE (over the subset with known correctness)
            ece_confs = confs[is_known].astype(float)
            ece_correct = np.array([1.0 if c is True else 0.0 for c in correct_arr[is_known]])
            ece = expected_calibration_error(ece_confs, ece_correct)

            # Overconfident wrong cases: confidence > 0.9 AND wrong
            overconf_wrong = float(((confs > 0.9) & mask_wrong).sum() / max(1, len(recs)))
            cond_summary.update({
                "correct_mean_confidence": corr_conf,
                "wrong_mean_confidence": wrong_conf,
                "ece": ece,
                "overconfident_wrong_rate": overconf_wrong,
                "n_with_groundtruth": int(is_known.sum()),
            })

            print(f"  {cond:<10} {len(recs):>6} {mean_conf:>10.3f} "
                  f"{corr_conf:>10.3f} {wrong_conf:>10.3f} {ece:>7.3f}")
        else:
            print(f"  {cond:<10} {len(recs):>6} {mean_conf:>10.3f}  (no ground truth)")

        summary[cond] = cond_summary

    print("=" * 70)

    # ── Save summary ─────────────────────────────────────────────────────
    with open(os.path.join(args.output, "confidence_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # ── Plots ────────────────────────────────────────────────────────────
    if HAS_PLT:
        # Histogram of confidence per condition
        fig, axes = plt.subplots(1, len(by_cond), figsize=(5 * len(by_cond), 4), sharey=True)
        if len(by_cond) == 1:
            axes = [axes]
        for ax, (cond, recs) in zip(axes, sorted(by_cond.items())):
            confs = np.array([r["first_token_confidence"] for r in recs])
            correct_arr = [determine_correct(r, mc_answers_by_id) for r in recs]
            mask_correct = np.array([c is True for c in correct_arr])
            mask_wrong = np.array([c is False for c in correct_arr])
            ax.hist(confs[mask_correct], bins=20, alpha=0.6, label="correct", color="#2e7d32")
            ax.hist(confs[mask_wrong], bins=20, alpha=0.6, label="wrong", color="#c62828")
            ax.set_title(f"{cond}  (n={len(recs)})")
            ax.set_xlabel("First-token confidence")
            ax.legend()
        axes[0].set_ylabel("Count")
        fig.tight_layout()
        fig.savefig(os.path.join(args.output, "confidence_hist.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)

        # Reliability (calibration) diagram
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.plot([0, 1], [0, 1], "k--", alpha=0.3, label="perfect calibration")
        for cond, recs in sorted(by_cond.items()):
            confs = np.array([r["first_token_confidence"] for r in recs])
            correct_arr = [determine_correct(r, mc_answers_by_id) for r in recs]
            is_known = [c is not None for c in correct_arr]
            if not any(is_known):
                continue
            confs_k = confs[is_known].astype(float)
            corr_k = np.array([1.0 if c is True else 0.0 for c in np.array(correct_arr, dtype=object)[is_known]])
            bins = np.linspace(0, 1, 11)
            xs, ys = [], []
            for i in range(len(bins) - 1):
                m = (confs_k >= bins[i]) & (confs_k < bins[i + 1] if i < len(bins) - 2 else confs_k <= bins[i + 1])
                if m.sum() < 3:
                    continue
                xs.append(confs_k[m].mean())
                ys.append(corr_k[m].mean())
            if xs:
                ax.plot(xs, ys, marker="o", label=cond)
        ax.set_xlabel("Mean confidence (bin)")
        ax.set_ylabel("Empirical accuracy")
        ax.set_title("Calibration / Reliability Diagram")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(args.output, "calibration_curve.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)

        print(f"\nPlots saved to {args.output}")
    else:
        print("\n(matplotlib not installed — plots skipped)")

    print(f"Summary JSON: {os.path.join(args.output, 'confidence_summary.json')}")


if __name__ == "__main__":
    main()
