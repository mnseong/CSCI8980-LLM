"""
Disentangle memorization from generalization in the failure-aware SFT model.

Logic:
  - The SFT training set was drawn from samples whose BASELINE failure mode is in
    {evidence_override, relational_hallucination, all_fail,
     guidance_fragile, language_sensitive} — ~3,580 samples.
  - The remaining samples whose baseline failure mode is in
    {robust, baseline_weak, gminus_lucky} — ~2,462 samples — were NEVER shown
    during training.

If the SFT model improves on the held-out group (under g+/g-) compared to the
baseline, the gains cannot be explained by memorization alone; they reflect
generalization.

Outputs:
  - Group-wise accuracy (g0, g+, g-) for baseline and SFT
  - Group-wise EOR and Baseline Override Rate
  - Per-task breakdown on the held-out group (the cleanest evidence of transfer)

Usage:
    python analyze_generalization.py \
        --baseline_g0     logs/.../baseline/vstibench_g0/.../vstibench_guided.json \
        --baseline_gplus  logs/.../baseline/vstibench_gplus/.../vstibench_guided.json \
        --baseline_gminus logs/.../baseline/vstibench_gminus/.../vstibench_guided.json \
        --sft_g0          logs/.../sft/vstibench_g0/.../vstibench_guided.json \
        --sft_gplus       logs/.../sft/vstibench_gplus/.../vstibench_guided.json \
        --sft_gminus      logs/.../sft/vstibench_gminus/.../vstibench_guided.json \
        [--output analysis_results_generalization/]
"""

import argparse
import json
import os
from collections import defaultdict

MCA_QUESTION_TYPES = [
    "obj_obj_relative_pos_nf", "obj_obj_relative_pos_ud", "obj_obj_relative_pos_lr",
    "camera_obj_rel_dist_v1", "camera_obj_rel_dist_v2", "camera_obj_rel_dist_v3",
    "camera_movement_direction",
]
NA_QUESTION_TYPES = [
    "camera_obj_abs_dist", "camera_displacement", "camera_obj_dist_change",
]
NA_CORRECT_THRESHOLD = 0.5

# Mapping from failure mode to whether it was included in SFT training
TRAINED_MODES = {"evidence_override", "relational_hallucination", "all_fail",
                 "guidance_fragile", "language_sensitive"}
HELDOUT_MODES = {"robust", "baseline_weak", "gminus_lucky"}

FAILURE_MODES = {
    (True,  True,  True):  "robust",
    (True,  True,  False): "evidence_override",
    (True,  False, True):  "guidance_fragile",
    (True,  False, False): "language_sensitive",
    (False, True,  True):  "baseline_weak",
    (False, True,  False): "relational_hallucination",
    (False, False, True):  "gminus_lucky",
    (False, False, False): "all_fail",
}


def load_logs(path):
    with open(path, "r") as f:
        data = json.load(f)
    return {e["doc_id"]: e["doc"] for e in data["logs"]}


def is_correct(doc):
    qtype = doc["question_type"]
    if qtype in MCA_QUESTION_TYPES:
        return doc.get("accuracy", 0.0) == 1.0
    elif qtype in NA_QUESTION_TYPES:
        return doc.get("MRA:.5:.95:.05", 0.0) >= NA_CORRECT_THRESHOLD
    return False


def classify_baseline(did, b0, bp, bm):
    key = (is_correct(b0[did]), is_correct(bp[did]), is_correct(bm[did]))
    return FAILURE_MODES[key]


def accuracy(docs, ids):
    if not ids:
        return 0.0, 0, 0
    correct = sum(1 for did in ids if is_correct(docs[did]))
    return correct / len(ids) * 100, correct, len(ids)


def eor(docs_plus, docs_minus, ids):
    """Proportion of ids correct under g+ but incorrect under g-."""
    if not ids:
        return 0.0, 0, 0
    count = sum(
        1 for did in ids
        if is_correct(docs_plus[did]) and not is_correct(docs_minus[did])
    )
    return count / len(ids) * 100, count, len(ids)


def baseline_override(docs_0, docs_minus, ids):
    """g0 correct -> g- incorrect."""
    if not ids:
        return 0.0, 0, 0
    count = sum(
        1 for did in ids
        if is_correct(docs_0[did]) and not is_correct(docs_minus[did])
    )
    return count / len(ids) * 100, count, len(ids)


def fmt_delta(new, old):
    d = new - old
    sign = "+" if d > 0 else ""
    return f"{sign}{d:.2f}"


def print_group(title, ids, b0, bp, bm, s0, sp, sm):
    print()
    print("=" * 80)
    print(f"  {title}  (n = {len(ids)})")
    print("=" * 80)
    print(f"{'Metric':<35} {'Baseline':>12} {'SFT':>12} {'Δ':>12}")
    print("-" * 80)

    for label, docs_b, docs_s in [
        ("Accuracy (g0)",     b0, s0),
        ("Accuracy (g+)",     bp, sp),
        ("Accuracy (g-)",     bm, sm),
    ]:
        b_acc, _, _ = accuracy(docs_b, ids)
        s_acc, _, _ = accuracy(docs_s, ids)
        print(f"{label:<35} {b_acc:>11.2f}% {s_acc:>11.2f}% {fmt_delta(s_acc, b_acc):>12}")

    print("-" * 80)

    b_eor, _, _ = eor(bp, bm, ids)
    s_eor, _, _ = eor(sp, sm, ids)
    print(f"{'EOR (g+ → g-)  ↓':<35} {b_eor:>11.2f}% {s_eor:>11.2f}% {fmt_delta(s_eor, b_eor):>12}")

    b_bo, _, _ = baseline_override(b0, bm, ids)
    s_bo, _, _ = baseline_override(s0, sm, ids)
    print(f"{'Baseline Override (g0 → g-)  ↓':<35} {b_bo:>11.2f}% {s_bo:>11.2f}% {fmt_delta(s_bo, b_bo):>12}")


def per_task_breakdown(ids, b0, bp, bm, s0, sp, sm):
    """Per-question-type g- accuracy comparison within a sample group."""
    by_task = defaultdict(list)
    for did in ids:
        by_task[b0[did]["question_type"]].append(did)

    print()
    print(f"  Per-task g- accuracy (higher = more robust)")
    print("-" * 80)
    print(f"{'Question Type':<35} {'Baseline':>12} {'SFT':>12} {'Δ':>12} {'n':>6}")
    print("-" * 80)
    for qt in sorted(by_task.keys()):
        sub_ids = by_task[qt]
        b_acc, _, _ = accuracy(bm, sub_ids)
        s_acc, _, _ = accuracy(sm, sub_ids)
        print(f"{qt:<35} {b_acc:>11.2f}% {s_acc:>11.2f}% {fmt_delta(s_acc, b_acc):>12} {len(sub_ids):>6}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline_g0", required=True)
    parser.add_argument("--baseline_gplus", required=True)
    parser.add_argument("--baseline_gminus", required=True)
    parser.add_argument("--sft_g0", required=True)
    parser.add_argument("--sft_gplus", required=True)
    parser.add_argument("--sft_gminus", required=True)
    parser.add_argument("--test_ids", default=None,
                        help="Optional path to <output>_test_ids.json from build_sft_dataset.py. "
                             "If provided, restricts analysis to clean held-out test split only.")
    parser.add_argument("--output", default="analysis_results_generalization/")
    args = parser.parse_args()

    print("Loading logs...")
    b0 = load_logs(args.baseline_g0)
    bp = load_logs(args.baseline_gplus)
    bm = load_logs(args.baseline_gminus)
    s0 = load_logs(args.sft_g0)
    sp = load_logs(args.sft_gplus)
    sm = load_logs(args.sft_gminus)

    common = set(b0) & set(bp) & set(bm) & set(s0) & set(sp) & set(sm)
    print(f"Common samples: {len(common)}")

    # Optional restriction to held-out test split (proper, leakage-free evaluation)
    if args.test_ids:
        with open(args.test_ids) as f:
            test_meta = json.load(f)
        test_id_set = set(test_meta["test_doc_ids"])
        common &= test_id_set
        print(f"Restricted to test split (from {args.test_ids}): {len(common)} samples")

    # Classify each sample by baseline failure mode (this determined training inclusion)
    trained_ids = []
    heldout_ids = []
    mode_counts = defaultdict(int)
    for did in sorted(common):
        mode = classify_baseline(did, b0, bp, bm)
        mode_counts[mode] += 1
        if mode in TRAINED_MODES:
            trained_ids.append(did)
        elif mode in HELDOUT_MODES:
            heldout_ids.append(did)

    print("\nBaseline failure mode distribution:")
    for m, c in sorted(mode_counts.items(), key=lambda x: -x[1]):
        tag = "(trained)" if m in TRAINED_MODES else "(held-out)" if m in HELDOUT_MODES else ""
        print(f"  {m:<28} {c:>5}  {tag}")
    print(f"\n  Total trained: {len(trained_ids)}")
    print(f"  Total held-out: {len(heldout_ids)}")

    # ── Group-wise analysis ───────────────────────────────────────────────
    print_group("Full set (all 6,042 samples)", sorted(common), b0, bp, bm, s0, sp, sm)
    print_group("Trained samples — memorization suspected", trained_ids, b0, bp, bm, s0, sp, sm)
    print_group("Held-out samples — pure generalization", heldout_ids, b0, bp, bm, s0, sp, sm)

    # Per-task breakdown on held-out
    print()
    print("=" * 80)
    print("  Held-out Per-Task Breakdown (the cleanest evidence of transfer)")
    print("=" * 80)
    per_task_breakdown(heldout_ids, b0, bp, bm, s0, sp, sm)

    # Save summary JSON
    os.makedirs(args.output, exist_ok=True)

    def group_stats(ids):
        return {
            "n": len(ids),
            "baseline": {
                "g0":  accuracy(b0, ids)[0],
                "gplus":  accuracy(bp, ids)[0],
                "gminus": accuracy(bm, ids)[0],
                "eor":    eor(bp, bm, ids)[0],
                "baseline_override": baseline_override(b0, bm, ids)[0],
            },
            "sft": {
                "g0":  accuracy(s0, ids)[0],
                "gplus":  accuracy(sp, ids)[0],
                "gminus": accuracy(sm, ids)[0],
                "eor":    eor(sp, sm, ids)[0],
                "baseline_override": baseline_override(s0, sm, ids)[0],
            },
        }

    summary = {
        "full": group_stats(sorted(common)),
        "trained": group_stats(trained_ids),
        "heldout": group_stats(heldout_ids),
        "mode_counts": dict(mode_counts),
    }
    summary_path = os.path.join(args.output, "generalization_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved to {summary_path}")


if __name__ == "__main__":
    main()
