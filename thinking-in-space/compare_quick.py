"""
Quick comparison summary between baseline and SFT model results.

Reads the 4 eval JSONs produced by eval_quick_compare.sh and prints
a side-by-side table (overall + per-question-type accuracy, EOR).

Usage:
    python compare_quick.py logs/quick_<date_tag>/
"""

import glob
import json
import os
import sys
from collections import defaultdict

MCA_QUESTION_TYPES = [
    "obj_obj_relative_pos_nf",
    "obj_obj_relative_pos_ud",
    "obj_obj_relative_pos_lr",
    "camera_obj_rel_dist_v1",
    "camera_obj_rel_dist_v2",
    "camera_obj_rel_dist_v3",
    "camera_movement_direction",
]
NA_QUESTION_TYPES = [
    "camera_obj_abs_dist",
    "camera_displacement",
    "camera_obj_dist_change",
]
NA_CORRECT_THRESHOLD = 0.5


def find_log(base_dir, model_name, mode):
    """Find the per-sample JSON for a given model/mode combination."""
    patterns = [
        os.path.join(base_dir, f"{model_name}_{mode}", "**", "vstibench_guided.json"),
        os.path.join(base_dir, f"{model_name}_{mode}", "**", "*.json"),
    ]
    for pat in patterns:
        matches = sorted(glob.glob(pat, recursive=True))
        for m in matches:
            # Prefer the per-sample log file (has "logs" field)
            try:
                with open(m) as f:
                    data = json.load(f)
                if isinstance(data, dict) and "logs" in data:
                    return m
            except (json.JSONDecodeError, OSError):
                continue
    return None


def load_samples(path):
    with open(path) as f:
        data = json.load(f)
    samples = {}
    for entry in data["logs"]:
        doc = entry["doc"]
        did = entry["doc_id"]
        qtype = doc["question_type"]
        if qtype in MCA_QUESTION_TYPES:
            correct = doc.get("accuracy", 0.0) == 1.0
        elif qtype in NA_QUESTION_TYPES:
            correct = doc.get("MRA:.5:.95:.05", 0.0) >= NA_CORRECT_THRESHOLD
        else:
            continue
        samples[did] = {"qtype": qtype, "correct": correct}
    return samples


def accuracy_stats(samples):
    """Return overall accuracy and per-type accuracy dict."""
    total_correct = sum(1 for s in samples.values() if s["correct"])
    total = len(samples)
    overall = total_correct / total * 100 if total else 0

    by_type = defaultdict(lambda: {"correct": 0, "total": 0})
    for s in samples.values():
        by_type[s["qtype"]]["total"] += 1
        if s["correct"]:
            by_type[s["qtype"]]["correct"] += 1
    per_type = {
        qt: (v["correct"] / v["total"] * 100) if v["total"] else 0
        for qt, v in by_type.items()
    }
    return overall, per_type, total


def eor(gplus_or_g0_samples, gminus_samples):
    """Override rate: correct under first, incorrect under g-."""
    common = set(gplus_or_g0_samples) & set(gminus_samples)
    if not common:
        return 0.0, 0, 0
    override = sum(
        1 for did in common
        if gplus_or_g0_samples[did]["correct"] and not gminus_samples[did]["correct"]
    )
    return override / len(common) * 100, override, len(common)


def main():
    if len(sys.argv) < 2:
        print("Usage: python compare_quick.py logs/quick_<date_tag>/")
        sys.exit(1)

    base_dir = sys.argv[1].rstrip("/")
    print(f"Scanning: {base_dir}\n")

    runs = {}
    for model in ("baseline", "sft"):
        for mode in ("g0", "gminus"):
            log = find_log(base_dir, model, mode)
            if not log:
                print(f"[MISSING] {model} {mode}")
                runs[(model, mode)] = None
                continue
            runs[(model, mode)] = load_samples(log)
            print(f"[OK] {model} {mode}: {len(runs[(model, mode)])} samples  ({log})")

    print()
    print("=" * 70)
    print(f"  {'':<28} {'Baseline':>12} {'SFT':>12} {'Δ':>10}")
    print("=" * 70)

    def delta(new, old):
        d = new - old
        sign = "+" if d > 0 else ""
        return f"{sign}{d:.2f}"

    # Overall accuracy per condition
    for mode in ("g0", "gminus"):
        if runs[("baseline", mode)] is None or runs[("sft", mode)] is None:
            continue
        b_overall, b_per, b_n = accuracy_stats(runs[("baseline", mode)])
        s_overall, s_per, s_n = accuracy_stats(runs[("sft", mode)])
        label = f"Overall ({mode})"
        print(f"  {label:<28} {b_overall:>11.2f}% {s_overall:>11.2f}% {delta(s_overall, b_overall):>10}")

    print("-" * 70)

    # Baseline Override Rate (g0 correct → g- incorrect)
    if all(runs[(m, c)] is not None for m in ("baseline", "sft") for c in ("g0", "gminus")):
        b_eor, b_n, b_total = eor(runs[("baseline", "g0")], runs[("baseline", "gminus")])
        s_eor, s_n, s_total = eor(runs[("sft", "g0")], runs[("sft", "gminus")])
        print(f"  {'Baseline Override (g0→g-)':<28} {b_eor:>11.2f}% {s_eor:>11.2f}% {delta(s_eor, b_eor):>10}")
        print(f"  {'(lower is better)':<28}")

    print("=" * 70)

    # Per-question-type breakdown for g- (the key metric)
    if runs[("baseline", "gminus")] and runs[("sft", "gminus")]:
        print(f"\n  g- per-task accuracy (higher = more robust to misleading language)")
        print("-" * 70)
        _, b_per, _ = accuracy_stats(runs[("baseline", "gminus")])
        _, s_per, _ = accuracy_stats(runs[("sft", "gminus")])
        all_qtypes = sorted(set(b_per) | set(s_per))
        for qt in all_qtypes:
            b = b_per.get(qt, 0)
            s = s_per.get(qt, 0)
            print(f"  {qt:<36} {b:>9.2f}% {s:>11.2f}% {delta(s, b):>10}")

    print()


if __name__ == "__main__":
    main()
