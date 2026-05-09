"""
Compare v5 SFT (quick eval, ~300 samples) to baseline (full eval, 6,042),
restricting to:
  (a) the doc_ids actually present in the v5 quick run, AND
  (b) the held-out test split from build_sft_dataset.py.

Reports baseline vs v5 accuracy under g0/g+/g-, EOR, baseline override —
all on a leakage-free intersection.

Usage:
    python compare_v5_baseline.py logs/quick_v5_<tag>/ \
        --baseline_dir logs/20260403/ \
        --test_ids data/sft_failure_aware_v5/train_test_ids.json
"""

import argparse
import glob
import json
import os
import sys
from collections import defaultdict

MCA_QUESTION_TYPES = [
    "obj_obj_relative_pos_nf", "obj_obj_relative_pos_ud", "obj_obj_relative_pos_lr",
    "camera_obj_rel_dist_v1", "camera_obj_rel_dist_v2", "camera_obj_rel_dist_v3",
    "camera_movement_direction",
]
NA_QUESTION_TYPES = [
    "camera_obj_abs_dist", "camera_displacement", "camera_obj_dist_change",
]
NA_THR = 0.5


def find_log(base_dir, sub):
    """Find vstibench_guided.json under base_dir/sub/**/."""
    pat = os.path.join(base_dir, sub, "**", "vstibench_guided.json")
    candidates = sorted(glob.glob(pat, recursive=True))
    for c in candidates:
        try:
            with open(c) as f:
                data = json.load(f)
            if isinstance(data, dict) and "logs" in data:
                return c
        except (json.JSONDecodeError, OSError):
            continue
    return None


def load_logs(path):
    if not path:
        return {}
    with open(path) as f:
        data = json.load(f)
    out = {}
    for entry in data["logs"]:
        out[entry["doc_id"]] = entry["doc"]
    return out


def is_correct(doc):
    qt = doc["question_type"]
    if qt in MCA_QUESTION_TYPES:
        return doc.get("accuracy", 0.0) == 1.0
    if qt in NA_QUESTION_TYPES:
        return doc.get("MRA:.5:.95:.05", 0.0) >= NA_THR
    return False


def acc(docs, ids):
    if not ids:
        return 0.0, 0
    n_correct = sum(1 for did in ids if is_correct(docs[did]))
    return n_correct / len(ids) * 100, len(ids)


def eor(plus, minus, ids):
    if not ids:
        return 0.0
    n = sum(1 for did in ids if is_correct(plus[did]) and not is_correct(minus[did]))
    return n / len(ids) * 100


def base_override(g0, gminus, ids):
    if not ids:
        return 0.0
    n = sum(1 for did in ids if is_correct(g0[did]) and not is_correct(gminus[did]))
    return n / len(ids) * 100


def fmt_d(new, old):
    d = new - old
    return f"{'+' if d > 0 else ''}{d:.2f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("v5_dir")
    parser.add_argument("--baseline_dir", default="logs/20260403")
    parser.add_argument("--test_ids", default="data/sft_failure_aware_v5/train_test_ids.json")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    # ── v5 logs ───────────────────────────────────────────────────────────
    v5_logs = {
        "g0":     find_log(args.v5_dir, "v5_g0"),
        "gplus":  find_log(args.v5_dir, "v5_gplus"),
        "gminus": find_log(args.v5_dir, "v5_gminus"),
    }
    print("v5 logs:")
    for k, v in v5_logs.items():
        print(f"  {k}: {v}")

    v5 = {k: load_logs(v) for k, v in v5_logs.items()}

    # ── Baseline logs ─────────────────────────────────────────────────────
    base_logs = {
        "g0":     find_log(args.baseline_dir, "vstibench_g0"),
        "gplus":  find_log(args.baseline_dir, "vstibench_gplus"),
        "gminus": find_log(args.baseline_dir, "vstibench_gminus"),
    }
    print("\nbaseline logs:")
    for k, v in base_logs.items():
        print(f"  {k}: {v}")

    base = {k: load_logs(v) for k, v in base_logs.items()}

    # ── Determine intersection of doc_ids ─────────────────────────────────
    common = set(v5["g0"]) & set(v5["gplus"]) & set(v5["gminus"])
    common &= set(base["g0"]) & set(base["gplus"]) & set(base["gminus"])

    # Restrict to test split if provided
    if args.test_ids and os.path.exists(args.test_ids):
        with open(args.test_ids) as f:
            tmeta = json.load(f)
        test_set = set(tmeta["test_doc_ids"])
        common &= test_set
        print(f"\nRestricted to test_ids: {len(common)} samples")
    else:
        print(f"\nNo test_ids filter — using all {len(common)} overlapping samples")

    if not common:
        print("ERROR: empty intersection.")
        sys.exit(1)

    # ── Print comparison ──────────────────────────────────────────────────
    print()
    print("=" * 75)
    print(f"  Baseline vs v5 SFT  on {len(common)} leakage-free samples")
    print("=" * 75)
    print(f"  {'Metric':<35} {'Baseline':>11} {'v5 SFT':>11} {'Δ':>10}")
    print("-" * 75)

    for label, mode in [("Accuracy (g0)", "g0"),
                        ("Accuracy (g+)", "gplus"),
                        ("Accuracy (g-)", "gminus")]:
        b_acc, _ = acc(base[mode], common)
        s_acc, _ = acc(v5[mode], common)
        print(f"  {label:<35} {b_acc:>10.2f}% {s_acc:>10.2f}% {fmt_d(s_acc, b_acc):>10}")

    print("-" * 75)
    b_eor = eor(base["gplus"], base["gminus"], common)
    s_eor = eor(v5["gplus"], v5["gminus"], common)
    print(f"  {'EOR (g+→g-) ↓':<35} {b_eor:>10.2f}% {s_eor:>10.2f}% {fmt_d(s_eor, b_eor):>10}")

    b_bo = base_override(base["g0"], base["gminus"], common)
    s_bo = base_override(v5["g0"], v5["gminus"], common)
    print(f"  {'Baseline Override (g0→g-) ↓':<35} {b_bo:>10.2f}% {s_bo:>10.2f}% {fmt_d(s_bo, b_bo):>10}")

    print("=" * 75)

    # Per-task g- breakdown
    print(f"\n  Per-task g- accuracy (n samples per task):")
    print("-" * 75)
    print(f"  {'Question Type':<35} {'Baseline':>11} {'v5 SFT':>11} {'Δ':>10} {'n':>6}")
    print("-" * 75)
    by_task = defaultdict(list)
    for did in common:
        by_task[base["g0"][did]["question_type"]].append(did)
    for qt in sorted(by_task):
        ids = by_task[qt]
        b_acc, _ = acc(base["gminus"], ids)
        s_acc, _ = acc(v5["gminus"], ids)
        print(f"  {qt:<35} {b_acc:>10.2f}% {s_acc:>10.2f}% {fmt_d(s_acc, b_acc):>10} {len(ids):>6}")

    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        out = {
            "n_samples": len(common),
            "baseline_g0_acc":     acc(base["g0"], common)[0],
            "baseline_gplus_acc":  acc(base["gplus"], common)[0],
            "baseline_gminus_acc": acc(base["gminus"], common)[0],
            "v5_g0_acc":           acc(v5["g0"], common)[0],
            "v5_gplus_acc":        acc(v5["gplus"], common)[0],
            "v5_gminus_acc":       acc(v5["gminus"], common)[0],
            "baseline_eor": b_eor,
            "v5_eor": s_eor,
            "baseline_override": b_bo,
            "v5_override": s_bo,
        }
        with open(args.output, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nSummary saved to {args.output}")


if __name__ == "__main__":
    main()
