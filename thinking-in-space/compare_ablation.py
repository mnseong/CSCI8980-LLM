"""
Compare ablation variants side-by-side from quick eval logs.

Reads logs/ablation_<date>/<variant>_<mode>/.../vstibench_guided.json for each
variant and condition, prints a single table comparing accuracy and override
rates across all variants.

Usage:
    python compare_ablation.py logs/ablation_<date_tag>/
"""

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
NA_CORRECT_THRESHOLD = 0.5


def find_log(base_dir, variant, mode):
    pat = os.path.join(base_dir, f"{variant}_{mode}", "**", "vstibench_guided.json")
    for m in sorted(glob.glob(pat, recursive=True)):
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
        samples[did] = correct
    return samples


def acc(samples):
    if not samples:
        return 0.0
    return sum(1 for v in samples.values() if v) / len(samples) * 100


def override(g0_samples, gm_samples):
    common = set(g0_samples) & set(gm_samples)
    if not common:
        return 0.0
    return sum(
        1 for did in common
        if g0_samples[did] and not gm_samples[did]
    ) / len(common) * 100


def main():
    if len(sys.argv) < 2:
        print("Usage: python compare_ablation.py logs/ablation_<date_tag>/")
        sys.exit(1)

    base_dir = sys.argv[1].rstrip("/")
    print(f"Scanning: {base_dir}\n")

    # Discover variant names from directory structure
    variants = set()
    for name in os.listdir(base_dir):
        for mode in ("g0", "gminus"):
            suffix = f"_{mode}"
            if name.endswith(suffix):
                variants.add(name[: -len(suffix)])

    variants = sorted(variants)
    if not variants:
        print("No variant directories found.")
        sys.exit(1)

    print(f"Variants discovered: {', '.join(variants)}\n")

    # Load all samples
    data = defaultdict(dict)  # data[variant][mode] = samples
    for v in variants:
        for mode in ("g0", "gminus"):
            log = find_log(base_dir, v, mode)
            if log:
                data[v][mode] = load_samples(log)
                print(f"  [OK]  {v} {mode}: {len(data[v][mode])} samples")
            else:
                print(f"  [MISS] {v} {mode}")
    print()

    # Print comparison table
    print("=" * (28 + 14 * len(variants)))
    header = f"{'Metric':<28}"
    for v in variants:
        header += f"{v:>14}"
    print(header)
    print("-" * (28 + 14 * len(variants)))

    for label, mode in [("Accuracy (g0)", "g0"), ("Accuracy (g-)", "gminus")]:
        row = f"{label:<28}"
        for v in variants:
            samples = data.get(v, {}).get(mode, {})
            row += f"{acc(samples):>13.2f}%"
        print(row)

    # Baseline override
    row = f"{'Baseline Override (g0→g-)':<28}"
    for v in variants:
        s0 = data.get(v, {}).get("g0", {})
        sm = data.get(v, {}).get("gminus", {})
        row += f"{override(s0, sm):>13.2f}%"
    print(row)

    print("=" * (28 + 14 * len(variants)))
    print()
    print("Lower is better for: Baseline Override")
    print("Higher is better for: Accuracy (both)")


if __name__ == "__main__":
    main()
