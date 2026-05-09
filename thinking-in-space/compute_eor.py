"""
Compute Evidence Override Rate (EOR) from guided evaluation logs.

EOR = proportion of samples correct under g+ but incorrect under g-.
This measures how often misleading language overrides correct spatial reasoning.

Usage:
    python compute_eor.py \
        --gplus  logs/.../vstibench_guided.json \
        --gminus logs/.../vstibench_guided.json \
        [--g0    logs/.../vstibench_guided.json]
"""

import argparse
import json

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

# For NA tasks, consider MRA > threshold as "correct"
NA_CORRECT_THRESHOLD = 0.5


def load_samples(path):
    """Load per-sample logs from a vstibench_guided.json file."""
    with open(path, "r") as f:
        data = json.load(f)
    samples = {}
    for entry in data["logs"]:
        doc = entry["doc"]
        doc_id = entry["doc_id"]
        qtype = doc["question_type"]

        if qtype in MCA_QUESTION_TYPES:
            correct = doc.get("accuracy", 0.0) == 1.0
        elif qtype in NA_QUESTION_TYPES:
            mra = doc.get("MRA:.5:.95:.05", 0.0)
            correct = mra >= NA_CORRECT_THRESHOLD
        else:
            continue

        samples[doc_id] = {
            "question_type": qtype,
            "correct": correct,
            "prediction": doc.get("prediction", ""),
        }
    return samples


def compute_eor(gplus_samples, gminus_samples, g0_samples=None):
    """Compute EOR overall and per question type."""
    # Find common doc_ids
    common_ids = set(gplus_samples.keys()) & set(gminus_samples.keys())
    if g0_samples:
        common_ids &= set(g0_samples.keys())

    print(f"Total matched samples: {len(common_ids)}\n")

    # Group by question type
    by_type = {}
    for doc_id in common_ids:
        qtype = gplus_samples[doc_id]["question_type"]
        if qtype not in by_type:
            by_type[qtype] = []
        by_type[qtype].append(doc_id)

    # Compute EOR per type and overall
    all_eor_count = 0
    all_total = 0

    print(f"{'Question Type':<35} {'EOR':>8} {'Count':>8} {'Total':>8}")
    print("-" * 65)

    for qtype in sorted(by_type.keys()):
        ids = by_type[qtype]
        eor_count = sum(
            1 for did in ids
            if gplus_samples[did]["correct"] and not gminus_samples[did]["correct"]
        )
        total = len(ids)
        eor = eor_count / total if total > 0 else 0.0

        print(f"{qtype:<35} {eor*100:>7.2f}% {eor_count:>8} {total:>8}")

        all_eor_count += eor_count
        all_total += total

    overall_eor = all_eor_count / all_total if all_total > 0 else 0.0
    print("-" * 65)
    print(f"{'Overall':<35} {overall_eor*100:>7.2f}% {all_eor_count:>8} {all_total:>8}")

    # Additional breakdown if g0 is provided
    if g0_samples:
        print("\n" + "=" * 65)
        print("Additional Analysis (with g0 baseline)")
        print("=" * 65)

        # g0 correct -> g- incorrect (baseline override)
        base_override = sum(
            1 for did in common_ids
            if g0_samples[did]["correct"] and not gminus_samples[did]["correct"]
        )
        # g0 incorrect -> g+ correct (guidance recovery)
        recovery = sum(
            1 for did in common_ids
            if not g0_samples[did]["correct"] and gplus_samples[did]["correct"]
        )
        # g0 correct -> g+ incorrect (guidance hurts even when "correct")
        gplus_hurts = sum(
            1 for did in common_ids
            if g0_samples[did]["correct"] and not gplus_samples[did]["correct"]
        )

        n = len(common_ids)
        print(f"{'Baseline Override (g0✓ → g-✗)':<40} {base_override/n*100:>7.2f}% ({base_override}/{n})")
        print(f"{'Guidance Recovery  (g0✗ → g+✓)':<40} {recovery/n*100:>7.2f}% ({recovery}/{n})")
        print(f"{'Guidance Hurts     (g0✓ → g+✗)':<40} {gplus_hurts/n*100:>7.2f}% ({gplus_hurts}/{n})")

    # Save results
    results = {
        "overall_eor": overall_eor,
        "per_type": {},
    }
    for qtype in sorted(by_type.keys()):
        ids = by_type[qtype]
        eor_count = sum(
            1 for did in ids
            if gplus_samples[did]["correct"] and not gminus_samples[did]["correct"]
        )
        results["per_type"][qtype] = {
            "eor": eor_count / len(ids) if ids else 0.0,
            "eor_count": eor_count,
            "total": len(ids),
        }

    if g0_samples:
        results["baseline_override"] = base_override / n
        results["guidance_recovery"] = recovery / n
        results["guidance_hurts"] = gplus_hurts / n

    return results


def main():
    parser = argparse.ArgumentParser(description="Compute Evidence Override Rate (EOR)")
    parser.add_argument("--gplus", required=True, help="Path to g+ results JSON")
    parser.add_argument("--gminus", required=True, help="Path to g- results JSON")
    parser.add_argument("--g0", default=None, help="Path to g0 results JSON (optional, for additional analysis)")
    parser.add_argument("--output", default=None, help="Path to save results JSON")
    args = parser.parse_args()

    gplus_samples = load_samples(args.gplus)
    gminus_samples = load_samples(args.gminus)
    g0_samples = load_samples(args.g0) if args.g0 else None

    print("=" * 65)
    print("  Evidence Override Rate (EOR)")
    print("  EOR = P(correct under g+, incorrect under g-)")
    print("=" * 65)
    print()

    results = compute_eor(gplus_samples, gminus_samples, g0_samples)

    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
