"""
Comprehensive failure analysis for guided spatial reasoning evaluation.

Performs four analyses from g0/g+/g- per-sample logs:
  1. Failure Mode Taxonomy — classify every sample by (g0, g+, g-) correctness pattern
  2. EOR Drill-down — within high-EOR tasks, break down by scene/video
  3. Guidance Hurts Analysis — deep dive into samples where even g+ degrades performance
  4. Summary statistics and JSON export

Usage:
    python analyze_failures.py \
        --g0     logs/.../vstibench_guided.json \
        --gplus  logs/.../vstibench_guided.json \
        --gminus logs/.../vstibench_guided.json \
        --output analysis_results/
"""

import argparse
import json
import os
from collections import Counter, defaultdict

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

# ── Failure mode definitions ──────────────────────────────────────────────
# Each mode is defined by (g0_correct, gplus_correct, gminus_correct)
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

FAILURE_DESCRIPTIONS = {
    "robust":                   "Correct under all conditions — strong visual grounding",
    "evidence_override":        "g0✓ g+✓ g-✗ — misleading language overrides visual evidence",
    "guidance_fragile":         "g0✓ g+✗ g-✓ — correct guidance hurts, misleading doesn't",
    "language_sensitive":       "g0✓ g+✗ g-✗ — any language injection degrades performance",
    "baseline_weak":            "g0✗ g+✓ g-✓ — needs help but resilient to misleading cues",
    "relational_hallucination": "g0✗ g+✓ g-✗ — relies on language, misled when guidance is wrong",
    "gminus_lucky":             "g0✗ g+✗ g-✓ — only correct under misleading guidance (likely guessing)",
    "all_fail":                 "g0✗ g+✗ g-✗ — fails regardless of guidance",
}


def load_samples(path):
    """Load per-sample logs with full doc info."""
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
            "ground_truth": doc.get("ground_truth", doc.get("mc_answer", "")),
            "video_path": doc.get("video_path", ""),
            "question": doc.get("question", ""),
        }
    return samples


def classify_samples(g0, gplus, gminus):
    """Classify each sample into a failure mode."""
    common_ids = set(g0.keys()) & set(gplus.keys()) & set(gminus.keys())
    classified = []
    for did in sorted(common_ids):
        key = (g0[did]["correct"], gplus[did]["correct"], gminus[did]["correct"])
        mode = FAILURE_MODES[key]
        classified.append({
            "doc_id": did,
            "failure_mode": mode,
            "question_type": g0[did]["question_type"],
            "video_path": g0[did]["video_path"],
            "question": g0[did]["question"],
            "ground_truth": g0[did]["ground_truth"],
            "pred_g0": g0[did]["prediction"],
            "pred_gplus": gplus[did]["prediction"],
            "pred_gminus": gminus[did]["prediction"],
        })
    return classified


# Analysis 1: Failure Mode Taxonomy

def analysis_taxonomy(classified):
    """Print and return failure mode distribution."""
    total = len(classified)
    mode_counts = Counter(s["failure_mode"] for s in classified)

    print("=" * 75)
    print("  Analysis 1: Failure Mode Taxonomy")
    print("=" * 75)
    print(f"\n{'Mode':<30} {'Count':>8} {'Rate':>8}   Description")
    print("-" * 95)
    for mode in FAILURE_MODES.values():
        count = mode_counts.get(mode, 0)
        rate = count / total * 100
        desc = FAILURE_DESCRIPTIONS[mode]
        print(f"{mode:<30} {count:>8} {rate:>7.2f}%   {desc}")
    print("-" * 95)
    print(f"{'Total':<30} {total:>8}")

    # Per question type breakdown
    print(f"\n{'Mode':<28}", end="")
    qtypes = sorted(set(s["question_type"] for s in classified))
    for qt in qtypes:
        short = qt.replace("camera_", "cam_").replace("obj_obj_relative_pos_", "pos_").replace("camera_obj_rel_dist_", "dist_")
        print(f" {short:>10}", end="")
    print(f" {'Overall':>10}")
    print("-" * (28 + 11 * (len(qtypes) + 1)))

    for mode in FAILURE_MODES.values():
        print(f"{mode:<28}", end="")
        for qt in qtypes:
            count = sum(1 for s in classified if s["failure_mode"] == mode and s["question_type"] == qt)
            qt_total = sum(1 for s in classified if s["question_type"] == qt)
            rate = count / qt_total * 100 if qt_total > 0 else 0
            print(f" {rate:>9.1f}%", end="")
        overall = mode_counts.get(mode, 0) / total * 100
        print(f" {overall:>9.1f}%")

    return {
        "overall": {mode: mode_counts.get(mode, 0) for mode in FAILURE_MODES.values()},
        "total": total,
    }


# Analysis 2: EOR Drill-down (by scene/video)

def analysis_eor_drilldown(classified):
    """Break down EOR by scene/video for high-EOR tasks."""
    print("\n" + "=" * 75)
    print("  Analysis 2: EOR Drill-down by Scene")
    print("=" * 75)

    # Focus on evidence_override + relational_hallucination (both are EOR contributors)
    eor_modes = {"evidence_override", "relational_hallucination"}

    # Group by question type
    by_type = defaultdict(list)
    for s in classified:
        by_type[s["question_type"]].append(s)

    drilldown_results = {}

    for qtype in sorted(by_type.keys()):
        samples = by_type[qtype]
        eor_count = sum(1 for s in samples if s["failure_mode"] in eor_modes)
        eor_rate = eor_count / len(samples) * 100 if samples else 0

        # Only drill down for high-EOR tasks (>25%)
        if eor_rate < 25:
            continue

        print(f"\n  {qtype} (EOR-related: {eor_rate:.1f}%)")
        print(f"  {'-' * 60}")

        # Group by scene (extract scene from video_path)
        scene_stats = defaultdict(lambda: {"total": 0, "eor": 0})
        for s in samples:
            scene = s["video_path"].rsplit("/", 1)[-1].replace(".mp4", "") if s["video_path"] else "unknown"
            scene_stats[scene]["total"] += 1
            if s["failure_mode"] in eor_modes:
                scene_stats[scene]["eor"] += 1

        # Sort by EOR rate descending
        scene_ranked = sorted(
            scene_stats.items(),
            key=lambda x: x[1]["eor"] / x[1]["total"] if x[1]["total"] > 0 else 0,
            reverse=True,
        )

        print(f"  {'Scene':<40} {'EOR':>8} {'Count':>8} {'Total':>8}")
        for scene, stats in scene_ranked[:10]:
            rate = stats["eor"] / stats["total"] * 100
            print(f"  {scene:<40} {rate:>7.1f}% {stats['eor']:>8} {stats['total']:>8}")

        drilldown_results[qtype] = {
            scene: {"eor_rate": s["eor"] / s["total"] if s["total"] > 0 else 0, **s}
            for scene, s in scene_ranked
        }

    return drilldown_results


# Analysis 3: Guidance Hurts (g0✓ → g+✗)

def analysis_guidance_hurts(classified):
    """Analyze samples where correct guidance hurts performance."""
    hurts = [s for s in classified if s["failure_mode"] in ("guidance_fragile", "language_sensitive")]

    print("\n" + "=" * 75)
    print("  Analysis 3: Guidance Hurts (g0✓ but g+✗)")
    print("=" * 75)
    print(f"\n  Total samples where correct guidance hurts: {len(hurts)}/{len(classified)} "
          f"({len(hurts)/len(classified)*100:.2f}%)")

    # Breakdown: guidance_fragile vs language_sensitive
    fragile = [s for s in hurts if s["failure_mode"] == "guidance_fragile"]
    sensitive = [s for s in hurts if s["failure_mode"] == "language_sensitive"]
    print(f"\n  guidance_fragile  (g0✓ g+✗ g-✓): {len(fragile)}")
    print(f"  language_sensitive (g0✓ g+✗ g-✗): {len(sensitive)}")

    # By question type
    print(f"\n  {'Question Type':<35} {'Fragile':>10} {'Sensitive':>10} {'Total':>10}")
    print(f"  {'-' * 70}")
    qtypes = sorted(set(s["question_type"] for s in classified))
    for qt in qtypes:
        f_count = sum(1 for s in fragile if s["question_type"] == qt)
        s_count = sum(1 for s in sensitive if s["question_type"] == qt)
        qt_total = sum(1 for s in classified if s["question_type"] == qt)
        if f_count + s_count > 0:
            print(f"  {qt:<35} {f_count:>10} {s_count:>10} {qt_total:>10}")

    # By scene for the top affected tasks
    print(f"\n  Top scenes where guidance hurts:")
    scene_counts = Counter(
        s["video_path"].rsplit("/", 1)[-1].replace(".mp4", "") for s in hurts if s["video_path"]
    )
    for scene, count in scene_counts.most_common(10):
        print(f"    {scene:<40} {count} samples")

    # Example samples
    print(f"\n  Example samples (guidance_fragile):")
    for s in fragile[:3]:
        print(f"    doc_id={s['doc_id']} | {s['question_type']}")
        print(f"      Q: {s['question'][:80]}...")
        print(f"      GT: {s['ground_truth']} | g0: {s['pred_g0']} | g+: {s['pred_gplus']} | g-: {s['pred_gminus']}")

    print(f"\n  Example samples (language_sensitive):")
    for s in sensitive[:3]:
        print(f"    doc_id={s['doc_id']} | {s['question_type']}")
        print(f"      Q: {s['question'][:80]}...")
        print(f"      GT: {s['ground_truth']} | g0: {s['pred_g0']} | g+: {s['pred_gplus']} | g-: {s['pred_gminus']}")

    return {
        "guidance_fragile_count": len(fragile),
        "language_sensitive_count": len(sensitive),
        "total_hurts": len(hurts),
        "by_question_type": {
            qt: {
                "fragile": sum(1 for s in fragile if s["question_type"] == qt),
                "sensitive": sum(1 for s in sensitive if s["question_type"] == qt),
            }
            for qt in qtypes
        },
    }


# Analysis 4: Summary

def analysis_summary(classified):
    """Print high-level summary statistics."""
    total = len(classified)
    modes = Counter(s["failure_mode"] for s in classified)

    print("\n" + "=" * 75)
    print("  Analysis 4: Summary")
    print("=" * 75)

    robust = modes.get("robust", 0)
    override = modes.get("evidence_override", 0)
    halluc = modes.get("relational_hallucination", 0)
    fragile = modes.get("guidance_fragile", 0)
    sensitive = modes.get("language_sensitive", 0)
    all_fail = modes.get("all_fail", 0)

    print(f"""
  Visually grounded (robust):            {robust:>5} ({robust/total*100:.1f}%)
  Language-vulnerable:
    Evidence Override:                   {override:>5} ({override/total*100:.1f}%)
    Relational Hallucination:            {halluc:>5} ({halluc/total*100:.1f}%)
  Guidance-harmful:
    Guidance Fragile (g+✗ g-✓):          {fragile:>5} ({fragile/total*100:.1f}%)
    Language Sensitive (g+✗ g-✗):        {sensitive:>5} ({sensitive/total*100:.1f}%)
  Fundamentally hard:
    All Fail:                            {all_fail:>5} ({all_fail/total*100:.1f}%)

  Key ratios:
    Visual grounding rate:               {robust/total*100:.1f}%
    Language vulnerability rate:         {(override+halluc)/total*100:.1f}%
    Guidance harm rate:                  {(fragile+sensitive)/total*100:.1f}%
    Unsolvable rate:                     {all_fail/total*100:.1f}%
    """)


def main():
    parser = argparse.ArgumentParser(description="Comprehensive failure analysis")
    parser.add_argument("--g0", required=True, help="Path to g0 results JSON")
    parser.add_argument("--gplus", required=True, help="Path to g+ results JSON")
    parser.add_argument("--gminus", required=True, help="Path to g- results JSON")
    parser.add_argument("--output", default="analysis_results", help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    print("Loading samples...")
    g0 = load_samples(args.g0)
    gplus = load_samples(args.gplus)
    gminus = load_samples(args.gminus)

    print("Classifying samples...")
    classified = classify_samples(g0, gplus, gminus)
    print(f"Classified {len(classified)} samples\n")

    # Run all analyses
    taxonomy = analysis_taxonomy(classified)
    drilldown = analysis_eor_drilldown(classified)
    hurts = analysis_guidance_hurts(classified)
    analysis_summary(classified)

    # Save results
    all_results = {
        "taxonomy": taxonomy,
        "eor_drilldown": drilldown,
        "guidance_hurts": hurts,
        "per_sample": classified,
    }

    output_file = os.path.join(args.output, "failure_analysis.json")
    with open(output_file, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nAll results saved to {output_file}")


if __name__ == "__main__":
    main()
