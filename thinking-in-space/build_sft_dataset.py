"""
Build failure-aware SFT dataset from guided evaluation logs.

Strategy per failure mode:
  - evidence_override      (g0✓ g+✓ g-✗): inject g- guidance, target = correct answer
       → Teach the model to ignore misleading language and trust visual evidence
  - relational_hallucination (g0✗ g+✓ g-✗): no guidance (g0), target = correct answer
       → Reduce language dependency; strengthen visual reasoning
  - all_fail               (g0✗ g+✗ g-✗): inject g+ guidance, target = correct answer
       → Bootstrap spatial reasoning with language scaffolding
  - guidance_fragile       (g0✓ g+✗ g-✓): inject g+ guidance, target = correct answer
       → Build tolerance to language injection (learn correct behavior under g+)
  - language_sensitive     (g0✓ g+✗ g-✗): inject g+ guidance, target = correct answer
       → Same as above
  - (Skipped) robust, baseline_weak, gminus_lucky — already correct or low-quality

Output JSON conforms to the LLaVA conversation format:
  {
    "id":     "sample_<doc_id>",
    "video":  "ScanNet/videos/val/scene0568_00.mp4",
    "conversations": [
      {"from": "human", "value": "<video>\n<prompt>"},
      {"from": "gpt",   "value": "<answer>"}
    ]
  }

Usage:
    python build_sft_dataset.py \
        --g0        logs/.../vstibench_guided.json \
        --gplus     logs/.../vstibench_guided.json \
        --gminus    logs/.../vstibench_guided.json \
        --guidance  guidance_data/vstibench_guidance.json \
        --output    data/sft_failure_aware/train.json \
        [--balance]
"""

import argparse
import hashlib
import json
import os
import random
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

# Maps each failure mode to the guidance condition used during training.
# None = skip this mode entirely.
TRAINING_STRATEGY_DEFAULT = {
    "robust":                   None,        # already correct — anchor candidate (see --include_anchors)
    "evidence_override":        "gminus",    # inject misleading guidance, teach to ignore
    "guidance_fragile":         "gplus",     # inject correct guidance, teach tolerance
    "language_sensitive":       "gplus",     # inject correct guidance, teach tolerance
    "baseline_weak":            None,        # optional anchor (see --include_anchors)
    "relational_hallucination": "g0",        # remove guidance, teach visual reasoning
    "gminus_lucky":             None,        # likely random correctness
    "all_fail":                 "gplus",     # scaffold with correct guidance
}


# ── Helpers ────────────────────────────────────────────────────────────────

def make_sample_id(doc):
    raw = f"{doc['video_path']}_{doc['question']}"
    return hashlib.md5(raw.encode()).hexdigest()[:12]


def load_logs(path):
    """Load eval logs keyed by doc_id, with full doc kept intact."""
    with open(path, "r") as f:
        data = json.load(f)
    samples = {}
    for entry in data["logs"]:
        samples[entry["doc_id"]] = entry["doc"]
    return samples


def load_guidance(path):
    if not path or not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        data = json.load(f)
    return {item["sample_id"]: item for item in data}


def is_correct(doc):
    qtype = doc["question_type"]
    if qtype in MCA_QUESTION_TYPES:
        return doc.get("accuracy", 0.0) == 1.0
    elif qtype in NA_QUESTION_TYPES:
        return doc.get("MRA:.5:.95:.05", 0.0) >= NA_CORRECT_THRESHOLD
    return False


def classify(doc_id, g0, gplus, gminus):
    if doc_id not in g0 or doc_id not in gplus or doc_id not in gminus:
        return None
    key = (is_correct(g0[doc_id]), is_correct(gplus[doc_id]), is_correct(gminus[doc_id]))
    return FAILURE_MODES[key]


def build_prompt(doc, guidance_text):
    """Reconstruct the exact prompt string used during evaluation."""
    question = doc["question"]
    pre_prompt = "These are frames of a video."

    guidance_block = f"\nHint: {guidance_text}\n" if guidance_text else "\n"

    if doc["question_type"] in NA_QUESTION_TYPES:
        post_prompt = "Please answer the question using a single word or phrase."
        return pre_prompt + "\n" + question + guidance_block + post_prompt
    else:  # MCA
        options = "Options:\n" + "\n".join(doc["options"])
        post_prompt = "Answer with the option's letter from the given choices directly."
        return "\n".join([pre_prompt, question + guidance_block, options, post_prompt])


def build_target(doc):
    """Correct answer string (letter for MCA, numeric string for NA)."""
    qtype = doc["question_type"]
    if qtype in MCA_QUESTION_TYPES:
        # mc_answer is the correct option letter (e.g. "A")
        return doc["mc_answer"]
    elif qtype in NA_QUESTION_TYPES:
        # ground_truth is the reference number
        gt = doc["ground_truth"]
        # Store as a plain number string
        try:
            f = float(gt)
            # Print without trailing zeros
            if f == int(f):
                return str(int(f))
            return f"{f:.2f}"
        except (ValueError, TypeError):
            return str(gt)
    return ""


def get_guidance_text(doc, mode, guidance_map):
    """Return guidance text for given mode, or empty string."""
    if mode == "g0":
        return ""
    sample_id = make_sample_id(doc)
    entry = guidance_map.get(sample_id)
    if entry is None:
        return ""
    if mode == "gplus":
        return entry.get("guidance_positive", "")
    if mode == "gminus":
        return entry.get("guidance_negative", "")
    return ""


# ── Main ───────────────────────────────────────────────────────────────────

def stratified_split(common_ids, g0, ratio, seed):
    """Split doc_ids into train/test pools with stratification by question_type.
    Each task contributes ratio fraction to train pool, the rest to test."""
    rng = random.Random(seed)
    by_qtype = defaultdict(list)
    for did in sorted(common_ids):
        qtype = g0[did]["question_type"]
        by_qtype[qtype].append(did)

    train_ids, test_ids = [], []
    for qtype, ids in by_qtype.items():
        rng.shuffle(ids)
        cut = int(len(ids) * ratio)
        train_ids.extend(ids[:cut])
        test_ids.extend(ids[cut:])
    return set(train_ids), set(test_ids)


def build_dataset(g0, gplus, gminus, guidance_map, balance=False,
                   include_anchors=False, anchor_count=0,
                   stratify_anchors=False,
                   train_split_ratio=1.0, seed=42):
    random.seed(seed)

    # Build the actual training strategy by optionally adding anchor modes.
    strategy = dict(TRAINING_STRATEGY_DEFAULT)
    if include_anchors:
        # Use g0 prompt with correct answer for held-out groups —
        # teaches the model to keep doing what it already does well.
        strategy["robust"] = "g0"
        strategy["baseline_weak"] = "g0"

    common_ids = set(g0) & set(gplus) & set(gminus)

    # ── Stratified train/test split BEFORE failure classification ──
    # This is the proper fix for the train/test leakage in the previous setup:
    # only train_pool samples are ever used to derive training data, so the
    # test_pool is guaranteed to be unseen during SFT.
    if train_split_ratio < 1.0:
        train_pool, test_pool = stratified_split(common_ids, g0, train_split_ratio, seed)
        print(f"  Train/test split (stratified by qtype, ratio={train_split_ratio}): "
              f"train={len(train_pool)}, test={len(test_pool)}")
    else:
        train_pool, test_pool = common_ids, set()

    # Group doc_ids by failure mode — only over the train pool
    by_mode = defaultdict(list)
    for did in sorted(train_pool):
        mode = classify(did, g0, gplus, gminus)
        if mode is None:
            continue
        by_mode[mode].append(did)

    # Anchor subsampling
    if include_anchors and anchor_count:
        if stratify_anchors:
            # Stratified sampling by question_type — protects under-represented
            # tasks (especially numerical ones like camera_displacement,
            # camera_obj_abs_dist) from catastrophic forgetting.
            by_qtype = defaultdict(list)
            for did in by_mode["robust"]:
                qtype = g0[did]["question_type"]
                by_qtype[qtype].append(did)

            num_qtypes = len(by_qtype)
            per_qtype_target = max(1, anchor_count // num_qtypes)
            sampled = []
            for qtype, ids in by_qtype.items():
                random.shuffle(ids)
                # If a task has fewer samples than target, take all and oversample
                if len(ids) >= per_qtype_target:
                    sampled.extend(ids[:per_qtype_target])
                else:
                    sampled.extend(ids)
                    sampled.extend(random.choices(ids, k=per_qtype_target - len(ids)))
            by_mode["robust"] = sampled
            print(f"  Stratified anchor sampling: {per_qtype_target}/qtype × {num_qtypes} qtypes = {len(sampled)}")
        elif len(by_mode["robust"]) > anchor_count:
            random.shuffle(by_mode["robust"])
            by_mode["robust"] = by_mode["robust"][:anchor_count]

    # Optionally upsample minority modes to the max used-mode size
    used_modes = [m for m, cond in strategy.items() if cond is not None]
    if balance:
        max_size = max(len(by_mode[m]) for m in used_modes if by_mode[m])
        for m in used_modes:
            ids = by_mode[m]
            if 0 < len(ids) < max_size:
                extra = random.choices(ids, k=max_size - len(ids))
                by_mode[m] = ids + extra

    # Build conversation entries
    entries = []
    mode_counts = Counter()
    skipped_no_guidance = 0

    for mode, guidance_mode in strategy.items():
        if guidance_mode is None:
            continue

        for did in by_mode[mode]:
            # Use the g0 doc as the "canonical" document (question/options are identical across conditions)
            doc = g0[did]
            guidance_text = get_guidance_text(doc, guidance_mode, guidance_map)

            # Skip if guidance is required but not available
            if guidance_mode != "g0" and not guidance_text:
                skipped_no_guidance += 1
                continue

            prompt = build_prompt(doc, guidance_text)
            target = build_target(doc)

            if not target:
                continue

            entry = {
                "id": f"sft_{mode}_{did}",
                "video": doc["video_path"],
                "conversations": [
                    {"from": "human", "value": f"<video>\n{prompt}"},
                    {"from": "gpt",   "value": target},
                ],
                "metadata": {
                    "failure_mode": mode,
                    "guidance_mode": guidance_mode,
                    "question_type": doc["question_type"],
                    "doc_id": did,
                },
            }
            entries.append(entry)
            mode_counts[mode] += 1

    random.shuffle(entries)

    stats = {
        "total": len(entries),
        "by_mode": dict(mode_counts),
        "skipped_no_guidance": skipped_no_guidance,
        "balanced": balance,
        "train_split_ratio": train_split_ratio,
        "train_pool_size": len(train_pool),
        "test_pool_size": len(test_pool),
    }
    return entries, stats, sorted(test_pool)


def main():
    parser = argparse.ArgumentParser(description="Build failure-aware SFT dataset")
    parser.add_argument("--g0", required=True)
    parser.add_argument("--gplus", required=True)
    parser.add_argument("--gminus", required=True)
    parser.add_argument("--guidance", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--balance", action="store_true",
                        help="Upsample minority failure modes for balanced training")
    parser.add_argument("--include_anchors", action="store_true",
                        help="Include robust + baseline_weak samples as anchors (g0 prompt + correct answer)")
    parser.add_argument("--anchor_count", type=int, default=1500,
                        help="Maximum number of robust anchor samples to include (only with --include_anchors)")
    parser.add_argument("--stratify_anchors", action="store_true",
                        help="Sample anchors stratified by question_type (protects numerical tasks)")
    parser.add_argument("--train_split_ratio", type=float, default=0.8,
                        help="Fraction of samples to put in train pool (rest become held-out test). "
                             "Set to 1.0 to disable splitting (legacy behavior).")
    parser.add_argument("--test_ids_output", type=str, default=None,
                        help="Path to save the held-out test doc_ids JSON (default: <output>_test_ids.json)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("Loading logs...")
    g0 = load_logs(args.g0)
    gplus = load_logs(args.gplus)
    gminus = load_logs(args.gminus)
    guidance_map = load_guidance(args.guidance)

    print(f"Loaded: g0={len(g0)}, g+={len(gplus)}, g-={len(gminus)}, "
          f"guidance entries={len(guidance_map)}")

    print("\nBuilding dataset...")
    entries, stats, test_ids = build_dataset(
        g0, gplus, gminus, guidance_map,
        balance=args.balance,
        include_anchors=args.include_anchors,
        anchor_count=args.anchor_count,
        stratify_anchors=args.stratify_anchors,
        train_split_ratio=args.train_split_ratio,
        seed=args.seed,
    )

    # Write output
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(entries, f, indent=2, ensure_ascii=False)

    # Write stats next to output
    stats_path = args.output.replace(".json", "_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    # Write held-out test doc_ids (clean evaluation set, never seen during training)
    test_ids_path = args.test_ids_output or args.output.replace(".json", "_test_ids.json")
    with open(test_ids_path, "w") as f:
        json.dump({"test_doc_ids": test_ids,
                   "n_test": len(test_ids),
                   "train_split_ratio": stats["train_split_ratio"]}, f, indent=2)

    print("\n" + "=" * 60)
    print("  SFT Dataset Construction Complete")
    print("=" * 60)
    print(f"Total training samples: {stats['total']}")
    print(f"Train pool (failure-classifiable): {stats['train_pool_size']}")
    print(f"Held-out test pool: {stats['test_pool_size']}")
    print("By failure mode:")
    for m, c in stats["by_mode"].items():
        print(f"  {m:<28} {c:>6}")
    if stats["skipped_no_guidance"]:
        print(f"Skipped (missing guidance): {stats['skipped_no_guidance']}")
    print(f"Balanced: {stats['balanced']}")
    print(f"\nSaved to:    {args.output}")
    print(f"Stats:       {stats_path}")
    print(f"Test doc_ids: {test_ids_path}")

    # Print one example for sanity check
    if entries:
        print("\n" + "-" * 60)
        print("  Example sample:")
        print("-" * 60)
        print(json.dumps(entries[0], indent=2, ensure_ascii=False)[:800])


if __name__ == "__main__":
    main()
