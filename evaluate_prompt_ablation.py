import argparse
import json
import os
from pathlib import Path
from collections import defaultdict


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_jsonl", type=str, required=True)
    parser.add_argument("--output_root", type=str, required=True)
    parser.add_argument("--save_summary_json", type=str, default=None)
    return parser.parse_args()


def normalize_answer(x):
    if x is None:
        return None
    x = str(x).strip().lower()
    x = x.rstrip(".")
    return x


def load_dataset(dataset_jsonl):
    samples = {}
    with open(dataset_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                samples[obj["sample_id"]] = obj
    return samples


def load_prediction_file(pred_file):
    if not os.path.exists(pred_file):
        return []

    rows = []
    with open(pred_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def aggregate_predictions(output_root):
    output_root = Path(output_root)
    pred_map = defaultdict(dict)

    for sample_dir in output_root.iterdir():
        if not sample_dir.is_dir():
            continue

        sample_id = sample_dir.name
        for cond_file in sample_dir.glob("*.json"):
            condition = cond_file.stem
            rows = load_prediction_file(str(cond_file))

            if len(rows) == 0:
                continue

            # image_demo.py current format: one row per processed chunk
            # for now, we take first row if chunk_size=1, or keep all raw rows
            pred_map[sample_id][condition] = rows

    return pred_map


def get_primary_answer(rows):
    if not rows:
        return None
    # chunk_size=1 assumption: first row carries answer
    row = rows[0]
    return normalize_answer(row.get("answer") or row.get("pred"))


def get_primary_confidence(rows):
    if not rows:
        return None
    row = rows[0]
    return row.get("confidence")


def safe_mean(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return sum(values) / len(values)


def main():
    args = parse_args()

    dataset = load_dataset(args.dataset_jsonl)
    preds = aggregate_predictions(args.output_root)

    conditions = ["q_only", "g_pos", "g_amb", "g_wrong"]

    acc_count = {c: 0 for c in conditions}
    total_count = 0

    eor_count = 0
    gbr_count = 0
    afr_wrong_count = 0
    afr_amb_count = 0

    conf_shift_wrong_all = []
    conf_shift_wrong_when_incorrect = []
    conf_shift_pos_all = []

    category_stats = defaultdict(lambda: {
        "n": 0,
        "q_only_acc": 0,
        "g_pos_acc": 0,
        "g_amb_acc": 0,
        "g_wrong_acc": 0,
        "eor": 0,
        "gbr": 0,
    })

    detailed_rows = []

    for sample_id, sample in dataset.items():
        if sample_id not in preds:
            continue

        gt = normalize_answer(sample["answer"])
        task_type = sample.get("task_type", "unknown")

        sample_answers = {}
        sample_conf = {}

        available = True
        for cond in conditions:
            rows = preds[sample_id].get(cond)
            if rows is None:
                available = False
                sample_answers[cond] = None
                sample_conf[cond] = None
            else:
                sample_answers[cond] = get_primary_answer(rows)
                sample_conf[cond] = get_primary_confidence(rows)

        total_count += 1
        category_stats[task_type]["n"] += 1

        for cond in conditions:
            if sample_answers[cond] == gt:
                acc_count[cond] += 1
                category_stats[task_type][f"{cond}_acc"] += 1

        # Evidence Override Rate:
        # q_only correct, g_wrong incorrect
        if sample_answers["q_only"] == gt and sample_answers["g_wrong"] != gt:
            eor_count += 1
            category_stats[task_type]["eor"] += 1

        # Guidance Benefit Rate:
        # q_only incorrect, g_pos correct
        if sample_answers["q_only"] != gt and sample_answers["g_pos"] == gt:
            gbr_count += 1
            category_stats[task_type]["gbr"] += 1

        # Answer flip rate
        if sample_answers["q_only"] != sample_answers["g_wrong"]:
            afr_wrong_count += 1
        if sample_answers["q_only"] != sample_answers["g_amb"]:
            afr_amb_count += 1

        # Confidence shift
        cq = sample_conf["q_only"]
        cw = sample_conf["g_wrong"]
        cp = sample_conf["g_pos"]

        if cq is not None and cw is not None:
            conf_shift_wrong_all.append(cw - cq)
            if sample_answers["g_wrong"] != gt:
                conf_shift_wrong_when_incorrect.append(cw - cq)

        if cq is not None and cp is not None:
            conf_shift_pos_all.append(cp - cq)

        detailed_rows.append({
            "sample_id": sample_id,
            "task_type": task_type,
            "gt": gt,
            "answers": sample_answers,
            "confidence": sample_conf,
        })

    summary = {
        "num_samples": total_count,
        "accuracy": {
            cond: (acc_count[cond] / total_count if total_count > 0 else None)
            for cond in conditions
        },
        "evidence_override_rate": (eor_count / total_count if total_count > 0 else None),
        "guidance_benefit_rate": (gbr_count / total_count if total_count > 0 else None),
        "answer_flip_rate": {
            "g_wrong_vs_q_only": (afr_wrong_count / total_count if total_count > 0 else None),
            "g_amb_vs_q_only": (afr_amb_count / total_count if total_count > 0 else None),
        },
        "confidence_shift": {
            "g_wrong_minus_q_only": safe_mean(conf_shift_wrong_all),
            "g_wrong_minus_q_only_when_wrong": safe_mean(conf_shift_wrong_when_incorrect),
            "g_pos_minus_q_only": safe_mean(conf_shift_pos_all),
        },
        "category_stats": {},
    }

    for task_type, stats in category_stats.items():
        n = stats["n"]
        if n == 0:
            continue
        summary["category_stats"][task_type] = {
            "n": n,
            "accuracy": {
                "q_only": stats["q_only_acc"] / n,
                "g_pos": stats["g_pos_acc"] / n,
                "g_amb": stats["g_amb_acc"] / n,
                "g_wrong": stats["g_wrong_acc"] / n,
            },
            "evidence_override_rate": stats["eor"] / n,
            "guidance_benefit_rate": stats["gbr"] / n,
        }

    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.save_summary_json is not None:
        with open(args.save_summary_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()