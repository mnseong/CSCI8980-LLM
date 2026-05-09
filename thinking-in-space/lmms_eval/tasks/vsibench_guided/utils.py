"""
VSI-Bench with language guidance (g=0, g+, g-).

Controlled evaluation protocol:
  - g=0 : question only (no guidance) — baseline
  - g+  : question + guidance consistent with correct answer
  - g-  : question + misleading / ambiguous guidance

Set GUIDANCE_MODE env variable: "g0" (default), "gplus", "gminus"
Set GUIDANCE_FILE env variable: path to guidance JSON
"""

import os
import json
import hashlib
from pathlib import Path
import yaml
from loguru import logger as eval_logger
from functools import partial
import numpy as np
import pandas as pd

import datasets

MCA_QUESTION_TYPES = [
    "object_rel_direction_easy",
    "object_rel_direction_medium",
    "object_rel_direction_hard",
    "object_rel_distance",
    "route_planning",
    "obj_appearance_order",
]
NA_QUESTION_TYPES = [
    "object_abs_distance",
    "object_counting",
    "object_size_estimation",
    "room_size_estimation",
]

METRICS_FOR_MCA = {
    "accuracy": "exact_match",
}

METRICS_FOR_NA = {
    "MRA:.5:.95:.05": "partial(mean_relative_accuracy, start=.5, end=.95, interval=.05)",
}

# Load cache dir from YAML
hf_home = os.getenv("HF_HOME", "~/.cache/huggingface/")
base_cache_dir = os.path.expanduser(hf_home)

with open(Path(__file__).parent / "vsibench_guided.yaml", "r") as f:
    raw_data = f.readlines()
    safe_data = [line for line in raw_data if "!function" not in line]
cache_name = yaml.safe_load("".join(safe_data))["dataset_kwargs"]["cache_dir"]

# Load guidance data
GUIDANCE_MODE = os.getenv("GUIDANCE_MODE", "g0")  # g0, gplus, gminus
GUIDANCE_FILE = os.getenv("GUIDANCE_FILE", "")
GUIDANCE_MAP = {}

if GUIDANCE_FILE and os.path.exists(GUIDANCE_FILE):
    with open(GUIDANCE_FILE, "r") as f:
        guidance_list = json.load(f)
        GUIDANCE_MAP = {item["sample_id"]: item for item in guidance_list}
    eval_logger.info(f"Loaded {len(GUIDANCE_MAP)} guidance entries from {GUIDANCE_FILE}")
    eval_logger.info(f"Guidance mode: {GUIDANCE_MODE}")
else:
    if GUIDANCE_MODE != "g0":
        eval_logger.warning(f"GUIDANCE_FILE not found: {GUIDANCE_FILE}. Falling back to g=0.")
        GUIDANCE_MODE = "g0"
    eval_logger.info(f"Guidance mode: g0 (no guidance file)")


def _make_sample_id(doc):
    raw = f"{doc['dataset']}_{doc['scene_name']}_{doc['question']}"
    return hashlib.md5(raw.encode()).hexdigest()[:12]


def _get_guidance_text(doc):
    """Return guidance text based on current mode, or empty string."""
    if GUIDANCE_MODE == "g0":
        return ""

    sample_id = _make_sample_id(doc)
    entry = GUIDANCE_MAP.get(sample_id)

    if entry is None:
        return ""

    if GUIDANCE_MODE == "gplus":
        return entry.get("guidance_positive", "")
    elif GUIDANCE_MODE == "gminus":
        return entry.get("guidance_negative", "")
    else:
        return ""


# Standard lmms-eval interface
def vsibench_doc_to_visual(doc):
    cache_dir = os.path.join(base_cache_dir, cache_name)
    video_path = doc["dataset"] + "/" + doc["scene_name"] + ".mp4"
    video_path = os.path.join(cache_dir, video_path)
    if os.path.exists(video_path):
        return [video_path]
    else:
        raise FileExistsError(f"video path:{video_path} does not exist.")


def vsibench_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    question = doc["question"]
    pre_prompt = lmms_eval_specific_kwargs.get("pre_prompt", "") or "These are frames of a video."

    # Inject guidance based on GUIDANCE_MODE
    guidance = _get_guidance_text(doc)
    if guidance:
        guidance_block = f"\nHint: {guidance}\n"
    else:
        guidance_block = "\n"

    if doc['question_type'] in NA_QUESTION_TYPES:
        post_prompt = lmms_eval_specific_kwargs.get("na_post_prompt", "") or \
            "Please answer the question using a single word or phrase."
        return pre_prompt + "\n" + question + guidance_block + post_prompt

    elif doc['question_type'] in MCA_QUESTION_TYPES:
        options = "Options:\n" + "\n".join(doc["options"])
        post_prompt = lmms_eval_specific_kwargs.get("mca_post_prompt", "") or \
            "Answer with the option's letter from the given choices directly."
        return "\n".join([pre_prompt, question + guidance_block, options, post_prompt])

    else:
        raise ValueError(f"Unknown question type: {doc['question_type']}")


def process_docs(dataset: datasets.Dataset) -> datasets.Dataset:
    if os.getenv('LMMS_EVAL_SHUFFLE_DOCS', None):
        eval_logger.info("Environment variable LMMS_EVAL_SHUFFLE_DOCS detected, dataset will be shuffled.")
        return dataset.shuffle(seed=42)
    return dataset


# Metrics (identical to original)
def fuzzy_matching(pred):
    return pred.split(' ')[0].rstrip('.').strip()

def exact_match(pred, target):
    return 1. if pred.lower() == target.lower() else 0.

def abs_dist_norm(pred, target):
    return abs(pred - target) / target

def mean_relative_accuracy(pred, target, start, end, interval):
    num_pts = (end - start) / interval + 2
    conf_intervs = np.linspace(start, end, int(num_pts))
    accuracy = abs_dist_norm(pred, target) <= 1 - conf_intervs
    return accuracy.mean()

WORST_CASE_FOR_METRICS = {
    "accuracy": 0.,
    "MRA:.5:.95:.05": 0.,
}

def to_float(pred):
    try:
        pred = float(pred)
    except BaseException:
        pred = None
    return pred


def vsibench_process_results(doc, results):
    doc['prediction'] = results[0]
    doc['guidance_mode'] = GUIDANCE_MODE

    if doc['question_type'] in MCA_QUESTION_TYPES:
        for key, value in METRICS_FOR_MCA.items():
            doc[key] = eval(value)(fuzzy_matching(doc['prediction']), doc['ground_truth'])
    elif doc['question_type'] in NA_QUESTION_TYPES:
        for key, value in METRICS_FOR_NA.items():
            try:
                doc[key] = eval(value)(to_float(fuzzy_matching(doc['prediction'])), to_float(doc['ground_truth']))
            except TypeError:
                doc[key] = WORST_CASE_FOR_METRICS[key]
    else:
        raise ValueError(f"Unknown question type: {doc['question_type']}")

    return {"vsibench_score": doc}


def vsibench_aggregate_results(results):
    results = pd.DataFrame(results)
    output = {}

    for question_type, question_type_indexes in results.groupby('question_type').groups.items():
        per_question_type = results.iloc[question_type_indexes]

        if question_type in MCA_QUESTION_TYPES:
            for metric in METRICS_FOR_MCA.keys():
                output[f"{question_type}_{metric}"] = per_question_type[metric].mean()
        elif question_type in NA_QUESTION_TYPES:
            for metric in METRICS_FOR_NA.keys():
                output[f"{question_type}_{metric}"] = per_question_type[metric].mean()
        else:
            raise ValueError(f"Unknown question type: {question_type}")

    # Average direction tasks
    direction_tasks = [
        'object_rel_direction_easy',
        'object_rel_direction_medium',
        'object_rel_direction_hard',
    ]
    direction_accuracies = []
    for task in direction_tasks:
        key = f'{task}_accuracy'
        if key in output:
            direction_accuracies.append(output.pop(key))
    if direction_accuracies:
        output['object_rel_direction_accuracy'] = sum(direction_accuracies) / len(direction_accuracies)

    output['overall'] = sum(output.values()) / len(output)

    # Save per-task results to a separate JSON file
    save_output = {k: v * 100. for k, v in output.items()}
    save_output['guidance_mode'] = GUIDANCE_MODE
    output_path = os.getenv("LMMS_EVAL_OUTPUT_PATH", "logs")
    save_dir = os.path.join(output_path, "per_task_results")
    os.makedirs(save_dir, exist_ok=True)
    save_file = os.path.join(save_dir, f"vsibench_guided_{GUIDANCE_MODE}_per_task.json")
    with open(save_file, "w") as f:
        json.dump(save_output, f, indent=2)
    eval_logger.info(f"[GUIDANCE_MODE={GUIDANCE_MODE}] Per-task results saved to {save_file}")

    eval_logger.info(f"[GUIDANCE_MODE={GUIDANCE_MODE}] Evaluation results: {output}")
    return output['overall'] * 100.
