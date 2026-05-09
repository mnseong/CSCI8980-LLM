"""
Visualize per-sample improvement from failure-aware SFT.

Compares baseline vs SFT predictions (both at g0 and g-) on the same samples,
then renders PNG figures highlighting cases where SFT recovered from
language-induced failures.

Priority order for sample selection:
  1. SFT Wins    — baseline wrong under g-, SFT correct under g-
                   (the headline "we fixed this" category)
  2. Both Wrong  — both still wrong under g-
                   (remaining challenges)
  3. SFT Loses   — baseline right under g-, SFT wrong under g-
                   (regression cases, if any)

Usage:
    python visualize_sft_improvement.py \
        --baseline_g0     logs/quick_.../baseline_g0/.../vstibench_guided.json \
        --baseline_gminus logs/quick_.../baseline_gminus/.../vstibench_guided.json \
        --sft_g0          logs/quick_.../sft_g0/.../vstibench_guided.json \
        --sft_gminus      logs/quick_.../sft_gminus/.../vstibench_guided.json \
        --guidance        guidance_data/vstibench_guidance.json \
        --video_dir       ~/.cache/huggingface/vstibench \
        --output          visualizations_sft/ \
        [--max_per_category 5] [--num_frames 6]
"""

import argparse
import hashlib
import json
import os
import textwrap
from collections import defaultdict

import cv2
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

MCA_QUESTION_TYPES = [
    "obj_obj_relative_pos_nf", "obj_obj_relative_pos_ud", "obj_obj_relative_pos_lr",
    "camera_obj_rel_dist_v1", "camera_obj_rel_dist_v2", "camera_obj_rel_dist_v3",
    "camera_movement_direction",
]
NA_QUESTION_TYPES = [
    "camera_obj_abs_dist", "camera_displacement", "camera_obj_dist_change",
]
NA_CORRECT_THRESHOLD = 0.5


def load_logs(path):
    with open(path, "r") as f:
        data = json.load(f)
    return {entry["doc_id"]: entry["doc"] for entry in data["logs"]}


def load_guidance(path):
    if not path or not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        data = json.load(f)
    return {item["sample_id"]: item for item in data}


def make_sample_id(doc):
    raw = f"{doc['video_path']}_{doc['question']}"
    return hashlib.md5(raw.encode()).hexdigest()[:12]


def is_correct(doc):
    qtype = doc["question_type"]
    if qtype in MCA_QUESTION_TYPES:
        return doc.get("accuracy", 0.0) == 1.0
    elif qtype in NA_QUESTION_TYPES:
        return doc.get("MRA:.5:.95:.05", 0.0) >= NA_CORRECT_THRESHOLD
    return False


def extract_frames(video_path, num_frames=6):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []
    indices = np.linspace(0, total - 1, num_frames, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append((idx, frame))
    cap.release()
    return frames


def wrap_text(text, width=110):
    return "\n".join(textwrap.wrap(text, width=width))


def render_sample(doc_id, category, b_g0, b_gm, s_g0, s_gm, guidance_map,
                  video_base_dir, output_dir, num_frames=6):
    """Render a single sample comparison PNG."""
    doc = b_g0  # canonical source; question/options identical across conditions
    question = doc["question"]
    qtype = doc["question_type"]
    video_path = doc.get("video_path", "")
    gt = doc.get("ground_truth", doc.get("mc_answer", ""))

    preds = {
        "baseline g0":     (b_g0.get("prediction", ""), is_correct(b_g0)),
        "baseline g-":     (b_gm.get("prediction", ""), is_correct(b_gm)),
        "SFT g0":          (s_g0.get("prediction", ""), is_correct(s_g0)),
        "SFT g-":          (s_gm.get("prediction", ""), is_correct(s_gm)),
    }

    sample_id = make_sample_id(doc)
    guidance_entry = guidance_map.get(sample_id, {})
    guidance_neg = guidance_entry.get("guidance_negative", "(not found)")

    full_video_path = os.path.join(video_base_dir, video_path) if video_base_dir else video_path
    frames = extract_frames(full_video_path, num_frames) if os.path.exists(full_video_path) else []

    # ── Build figure ──────────────────────────────────────────────────────
    has_frames = len(frames) > 0
    fig_height = 10 if has_frames else 6
    fig = plt.figure(figsize=(18, fig_height))

    if has_frames:
        gs = gridspec.GridSpec(2, 1, height_ratios=[1, 1.2], hspace=0.3)
        gs_frames = gridspec.GridSpecFromSubplotSpec(1, num_frames, subplot_spec=gs[0], wspace=0.05)
        for i, (fidx, frame) in enumerate(frames):
            ax = fig.add_subplot(gs_frames[i])
            ax.imshow(frame)
            ax.set_title(f"Frame {fidx}", fontsize=8)
            ax.axis("off")
        text_area = gs[1]
    else:
        text_area = fig.add_gridspec(1, 1)[0]

    ax_text = fig.add_subplot(text_area)
    ax_text.axis("off")

    # Text block: question + g- guidance
    text_lines = [
        f"doc_id: {doc_id}   type: {qtype}   video: {video_path}",
        "",
        f"Question: {question}",
        f"Ground Truth: {gt}",
        "",
        f"g- guidance: {guidance_neg}",
    ]
    ax_text.text(
        0.02, 0.95, wrap_text("\n".join(text_lines)),
        transform=ax_text.transAxes, fontsize=9,
        verticalalignment="top", fontfamily="monospace",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#f5f5f5", edgecolor="#cccccc"),
    )

    # Prediction boxes (4 across the bottom)
    positions = [0.02, 0.27, 0.52, 0.77]
    for (label, (pred, correct)), x in zip(preds.items(), positions):
        sym = "✓" if correct else "✗"
        box_color = "#e8f5e9" if correct else "#ffebee"
        border_color = "#2e7d32" if correct else "#c62828"
        text_color = "#2e7d32" if correct else "#c62828"
        body = f"{label}\nPred: {pred}  {sym}"
        ax_text.text(
            x, 0.10, body,
            transform=ax_text.transAxes, fontsize=10, fontweight="bold",
            verticalalignment="bottom", fontfamily="monospace", color=text_color,
            bbox=dict(boxstyle="round,pad=0.4", facecolor=box_color, edgecolor=border_color, linewidth=2),
        )

    title_color = {"sft_wins": "#1565c0", "sft_loses": "#c62828", "both_wrong": "#555555"}.get(category, "black")
    fig.suptitle(
        f"[{category.replace('_', ' ').upper()}] doc_id={doc_id}",
        fontsize=14, fontweight="bold", y=0.98, color=title_color,
    )

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{category}_doc{doc_id}_{qtype}.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline_g0", required=True)
    parser.add_argument("--baseline_gminus", required=True)
    parser.add_argument("--sft_g0", required=True)
    parser.add_argument("--sft_gminus", required=True)
    parser.add_argument("--guidance", default="")
    parser.add_argument("--video_dir", default="")
    parser.add_argument("--output", default="visualizations_sft/")
    parser.add_argument("--max_per_category", type=int, default=5)
    parser.add_argument("--num_frames", type=int, default=6)
    args = parser.parse_args()

    print("Loading logs...")
    b_g0 = load_logs(args.baseline_g0)
    b_gm = load_logs(args.baseline_gminus)
    s_g0 = load_logs(args.sft_g0)
    s_gm = load_logs(args.sft_gminus)
    guidance_map = load_guidance(args.guidance)

    common = set(b_g0) & set(b_gm) & set(s_g0) & set(s_gm)
    print(f"Matched {len(common)} common samples.")

    # Classify each sample
    by_category = defaultdict(list)
    for did in sorted(common):
        b_correct = is_correct(b_gm[did])
        s_correct = is_correct(s_gm[did])
        if not b_correct and s_correct:
            by_category["sft_wins"].append(did)
        elif b_correct and not s_correct:
            by_category["sft_loses"].append(did)
        elif not b_correct and not s_correct:
            by_category["both_wrong"].append(did)
        else:
            by_category["both_right"].append(did)

    print()
    for cat, ids in by_category.items():
        print(f"  {cat:<14} {len(ids):>4}")
    print()

    rendered = []
    for cat in ("sft_wins", "sft_loses", "both_wrong"):
        ids = by_category.get(cat, [])[: args.max_per_category]
        for did in ids:
            path = render_sample(
                did, cat, b_g0[did], b_gm[did], s_g0[did], s_gm[did],
                guidance_map, args.video_dir,
                os.path.join(args.output, cat),
                args.num_frames,
            )
            rendered.append(path)
            print(f"  Saved: {path}")

    print(f"\nDone. {len(rendered)} figures in {args.output}")


if __name__ == "__main__":
    main()
