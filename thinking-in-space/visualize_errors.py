"""
Visualize incorrect samples from VSTi-Bench / VSI-Bench evaluation logs.

Usage:
    python visualize_errors.py \
        --log_json logs/20260314/vstibench/.../vstibench.json \
        --video_root /path/to/datasets \
        --num_samples 5 \
        --output_dir viz_errors
"""

import argparse
import json
import os
import re
import cv2
import textwrap
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec


def extract_frame_number(question: str):
    """Extract 'frame N of M' from question text."""
    match = re.search(r'frame\s+(\d+)\s+of\s+(\d+)', question)
    if match:
        return int(match.group(1)), int(match.group(2))
    return None, None


def get_frame_from_video(video_path: str, frame_idx: int, total_frames_sampled: int):
    """Extract the specific frame from video, matching the uniform sampling used during eval."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [WARN] Cannot open video: {video_path}")
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # lmms_eval uniformly samples `total_frames_sampled` frames from the video
    # frame_idx is 1-indexed in the question
    indices = np.linspace(0, total_frames - 1, total_frames_sampled, dtype=int)
    actual_frame = indices[frame_idx - 1] if frame_idx <= len(indices) else indices[-1]

    cap.set(cv2.CAP_PROP_POS_FRAMES, actual_frame)
    ret, frame = cap.read()
    cap.release()

    if ret:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return None


def visualize_sample(sample, video_root, ax):
    """Visualize a single incorrect sample on a matplotlib axes."""
    doc = sample["doc"]
    question = doc["question"]
    gt = doc["mc_answer"]
    gt_text = doc["ground_truth"]
    pred = sample["filtered_resps"][0] if isinstance(sample["filtered_resps"], list) else sample["filtered_resps"]
    options = doc["options"]
    video_path = os.path.join(video_root, doc["video_path"])
    question_type = doc.get("question_type", "unknown")

    frame_num, total_frames = extract_frame_number(question)

    frame = None
    if frame_num and os.path.exists(video_path):
        frame = get_frame_from_video(video_path, frame_num, total_frames)

    if frame is not None:
        ax.imshow(frame)
    else:
        ax.set_facecolor('#333333')
        ax.text(0.5, 0.5, f"Video not found:\n{doc['video_path']}",
                ha='center', va='center', color='white', fontsize=8,
                transform=ax.transAxes)

    ax.set_xticks([])
    ax.set_yticks([])

    # Build caption
    wrapped_q = textwrap.fill(question, width=60)
    options_str = "  ".join(options)

    caption = (
        f"[{question_type}]\n"
        f"Q: {wrapped_q}\n"
        f"Options: {options_str}\n"
        f"GT: {gt} ({gt_text})  |  Pred: {pred}"
    )

    # Color the title: red for wrong
    ax.set_title(caption, fontsize=7, color='red', loc='left', pad=8,
                 fontfamily='monospace', linespacing=1.4)


def main():
    parser = argparse.ArgumentParser(description="Visualize incorrect benchmark samples")
    parser.add_argument("--log_json", required=True, help="Path to the benchmark log JSON file")
    parser.add_argument("--video_root", required=True, help="Root directory containing videos (parent of ScanNet/)")
    parser.add_argument("--num_samples", type=int, default=5, help="Number of error samples to visualize")
    parser.add_argument("--output_dir", default="viz_errors", help="Output directory for visualization")
    parser.add_argument("--question_type", default=None, help="Filter by question_type (optional)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sample selection")
    args = parser.parse_args()

    # Load log
    with open(args.log_json, 'r') as f:
        data = json.load(f)

    logs = data["logs"]

    # Filter incorrect samples
    errors = [s for s in logs if s["doc"].get("accuracy", 1.0) == 0.0]

    if args.question_type:
        errors = [s for s in errors if s["doc"].get("question_type") == args.question_type]

    print(f"Total samples: {len(logs)}")
    print(f"Incorrect samples: {len(errors)}")

    if not errors:
        print("No incorrect samples found!")
        return

    # Sample selection
    np.random.seed(args.seed)
    n = min(args.num_samples, len(errors))
    selected = [errors[i] for i in np.random.choice(len(errors), n, replace=False)]

    # Create visualization
    fig = plt.figure(figsize=(16, 4 * n))
    gs = GridSpec(n, 1, figure=fig, hspace=0.6)

    for i, sample in enumerate(selected):
        ax = fig.add_subplot(gs[i])
        visualize_sample(sample, args.video_root, ax)
        print(f"  [{i+1}/{n}] doc_id={sample['doc_id']} | "
              f"GT={sample['doc']['mc_answer']} | "
              f"Pred={sample['filtered_resps']} | "
              f"type={sample['doc'].get('question_type', '?')}")

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "error_samples.png")
    fig.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\nSaved to: {out_path}")


if __name__ == "__main__":
    main()
