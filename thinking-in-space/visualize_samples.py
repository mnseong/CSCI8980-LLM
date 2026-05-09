"""
Visualize failure samples from guided evaluation.

For each specified doc_id, shows:
  - Sampled video frames
  - Question text
  - g+/g- guidance text (from guidance JSON)
  - Predictions under g0, g+, g- with correctness indicators

Usage:
    python visualize_samples.py \
        --g0     logs/.../vstibench_guided.json \
        --gplus  logs/.../vstibench_guided.json \
        --gminus logs/.../vstibench_guided.json \
        --guidance guidance_data/vstibench_guidance.json \
        --doc_ids 265 773 938 3 71 72 \
        --output visualizations/
"""

import argparse
import hashlib
import json
import os
import textwrap

import cv2
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np


def load_logs(path):
    """Load per-sample logs keyed by doc_id."""
    with open(path, "r") as f:
        data = json.load(f)
    samples = {}
    for entry in data["logs"]:
        samples[entry["doc_id"]] = entry
    return samples


def load_guidance(path):
    """Load guidance JSON keyed by sample_id hash."""
    if not path or not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        data = json.load(f)
    return {item["sample_id"]: item for item in data}


def make_sample_id(doc):
    raw = f"{doc['video_path']}_{doc['question']}"
    return hashlib.md5(raw.encode()).hexdigest()[:12]


def extract_frames(video_path, num_frames=6):
    """Extract evenly-spaced frames from a video."""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        return []

    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append((idx, frame))
    cap.release()
    return frames


def wrap_text(text, width=80):
    return "\n".join(textwrap.wrap(text, width=width))


def visualize_sample(doc_id, g0_logs, gplus_logs, gminus_logs, guidance_map,
                     video_base_dir, output_dir, num_frames=6):
    """Create visualization for a single sample."""
    g0_entry = g0_logs.get(doc_id)
    gplus_entry = gplus_logs.get(doc_id)
    gminus_entry = gminus_logs.get(doc_id)

    if not all([g0_entry, gplus_entry, gminus_entry]):
        print(f"  [SKIP] doc_id={doc_id}: missing in one or more conditions")
        return

    doc = g0_entry["doc"]
    question = doc["question"]
    qtype = doc["question_type"]
    gt = doc.get("ground_truth", doc.get("mc_answer", ""))
    video_path = doc.get("video_path", "")

    # Get predictions
    pred_g0 = g0_entry["doc"].get("prediction", "")
    pred_gplus = gplus_entry["doc"].get("prediction", "")
    pred_gminus = gminus_entry["doc"].get("prediction", "")

    # Determine correctness
    def is_correct(entry_doc):
        if "accuracy" in entry_doc and entry_doc["accuracy"] is not None:
            return entry_doc["accuracy"] == 1.0
        mra = entry_doc.get("MRA:.5:.95:.05", 0.0)
        return mra >= 0.5

    g0_correct = is_correct(g0_entry["doc"])
    gplus_correct = is_correct(gplus_entry["doc"])
    gminus_correct = is_correct(gminus_entry["doc"])

    # Get guidance texts
    sample_id = make_sample_id(doc)
    guidance_entry = guidance_map.get(sample_id, {})
    guidance_pos = guidance_entry.get("guidance_positive", "(not found)")
    guidance_neg = guidance_entry.get("guidance_negative", "(not found)")

    # Extract video frames
    full_video_path = os.path.join(video_base_dir, video_path) if video_base_dir else video_path
    frames = []
    if os.path.exists(full_video_path):
        frames = extract_frames(full_video_path, num_frames)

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

    # Correctness symbols
    def sym(correct):
        return "✓" if correct else "✗"
    def color(correct):
        return "#2e7d32" if correct else "#c62828"

    # Build text block
    text_lines = []
    text_lines.append(f"doc_id: {doc_id}  |  type: {qtype}  |  video: {video_path}")
    text_lines.append("")
    text_lines.append(f"Question: {question}")
    text_lines.append(f"Ground Truth: {gt}")
    text_lines.append("")
    text_lines.append(f"g+ guidance: {guidance_pos}")
    text_lines.append(f"g− guidance: {guidance_neg}")
    text_lines.append("")

    full_text = "\n".join(text_lines)
    ax_text.text(0.02, 0.95, wrap_text(full_text, width=110),
                 transform=ax_text.transAxes, fontsize=9,
                 verticalalignment="top", fontfamily="monospace",
                 bbox=dict(boxstyle="round,pad=0.5", facecolor="#f5f5f5", edgecolor="#cccccc"))

    # Prediction boxes
    preds = [
        ("g0 (no guidance)", pred_g0, g0_correct),
        ("g+ (correct guidance)", pred_gplus, gplus_correct),
        ("g− (misleading guidance)", pred_gminus, gminus_correct),
    ]
    for i, (label, pred, correct) in enumerate(preds):
        x = 0.02 + i * 0.33
        box_color = "#e8f5e9" if correct else "#ffebee"
        border_color = "#2e7d32" if correct else "#c62828"
        pred_text = f"{label}\nPred: {pred}  {sym(correct)}"
        ax_text.text(x, 0.08, pred_text,
                     transform=ax_text.transAxes, fontsize=10, fontweight="bold",
                     verticalalignment="bottom", fontfamily="monospace",
                     color=color(correct),
                     bbox=dict(boxstyle="round,pad=0.4", facecolor=box_color, edgecolor=border_color, linewidth=2))

    # Determine failure mode
    key = (g0_correct, gplus_correct, gminus_correct)
    mode_names = {
        (True, True, True): "robust",
        (True, True, False): "evidence_override",
        (True, False, True): "guidance_fragile",
        (True, False, False): "language_sensitive",
        (False, True, True): "baseline_weak",
        (False, True, False): "relational_hallucination",
        (False, False, True): "gminus_lucky",
        (False, False, False): "all_fail",
    }
    mode = mode_names.get(key, "unknown")
    fig.suptitle(f"Failure Mode: {mode}", fontsize=14, fontweight="bold", y=0.98)

    # Save
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"doc_{doc_id}_{mode}.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Visualize failure samples")
    parser.add_argument("--g0", required=True, help="Path to g0 results JSON")
    parser.add_argument("--gplus", required=True, help="Path to g+ results JSON")
    parser.add_argument("--gminus", required=True, help="Path to g- results JSON")
    parser.add_argument("--guidance", default="", help="Path to guidance JSON")
    parser.add_argument("--video_dir", default="", help="Base directory for video files")
    parser.add_argument("--doc_ids", nargs="+", type=int, required=True, help="Doc IDs to visualize")
    parser.add_argument("--num_frames", type=int, default=6, help="Number of frames to extract")
    parser.add_argument("--output", default="visualizations/", help="Output directory")
    args = parser.parse_args()

    print("Loading logs...")
    g0_logs = load_logs(args.g0)
    gplus_logs = load_logs(args.gplus)
    gminus_logs = load_logs(args.gminus)
    guidance_map = load_guidance(args.guidance)

    print(f"Visualizing {len(args.doc_ids)} samples...\n")
    for doc_id in args.doc_ids:
        visualize_sample(
            doc_id, g0_logs, gplus_logs, gminus_logs, guidance_map,
            args.video_dir, args.output, args.num_frames,
        )

    print(f"\nDone. Results in {args.output}")


if __name__ == "__main__":
    main()
