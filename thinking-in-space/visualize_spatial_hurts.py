"""
Visualize samples where VLM-3R (with 3D spatial fusion) and Vision-only
(without spatial fusion) produce different results.

Supports both VSTi-Bench (multiple-choice, binary accuracy) and
VSI-Bench (open-ended, MRA-based scoring).

Usage (VSTi-Bench):
    python visualize_spatial_hurts.py \
        --full_json logs/.../vstibench.json \
        --visiononly_json logs/.../vstibench.json \
        --video_root /path/to/datasets \
        --mode hurts --num_samples 5

Usage (VSI-Bench):
    python visualize_spatial_hurts.py \
        --full_json logs/.../vsibench.json \
        --visiononly_json logs/.../vsibench.json \
        --video_root /path/to/datasets \
        --mode hurts --num_samples 5
"""

import argparse
import json
import os
import re
import cv2
import textwrap
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


def detect_benchmark_type(logs):
    """Detect whether logs are from VSTi-Bench or VSI-Bench."""
    if not logs:
        return "unknown"
    doc = logs[0]["doc"]
    if "video_path" in doc:
        return "vstibench"
    elif "scene_name" in doc:
        return "vsibench"
    return "unknown"


def extract_frame_number(question: str):
    match = re.search(r'frame\s+(\d+)\s+of\s+(\d+)', question)
    if match:
        return int(match.group(1)), int(match.group(2))
    return None, None


def get_frame_from_video(video_path: str, frame_idx=None, total_frames_sampled=None):
    """Extract a frame from video. If frame_idx is None, extract middle frame."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [WARN] Cannot open video: {video_path}")
        return None
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if frame_idx is not None and total_frames_sampled is not None:
        indices = np.linspace(0, total_frames - 1, total_frames_sampled, dtype=int)
        actual_frame = indices[frame_idx - 1] if frame_idx <= len(indices) else indices[-1]
    else:
        # Middle frame
        actual_frame = total_frames // 2

    cap.set(cv2.CAP_PROP_POS_FRAMES, actual_frame)
    ret, frame = cap.read()
    cap.release()
    if ret:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return None


def get_video_path_vsibench(doc, video_root):
    """Construct video path for VSI-Bench from scene_name and dataset."""
    dataset = doc.get("dataset", "")
    scene_name = doc.get("scene_name", "")
    # Try common patterns
    candidates = [
        os.path.join(video_root, dataset, scene_name + ".mp4"),
        os.path.join(video_root, dataset, "videos", scene_name + ".mp4"),
        os.path.join(video_root, scene_name + ".mp4"),
        os.path.join(video_root, dataset, scene_name),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    # Try glob for scene directories with images
    scene_dir = os.path.join(video_root, dataset, scene_name)
    if os.path.isdir(scene_dir):
        return scene_dir  # Return directory path for image-based scenes
    return candidates[0]  # Return first candidate even if not found


def get_sample_accuracy(doc, bench_type):
    """Get accuracy for a sample based on benchmark type."""
    if bench_type == "vstibench":
        return doc.get("accuracy", 0.0)
    else:  # vsibench - MRA based
        return doc.get("MRA:.5:.95:.05", 0.0)


def classify_samples(full_by_id, vo_by_id, bench_type, mra_threshold=0.5):
    """Classify samples into hurts/helps lists."""
    hurts_list = []
    helps_list = []

    for doc_id in full_by_id:
        if doc_id not in vo_by_id:
            continue
        full_s = full_by_id[doc_id]
        vo_s = vo_by_id[doc_id]

        if bench_type == "vstibench":
            full_acc = full_s["doc"].get("accuracy", 1.0)
            vo_acc = vo_s["doc"].get("accuracy", 1.0)
            if full_acc == 0.0 and vo_acc == 1.0:
                hurts_list.append((full_s, vo_s))
            elif full_acc == 1.0 and vo_acc == 0.0:
                helps_list.append((full_s, vo_s))
        else:  # vsibench - MRA based
            full_mra = full_s["doc"].get("MRA:.5:.95:.05", 0.0)
            vo_mra = vo_s["doc"].get("MRA:.5:.95:.05", 0.0)
            # hurts: vision-only did better than full VLM-3R
            if vo_mra > full_mra:
                hurts_list.append((full_s, vo_s))
            elif full_mra > vo_mra:
                helps_list.append((full_s, vo_s))

    return hurts_list, helps_list


def visualize_comparison(full_sample, vo_sample, video_root, ax, mode="hurts", bench_type="vstibench"):
    """Visualize a sample comparing full VLM-3R vs vision-only."""
    doc = full_sample["doc"]
    question = doc["question"]
    question_type = doc.get("question_type", "unknown")

    full_pred = full_sample["filtered_resps"][0] if isinstance(full_sample["filtered_resps"], list) else full_sample["filtered_resps"]
    vo_pred = vo_sample["filtered_resps"][0] if isinstance(vo_sample["filtered_resps"], list) else vo_sample["filtered_resps"]

    # Get video frame
    frame = None
    if bench_type == "vstibench":
        video_path = os.path.join(video_root, doc["video_path"])
        frame_num, total_frames = extract_frame_number(question)
        if frame_num and os.path.exists(video_path):
            frame = get_frame_from_video(video_path, frame_num, total_frames)
    else:  # vsibench
        video_path = get_video_path_vsibench(doc, video_root)
        if os.path.isdir(video_path):
            # Image-based scene: pick a middle image
            imgs = sorted([f for f in os.listdir(video_path)
                          if f.endswith(('.jpg', '.png', '.jpeg'))])
            if imgs:
                mid_img = os.path.join(video_path, imgs[len(imgs) // 2])
                frame = cv2.imread(mid_img)
                if frame is not None:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        elif os.path.exists(video_path):
            frame = get_frame_from_video(video_path)

    if frame is not None:
        ax.imshow(frame)
    else:
        ax.set_facecolor('#333333')
        path_info = doc.get("video_path", f"{doc.get('dataset','')}/{doc.get('scene_name','')}")
        ax.text(0.5, 0.5, f"Video/Scene not found:\n{path_info}",
                ha='center', va='center', color='white', fontsize=8,
                transform=ax.transAxes)

    ax.set_xticks([])
    ax.set_yticks([])

    # Build caption
    wrapped_q = textwrap.fill(question, width=70)

    if bench_type == "vstibench":
        gt = doc.get("mc_answer", doc.get("ground_truth", "N/A"))
        gt_text = doc.get("ground_truth", gt)
        options = doc.get("options", [])
        options_str = "  ".join(options) if options else "N/A"
        gt_line = f"GT: {gt} ({gt_text})"
        full_acc = doc.get("accuracy", 0.0)
        vo_acc = vo_sample["doc"].get("accuracy", 0.0)

        if mode == "hurts":
            full_label = f"VLM-3R (2D+3D): {full_pred}  <<< WRONG"
            vo_label = f"Vision-only (2D): {vo_pred}  >>> CORRECT"
        else:
            full_label = f"VLM-3R (2D+3D): {full_pred}  >>> CORRECT"
            vo_label = f"Vision-only (2D): {vo_pred}  <<< WRONG"

        caption = (
            f"[{question_type}]  doc_id={full_sample['doc_id']}\n"
            f"Q: {wrapped_q}\n"
            f"Options: {options_str}\n"
            f"{gt_line}\n"
            f"{full_label}\n"
            f"{vo_label}"
        )
    else:  # vsibench
        gt = doc.get("ground_truth", "N/A")
        scene = doc.get("scene_name", "N/A")
        dataset = doc.get("dataset", "N/A")
        full_mra = doc.get("MRA:.5:.95:.05", 0.0)
        vo_mra = vo_sample["doc"].get("MRA:.5:.95:.05", 0.0)

        if mode == "hurts":
            full_label = f"VLM-3R (2D+3D): {full_pred} (MRA={full_mra:.2f})  <<< WORSE"
            vo_label = f"Vision-only (2D): {vo_pred} (MRA={vo_mra:.2f})  >>> BETTER"
        else:
            full_label = f"VLM-3R (2D+3D): {full_pred} (MRA={full_mra:.2f})  >>> BETTER"
            vo_label = f"Vision-only (2D): {vo_pred} (MRA={vo_mra:.2f})  <<< WORSE"

        caption = (
            f"[{question_type}]  doc_id={full_sample['doc_id']}  scene={scene} ({dataset})\n"
            f"Q: {wrapped_q}\n"
            f"GT: {gt}\n"
            f"{full_label}\n"
            f"{vo_label}"
        )

    border_color = 'red' if mode == "hurts" else 'green'

    ax.set_title(caption, fontsize=7, loc='left', pad=8,
                 fontfamily='monospace', linespacing=1.5,
                 color='#333333')

    for spine in ax.spines.values():
        spine.set_edgecolor(border_color)
        spine.set_linewidth(2)


def main():
    parser = argparse.ArgumentParser(
        description="Visualize samples where 3D spatial priors HURT or HELP performance")
    parser.add_argument("--full_json", required=True,
                        help="Log JSON from full VLM-3R (with spatial fusion)")
    parser.add_argument("--visiononly_json", required=True,
                        help="Log JSON from vision-only VLM-3R (no spatial fusion)")
    parser.add_argument("--video_root", required=True,
                        help="Root directory containing videos/scenes")
    parser.add_argument("--mode", choices=["hurts", "helps"], default="hurts",
                        help="'hurts': 3D made it worse. 'helps': 3D made it better.")
    parser.add_argument("--num_samples", type=int, default=5)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--question_type", default=None,
                        help="Filter by question_type (optional)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Load both logs
    with open(args.full_json, 'r') as f:
        full_data = json.load(f)
    with open(args.visiononly_json, 'r') as f:
        vo_data = json.load(f)

    full_logs = full_data["logs"]
    vo_logs = vo_data["logs"]

    # Detect benchmark type
    bench_type = detect_benchmark_type(full_logs)
    print(f"Detected benchmark type: {bench_type}")

    # Build lookup by doc_id
    full_by_id = {s["doc_id"]: s for s in full_logs}
    vo_by_id = {s["doc_id"]: s for s in vo_logs}

    # Classify samples
    hurts_list, helps_list = classify_samples(full_by_id, vo_by_id, bench_type)

    print(f"Total samples: {len(full_logs)}")
    print(f"3D hurts: {len(hurts_list)}")
    print(f"3D helps: {len(helps_list)}")
    print(f"Net effect of 3D priors: helps {len(helps_list)}, hurts {len(hurts_list)}")

    # Select based on mode
    selected_list = hurts_list if args.mode == "hurts" else helps_list

    if args.question_type:
        selected_list = [(f, v) for f, v in selected_list
                         if f["doc"].get("question_type") == args.question_type]

    # Breakdown by question type
    type_counts = {}
    for full_s, vo_s in selected_list:
        qt = full_s["doc"].get("question_type", "unknown")
        type_counts[qt] = type_counts.get(qt, 0) + 1
    print(f"\nBreakdown by question type ({args.mode}):")
    for qt, cnt in sorted(type_counts.items(), key=lambda x: -x[1]):
        print(f"  {qt}: {cnt}")

    if not selected_list:
        print(f"\nNo samples found for mode '{args.mode}'!")
        return

    # Sort by severity for vsibench (biggest MRA difference first)
    if bench_type == "vsibench":
        def mra_diff(pair):
            f, v = pair
            fm = f["doc"].get("MRA:.5:.95:.05", 0.0)
            vm = v["doc"].get("MRA:.5:.95:.05", 0.0)
            return abs(vm - fm)
        selected_list.sort(key=mra_diff, reverse=True)

    # Select samples
    np.random.seed(args.seed)
    n = min(args.num_samples, len(selected_list))
    if bench_type == "vsibench":
        # Pick top-N most severe cases
        selected = selected_list[:n]
    else:
        indices = np.random.choice(len(selected_list), n, replace=False)
        selected = [selected_list[i] for i in indices]

    # Output dir default
    output_dir = args.output_dir or f"viz_spatial_{args.mode}"

    # Visualize
    fig = plt.figure(figsize=(16, 4.5 * n))
    bench_label = "VSTi-Bench" if bench_type == "vstibench" else "VSI-Bench"
    if args.mode == "hurts":
        fig.suptitle(
            f"[{bench_label}] Cases where 3D Spatial Fusion HURT Performance\n"
            "(VLM-3R worse than Vision-only)",
            fontsize=12, fontweight='bold', color='red', y=0.98
        )
    else:
        fig.suptitle(
            f"[{bench_label}] Cases where 3D Spatial Fusion HELPED Performance\n"
            "(VLM-3R better than Vision-only)",
            fontsize=12, fontweight='bold', color='green', y=0.98
        )
    gs = GridSpec(n, 1, figure=fig, hspace=0.7)

    for i, (full_s, vo_s) in enumerate(selected):
        ax = fig.add_subplot(gs[i])
        visualize_comparison(full_s, vo_s, args.video_root, ax,
                           mode=args.mode, bench_type=bench_type)
        print(f"\n  [{i+1}/{n}] doc_id={full_s['doc_id']}")
        print(f"    type: {full_s['doc'].get('question_type')}")
        print(f"    GT: {full_s['doc'].get('ground_truth', 'N/A')}")
        print(f"    VLM-3R pred: {full_s['filtered_resps']}")
        print(f"    Vision-only pred: {vo_s['filtered_resps']}")
        if bench_type == "vsibench":
            print(f"    VLM-3R MRA: {full_s['doc'].get('MRA:.5:.95:.05', 0.0)}")
            print(f"    Vision-only MRA: {vo_s['doc'].get('MRA:.5:.95:.05', 0.0)}")

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"spatial_{args.mode}.png")
    fig.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\nSaved to: {out_path}")


if __name__ == "__main__":
    main()
