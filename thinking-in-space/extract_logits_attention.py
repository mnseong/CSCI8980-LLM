"""
Extract per-sample confidence (logits) and attention from VLM-3R on VSTi-Bench.

Runs forward inference on a configurable subset of VSTi-Bench, capturing:
  - First-token logits → confidence (softmax probability of the predicted answer)
  - Last-layer attention from the generated token to input segments
    (visual frames, question, guidance, post-prompt)

For each (sample, condition) the script saves a single record. Results are
written to JSONL so partial progress is preserved if the run is interrupted.

Usage:
    python extract_logits_attention.py \
        --pretrained Journey9ni/vlm-3r-llava-qwen2-lora \
        --model_base lmms-lab/LLaVA-NeXT-Video-7B-Qwen2 \
        --guidance guidance_data/vstibench_guidance.json \
        --num_samples 200 \
        --conditions g0 gplus gminus \
        --output analysis_attn_conf/extracted.jsonl

Notes:
  - With 32 frames the sequence is long (~5–7k tokens). Capturing attention
    across all 28 layers is memory-prohibitive, so we only retain the LAST
    layer's attention. Averaging over heads keeps memory manageable.
  - The script processes one sample at a time (batch_size=1).
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from datasets import load_dataset

# ── Path setup so we can import from llava ─────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT))

from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
from llava.conversation import conv_templates, SeparatorStyle
from llava.mm_utils import tokenizer_image_token
from llava.model.builder import load_pretrained_model
from llava.utils import process_video_with_decord  # auto-fallbacks to pyav

# ── Task config (mirrors vstibench_guided/utils.py) ────────────────────────
MCA_QUESTION_TYPES = [
    "obj_obj_relative_pos_nf", "obj_obj_relative_pos_ud", "obj_obj_relative_pos_lr",
    "camera_obj_rel_dist_v1", "camera_obj_rel_dist_v2", "camera_obj_rel_dist_v3",
    "camera_movement_direction",
]
NA_QUESTION_TYPES = [
    "camera_obj_abs_dist", "camera_displacement", "camera_obj_dist_change",
]


def make_sample_id(doc):
    raw = f"{doc['video_path']}_{doc['question']}"
    return hashlib.md5(raw.encode()).hexdigest()[:12]


def get_guidance_text(doc, mode, guidance_map):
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


def build_prompt_segments(doc, guidance_text):
    """Build the prompt and return its segments for attention bucketing."""
    pre_prompt = "These are frames of a video."
    question = doc["question"]
    qtype = doc["question_type"]

    guidance_block = f"\nHint: {guidance_text}\n" if guidance_text else "\n"

    if qtype in NA_QUESTION_TYPES:
        post_prompt = "Please answer the question using a single word or phrase."
        full = pre_prompt + "\n" + question + guidance_block + post_prompt
    else:
        options = "Options:\n" + "\n".join(doc["options"])
        post_prompt = "Answer with the option's letter from the given choices directly."
        full = "\n".join([pre_prompt, question + guidance_block, options, post_prompt])

    return {
        "pre": pre_prompt,
        "question": question,
        "guidance": guidance_block.strip(),
        "post": post_prompt,
        "full": full,
    }


def conv_wrap(prompt_text, conv_template_name="qwen_1_5"):
    conv = conv_templates[conv_template_name].copy()
    conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + prompt_text)
    conv.append_message(conv.roles[1], None)
    return conv.get_prompt()


def is_correct_mca(prediction, mc_answer):
    pred = prediction.split(" ")[0].rstrip(".").strip().lower()
    return pred == mc_answer.lower()


def find_segment_token_spans(tokenizer, model_input_ids, full_prompt_text, segments):
    """Locate approximate token spans of (visual, question, guidance, post) in input_ids.

    Returns a dict: segment -> (start_idx, end_idx). The visual segment is the
    contiguous run of IMAGE_TOKEN_INDEX (-200) entries inserted by
    tokenizer_image_token.
    """
    ids = model_input_ids[0].tolist()
    spans = {}

    # Visual span: first contiguous run of IMAGE_TOKEN_INDEX tokens
    visual_start, visual_end = None, None
    in_image = False
    for i, t in enumerate(ids):
        if t == IMAGE_TOKEN_INDEX:
            if not in_image:
                visual_start = i
                in_image = True
            visual_end = i + 1
        elif in_image:
            break
    if visual_start is not None:
        spans["visual"] = (visual_start, visual_end)
    else:
        spans["visual"] = (0, 0)

    # The remaining segments are textual; we approximate their spans by
    # tokenizing the substrings independently and aligning sequentially.
    text_start = visual_end if visual_end is not None else 0

    def _tokenize(s):
        return tokenizer(s, add_special_tokens=False)["input_ids"]

    cursor = text_start
    for name in ("question", "guidance", "post"):
        seg_text = segments.get(name, "")
        if not seg_text:
            spans[name] = (cursor, cursor)
            continue
        seg_ids = _tokenize(seg_text)
        seg_len = len(seg_ids)
        spans[name] = (cursor, cursor + seg_len)
        cursor += seg_len

    return spans


@torch.no_grad()
def run_one_sample(model, tokenizer, image_processor, device, doc, condition,
                    guidance_map, frames_upbound, video_base_dir, conv_template,
                    capture_attention=True):
    """Run inference on a single sample under the given condition.
    Returns a dict with confidence, prediction, attention_segments (optional)."""
    guidance_text = get_guidance_text(doc, condition, guidance_map)
    segments = build_prompt_segments(doc, guidance_text)

    # ── Video → image tensor ──────────────────────────────────────────────
    video_path = os.path.join(video_base_dir, doc["video_path"])
    if not os.path.exists(video_path):
        return {"error": f"video missing: {video_path}"}

    class _DA:
        pass
    da = _DA()
    da.video_fps = 1
    da.frames_upbound = frames_upbound
    da.force_sample = True

    video, _, _, _ = process_video_with_decord(video_path, da)
    image_tensor = image_processor.preprocess(video, return_tensors="pt")["pixel_values"]
    image_tensor = image_tensor.to(device, dtype=torch.bfloat16)

    # ── Build full prompt with conv template + image token ────────────────
    prompt_with_image = conv_wrap(segments["full"], conv_template_name=conv_template)
    input_ids = tokenizer_image_token(
        prompt_with_image, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
    ).unsqueeze(0).to(device)

    # ── Generate ──────────────────────────────────────────────────────────
    gen_kwargs = dict(
        images=[image_tensor],
        modalities=["video"],
        max_new_tokens=16,
        do_sample=False,
        temperature=0.0,
        return_dict_in_generate=True,
        output_scores=True,
        output_attentions=capture_attention,
    )
    out = model.generate(input_ids, **gen_kwargs)

    # First-token confidence (the answer letter or first numeric token)
    first_logits = out.scores[0][0]  # [vocab]
    first_probs = F.softmax(first_logits.float(), dim=-1)
    pred_id = int(first_logits.argmax().item())
    pred_conf = float(first_probs[pred_id].item())

    # Top-5 alternatives for diagnostic
    top_vals, top_ids = torch.topk(first_probs, 5)
    top5 = [(tokenizer.decode([int(i)]).strip(), float(v))
            for v, i in zip(top_vals.tolist(), top_ids.tolist())]

    # Decoded prediction (full generation, like in the eval)
    prediction_full = tokenizer.decode(
        out.sequences[0, input_ids.shape[1]:], skip_special_tokens=True
    ).strip()

    result = {
        "doc_id": doc.get("doc_id", doc.get("id", -1)),
        "question_type": doc["question_type"],
        "condition": condition,
        "prediction": prediction_full,
        "first_token_pred": tokenizer.decode([pred_id]).strip(),
        "first_token_confidence": pred_conf,
        "top5": top5,
    }

    # ── Attention segmentation ────────────────────────────────────────────
    if capture_attention:
        try:
            # out.attentions[step][layer] = [batch, heads, q_len, k_len]
            # Use first generated step (the answer letter) and last layer.
            last_layer_attn = out.attentions[0][-1]  # [1, heads, q_len, k_len]
            avg_heads = last_layer_attn.mean(dim=1)[0]  # [q_len, k_len]
            # Attention from the just-generated token (last query position)
            attn_vec = avg_heads[-1, :].float().cpu().numpy()  # [k_len]

            # Compute segment spans
            spans = find_segment_token_spans(tokenizer, input_ids, segments["full"], segments)

            # Aggregate attention per segment
            seg_attn = {}
            for name, (s, e) in spans.items():
                if e > s:
                    seg_attn[name] = float(attn_vec[s:e].sum())
                else:
                    seg_attn[name] = 0.0
            # Normalize to fractions of input attention
            total = sum(seg_attn.values()) or 1.0
            seg_attn_norm = {k: v / total for k, v in seg_attn.items()}

            result["attention_spans"] = {k: list(v) for k, v in spans.items()}
            result["attention_per_segment"] = seg_attn
            result["attention_per_segment_norm"] = seg_attn_norm
        except Exception as e:
            result["attention_error"] = str(e)

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained", default="Journey9ni/vlm-3r-llava-qwen2-lora")
    parser.add_argument("--model_base", default="lmms-lab/LLaVA-NeXT-Video-7B-Qwen2")
    parser.add_argument("--model_name", default=None,
                        help="Force loader branch (e.g., llava_qwen_lora). Auto-detect if omitted.")
    parser.add_argument("--conv_template", default="qwen_1_5")
    parser.add_argument("--guidance", required=True)
    parser.add_argument("--video_base_dir", default=None,
                        help="Defaults to ~/.cache/huggingface/vstibench")
    parser.add_argument("--num_samples", type=int, default=200)
    parser.add_argument("--frames_upbound", type=int, default=32)
    parser.add_argument("--conditions", nargs="+", default=["g0", "gplus", "gminus"])
    parser.add_argument("--output", required=True,
                        help="Output JSONL path; appended one record per (sample, condition).")
    parser.add_argument("--no_attention", action="store_true",
                        help="Skip attention capture (confidence only — much faster).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.video_base_dir is None:
        args.video_base_dir = os.path.expanduser("~/.cache/huggingface/vstibench")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    # ── Load model ───────────────────────────────────────────────────────
    print("Loading model...")
    overwrite_config = {"mm_spatial_pool_stride": 2}
    model_name = args.model_name
    if model_name is None:
        # Auto-detect "lora" in the path; otherwise pass standard
        model_name = "llava_qwen_lora" if (
            "lora" in args.pretrained.lower() or os.path.isdir(args.pretrained)
        ) else "llava_qwen"

    tokenizer, model, image_processor, _ = load_pretrained_model(
        args.pretrained, args.model_base, model_name,
        device_map="cuda:0", overwrite_config=overwrite_config,
    )
    model.eval()
    device = next(model.parameters()).device
    print(f"Model loaded on {device}")

    # ── Load guidance ────────────────────────────────────────────────────
    with open(args.guidance) as f:
        guidance_list = json.load(f)
    guidance_map = {item["sample_id"]: item for item in guidance_list}
    print(f"Loaded {len(guidance_map)} guidance entries")

    # ── Load dataset ─────────────────────────────────────────────────────
    print("Loading VSTi-Bench dataset...")
    ds = load_dataset("Journey9ni/vstibench", split="test")
    n = min(args.num_samples, len(ds))
    indices = list(range(n))
    print(f"Will process {n} samples × {len(args.conditions)} conditions = {n * len(args.conditions)} runs")

    # ── Inference loop ───────────────────────────────────────────────────
    f_out = open(args.output, "a")
    t0 = time.time()
    done = 0
    total = n * len(args.conditions)

    for idx in indices:
        doc = dict(ds[idx])
        doc["doc_id"] = idx
        for cond in args.conditions:
            try:
                rec = run_one_sample(
                    model, tokenizer, image_processor, device, doc, cond,
                    guidance_map, args.frames_upbound, args.video_base_dir,
                    args.conv_template, capture_attention=(not args.no_attention),
                )
                f_out.write(json.dumps(rec) + "\n")
                f_out.flush()
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"  [OOM] doc {idx} {cond}")
            except Exception as e:
                print(f"  [ERR] doc {idx} {cond}: {e}")
            done += 1
            if done % 10 == 0:
                elapsed = time.time() - t0
                rate = done / elapsed
                eta = (total - done) / rate if rate > 0 else 0
                print(f"  [{done}/{total}] {rate:.2f} runs/s, ETA {eta/60:.1f} min")

    f_out.close()
    print(f"\nDone. Wrote {done} records to {args.output}")


if __name__ == "__main__":
    main()
