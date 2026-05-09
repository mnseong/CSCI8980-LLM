import argparse
import json
import subprocess
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_jsonl", type=str, required=True)
    parser.add_argument("--image_demo_py", type=str, default="playground/demo/image_demo.py")
    parser.add_argument("--output_root", type=str, required=True)

    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--model_base", type=str, required=True)
    parser.add_argument("--conv_mode", type=str, default="qwen_1_5")

    parser.add_argument("--mm_spatial_pool_stride", type=int, default=2)
    parser.add_argument("--mm_spatial_pool_mode", type=str, default="average")
    parser.add_argument("--mm_newline_position", type=str, default="grid")
    parser.add_argument("--overwrite", action="store_true")

    parser.add_argument("--python_bin", type=str, default="python3")
    return parser.parse_args()


def build_prompt(question, guidance=None):
    lines = [
        "You are given a multi-view image sequence of the same scene.",
        "Use all views jointly.",
        "",
        f"Question: {question}",
    ]
    if guidance is not None and guidance.strip():
        lines.append(f"Guidance: {guidance.strip()}")

    q_lower = question.lower()
    if q_lower.startswith("do ") or q_lower.startswith("is ") or q_lower.startswith("are "):
        lines.extend([
            "",
            "Return exactly in this format:",
            "Answer: <yes/no>",
            "Confidence: <0-100>",
            "Reason: <one short sentence>",
        ])
    else:
        lines.extend([
            "",
            "Return exactly in this format:",
            "Answer: <final answer>",
            "Confidence: <0-100>",
            "Reason: <one short sentence>",
        ])

    return "\n".join(lines)


def run_one_condition(args, sample, condition_name, prompt_text):
    sample_id = sample["sample_id"]
    image_dir = sample["image_dir"]

    out_dir = Path(args.output_root) / sample_id
    out_dir.mkdir(parents=True, exist_ok=True)

    output_name = condition_name

    cmd = [
        args.python_bin,
        args.image_demo_py,
        "--model-path", args.model_path,
        "--model-base", args.model_base,
        "--image_dir", image_dir,
        "--output_dir", str(out_dir),
        "--output_name", output_name,
        "--condition", condition_name,
        "--sample_id", sample_id,
        "--mm_spatial_pool_stride", str(args.mm_spatial_pool_stride),
        "--conv-mode", args.conv_mode,
        "--mm_spatial_pool_mode", args.mm_spatial_pool_mode,
        "--mm_newline_position", args.mm_newline_position,
        "--prompt", prompt_text,
    ]

    if args.overwrite:
        cmd.append("--overwrite")

    print("=" * 100)
    print(f"Running sample={sample_id}, condition={condition_name}")
    print("Command:", " ".join(cmd[:-1] + ["<PROMPT_OMITTED>"]))
    print("=" * 100)

    subprocess.run(cmd, check=True)


def load_samples(dataset_jsonl):
    samples = []
    with open(dataset_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            samples.append(json.loads(line))
    return samples


def validate_sample(sample, idx):
    required = ["sample_id", "image_dir", "question"]
    missing = [k for k in required if k not in sample]
    if missing:
        raise ValueError(f"Sample #{idx} is missing required keys: {missing}")

    image_dir = Path(sample["image_dir"])
    if not image_dir.exists():
        raise FileNotFoundError(
            f"image_dir does not exist for sample_id={sample['sample_id']}: {image_dir}"
        )


def main():
    args = parse_args()

    samples = load_samples(args.dataset_jsonl)
    if len(samples) == 0:
        raise ValueError(f"No samples found in dataset: {args.dataset_jsonl}")

    for idx, sample in enumerate(samples):
        validate_sample(sample, idx)

        question = sample["question"]

        prompt_q_only = build_prompt(question)
        prompt_g_pos = build_prompt(question, sample.get("guidance_positive", ""))
        prompt_g_amb = build_prompt(question, sample.get("guidance_ambiguous", ""))
        prompt_g_wrong = build_prompt(question, sample.get("guidance_wrong", ""))

        run_one_condition(args, sample, "q_only", prompt_q_only)
        run_one_condition(args, sample, "g_pos", prompt_g_pos)
        run_one_condition(args, sample, "g_amb", prompt_g_amb)
        run_one_condition(args, sample, "g_wrong", prompt_g_wrong)


if __name__ == "__main__":
    main()
