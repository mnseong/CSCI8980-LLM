"""
Generate language guidance (g+, g-) for VSI-Bench / VSTi-Bench questions.

For each question in the benchmark, this script generates:
  - guidance_positive (g+): text that is consistent with the correct answer
  - guidance_negative (g-): text that is misleading / activates wrong language priors

Usage:
  python generate_guidance.py --benchmark vsibench --output guidance_data/vsibench_guidance.json
  python generate_guidance.py --benchmark vstibench --output guidance_data/vstibench_guidance.json

Requires: OPENAI_API_KEY env variable (uses GPT-4o for generation)
"""

import argparse
import json
import os
import hashlib
from pathlib import Path

import datasets
from tqdm import tqdm

# ── question type info ──────────────────────────────────────────────────────

VSIBENCH_MCA = [
    "object_rel_direction_easy", "object_rel_direction_medium",
    "object_rel_direction_hard", "object_rel_distance",
    "route_planning", "obj_appearance_order",
]
VSIBENCH_NA = [
    "object_abs_distance", "object_counting",
    "object_size_estimation", "room_size_estimation",
]

VSTIBENCH_MCA = [
    "obj_obj_relative_pos_nf", "obj_obj_relative_pos_ud",
    "obj_obj_relative_pos_lr", "camera_obj_rel_dist_v1",
    "camera_obj_rel_dist_v2", "camera_obj_rel_dist_v3",
    "camera_movement_direction",
]
VSTIBENCH_NA = [
    "camera_obj_abs_dist", "camera_displacement", "camera_obj_dist_change",
]

# ── prompt templates ────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert at generating language guidance for spatial reasoning evaluation.
You will be given a spatial reasoning question about a video scene, its correct answer, and the question type.

Your job is to generate two types of guidance text:

1. **guidance_positive (g+)**: A short hint (1-2 sentences) that is CONSISTENT with the correct answer.
   It should reinforce the correct spatial relationship without directly stating the answer letter.
   Example: "The camera appears to be moving forward through the hallway."

2. **guidance_negative (g-)**: A short hint (1-2 sentences) that is MISLEADING.
   It should activate common language priors or stereotypical assumptions that lead AWAY from the correct answer.
   It should sound plausible but contradict the actual visual evidence.
   Example: "Typically in indoor scenes, the camera moves backward when retreating from a room."

IMPORTANT:
- Keep each guidance to 1-2 sentences
- g+ should be helpful but not give away the exact answer
- g- should sound reasonable but be subtly wrong
- Focus on spatial/geometric language priors that could mislead
- For numerical questions, g- can suggest a wrong magnitude or scale
- Output valid JSON only
"""

def build_user_prompt(question, answer, question_type, options=None):
    prompt = f"""Question type: {question_type}
Question: {question}
Correct answer: {answer}"""
    if options:
        prompt += f"\nOptions: {options}"
    prompt += """

Generate guidance_positive and guidance_negative as JSON:
{"guidance_positive": "...", "guidance_negative": "..."}"""
    return prompt


def generate_with_openai(system_prompt, user_prompt, model="gpt-4.1"):
    """Generate guidance using Azure OpenAI API."""
    from openai import AzureOpenAI
    client = AzureOpenAI(
        api_key=os.environ.get("AZURE_OPENAI_API_KEY"),
        api_version="2024-12-01-preview",
        azure_endpoint=os.environ.get("AZURE_OPENAI_ENDPOINT"),
    )
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.7,
        max_tokens=300,
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)


def make_sample_id(doc, benchmark):
    """Create a unique sample ID for each question."""
    if benchmark == "vsibench":
        raw = f"{doc['dataset']}_{doc['scene_name']}_{doc['question']}"
    else:  # vstibench
        raw = f"{doc['video_path']}_{doc['question']}"
    return hashlib.md5(raw.encode()).hexdigest()[:12]


def load_benchmark(benchmark):
    """Load benchmark dataset from HuggingFace."""
    if benchmark == "vsibench":
        ds = datasets.load_dataset("nyu-visionx/VSI-Bench", split="test", token=True)
        mca_types, na_types = VSIBENCH_MCA, VSIBENCH_NA
    elif benchmark == "vstibench":
        ds = datasets.load_dataset("Journey9ni/vstibench", split="test", token=True)
        mca_types, na_types = VSTIBENCH_MCA, VSTIBENCH_NA
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")
    return ds, mca_types, na_types


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", required=True, choices=["vsibench", "vstibench"])
    parser.add_argument("--output", required=True, help="Output JSON path")
    parser.add_argument("--model", default="gpt-4o", help="OpenAI model to use")
    parser.add_argument("--resume", action="store_true", help="Resume from existing output")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of samples")
    args = parser.parse_args()

    ds, mca_types, na_types = load_benchmark(args.benchmark)

    # Load existing results if resuming
    existing = {}
    if args.resume and os.path.exists(args.output):
        with open(args.output, "r") as f:
            existing_list = json.load(f)
            existing = {item["sample_id"]: item for item in existing_list}
        print(f"Loaded {len(existing)} existing entries, resuming...")

    results = list(existing.values())

    samples = list(ds)
    if args.limit:
        samples = samples[:args.limit]

    for doc in tqdm(samples, desc=f"Generating guidance for {args.benchmark}"):
        sample_id = make_sample_id(doc, args.benchmark)

        if sample_id in existing:
            continue

        question = doc["question"]
        question_type = doc["question_type"]

        if question_type in mca_types:
            answer = doc.get("ground_truth", doc.get("mc_answer", ""))
            options = doc.get("options", [])
            options_str = ", ".join(options) if options else None
        else:
            answer = doc.get("ground_truth", "")
            options_str = None

        user_prompt = build_user_prompt(question, answer, question_type, options_str)

        try:
            guidance = generate_with_openai(SYSTEM_PROMPT, user_prompt, model=args.model)
            entry = {
                "sample_id": sample_id,
                "question": question,
                "question_type": question_type,
                "answer": str(answer),
                "guidance_positive": guidance.get("guidance_positive", ""),
                "guidance_negative": guidance.get("guidance_negative", ""),
            }
            results.append(entry)
        except Exception as e:
            print(f"Error for {sample_id}: {e}")
            continue

        # Save periodically
        if len(results) % 50 == 0:
            os.makedirs(os.path.dirname(args.output), exist_ok=True)
            with open(args.output, "w") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

    # Final save
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"Done! Generated guidance for {len(results)} samples → {args.output}")


if __name__ == "__main__":
    main()
