# When Language Hurts: Diagnosing and Mitigating Language-Induced Failures in 3D Spatial Reasoning of VLMs

This repository contains the code for the final project of **CSCI 8980 (LLM)** at the University of Minnesota, conducted under the supervision of **Prof. Dongyeop Kang**.

The project diagnoses how language guidance interferes with the 3D spatial reasoning of vision–language models, introduces the *Evidence Override Rate (EOR)* and an eight-mode failure taxonomy, and proposes a failure-aware supervised fine-tuning (SFT) objective with a stratified anchoring loss to mitigate the resulting language vulnerability.

## Setup

```bash
conda create -n vlm3r python=3.10 -y
conda activate vlm3r
pip install -r requirements.txt
pip install -e thinking-in-space
pip install av
```

## v2 Training (anchored failure-aware SFT)

```bash
# 1. Build the SFT dataset with stratified anchors and an 80/20 train/test split
python thinking-in-space/build_sft_dataset.py \
    --g0       logs/<date>/vstibench_g0/<run>/vstibench_guided.json \
    --gplus    logs/<date>/vstibench_gplus/<run>/vstibench_guided.json \
    --gminus   logs/<date>/vstibench_gminus/<run>/vstibench_guided.json \
    --guidance thinking-in-space/guidance_data/vstibench_guidance.json \
    --output   thinking-in-space/data/sft_failure_aware_v5/train.json \
    --include_anchors --anchor_count 1500 --stratify_anchors \
    --train_split_ratio 0.8

# 2. Fine-tune with the parameterized ablation script
SUFFIX=v5_clean \
DATA_YAML=scripts/VLM_3R/failure_aware_data_v5.yaml \
LORA_R=32 LORA_ALPHA=64 LR=1e-6 EPOCHS=2 \
NUM_GPUS_PER_NODE=1 \
    bash scripts/VLM_3R/train_failure_aware_ablation.sh
```

## v2 Inference (held-out, leakage-free evaluation)

```bash
# 1. Run the trained checkpoint under all three guidance conditions
SFT_CKPT=work_dirs_auto_eval/llava_video_7b_qwen2_failure_aware_v5_clean \
    bash thinking-in-space/eval_guided_sft.sh

# 2. Compare against the baseline on the held-out test split
python thinking-in-space/analyze_generalization.py \
    --baseline_g0     logs/<base>/vstibench_g0/<run>/vstibench_guided.json \
    --baseline_gplus  logs/<base>/vstibench_gplus/<run>/vstibench_guided.json \
    --baseline_gminus logs/<base>/vstibench_gminus/<run>/vstibench_guided.json \
    --sft_g0          logs/<sft>/sft_vstibench_g0/<run>/vstibench_guided.json \
    --sft_gplus       logs/<sft>/sft_vstibench_gplus/<run>/vstibench_guided.json \
    --sft_gminus      logs/<sft>/sft_vstibench_gminus/<run>/vstibench_guided.json \
    --test_ids        thinking-in-space/data/sft_failure_aware_v5/train_test_ids.json \
    --output          analysis_v5_clean/
```

## Acknowledgement

This coursework project is built on top of the [VITA-Group/VLM-3R](https://github.com/VITA-Group/VLM-3R) repository.
