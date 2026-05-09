#!/bin/bash
# Quick eval of the v2 (anchored) SFT model under all three guidance conditions.
# Uses LMMS_EVAL_SHUFFLE_DOCS=1 so that --limit takes a stratified-random subset
# rather than the first N samples (which are dominated by one question type).
#
# Targeted runtime: ~1.5-2 hours total (300 samples x 3 conditions on a single GPU).

set -e

export CUDA_VISIBLE_DEVICES=0
export LMMS_EVAL_LAUNCHER="accelerate"
export LMMS_EVAL_SHUFFLE_DOCS=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GUIDANCE_DIR="${SCRIPT_DIR}/guidance_data"
DATE_TAG=$(TZ="America/New_York" date "+%Y%m%d_%H%M")

LIMIT=${LIMIT:-300}

SFT_CKPT=${SFT_CKPT:-"/home/minseong/src/VLM-3R/work_dirs_auto_eval/llava_video_7b_qwen2_failure_aware_v5_clean"}
MODEL_ARGS="pretrained=${SFT_CKPT},model_base=lmms-lab/LLaVA-NeXT-Video-7B-Qwen2,model_name=llava_qwen_lora,conv_template=qwen_1_5,max_frames_num=32"

VSTI_GUIDANCE="${GUIDANCE_DIR}/vstibench_guidance.json"

run_eval() {
    local MODE=$1
    local GUIDANCE_JSON=$2

    echo ""
    echo "[v5 SFT] guidance=${MODE}  limit=${LIMIT} (shuffled)"
    echo "----------------------------------------------------------------"

    export GUIDANCE_MODE="${MODE}"
    export GUIDANCE_FILE="${GUIDANCE_JSON}"
    export LMMS_EVAL_OUTPUT_PATH="logs/quick_v5_${DATE_TAG}/v5_${MODE}"

    accelerate launch \
        --num_processes=1 \
        -m lmms_eval \
        --model vlm_3r \
        --model_args "${MODEL_ARGS}" \
        --tasks "vstibench_guided" \
        --batch_size 1 \
        --limit "${LIMIT}" \
        --log_samples \
        --log_samples_suffix "v5_quick_${MODE}" \
        --output_path "logs/quick_v5_${DATE_TAG}/v5_${MODE}"

    echo "Done: v5 ${MODE}"
}

echo "v5 quick eval (${LIMIT} stratified-random samples x 3 conditions)"

run_eval "g0"     ""
run_eval "gplus"  "${VSTI_GUIDANCE}"
run_eval "gminus" "${VSTI_GUIDANCE}"

echo ""
echo "Done. Results: logs/quick_v5_${DATE_TAG}/"
echo "Summary: python compare_v5_baseline.py logs/quick_v5_${DATE_TAG}/"
