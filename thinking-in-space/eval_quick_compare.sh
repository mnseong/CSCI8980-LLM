#!/bin/bash
# Quick g0 + g- comparison between baseline and the SFT model on a small subset
# (default 50 samples). Useful for fast iteration before running the full eval.
#
# Usage:
#   bash eval_quick_compare.sh              # 50 samples
#   bash eval_quick_compare.sh 30           # 30 samples
#   LIMIT=100 bash eval_quick_compare.sh    # via env var

set -e

export CUDA_VISIBLE_DEVICES=0
export LMMS_EVAL_LAUNCHER="accelerate"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GUIDANCE_DIR="${SCRIPT_DIR}/guidance_data"
DATE_TAG=$(TZ="America/New_York" date "+%Y%m%d_%H%M")

LIMIT=${1:-${LIMIT:-50}}

BASELINE_MODEL="pretrained=Journey9ni/vlm-3r-llava-qwen2-lora,model_base=lmms-lab/LLaVA-NeXT-Video-7B-Qwen2,conv_template=qwen_1_5,max_frames_num=32"
# Pass model_name=llava_qwen_lora explicitly: builder.py uses path-name matching
# to pick the LoRA loader, but our local checkpoint dir does not contain "lora".
SFT_MODEL="pretrained=/home/minseong/src/VLM-3R/work_dirs_auto_eval/llava_video_7b_qwen2_vlm_3r_failure_aware_sft,model_base=lmms-lab/LLaVA-NeXT-Video-7B-Qwen2,model_name=llava_qwen_lora,conv_template=qwen_1_5,max_frames_num=32"

VSTI_GUIDANCE="${GUIDANCE_DIR}/vstibench_guidance.json"

run_eval() {
    local MODEL_NAME=$1
    local MODEL_ARGS=$2
    local MODE=$3
    local GUIDANCE_JSON=$4

    echo ""
    echo "[${MODEL_NAME}] guidance=${MODE}  limit=${LIMIT}"
    echo "----------------------------------------------------------------"

    export GUIDANCE_MODE="${MODE}"
    export GUIDANCE_FILE="${GUIDANCE_JSON}"
    export LMMS_EVAL_OUTPUT_PATH="logs/quick_${DATE_TAG}/${MODEL_NAME}_${MODE}"

    accelerate launch \
        --num_processes=1 \
        -m lmms_eval \
        --model vlm_3r \
        --model_args "${MODEL_ARGS}" \
        --tasks "vstibench_guided" \
        --batch_size 1 \
        --limit "${LIMIT}" \
        --log_samples \
        --log_samples_suffix "vlm_3r_7b_quick_${MODEL_NAME}_${MODE}" \
        --output_path "logs/quick_${DATE_TAG}/${MODEL_NAME}_${MODE}"

    echo "Done: ${MODEL_NAME} ${MODE}"
}

echo "Quick comparison (${LIMIT} samples per condition)"

run_eval "baseline" "${BASELINE_MODEL}" "g0"     ""
run_eval "baseline" "${BASELINE_MODEL}" "gminus" "${VSTI_GUIDANCE}"
run_eval "sft"      "${SFT_MODEL}"      "g0"     ""
run_eval "sft"      "${SFT_MODEL}"      "gminus" "${VSTI_GUIDANCE}"

echo ""
echo "Done. Results: logs/quick_${DATE_TAG}/"
echo "Summary: python compare_quick.py logs/quick_${DATE_TAG}/"
