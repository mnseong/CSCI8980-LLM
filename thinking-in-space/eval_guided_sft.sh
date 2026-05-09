#!/bin/bash
# Full VSTi-Bench evaluation on the failure-aware SFT checkpoint
# (3 conditions x 6042 samples; roughly a day on a single GPU).
#
# Outputs to logs/<date>/sft_vstibench_{g0,gplus,gminus}/.
#
# Usage:
#   bash eval_guided_sft.sh              # all 3 conditions
#   bash eval_guided_sft.sh g0           # only g0
#   bash eval_guided_sft.sh gminus       # only g-

set -e

export CUDA_VISIBLE_DEVICES=0
export LMMS_EVAL_LAUNCHER="accelerate"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GUIDANCE_DIR="${SCRIPT_DIR}/guidance_data"
DATE_TAG=$(TZ="America/New_York" date "+%Y%m%d")

SFT_CKPT="/home/minseong/src/VLM-3R/work_dirs_auto_eval/llava_video_7b_qwen2_vlm_3r_failure_aware_sft"
MODEL_ARGS="pretrained=${SFT_CKPT},model_base=lmms-lab/LLaVA-NeXT-Video-7B-Qwen2,model_name=llava_qwen_lora,conv_template=qwen_1_5,max_frames_num=32"

FILTER_MODE="${1:-all}"
VSTI_GUIDANCE="${GUIDANCE_DIR}/vstibench_guidance.json"

run_eval() {
    local MODE=$1
    local GUIDANCE_JSON=$2

    echo ""
    echo "[SFT] vstibench guidance=${MODE}"
    echo "----------------------------------------------------------------"

    export GUIDANCE_MODE="${MODE}"
    export GUIDANCE_FILE="${GUIDANCE_JSON}"
    export LMMS_EVAL_OUTPUT_PATH="logs/${DATE_TAG}/sft_vstibench_${MODE}"

    accelerate launch \
        --num_processes=1 \
        -m lmms_eval \
        --model vlm_3r \
        --model_args "${MODEL_ARGS}" \
        --tasks "vstibench_guided" \
        --batch_size 1 \
        --log_samples \
        --log_samples_suffix "vlm_3r_7b_sft_${MODE}" \
        --output_path "logs/${DATE_TAG}/sft_vstibench_${MODE}"

    echo "Done: SFT ${MODE}"
}

should_run() { [[ "$FILTER_MODE" == "all" || "$FILTER_MODE" == "$1" ]]; }

echo "SFT model full evaluation"
echo "Checkpoint: ${SFT_CKPT}"

if should_run "g0";     then run_eval "g0"     ""; fi
if should_run "gplus";  then run_eval "gplus"  "${VSTI_GUIDANCE}"; fi
if should_run "gminus"; then run_eval "gminus" "${VSTI_GUIDANCE}"; fi

echo ""
echo "Done. Results: logs/${DATE_TAG}/"
