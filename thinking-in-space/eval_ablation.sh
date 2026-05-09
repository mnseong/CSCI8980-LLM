#!/bin/bash
# Run quick g0 + g- comparison across multiple SFT variants on a small subset.
# Variants come from the VARIANTS env var (semicolon-separated NAME=PATH pairs)
# or from the default list below.
#
# Usage:
#   bash eval_ablation.sh                    # default variants, 100 samples
#   LIMIT=200 bash eval_ablation.sh          # 200 samples
#   VARIANTS="v2=path/to/v2;v3=path/to/v3" bash eval_ablation.sh

set -e

export CUDA_VISIBLE_DEVICES=0
export LMMS_EVAL_LAUNCHER="accelerate"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GUIDANCE_DIR="${SCRIPT_DIR}/guidance_data"
DATE_TAG=$(TZ="America/New_York" date "+%Y%m%d_%H%M")

LIMIT=${LIMIT:-100}

DEFAULT_VARIANTS=(
    "baseline=Journey9ni/vlm-3r-llava-qwen2-lora"
    "v1=/home/minseong/src/VLM-3R/work_dirs_auto_eval/llava_video_7b_qwen2_vlm_3r_failure_aware_sft"
    "v2_anchor=/home/minseong/src/VLM-3R/work_dirs_auto_eval/llava_video_7b_qwen2_failure_aware_v2_anchor"
    "v3_smalllora=/home/minseong/src/VLM-3R/work_dirs_auto_eval/llava_video_7b_qwen2_failure_aware_v3_smalllora"
    "v4_combined=/home/minseong/src/VLM-3R/work_dirs_auto_eval/llava_video_7b_qwen2_failure_aware_v4_combined"
)

if [ -z "${VARIANTS}" ]; then
    VARIANT_LIST=("${DEFAULT_VARIANTS[@]}")
else
    IFS=';' read -ra VARIANT_LIST <<< "${VARIANTS}"
fi

VSTI_GUIDANCE="${GUIDANCE_DIR}/vstibench_guidance.json"
BASE_LORA="model_base=lmms-lab/LLaVA-NeXT-Video-7B-Qwen2,conv_template=qwen_1_5,max_frames_num=32"

run_eval() {
    local NAME=$1
    local CKPT=$2
    local MODE=$3
    local GUIDANCE_JSON=$4

    echo ""
    echo "[$NAME] guidance=${MODE}  limit=${LIMIT}"
    echo "----------------------------------------------------------------"

    if [[ "${CKPT}" != *"Journey9ni"* ]]; then
        local MODEL_ARGS="pretrained=${CKPT},${BASE_LORA},model_name=llava_qwen_lora"
    else
        local MODEL_ARGS="pretrained=${CKPT},${BASE_LORA}"
    fi

    export GUIDANCE_MODE="${MODE}"
    export GUIDANCE_FILE="${GUIDANCE_JSON}"
    export LMMS_EVAL_OUTPUT_PATH="logs/ablation_${DATE_TAG}/${NAME}_${MODE}"

    accelerate launch \
        --num_processes=1 \
        -m lmms_eval \
        --model vlm_3r \
        --model_args "${MODEL_ARGS}" \
        --tasks "vstibench_guided" \
        --batch_size 1 \
        --limit "${LIMIT}" \
        --log_samples \
        --log_samples_suffix "ablation_${NAME}_${MODE}" \
        --output_path "logs/ablation_${DATE_TAG}/${NAME}_${MODE}"

    echo "Done: ${NAME} ${MODE}"
}

echo "Ablation study: ${LIMIT} samples per condition, ${#VARIANT_LIST[@]} variants"

for v in "${VARIANT_LIST[@]}"; do
    NAME="${v%%=*}"
    CKPT="${v#*=}"
    if [[ "${CKPT}" != "Journey9ni"* && ! -d "${CKPT}" ]]; then
        echo "[skip] ${NAME}: checkpoint not found at ${CKPT}"
        continue
    fi
    run_eval "${NAME}" "${CKPT}" "g0"     ""
    run_eval "${NAME}" "${CKPT}" "gminus" "${VSTI_GUIDANCE}"
done

echo ""
echo "Done. Results: logs/ablation_${DATE_TAG}/"
echo "Summary: python compare_ablation.py logs/ablation_${DATE_TAG}/"
