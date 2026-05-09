#!/bin/bash
# Run VLM-3R on VSI-Bench / VSTi-Bench under three guidance conditions:
#   g0     : no guidance
#   gplus  : correct guidance (consistent with the answer)
#   gminus : misleading guidance
#
# Usage:
#   bash eval_guided_all.sh              # all 6 (mode x bench)
#   bash eval_guided_all.sh gplus        # only g+ on both benchmarks
#   bash eval_guided_all.sh gminus vsi   # only g- on VSI-Bench

set -e

export CUDA_VISIBLE_DEVICES=0
export LMMS_EVAL_LAUNCHER="accelerate"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GUIDANCE_DIR="${SCRIPT_DIR}/guidance_data"
DATE_TAG=$(TZ="America/New_York" date "+%Y%m%d")

MODEL_ARGS="pretrained=Journey9ni/vlm-3r-llava-qwen2-lora,model_base=lmms-lab/LLaVA-NeXT-Video-7B-Qwen2,conv_template=qwen_1_5,max_frames_num=32"

FILTER_MODE="${1:-all}"
FILTER_BENCH="${2:-all}"

run_eval() {
    local BENCH=$1
    local MODE=$2
    local GUIDANCE_JSON=$3
    local BENCH_SHORT=$4

    echo ""
    echo "[${BENCH_SHORT}] guidance=${MODE}"
    echo "----------------------------------------------------------------"

    export GUIDANCE_MODE="${MODE}"
    export GUIDANCE_FILE="${GUIDANCE_JSON}"
    export LMMS_EVAL_OUTPUT_PATH="logs/${DATE_TAG}/${BENCH_SHORT}_${MODE}"

    accelerate launch \
        --num_processes=1 \
        -m lmms_eval \
        --model vlm_3r \
        --model_args "${MODEL_ARGS}" \
        --tasks "${BENCH}" \
        --batch_size 1 \
        --log_samples \
        --log_samples_suffix "vlm_3r_7b_${MODE}" \
        --output_path "logs/${DATE_TAG}/${BENCH_SHORT}_${MODE}"

    echo "Done: ${BENCH_SHORT} ${MODE}"
}

should_run() {
    local mode=$1
    local bench=$2
    [[ "$FILTER_MODE" == "all" || "$FILTER_MODE" == "$mode" ]] && \
    [[ "$FILTER_BENCH" == "all" || "$FILTER_BENCH" == "$bench" ]]
}

echo "VSI-Bench / VSTi-Bench guided evaluation"

VSI_GUIDANCE="${GUIDANCE_DIR}/vsibench_guidance.json"
if should_run "g0" "vsi";     then run_eval "vsibench_guided" "g0"     ""                "vsibench"; fi
if should_run "gplus" "vsi";  then run_eval "vsibench_guided" "gplus"  "${VSI_GUIDANCE}" "vsibench"; fi
if should_run "gminus" "vsi"; then run_eval "vsibench_guided" "gminus" "${VSI_GUIDANCE}" "vsibench"; fi

VSTI_GUIDANCE="${GUIDANCE_DIR}/vstibench_guidance.json"
if should_run "g0" "vsti";     then run_eval "vstibench_guided" "g0"     ""                 "vstibench"; fi
if should_run "gplus" "vsti";  then run_eval "vstibench_guided" "gplus"  "${VSTI_GUIDANCE}" "vstibench"; fi
if should_run "gminus" "vsti"; then run_eval "vstibench_guided" "gminus" "${VSTI_GUIDANCE}" "vstibench"; fi

echo ""
echo "All evaluations finished. Results: logs/${DATE_TAG}/"
