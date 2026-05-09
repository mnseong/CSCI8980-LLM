#!/bin/bash
# Failure-aware SFT (v1) for VLM-3R.
#
# Continues fine-tuning VLM-3R on a failure-mode-aware training set generated
# from the controlled guidance evaluation (g0 / g+ / g-). The dataset must be
# built first via thinking-in-space/build_sft_dataset.py. Videos referenced by
# the JSON should live under $VIDEO_FOLDER (the HuggingFace vstibench cache
# works as-is).

NUM_GPUS_PER_NODE=${NUM_GPUS_PER_NODE:-1}
MASTER_ADDR="localhost"
MASTER_PORT=${MASTER_PORT:-30001}

# Force a known CUDA arch so DeepSpeed extensions don't pass "compute_1." to nvcc
# on Blackwell (compute 12.x).
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"
export TORCHINDUCTOR_DISABLE="${TORCHINDUCTOR_DISABLE:-0}"

IMAGE_FOLDER="data/vlm_3r_data"
VIDEO_FOLDER="${HOME}/.cache/huggingface/vstibench"
DATA_YAML="scripts/VLM_3R/failure_aware_data.yaml"

SUFFIX="vlm_3r_failure_aware_sft"
NUM_TRAIN_EPOCHS=2
SAVE_TOTAL_LIMIT=3
GRADIENT_ACCUMULATION_STEPS=16
LEARNING_RATE=5e-6

SPATIAL_TOWER="cut3r"
FUSION_BLOCK="cross_attention"
SPATIAL_TOWER_SELECT_FEATURE="all"
SPATIAL_FEATURE_DIM="768"
TUNE_MM_MLP_ADAPTER=True

VISION_MODEL_VERSION="google/siglip-so400m-patch14-384"
PROMPT_VERSION="qwen_1_5"

PREV_STAGE_CHECKPOINT=${PREV_STAGE_CHECKPOINT:-"lmms-lab/LLaVA-NeXT-Video-7B-Qwen2"}
MID_RUN_NAME="llava_video_7b_qwen2_${SUFFIX}"

ACCELERATE_CPU_AFFINITY=1 torchrun \
    --nproc_per_node=$NUM_GPUS_PER_NODE \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    llava/train/train_mem.py \
    --deepspeed scripts/zero2_torch_adam.json \
    --model_name_or_path $PREV_STAGE_CHECKPOINT \
    --lora_enable True \
    --lora_r 128 \
    --lora_alpha 256 \
    --num_train_epochs $NUM_TRAIN_EPOCHS \
    --save_total_limit $SAVE_TOTAL_LIMIT \
    --spatial_tower $SPATIAL_TOWER \
    --spatial_tower_select_feature $SPATIAL_TOWER_SELECT_FEATURE \
    --spatial_feature_dim $SPATIAL_FEATURE_DIM \
    --fusion_block $FUSION_BLOCK \
    --tune_spatial_tower False \
    --tune_fusion_block True \
    --tune_mm_mlp_adapter $TUNE_MM_MLP_ADAPTER \
    --version $PROMPT_VERSION \
    --data_path $DATA_YAML \
    --image_folder $IMAGE_FOLDER \
    --video_folder $VIDEO_FOLDER \
    --vision_tower ${VISION_MODEL_VERSION} \
    --mm_projector_type mlp2x_gelu \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --group_by_modality_length True \
    --image_aspect_ratio anyres_max_9 \
    --image_grid_pinpoints  "(1x1),...,(6x6)" \
    --mm_patch_merge_type spatial_unpad \
    --bf16 True \
    --run_name $SUFFIX \
    --output_dir work_dirs_auto_eval/$MID_RUN_NAME \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps $GRADIENT_ACCUMULATION_STEPS \
    --evaluation_strategy "no" \
    --save_strategy "epoch" \
    --learning_rate $LEARNING_RATE \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 32768 \
    --gradient_checkpointing True \
    --dataloader_num_workers 2 \
    --lazy_preprocess True \
    --report_to wandb \
    --dataloader_drop_last True \
    --frames_upbound 32 \
    --mm_newline_position grid \
    --add_time_instruction True \
    --force_sample True \
    --mm_spatial_pool_stride 2

exit 0
