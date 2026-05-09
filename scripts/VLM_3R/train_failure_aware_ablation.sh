#!/bin/bash
# Failure-aware SFT, parameterized for ablation experiments. Hyperparameters
# can be overridden via environment variables: SUFFIX, DATA_YAML, LORA_R,
# LORA_ALPHA, LR, EPOCHS.
#
# Examples:
#   # Anchor samples (data change)
#   SUFFIX=v2_anchor DATA_YAML=scripts/VLM_3R/failure_aware_data_anchor.yaml \
#       bash scripts/VLM_3R/train_failure_aware_ablation.sh
#
#   # Smaller LoRA + lower LR
#   SUFFIX=v3_smalllora LORA_R=32 LORA_ALPHA=64 LR=1e-6 EPOCHS=1 \
#       bash scripts/VLM_3R/train_failure_aware_ablation.sh

NUM_GPUS_PER_NODE=${NUM_GPUS_PER_NODE:-1}
MASTER_ADDR="localhost"
MASTER_PORT=${MASTER_PORT:-30002}

export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"

SUFFIX=${SUFFIX:-ablation_default}
DATA_YAML=${DATA_YAML:-scripts/VLM_3R/failure_aware_data.yaml}
LORA_R=${LORA_R:-128}
LORA_ALPHA=${LORA_ALPHA:-256}
LR=${LR:-5e-6}
EPOCHS=${EPOCHS:-2}

IMAGE_FOLDER="data/vlm_3r_data"
VIDEO_FOLDER="${HOME}/.cache/huggingface/vstibench"

SPATIAL_TOWER="cut3r"
FUSION_BLOCK="cross_attention"
SPATIAL_TOWER_SELECT_FEATURE="all"
SPATIAL_FEATURE_DIM="768"
TUNE_MM_MLP_ADAPTER=True
GRADIENT_ACCUMULATION_STEPS=16
SAVE_TOTAL_LIMIT=2

VISION_MODEL_VERSION="google/siglip-so400m-patch14-384"
PROMPT_VERSION="qwen_1_5"
PREV_STAGE_CHECKPOINT=${PREV_STAGE_CHECKPOINT:-"lmms-lab/LLaVA-NeXT-Video-7B-Qwen2"}
MID_RUN_NAME="llava_video_7b_qwen2_failure_aware_${SUFFIX}"

echo "Ablation training: ${SUFFIX}"
echo "  DATA_YAML  = ${DATA_YAML}"
echo "  LORA_R     = ${LORA_R}"
echo "  LORA_ALPHA = ${LORA_ALPHA}"
echo "  LR         = ${LR}"
echo "  EPOCHS     = ${EPOCHS}"
echo "  OUTPUT     = work_dirs_auto_eval/${MID_RUN_NAME}"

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
    --lora_r $LORA_R \
    --lora_alpha $LORA_ALPHA \
    --num_train_epochs $EPOCHS \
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
    --learning_rate $LR \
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
