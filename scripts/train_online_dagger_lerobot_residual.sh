#!/usr/bin/env bash

: "${OPENPI_JAX_DEBUG:=0}"
export OPENPI_JAX_DEBUG
# This shell entrypoint is for unattended training. Use the VSCode launch
# configuration when an interactive debugpy breakpoint is needed.
: "${OPENPI_JAX_DEBUG_BREAK:=0}"
: "${OPENPI_JAX_DEBUG_TAGS:=residual/targets,residual/prediction,train/metrics}"
: "${JAX_DEBUG_NANS:=0}"
: "${XLA_PYTHON_CLIENT_MEM_FRACTION:=0.95}"
: "${WANDB_MODE:=disabled}"
export OPENPI_JAX_DEBUG_BREAK OPENPI_JAX_DEBUG_TAGS JAX_DEBUG_NANS
export XLA_PYTHON_CLIENT_MEM_FRACTION WANDB_MODE
export OPENPI_RESIDUAL_CROSS_ATTN_MASK_PATH=/home/wendi/Desktop/openpi/residual_cross_attn_mask.png

: "${OPENPI_RESUME:=1}"
export OPENPI_RESUME

exp_name="${OPENPI_EXP_NAME:-towelv13_100_residual_online_manual_20260807}"
base_init_checkpoint="${OPENPI_BASE_INIT_CHECKPOINT:-/home/wendi/Desktop/openpi/checkpoints/pi05_iPhoneSingle_towelv13_100_reactive/towelv13_100_reactive_run1/29999/params}"
residual_init_checkpoint="${OPENPI_RESIDUAL_INIT_CHECKPOINT:-/home/wendi/Desktop/openpi/checkpoints/pi05_iPhoneSingle_towelv13_100_residual/towelv13_100_residual_online_manual_20260807/500/params}"
save_interval="${OPENPI_SAVE_INTERVAL:-100}"
log_interval="${OPENPI_LOG_INTERVAL:-5}"
fetch_interval="${OPENPI_FETCH_INTERVAL:-1}"
prefetch_batches="${OPENPI_PREFETCH_BATCHES:-2}"
sampler_update_interval="${OPENPI_SAMPLER_UPDATE_INTERVAL:-10}"
batch_size="${OPENPI_BATCH_SIZE:-}"

run_mode_args=(--overwrite)
if [[ "${OPENPI_RESUME:-0}" == "1" ]]; then
    run_mode_args=(--resume)
fi

step_args=()
if [[ -n "${OPENPI_NUM_TRAIN_STEPS:-}" ]]; then
    step_args=(--num-train-steps "${OPENPI_NUM_TRAIN_STEPS}")
fi

batch_args=()
if [[ -n "${batch_size}" ]]; then
    batch_args=(--batch-size "${batch_size}")
fi

init_args=(--base-init-checkpoint "${base_init_checkpoint}")
if [[ -n "${residual_init_checkpoint}" ]]; then
    init_args+=(--residual-init-checkpoint "${residual_init_checkpoint}")
fi
# Backward-compatible environment names. New runs should set the two explicit
# checkpoint variables above.
if [[ -n "${OPENPI_INIT_CHECKPOINT:-}" ]]; then
    init_args=(--base-init-checkpoint "${OPENPI_INIT_CHECKPOINT}")
    if [[ "${OPENPI_INIT_CHECKPOINT_IS_RESIDUAL:-0}" == "1" ]]; then
        init_args=(--residual-init-checkpoint "${OPENPI_INIT_CHECKPOINT}")
    fi
fi

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
.venv/bin/python scripts/train_online_dagger.py \
    --config-name pi05_iPhoneSingle_towelv13_100_residual \
    --exp-name "${exp_name}" \
    "${init_args[@]}" \
    "${run_mode_args[@]}" \
    "${step_args[@]}" \
    "${batch_args[@]}" \
    --datacloud-endpoint '' \
    --identifier '' \
    --local-lerobot-data-root /home/wendi/.cache/huggingface/lerobot/flexiv/towelv13_100_online_local \
    --online-repo-id flexiv/towelv13_100_residual_online_manual \
    --fetch-interval "${fetch_interval}" \
    --robot-type single_iphone_flexiv \
    --fps 10 \
    --task-description 'Fold the towel twice into a triangle.' \
    --online-use-wrench \
    --save-interval "${save_interval}" \
    --log-interval "${log_interval}" \
    --prefetch-batches "${prefetch_batches}" \
    --sampler-update-interval "${sampler_update_interval}"
