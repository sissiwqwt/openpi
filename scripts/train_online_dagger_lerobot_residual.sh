#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/.." && pwd)"
cd "${repo_root}"

python_bin="${OPENPI_PYTHON:-${repo_root}/.venv/bin/python}"
if [[ ! -x "${python_bin}" ]]; then
    echo "Python executable not found or not executable: ${python_bin}" >&2
    exit 1
fi

: "${OPENPI_JAX_DEBUG:=0}"
export OPENPI_JAX_DEBUG
# This shell entrypoint is for unattended training. Use the VSCode launch
# configuration when an interactive debugpy breakpoint is needed.
: "${OPENPI_JAX_DEBUG_BREAK:=0}"
: "${OPENPI_JAX_DEBUG_TAGS:=residual/targets,residual/prediction,train/metrics}"
: "${JAX_DEBUG_NANS:=0}"
: "${XLA_PYTHON_CLIENT_MEM_FRACTION:=0.95}"
: "${WANDB_MODE:=online}"
export OPENPI_JAX_DEBUG_BREAK OPENPI_JAX_DEBUG_TAGS JAX_DEBUG_NANS
export XLA_PYTHON_CLIENT_MEM_FRACTION WANDB_MODE
export OPENPI_RESIDUAL_CROSS_ATTN_MASK_PATH="${OPENPI_RESIDUAL_CROSS_ATTN_MASK_PATH:-${repo_root}/residual_cross_attn_mask.png}"

: "${OPENPI_RESUME:=0}"
: "${OPENPI_OVERWRITE:=1}"
export OPENPI_RESUME

exp_name="${OPENPI_EXP_NAME:-towel_v13_100_residual_v4_offline_0809_run1}"
base_init_checkpoint="${OPENPI_BASE_INIT_CHECKPOINT:-/home/wendi/Desktop/openpi/checkpoints/pi05_iPhoneSingle_towelv13_100_reactive/towelv13_100_reactive_run1/29999/params}"
residual_init_checkpoint="${OPENPI_RESIDUAL_INIT_CHECKPOINT:-}"
save_interval="${OPENPI_SAVE_INTERVAL:-1000}"
log_interval="${OPENPI_LOG_INTERVAL:-5}"
fetch_interval="${OPENPI_FETCH_INTERVAL:-1}"
prefetch_batches="${OPENPI_PREFETCH_BATCHES:-2}"
sampler_update_interval="${OPENPI_SAMPLER_UPDATE_INTERVAL:-10}"
batch_size="${OPENPI_BATCH_SIZE:-}"
residual_target_num_steps="${OPENPI_RESIDUAL_TARGET_NUM_STEPS:-10}"
residual_target_batch_size="${OPENPI_RESIDUAL_TARGET_BATCH_SIZE:-}"
gpu_ids="${OPENPI_CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
local_data_root="${OPENPI_LOCAL_LEROBOT_DATA_ROOT:-/home/wendi/.cache/huggingface/lerobot/flexiv/towel_v13_100_offline_local_residual}"
online_repo_id="${OPENPI_ONLINE_REPO_ID:-flexiv/towelv13_100_residual_offline}"
datacloud_endpoint="${OPENPI_DATACLOUD_ENDPOINT:-}"
identifier="${OPENPI_IDENTIFIER:-}"
robot_type="${OPENPI_ROBOT_TYPE:-single_iphone_flexiv}"
fps="${OPENPI_FPS:-10}"
task_description="${OPENPI_TASK_DESCRIPTION:-Fold the towel twice into a triangle.}"

if [[ "${OPENPI_RESUME:-0}" == "1" ]]; then
    run_mode_args=(--resume)
elif [[ "${OPENPI_OVERWRITE:-0}" == "1" ]]; then
    run_mode_args=(--overwrite)
else
    run_mode_args=()
fi
if [[ "${OPENPI_RESUME:-0}" == "1" && "${OPENPI_OVERWRITE:-0}" == "1" ]]; then
    echo "OPENPI_RESUME and OPENPI_OVERWRITE cannot both be 1." >&2
    exit 1
fi

step_args=()
if [[ -n "${OPENPI_NUM_TRAIN_STEPS:-}" ]]; then
    step_args=(--num-train-steps "${OPENPI_NUM_TRAIN_STEPS}")
fi

batch_args=()
if [[ -n "${batch_size}" ]]; then
    batch_args=(--batch-size "${batch_size}")
fi

residual_target_batch_args=()
if [[ -n "${residual_target_batch_size}" ]]; then
    residual_target_batch_args=(--residual-target-batch-size "${residual_target_batch_size}")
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

if [[ "${init_args[0]}" == "--base-init-checkpoint" && ! -d "${init_args[1]}" ]]; then
    echo "Base checkpoint params directory not found: ${init_args[1]}" >&2
    exit 1
fi
if [[ "${init_args[0]}" == "--residual-init-checkpoint" && ! -d "${init_args[1]}" ]]; then
    echo "Residual checkpoint params directory not found: ${init_args[1]}" >&2
    exit 1
fi
if [[ "${#init_args[@]}" -ge 4 && ! -d "${init_args[3]}" ]]; then
    echo "Residual checkpoint params directory not found: ${init_args[3]}" >&2
    exit 1
fi

CUDA_VISIBLE_DEVICES="${gpu_ids}" \
"${python_bin}" "${repo_root}/scripts/train_online_dagger.py" \
    --config-name pi05_iPhoneSingle_towelv13_100_residual \
    --exp-name "${exp_name}" \
    "${init_args[@]}" \
    "${run_mode_args[@]}" \
    "${step_args[@]}" \
    "${batch_args[@]}" \
    "${residual_target_batch_args[@]}" \
    --residual-target-num-steps "${residual_target_num_steps}" \
    --datacloud-endpoint "${datacloud_endpoint}" \
    --identifier "${identifier}" \
    --local-lerobot-data-root "${local_data_root}" \
    --online-repo-id "${online_repo_id}" \
    --fetch-interval "${fetch_interval}" \
    --robot-type "${robot_type}" \
    --fps "${fps}" \
    --task-description "${task_description}" \
    --online-use-wrench \
    --save-interval "${save_interval}" \
    --log-interval "${log_interval}" \
    --prefetch-batches "${prefetch_batches}" \
    --sampler-update-interval "${sampler_update_interval}"
