#!/usr/bin/env bash
set -euo pipefail

# -----------------------------------------------------------------------------
# 这个脚本用于做一个最小可验证的 online train smoke test。
#
# 测试目标：
# 1. 使用 /mnt/data/users/wendi/openpi/data/towel_100 作为离线数据来源。
# 2. 使用 config-name=pi05_iPhoneSingle_towelv10_200 启动训练。
# 3. 训练过程中轮询本地目录 local_lerobot_data_root。
# 4. 在另一个终端里把新的 zarr 数据转成独立的 LeRobot 子目录，再移动到监听目录。
# 5. 通过训练日志和 online dataset 元数据增长，证明 online 数据被成功追加。
#
# 重要说明：
# - 当前 online 路径不是操作系统级别的“实时文件监控”，而是训练循环按 fetch_interval 轮询目录。
# - 监听目录下的“每个一级子目录”都必须是一个完整的 LeRobot 数据集，也就是子目录中直接有 meta/ 和 data/。
# - 不要把 replay_buffer.zarr 直接扔到监听目录；必须先转成 LeRobot 子目录。
# - 训练进程会按“目录路径”去重，所以每次追加在线数据时，请使用新的 episode 名称，例如 ep_001、ep_002。
#
# 建议使用方式：
#
# 终端 A：
#   bash scripts/online_train_towel_smoke_test.sh prepare_offline
#   bash scripts/online_train_towel_smoke_test.sh start_train
#
# 终端 B：
#   bash scripts/online_train_towel_smoke_test.sh add_demo_1
#   bash scripts/online_train_towel_smoke_test.sh add_demo_2
#   bash scripts/online_train_towel_smoke_test.sh check_online
#
# 如需查看完整步骤：
#   bash scripts/online_train_towel_smoke_test.sh print_workflow
# -----------------------------------------------------------------------------

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# 允许你通过环境变量覆盖默认值。
export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-/home/zimo/.cache/huggingface/lerobot}"
export CONFIG_NAME="${CONFIG_NAME:-pi05_iPhoneSingle_towelv10_200}"

# 注意：
# 这里为了复用 pi05_iPhoneSingle_towelv10_200 这套 config，
# 会把 towel_100 转换到 repo_id=flexiv/towelv10_200 下。
# 这适合做 smoke test，但不是“数据名和实验名严格匹配”的正式实验。
export OFFLINE_ZARR_PATH="${OFFLINE_ZARR_PATH:-/mnt/data/users/wendi/openpi/data/towel_100/replay_buffer.zarr}"
export OFFLINE_REPO_ID="${OFFLINE_REPO_ID:-flexiv/towelv10_200}"

export ONLINE_REPO_ID="${ONLINE_REPO_ID:-flexiv/towelv10_200_online_smoke}"
export EXP_NAME="${EXP_NAME:-towel_online_smoke}"
export TASK_DESCRIPTION="${TASK_DESCRIPTION:-Fold the towel twice into a triangle.}"
export ROBOT_TYPE="${ROBOT_TYPE:-single_iphone_flexiv}"
export FPS="${FPS:-10}"
export FETCH_INTERVAL="${FETCH_INTERVAL:-1}"

# 这套 config 的 batch_size=64。当前机器一般是 8 卡，64 可以整除 8。
# 如果你只想用更少的 GPU，这个 config 就需要一起改 batch_size，否则训练脚本会报错。
export USED_GPUS="${USED_GPUS:-0,1,2,3,4,5,6,7}"
export INIT_CHECKPOINT="${INIT_CHECKPOINT:-}"

# 监听目录和中转目录都放在 HF_LEROBOT_HOME 下面，保证 mv 是同盘原子移动，
# 避免训练进程扫描到半成品目录。
export WATCH_ROOT="${WATCH_ROOT:-${HF_LEROBOT_HOME}/local_towel_online_watch}"
export STAGE_ROOT="${STAGE_ROOT:-${HF_LEROBOT_HOME}/local_towel_online_stage}"

# 训练日志保存位置。后面 check_online / tail_log 都会用这个文件。
export LOG_FILE="${LOG_FILE:-/tmp/towel_online_smoke.log}"

# 两个演示用在线数据源。你也可以不用它们，直接调用 add_online <zarr_path> <episode_name>。
export ONLINE_ZARR_1="${ONLINE_ZARR_1:-/mnt/data/users/wendi/openpi/data/towel_dagger_50/replay_buffer.zarr}"
export ONLINE_ZARR_2="${ONLINE_ZARR_2:-/mnt/data/users/wendi/openpi/data/towel_dagger_v2_50/replay_buffer.zarr}"

die() {
  echo "[ERROR] $*" >&2
  exit 1
}

info() {
  echo "[INFO] $*"
}

require_file() {
  local path="$1"
  [[ -f "${path}" ]] || die "文件不存在: ${path}"
}

require_dir() {
  local path="$1"
  [[ -d "${path}" ]] || die "目录不存在: ${path}"
}

online_dataset_path() {
  python - <<'PY'
import os
from pathlib import Path

hf_home = Path(os.environ["HF_LEROBOT_HOME"])
repo_id = Path(os.environ["ONLINE_REPO_ID"])
print(hf_home / repo_id)
PY
}

offline_dataset_path() {
  python - <<'PY'
import os
from pathlib import Path

hf_home = Path(os.environ["HF_LEROBOT_HOME"])
repo_id = Path(os.environ["OFFLINE_REPO_ID"])
print(hf_home / repo_id)
PY
}

show_config() {
  cat <<EOF
[CONFIG]
REPO_ROOT=${REPO_ROOT}
HF_LEROBOT_HOME=${HF_LEROBOT_HOME}
CONFIG_NAME=${CONFIG_NAME}
OFFLINE_ZARR_PATH=${OFFLINE_ZARR_PATH}
OFFLINE_REPO_ID=${OFFLINE_REPO_ID}
ONLINE_REPO_ID=${ONLINE_REPO_ID}
EXP_NAME=${EXP_NAME}
TASK_DESCRIPTION=${TASK_DESCRIPTION}
ROBOT_TYPE=${ROBOT_TYPE}
FPS=${FPS}
FETCH_INTERVAL=${FETCH_INTERVAL}
USED_GPUS=${USED_GPUS}
WATCH_ROOT=${WATCH_ROOT}
STAGE_ROOT=${STAGE_ROOT}
LOG_FILE=${LOG_FILE}
ONLINE_ZARR_1=${ONLINE_ZARR_1}
ONLINE_ZARR_2=${ONLINE_ZARR_2}
EOF
}

write_single_iphone_yaml() {
  local yaml_path="$1"
  local zarr_path="$2"

  cat > "${yaml_path}" <<EOF
data:
  - "${zarr_path}"
task:
  - "${TASK_DESCRIPTION}"
features:
  left_wrist_img:
    dtype: "image"
    shape: [224, 224, 3]
    names: ["height", "width", "channel"]
  state:
    dtype: "float32"
    shape: [7]
    names: ["state"]
  actions:
    dtype: "float32"
    shape: [7]
    names: ["actions"]
EOF
}

preflight() {
  require_file "${REPO_ROOT}/scripts/train_online_dagger.py"
  require_file "${REPO_ROOT}/preprocess_data/iphone_zarr_to_lerobot.py"
  require_file "${REPO_ROOT}/scripts/compute_norm_stats.py"
  require_file "${OFFLINE_ZARR_PATH}"
  mkdir -p "${HF_LEROBOT_HOME}" "${WATCH_ROOT}" "${STAGE_ROOT}"
}

prepare_offline() {
  preflight
  local yaml_path="/tmp/towel_100_offline_smoke.yaml"
  local offline_path
  offline_path="$(offline_dataset_path)"

  info "准备离线数据。会把 ${OFFLINE_ZARR_PATH} 转成 LeRobot 数据集 ${OFFLINE_REPO_ID}"
  info "输出目录: ${offline_path}"

  # 这里清理的是本次 smoke test 专用目录，不会碰你的其它 repo。
  rm -rf "${WATCH_ROOT}"/* "${STAGE_ROOT}"/*

  write_single_iphone_yaml "${yaml_path}" "${OFFLINE_ZARR_PATH}"

  # 把 zarr 离线数据转成 config 能直接读取的 LeRobot 数据集。
  uv run python preprocess_data/iphone_zarr_to_lerobot.py \
    "${yaml_path}" \
    "${OFFLINE_REPO_ID}" \
    --fps "${FPS}" \
    --robot_type "${ROBOT_TYPE}"

  # 训练会读取 norm stats；如果没有这一步，后面会直接报错。
  uv run python scripts/compute_norm_stats.py \
    --config-name "${CONFIG_NAME}"

  # 打印转换后的离线数据集元数据，确认离线集已经就绪。
  uv run python - <<'PY'
import os
from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata

repo_id = os.environ["OFFLINE_REPO_ID"]
meta = LeRobotDatasetMetadata(repo_id)
print(f"[OFFLINE_DATASET] repo_id={repo_id}")
print(f"[OFFLINE_DATASET] total_episodes={meta.total_episodes}")
print(f"[OFFLINE_DATASET] total_frames={meta.total_frames}")
print(f"[OFFLINE_DATASET] fps={meta.fps}")
PY

  info "离线数据准备完成。现在可以在另一个终端执行 start_train。"
}

start_train() {
  preflight
  local offline_path
  offline_path="$(offline_dataset_path)"

  require_dir "${offline_path}"

  # 做一个轻量预检查，避免 batch_size 和可见设备数不匹配时把问题误认为 online 路径故障。
  CUDA_VISIBLE_DEVICES="${USED_GPUS}" uv run python - <<'PY'
import os
import jax

device_count = jax.device_count()
if device_count == 0:
    raise SystemExit("没有检测到可用 JAX 设备。")
if 64 % device_count != 0:
    raise SystemExit(f"当前可见设备数为 {device_count}，但 config batch_size=64 不能整除该设备数。请修改 USED_GPUS 或修改 config。")
print(f"[PRECHECK] visible_jax_devices={device_count}")
PY

  info "开始训练。这个命令会阻塞当前终端，请在另一个终端执行 add_online。"
  info "日志文件: ${LOG_FILE}"
  rm -f "${LOG_FILE}"

  # online_repo_id 对应的在线数据集会在训练初始化时被重新创建。
  # 训练脚本会每 fetch_interval 个 step 轮询 WATCH_ROOT，并把新 LeRobot 子目录追加到 online dataset。
  local -a cmd=(
    uv run python -u scripts/train_online_dagger.py
    --config-name "${CONFIG_NAME}"
    --exp-name "${EXP_NAME}"
    --overwrite
    --online-repo-id "${ONLINE_REPO_ID}"
    --local-lerobot-data-root "${WATCH_ROOT}"
    --fetch-interval "${FETCH_INTERVAL}"
    --identifier ""
    --datacloud-endpoint ""
    --robot-type "${ROBOT_TYPE}"
    --fps "${FPS}"
    --task-description "${TASK_DESCRIPTION}"
  )

  if [[ -n "${INIT_CHECKPOINT}" ]]; then
    cmd+=(--init-checkpoint "${INIT_CHECKPOINT}")
  fi

  WANDB_MODE=disabled CUDA_VISIBLE_DEVICES="${USED_GPUS}" "${cmd[@]}" 2>&1 | tee "${LOG_FILE}"
}

add_online() {
  preflight

  # 用法示例：
  #   bash scripts/online_train_towel_smoke_test.sh add_online \
  #     /mnt/data/users/wendi/openpi/data/towel_dagger_50/replay_buffer.zarr ep_001
  local zarr_path="${1:-}"
  local episode_name="${2:-}"

  [[ -n "${zarr_path}" ]] || die "缺少 zarr 路径。用法: add_online <zarr_path> <episode_name>"
  [[ -n "${episode_name}" ]] || die "缺少 episode 名称。用法: add_online <zarr_path> <episode_name>"

  require_file "${zarr_path}"
  mkdir -p "${WATCH_ROOT}" "${STAGE_ROOT}"

  local stage_dataset_path="${STAGE_ROOT}/${episode_name}"
  local watch_dataset_path="${WATCH_ROOT}/${episode_name}"
  local yaml_path="/tmp/${episode_name}_online_smoke.yaml"

  # 一个训练进程里会按路径去重，所以每次 episode_name 都必须是新名字。
  [[ ! -e "${stage_dataset_path}" ]] || die "中转目录已存在，请换一个新的 episode 名称: ${stage_dataset_path}"
  [[ ! -e "${watch_dataset_path}" ]] || die "监听目录下已存在同名数据集，请换一个新的 episode 名称: ${watch_dataset_path}"

  write_single_iphone_yaml "${yaml_path}" "${zarr_path}"

  info "先把 zarr 转换到中转目录，再整体移动到监听目录。"
  info "zarr_path=${zarr_path}"
  info "stage_dataset_path=${stage_dataset_path}"
  info "watch_dataset_path=${watch_dataset_path}"

  uv run python preprocess_data/iphone_zarr_to_lerobot.py \
    "${yaml_path}" \
    "${stage_dataset_path}" \
    --fps "${FPS}" \
    --robot_type "${ROBOT_TYPE}"

  # 使用 mv 而不是边写边生成到 WATCH_ROOT，避免训练进程在目录还没写完时提前扫描到。
  mv "${stage_dataset_path}" "${watch_dataset_path}"

  info "新的在线 LeRobot 数据已经放入监听目录。等待训练进程下一轮 fetch。"
}

add_demo_1() {
  add_online "${ONLINE_ZARR_1}" "ep_001"
}

add_demo_2() {
  add_online "${ONLINE_ZARR_2}" "ep_002"
}

check_online() {
  preflight
  local online_path
  online_path="$(online_dataset_path)"

  info "检查监听目录下已经放入的 LeRobot 子目录"
  find "${WATCH_ROOT}" -mindepth 1 -maxdepth 1 -type d | sort || true

  info "抓取训练日志中的关键在线追加信息"
  if [[ -f "${LOG_FILE}" ]]; then
    grep -E "Loaded .* episodes from local LeRobot dataset|Loaded .* episodes from local LeRobot datasets under|Online dataset updated|Added .* new episodes at step" "${LOG_FILE}" || true
  else
    info "日志文件还不存在: ${LOG_FILE}"
  fi

  # 训练启动后，这个 repo 会被创建。这里直接读 online dataset 元数据，确认在线 episode 和 frame 是否增长。
  if [[ -d "${online_path}" ]]; then
    uv run python - <<'PY'
import os
from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata

repo_id = os.environ["ONLINE_REPO_ID"]
meta = LeRobotDatasetMetadata(repo_id)
print(f"[ONLINE_DATASET] repo_id={repo_id}")
print(f"[ONLINE_DATASET] total_episodes={meta.total_episodes}")
print(f"[ONLINE_DATASET] total_frames={meta.total_frames}")
print(f"[ONLINE_DATASET] fps={meta.fps}")
PY
  else
    info "online dataset 目录还不存在，说明训练可能尚未启动到创建 online dataset 的阶段。"
  fi
}

tail_log() {
  if [[ -f "${LOG_FILE}" ]]; then
    tail -n 100 -f "${LOG_FILE}"
  else
    die "日志文件不存在: ${LOG_FILE}"
  fi
}

reset_runtime_dirs() {
  local online_path
  online_path="$(online_dataset_path)"

  info "清理本次 smoke test 的运行目录"
  rm -rf "${WATCH_ROOT}" "${STAGE_ROOT}" "${online_path}"
  rm -f "${LOG_FILE}"
  mkdir -p "${WATCH_ROOT}" "${STAGE_ROOT}"
  info "清理完成"
}

print_workflow() {
  cat <<EOF
推荐执行顺序
==============

1. 先准备离线数据和 norm stats：
   bash scripts/online_train_towel_smoke_test.sh prepare_offline

2. 在终端 A 启动训练：
   bash scripts/online_train_towel_smoke_test.sh start_train

3. 在终端 B 追加第一批在线数据：
   bash scripts/online_train_towel_smoke_test.sh add_demo_1

4. 在终端 B 追加第二批在线数据：
   bash scripts/online_train_towel_smoke_test.sh add_demo_2

5. 在终端 B 检查是否真的追加成功：
   bash scripts/online_train_towel_smoke_test.sh check_online

6. 如果你想实时看日志：
   bash scripts/online_train_towel_smoke_test.sh tail_log

手动指定在线 zarr 数据的通用用法
============================

   bash scripts/online_train_towel_smoke_test.sh add_online \\
     /mnt/data/users/wendi/openpi/data/towel_dagger_50/replay_buffer.zarr \\
     ep_003

如何判断 online train 成功
========================

训练日志中应该出现这些关键词：
  - Loaded X episodes from local LeRobot dataset ...
  - Loaded X episodes from local LeRobot datasets under ...
  - Online dataset updated: X episodes, Y samples
  - Added X new episodes at step S

另外，check_online 会直接读取 ONLINE_REPO_ID 对应的数据集元数据。
只要 total_episodes / total_frames 在你 add_online 之后继续增长，就说明新的本地 LeRobot 数据已经被训练进程追加到了 online dataset 中。
EOF
}

usage() {
  cat <<EOF
用法:
  bash scripts/online_train_towel_smoke_test.sh <command>

commands:
  show_config         打印当前脚本使用的所有关键变量
  prepare_offline     把 towel_100 转成 OFFLINE_REPO_ID，并计算 norm stats
  start_train         启动 online train，并轮询 WATCH_ROOT
  add_online          把指定 zarr 转成 LeRobot 子目录并移动到 WATCH_ROOT
  add_demo_1          等价于 add_online "\${ONLINE_ZARR_1}" ep_001
  add_demo_2          等价于 add_online "\${ONLINE_ZARR_2}" ep_002
  check_online        查看关键日志并打印 online dataset 元数据
  tail_log            实时查看训练日志
  reset_runtime_dirs  清理本次 smoke test 的 watch/stage/online/log 目录
  print_workflow      打印推荐的完整测试流程

示例:
  bash scripts/online_train_towel_smoke_test.sh prepare_offline
  bash scripts/online_train_towel_smoke_test.sh start_train
  bash scripts/online_train_towel_smoke_test.sh add_demo_1
  bash scripts/online_train_towel_smoke_test.sh check_online
EOF
}

main() {
  local cmd="${1:-}"
  case "${cmd}" in
    show_config)
      show_config
      ;;
    prepare_offline)
      prepare_offline
      ;;
    start_train)
      start_train
      ;;
    add_online)
      shift
      add_online "$@"
      ;;
    add_demo_1)
      add_demo_1
      ;;
    add_demo_2)
      add_demo_2
      ;;
    check_online)
      check_online
      ;;
    tail_log)
      tail_log
      ;;
    reset_runtime_dirs)
      reset_runtime_dirs
      ;;
    print_workflow)
      print_workflow
      ;;
    ""|-h|--help|help)
      usage
      ;;
    *)
      die "未知命令: ${cmd}"
      ;;
  esac
}

main "$@"
