#!/usr/bin/env bash
set -euo pipefail

# 基于已经切好的 80/20 LeRobot 数据，做 online train smoke test。
#
# 数据布局：
# - offline dataset:
#   /mnt/workspace/users/zimo/openpi/.towel_80_20_split/hf_lerobot_home/flexiv/towelv10_200
# - online pool:
#   /mnt/workspace/users/zimo/openpi/.towel_80_20_split/online_pool/ep_080 ... ep_099
# - watch root:
#   /mnt/workspace/users/zimo/openpi/.towel_80_20_split/watch_root
#
# 用法：
#   bash scripts/run_towel_online_test_80_20.sh prepare
#   bash scripts/run_towel_online_test_80_20.sh start
#   bash scripts/run_towel_online_test_80_20.sh add 80
#   bash scripts/run_towel_online_test_80_20.sh add 81
#   bash scripts/run_towel_online_test_80_20.sh status
#   bash scripts/run_towel_online_test_80_20.sh tail-log

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON="${PYTHON:-${REPO_ROOT}/.venv/bin/python}"
SPLIT_BASE="${SPLIT_BASE:-${REPO_ROOT}/.towel_80_20_split}"
HF_LEROBOT_HOME_DIR="${HF_LEROBOT_HOME_DIR:-${SPLIT_BASE}/hf_lerobot_home}"
WATCH_ROOT="${WATCH_ROOT:-${SPLIT_BASE}/watch_root}"
ONLINE_POOL_ROOT="${ONLINE_POOL_ROOT:-${SPLIT_BASE}/online_pool}"
SUMMARY_PATH="${SUMMARY_PATH:-${SPLIT_BASE}/split_summary.json}"

CONFIG_NAME="${CONFIG_NAME:-pi05_iPhoneSingle_towelv10_200}"
OFFLINE_REPO_ID="${OFFLINE_REPO_ID:-flexiv/towelv10_200}"
ONLINE_REPO_ID="${ONLINE_REPO_ID:-flexiv/towelv10_200_online_test_80_20}"
EXP_NAME="${EXP_NAME:-towel_online_test_80_20}"
TASK_DESCRIPTION="${TASK_DESCRIPTION:-Fold the towel twice into a triangle.}"
ROBOT_TYPE="${ROBOT_TYPE:-single_iphone_flexiv}"
FPS="${FPS:-10}"
FETCH_INTERVAL="${FETCH_INTERVAL:-1}"
USED_GPUS="${USED_GPUS:-0,1,2,3,4,5,6,7}"
LOG_FILE="${LOG_FILE:-/tmp/towel_online_test_80_20.log}"
HF_DATASETS_CACHE_DIR="${HF_DATASETS_CACHE_DIR:-/tmp/hf_datasets_cache}"
OPENPI_DATA_HOME_DIR="${OPENPI_DATA_HOME_DIR:-/mnt/data/users/zimo/openpi/checkpoints}"

die() {
  echo "[ERROR] $*" >&2
  exit 1
}

info() {
  echo "[INFO] $*"
}

require_dir() {
  local path="$1"
  [[ -d "${path}" ]] || die "目录不存在: ${path}"
}

show_config() {
  cat <<EOF
[CONFIG]
REPO_ROOT=${REPO_ROOT}
PYTHON=${PYTHON}
SPLIT_BASE=${SPLIT_BASE}
HF_LEROBOT_HOME_DIR=${HF_LEROBOT_HOME_DIR}
WATCH_ROOT=${WATCH_ROOT}
ONLINE_POOL_ROOT=${ONLINE_POOL_ROOT}
SUMMARY_PATH=${SUMMARY_PATH}
CONFIG_NAME=${CONFIG_NAME}
OFFLINE_REPO_ID=${OFFLINE_REPO_ID}
ONLINE_REPO_ID=${ONLINE_REPO_ID}
EXP_NAME=${EXP_NAME}
TASK_DESCRIPTION=${TASK_DESCRIPTION}
ROBOT_TYPE=${ROBOT_TYPE}
FPS=${FPS}
FETCH_INTERVAL=${FETCH_INTERVAL}
USED_GPUS=${USED_GPUS}
LOG_FILE=${LOG_FILE}
HF_DATASETS_CACHE_DIR=${HF_DATASETS_CACHE_DIR}
OPENPI_DATA_HOME_DIR=${OPENPI_DATA_HOME_DIR}
EOF
}

preflight() {
  [[ -x "${PYTHON}" ]] || die "Python 不可执行: ${PYTHON}"
  require_dir "${HF_LEROBOT_HOME_DIR}"
  require_dir "${WATCH_ROOT}"
  require_dir "${ONLINE_POOL_ROOT}"
  [[ -f "${SUMMARY_PATH}" ]] || die "切分摘要不存在: ${SUMMARY_PATH}"
  require_dir "${HF_LEROBOT_HOME_DIR}/flexiv/towelv10_200"
}

prepare() {
  preflight
  mkdir -p "${HF_DATASETS_CACHE_DIR}" "${WATCH_ROOT}" "${OPENPI_DATA_HOME_DIR}"

  info "当前 watch_root 内已有的在线 episode 目录："
  find "${WATCH_ROOT}" -mindepth 1 -maxdepth 1 -type d | sort || true

  info "为 split 后的 offline 数据计算 norm stats。"
  HF_LEROBOT_HOME="${HF_LEROBOT_HOME_DIR}" \
  HF_DATASETS_CACHE="${HF_DATASETS_CACHE_DIR}" \
  "${PYTHON}" scripts/compute_norm_stats.py --config-name "${CONFIG_NAME}"

  info "norm stats 计算完成。"
}

start() {
  preflight
  mkdir -p "${HF_DATASETS_CACHE_DIR}" "${WATCH_ROOT}" "${OPENPI_DATA_HOME_DIR}"

  info "启动 online train。这个命令会持续运行。"
  info "训练会从 ${HF_LEROBOT_HOME_DIR} 读取 offline 数据。"
  info "训练会轮询 ${WATCH_ROOT}。你可以在另一个终端执行 add。"
  info "OpenPI 下载缓存根目录: ${OPENPI_DATA_HOME_DIR}"
  info "pi0.5 基础权重大概率会下载到: ${OPENPI_DATA_HOME_DIR}/openpi-assets/checkpoints/pi05_base/params"

  OPENPI_DATA_HOME="${OPENPI_DATA_HOME_DIR}" \
  HF_LEROBOT_HOME="${HF_LEROBOT_HOME_DIR}" \
  HF_DATASETS_CACHE="${HF_DATASETS_CACHE_DIR}" \
  WANDB_MODE=disabled \
  CUDA_VISIBLE_DEVICES="${USED_GPUS}" \
  "${PYTHON}" -u scripts/train_online_dagger.py \
    --config-name "${CONFIG_NAME}" \
    --exp-name "${EXP_NAME}" \
    --overwrite \
    --online-repo-id "${ONLINE_REPO_ID}" \
    --local-lerobot-data-root "${WATCH_ROOT}" \
    --fetch-interval "${FETCH_INTERVAL}" \
    --identifier "" \
    --datacloud-endpoint "" \
    --robot-type "${ROBOT_TYPE}" \
    --fps "${FPS}" \
    --task-description "${TASK_DESCRIPTION}" \
    2>&1 | tee "${LOG_FILE}"
}

normalize_episode_name() {
  local raw="${1:?missing episode id}"
  if [[ "${raw}" =~ ^ep_[0-9]{3}$ ]]; then
    printf "%s" "${raw}"
    return
  fi
  if [[ "${raw}" =~ ^[0-9]+$ ]]; then
    printf "ep_%03d" "${raw}"
    return
  fi
  die "非法 episode 标识: ${raw}。支持 80 或 ep_080 这两种格式。"
}

add_episode() {
  preflight
  local episode_name
  episode_name="$(normalize_episode_name "${1:?missing episode id}")"
  local src_dir="${ONLINE_POOL_ROOT}/${episode_name}"
  local dst_dir="${WATCH_ROOT}/${episode_name}"

  require_dir "${src_dir}"
  [[ ! -e "${dst_dir}" ]] || die "watch_root 已经存在同名目录: ${dst_dir}"

  # 这里用 mv，是为了模拟“新数据后来才出现到被监听目录中”。
  mv "${src_dir}" "${dst_dir}"
  info "已加入在线数据: ${episode_name}"
  info "目标目录: ${dst_dir}"
}

add_batch() {
  shift
  [[ "$#" -gt 0 ]] || die "用法: add-batch 80 81 82"
  for ep in "$@"; do
    add_episode "${ep}"
  done
}

status() {
  preflight
  info "offline / online split 摘要："
  sed -n '1,220p' "${SUMMARY_PATH}"

  info "watch_root 当前已有："
  find "${WATCH_ROOT}" -mindepth 1 -maxdepth 1 -type d | sort || true

  info "online_pool 当前剩余："
  find "${ONLINE_POOL_ROOT}" -mindepth 1 -maxdepth 1 -type d | sort || true

  info "读取 offline 数据集元数据："
  HF_LEROBOT_HOME="${HF_LEROBOT_HOME_DIR}" \
  HF_DATASETS_CACHE="${HF_DATASETS_CACHE_DIR}" \
  "${PYTHON}" - <<'PY'
import os
from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata

repo_id = os.environ["OFFLINE_REPO_ID"]
meta = LeRobotDatasetMetadata(repo_id)
print(f"[OFFLINE] repo_id={repo_id}")
print(f"[OFFLINE] total_episodes={meta.total_episodes}")
print(f"[OFFLINE] total_frames={meta.total_frames}")
print(f"[OFFLINE] fps={meta.fps}")
PY

  info "读取 online 数据集元数据（如果训练已经创建过）："
  HF_LEROBOT_HOME="${HF_LEROBOT_HOME_DIR}" \
  HF_DATASETS_CACHE="${HF_DATASETS_CACHE_DIR}" \
  "${PYTHON}" - <<'PY'
import os
from pathlib import Path
from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata

hf_lerobot_home = Path(os.environ["HF_LEROBOT_HOME"])
repo_id = os.environ["ONLINE_REPO_ID"]
dataset_root = hf_lerobot_home / repo_id
if not dataset_root.exists():
    print(f"[ONLINE] dataset root not created yet: {dataset_root}")
else:
    meta = LeRobotDatasetMetadata(repo_id)
    print(f"[ONLINE] repo_id={repo_id}")
    print(f"[ONLINE] total_episodes={meta.total_episodes}")
    print(f"[ONLINE] total_frames={meta.total_frames}")
    print(f"[ONLINE] fps={meta.fps}")
PY

  if [[ -f "${LOG_FILE}" ]]; then
    info "训练日志中的关键行："
    grep -E "Loaded .* episodes from local LeRobot dataset|Loaded .* episodes from local LeRobot datasets under|Online dataset updated|Added .* new episodes at step" "${LOG_FILE}" || true
  fi
}

tail_log() {
  [[ -f "${LOG_FILE}" ]] || die "日志文件不存在: ${LOG_FILE}"
  tail -n 100 -f "${LOG_FILE}"
}

help_msg() {
  cat <<EOF
用法:
  bash scripts/run_towel_online_test_80_20.sh <command> [args]

commands:
  show-config         打印当前配置
  prepare             计算 split 后 offline 数据的 norm stats
  start               启动 online train
  add <ep>            把 online_pool 中一个 episode 加到 watch_root
  add-batch <...>     一次加入多个 episode，例如 add-batch 80 81 82
  status              查看当前 split / watch_root / online dataset 状态
  tail-log            实时看训练日志

推荐步骤:
  1. bash scripts/run_towel_online_test_80_20.sh prepare
  2. bash scripts/run_towel_online_test_80_20.sh start
  3. 在另一个终端执行:
     bash scripts/run_towel_online_test_80_20.sh add 80
  4. 再执行:
     bash scripts/run_towel_online_test_80_20.sh add 81
  5. 最后执行:
     bash scripts/run_towel_online_test_80_20.sh status
EOF
}

main() {
  local cmd="${1:-}"
  case "${cmd}" in
    show-config)
      show_config
      ;;
    prepare)
      prepare
      ;;
    start)
      start
      ;;
    add)
      shift
      add_episode "$@"
      ;;
    add-batch)
      add_batch "$@"
      ;;
    status)
      status
      ;;
    tail-log)
      tail_log
      ;;
    ""|-h|--help|help)
      help_msg
      ;;
    *)
      die "未知命令: ${cmd}"
      ;;
  esac
}

main "$@"
