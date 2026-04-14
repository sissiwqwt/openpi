#!/usr/bin/env bash

# Experiment configs
USED_GPUS=1,2,3,4
CONFIG_NAME=pi05_iPhoneSingle_towelv11_100_reactive
EXP_NAME=towelv11_100_reactive_online_run1
INIT_CHECKPOINT="/home/wendi/Desktop/openpi/checkpoints/pi05_iPhoneSingle_towelv11_100_reactive/towelv11_100_reactive_base_run1/29999/params"
# assert is an existing directory
if [ ! -d "${INIT_CHECKPOINT}" ]; then
    echo "INIT_CHECKPOINT is not an existing directory"
    exit 1
fi

# Data configs
LOCAL_LEROBOT_DATA_ROOT=/home/wendi/.cache/huggingface/lerobot/flexiv/towelv11_100_online_local
ONLINE_REPO_ID=flexiv/towelv11_100_online
FETCH_INTERVAL=1
ROBOT_TYPE=single_iphone_flexiv
FPS=10
TASK_DESCRIPTION="Fold the towel twice into a triangle."

# Checkpoint configs
CHECKPOINT_SAVE_INTERVAL=300

# Adaptive sampling parameters
WINDOW_SIZE=200
BOOST_FACTOR=1.5
MIN_ONLINE_RATIO=0.2
MAX_ONLINE_RATIO=0.8
INITIAL_ONLINE_WEIGHT=0.5

export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95

CUDA_VISIBLE_DEVICES=${USED_GPUS} \
python scripts/train_online_dagger.py \
    --config-name "${CONFIG_NAME}" \
    --exp-name "${EXP_NAME}" \
    --init-checkpoint "${INIT_CHECKPOINT}" \
    --overwrite \
    \
    `# === Do not use data cloud ===` \
    --datacloud-endpoint "" \
    --identifier "" \
    --inference_server_url "" \
    --local-lerobot-data-root "${LOCAL_LEROBOT_DATA_ROOT}" \
    \
    `# === Do not use inference server ===` \
    --inference-server-url "" \
    \
    `# === Data configs ===` \
    --online-repo-id "${ONLINE_REPO_ID}" \
    --fetch-interval "${FETCH_INTERVAL}" \
    --robot-type "${ROBOT_TYPE}" \
    --fps "${FPS}" \
    --task-description "${TASK_DESCRIPTION}" \
    --online-use-wrench \
    \
    `# === Checkpoint configs ===` \
    --save-interval "${CHECKPOINT_SAVE_INTERVAL}" \
    \
    `# === Adaptive sampling parameters ===` \
    --window-size "${WINDOW_SIZE}" \
    --boost-factor "${BOOST_FACTOR}" \
    --min-online-ratio "${MIN_ONLINE_RATIO}" \
    --max-online-ratio "${MAX_ONLINE_RATIO}" \
    --initial-online-weight "${INITIAL_ONLINE_WEIGHT}"