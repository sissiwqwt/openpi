#!/usr/bin/env bash

# Experiment configs
USED_GPUS=0,1,2,3,4,5,6,7
CONFIG_NAME=pi05_iPhoneSingle_hanoi_v1_100_reactive
EXP_NAME=hanoi_v1_100_reactive_online_run1_0522
INIT_CHECKPOINT="/home/wendi/Desktop/openpi/checkpoints/pi05_iPhoneSingle_hanoi_v1_100_reactive/hanoi_v1_base/params"
# CONFIG_NAME=pi05_iPhoneSingle_towelv13_100_reactive
# EXP_NAME=towelv13_100_reactive_online_run1
# INIT_CHECKPOINT="/home/wendi/Desktop/openpi/checkpoints/pi05_iPhoneSingle_towelv13_100_reactive/towelv13_100_reactive_run1/29999/params"
# CONFIG_NAME=pi05_iPhoneSingle_book_insertion_v3_100_reactive
# EXP_NAME=book_insertion_v3_100_reactive_online_run3
# INIT_CHECKPOINT="/home/wendi/Desktop/openpi/checkpoints/pi05_iPhoneSingle_book_insertion_v3_100_reactive/book_insertion_v3_100_reactive_online_run3/6000/params"
# assert is an existing directory
if [ ! -d "${INIT_CHECKPOINT}" ]; then
    echo "INIT_CHECKPOINT is not an existing directory"
    exit 1
fi

# Data configs
# LOCAL_LEROBOT_DATA_ROOT=/home/wendi/.cache/huggingface/lerobot/flexiv/towel_v13_100_online_local
# ONLINE_REPO_ID=flexiv/towel_v13_100_online
# LOCAL_LEROBOT_DATA_ROOT=/home/wendi/.cache/huggingface/lerobot/flexiv/book_insertion_v3_100_online_local
# ONLINE_REPO_ID=flexiv/book_insertion_v3_100_online
LOCAL_LEROBOT_DATA_ROOT=/home/wendi/.cache/huggingface/lerobot/flexiv/hanoi_v1_100_online_local
ONLINE_REPO_ID=flexiv/hanoi_v1_100_online
FETCH_INTERVAL=1
ROBOT_TYPE=single_iphone_flexiv
FPS=10
# TASK_DESCRIPTION="Fold the towel twice into a triangle."
# TASK_DESCRIPTION="Insert the book into the shelf."
TASK_DESCRIPTION="Solve the Tower of Hanoi by moving the rings onto the target peg."

# Checkpoint configs
CHECKPOINT_SAVE_INTERVAL=1000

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
    --online-require-control-flag-one \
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