python scripts/sync_checkpoints_to_remote.py \
    --remote-host 100.100.101.242 \
    --remote-user wangyi \
    --run-rsync-on-remote \
    --local-host-for-remote-pull 47.116.54.247 \
    --local-user-for-remote-pull wendi \
    --checkpoint-dir /home/wendi/Desktop/openpi/checkpoints/pi05_iPhoneSingle_towelv13_100_reactive/towelv13_100_reactive_online_run1 \
    --remote-dir /home/wangyi/Desktop/pi_ckpt/towel_v13_online_run1
