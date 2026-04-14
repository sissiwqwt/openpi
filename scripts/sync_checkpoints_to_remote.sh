python scripts/sync_checkpoints_to_remote.py \
    --remote-host 100.100.101.242 \
    --remote-user wangyi \
    --run-rsync-on-remote \
    --local-host-for-remote-pull 8.153.94.10 \
    --local-user-for-remote-pull wendi \
    --checkpoint-dir /home/wendi/Desktop/openpi/checkpoints/pi05_iPhoneSingle_towelv11_100_reactive/towelv11_100_reactive_online_run1 \
    --remote-dir /home/wangyi/Desktop/pi_ckpt