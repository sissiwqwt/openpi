python preprocess_data/nedf2_to_lerobot_incremental_flexiv_tdk.py \
    preprocess_data/configs/towelv10_online.yaml \
    --source-dir /home/wendi/.cache/huggingface/lerobot/flexiv/towel_v13_100_residual_offline_run1_0808_nedf2 \
    --output-path /home/wendi/.cache/huggingface/lerobot/flexiv/towel_v13_100_offline_local_residual \
    --poll-interval 1 \
    --fps 10

    # preprocess_data/configs/book_insertion_v3_online.yaml \
    # --source-dir /home/wendi/.cache/huggingface/lerobot/flexiv/book_insertion_v3_100_online_nedf2 \
    # --output-path /home/wendi/.cache/huggingface/lerobot/flexiv/book_insertion_v3_100_online_local \

    # preprocess_data/configs/towelv10_online.yaml \
    # --source-dir /home/wendi/.cache/huggingface/lerobot/flexiv/towel_v13_100_online_nedf2 \
    # --output-path /home/wendi/.cache/huggingface/lerobot/flexiv/towel_v13_100_online_local \

    # preprocess_data/configs/hanoi_v1_online.yaml \
    # --source-dir /home/wendi/.cache/huggingface/lerobot/flexiv/hanoi_v1_100_online_nedf2 \
    # --output-path /home/wendi/.cache/huggingface/lerobot/flexiv/hanoi_v1_100_online_local \