# Residual Online Training Runbook

This repo now has a residual-policy path for `pi05_residual`.
The original reactive copy-expert path stays unchanged.

## 1. Local online subset

`local_lerobot_data_root` should point to a directory whose immediate children are LeRobot dataset roots.

For a small smoke run, I used 2 episodes from:

`~/.cache/huggingface/lerobot/flexiv/book_insertion_v3_100_online_local`

Create a tiny subset root:

```bash
mkdir -p /tmp/openpi_book_insertion_residual_subset
ln -sfn ~/.cache/huggingface/lerobot/flexiv/book_insertion_v3_100_online_local/episode_0000 /tmp/openpi_book_insertion_residual_subset/episode_0000
ln -sfn ~/.cache/huggingface/lerobot/flexiv/book_insertion_v3_100_online_local/episode_0001 /tmp/openpi_book_insertion_residual_subset/episode_0001
```

## 2. CPU smoke run

This uses the small debug config:

`pi05_iPhoneSingle_book_insertion_v3_100_residual_debug`

Run:

```bash
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= uv run python scripts/train_online_dagger.py \
  --config-name pi05_iPhoneSingle_book_insertion_v3_100_residual_debug \
  --exp-name pi05_iPhoneSingle_book_insertion_v3_100_residual_debug_smoke \
  --datacloud-endpoint '' \
  --identifier '' \
  --local-lerobot-data-root /tmp/openpi_book_insertion_residual_subset \
  --online-repo-id flexiv/book_insertion_v3_100_residual_debug_online_smoke \
  --fetch-interval 1 \
  --robot-type single_iphone_flexiv \
  --fps 10 \
  --task-description 'Insert the book into the shelf.' \
  --online-use-wrench
```

What this validates:

- residual policy builds and trains
- base policy stays frozen
- local online episodes are discovered and appended
- online DAgger loop can run end-to-end on CPU

## 3. Full residual training

For the real residual setup, use:

`pi05_iPhoneSingle_book_insertion_v3_100_residual`

Example:

```bash
uv run python scripts/train_online_dagger.py \
  --config-name pi05_iPhoneSingle_book_insertion_v3_100_residual \
  --exp-name <your_run_name> \
  --datacloud-endpoint '' \
  --identifier '' \
  --local-lerobot-data-root ~/.cache/huggingface/lerobot/flexiv/book_insertion_v3_100_online_local \
  --online-repo-id flexiv/book_insertion_v3_100_online \
  --fetch-interval 1 \
  --robot-type single_iphone_flexiv \
  --fps 10 \
  --task-description 'Insert the book into the shelf.' \
  --online-use-wrench
```

Notes:

- `residual_policy_in_use=True` automatically skips the reactive copy-expert path.
- `online_use_wrench=True` is required for residual training.
- If you want a smaller online subset, use a temp root like the one above.
- Residual-only checkpoints must be loaded with a config whose `weight_loader` resolves to a concrete fixed base policy.
- The `pi05_iPhoneSingle_book_insertion_v3_100_residual_debug` config is for CPU smoke training only; it uses `NoOpWeightLoader()` and is not a deployment config.
