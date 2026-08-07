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
- The first run rolls the frozen base policy over the offline dataset and writes a
  `.openpi_residual_targets/<cache-key>.npy` sidecar next to the dataset. Later
  runs memory-map that file instead of running the base policy in training batches.
- Newly fetched online episodes are rolled out once when they are appended. The
  training loader then replaces their action chunks with the cached residual targets.
- The residual flow-matching head predicts the velocity target
  `noise - residual_target`; inference integrates that velocity from noise to the
  residual action chunk before adding it to the base action.
- For residual initialization, pass `--base-init-checkpoint <base/params>` and,
  when resuming residual weights from an earlier run, also pass
  `--residual-init-checkpoint <residual/params>`. The latter is overlaid on the
  base checkpoint before training starts.
- If you want a smaller online subset, use a temp root like the one above.
- Residual-only checkpoints must be loaded with a config whose `weight_loader` resolves to a concrete fixed base policy.
- The `pi05_iPhoneSingle_book_insertion_v3_100_residual_debug` config is for CPU smoke training only; it uses `NoOpWeightLoader()` and is not a deployment config.

## 4. Towel v13 manual online debug

The repository also contains `pi05_iPhoneSingle_towelv13_100_residual`, which
uses the offline dataset `flexiv/towel_v13_100` and the normalization statistics
from the existing towelv13 reactive checkpoint.

For a local-data-only run, start one Python process with all eight GPUs. Do not
start `dagger_serve.py`, `dagger_backend.py`, a policy server, or a data-cloud
service: the training process scans `local_lerobot_data_root` itself. LeRobot's
image writer workers are created internally by the process and do not need to be
started manually.

Use a new online repo id because `HybridDataset` deletes that cache directory
and recreates it at startup:

```bash
export OPENPI_JAX_DEBUG=1
export OPENPI_JAX_DEBUG_BREAK=1
# Optional: stop only at selected callbacks. Remove this line to stop at all.
export OPENPI_JAX_DEBUG_TAGS=residual/targets,residual/prediction,train/metrics
export JAX_DEBUG_NANS=1
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
.venv/bin/python scripts/train_online_dagger.py \
  --config-name pi05_iPhoneSingle_towelv13_100_residual \
  --exp-name towelv13_100_residual_online_manual_20260806 \
  --base-init-checkpoint /home/wendi/Desktop/openpi/checkpoints/pi05_iPhoneSingle_towelv13_100_reactive/towelv13_100_reactive_run1/29999/params \
  --overwrite \
  --datacloud-endpoint '' \
  --identifier '' \
  --local-lerobot-data-root /home/wendi/.cache/huggingface/lerobot/flexiv/towelv13_100_online_local \
  --online-repo-id flexiv/towelv13_100_residual_online_manual \
  --fetch-interval 1 \
  --robot-type single_iphone_flexiv \
  --fps 10 \
  --task-description 'Fold the towel twice into a triangle.' \
  --online-use-wrench \
  --prefetch-batches 2 \
  --sampler-update-interval 10 \
  --save-interval 100
```

Before the first batch, a cache miss triggers one pass of base-policy rollout
over the offline dataset. At step 1 the fetcher imports the completed local
episode datasets, computes their residual targets while appending them, and the
adaptive sampler starts mixing online and offline samples. Restarting with the
same base checkpoint and configuration reuses the offline cache.

At a breakpoint, inspect the callback-local `debug_values` dictionary. The
callback tags correspond to the cached residual target and noisy input,
residual velocity output/loss, and optimizer metrics. Set
`OPENPI_JAX_DEBUG_BREAK=0` to run with host-side summaries only.

For normal throughput, keep `OPENPI_JAX_DEBUG=0`; enabled host callbacks force
device-to-host synchronization and are intended for short diagnostics only.
The default global batch is 32 (four samples per GPU on eight GPUs); if memory
allows, set `OPENPI_BATCH_SIZE=64` or `128` to increase GPU occupancy.

The legacy `--init-checkpoint` and `--init-checkpoint-is-residual` flags remain
supported. New residual runs should use the two explicit checkpoint flags so a
base-policy checkpoint and a residual-only checkpoint can be selected independently.
