# Residual Policy Session Memory

Date: 2026-08-06

## What is already done

- Added a new residual policy branch for `pi05_residual`.
- Kept the original `reactive_in_use=True` path and `maybe_copy_reactive_expert_params` behavior intact, only guarded by flags.
- Residual policy uses:
  - processed prefix tokens
  - residual suffix/noisy action
  - wrench memory from GRU
  - existing cross-attention module
- Residual target is direct subtraction in current action space.
- Residual output projection is zero-initialized.
- Base policy params are frozen; only residual policy params train.

## Verified tests

- `JAX_PLATFORMS=cpu uv run pytest src/openpi/models/model_test.py::test_pi0_residual_policy_model`
- `JAX_PLATFORMS=cpu uv run pytest src/openpi/models/pi0_test.py`
- `JAX_PLATFORMS=cpu uv run pytest src/openpi/models/pi0_test.py::test_residual_cross_attn_mask`
- Residual cross-attention mask image is saved locally as `residual_cross_attn_mask.png`.

## Important files

- `src/openpi/models/residual_policy.py`
- `src/openpi/models/pi0.py`
- `src/openpi/models/pi0_config.py`
- `src/openpi/training/config.py`
- `scripts/train.py`
- `scripts/train_online_dagger.py`

## Current follow-up

- Run a minimal online-training smoke test on CPU.
- Use local cached LeRobot online data under `~/.cache/huggingface/lerobot/flexiv`.
- Prefer a small subset of `book_insertion_v3_100_online_local` for the test.
- After the smoke test, write a short runbook MD for the residual workflow.
- Residual-only checkpoint loading requires a concrete fixed base loader; the debug smoke config uses `NoOpWeightLoader()` and is training-only.
