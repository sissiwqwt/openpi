from collections.abc import Callable, Sequence
import contextlib
import hashlib
import logging
import os
from pathlib import Path
import time
from typing import Any, Protocol

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

import openpi.models.model as _model
import openpi.training.sharding as _sharding

_CACHE_VERSION = 1


class BaseActionRolloutFn(Protocol):
    def __call__(self, model_state: nnx.State, observation: _model.Observation) -> np.ndarray: ...


class BaseActionRollout:
    """Jitted base-policy sampler that borrows, but does not retain, model parameters."""

    def __init__(
        self,
        model_def: nnx.GraphDef,
        *,
        mesh: jax.sharding.Mesh | None,
        input_sharding: jax.sharding.Sharding | None,
        num_steps: int,
        seed: int,
    ):
        self._mesh = mesh
        self._input_sharding = input_sharding
        self._num_steps = num_steps
        self._rng = jax.random.key(seed)

        def sample(model_state: nnx.State, rng: jax.Array, observation: _model.Observation):
            model = nnx.merge(model_def, model_state)
            if not hasattr(model, "sample_base_actions"):
                raise TypeError("Residual target generation requires a model with sample_base_actions().")
            return model.sample_base_actions(rng, observation, num_steps=self._num_steps)

        self._sample = jax.jit(sample)

    def __call__(self, model_state: nnx.State, observation: _model.Observation) -> np.ndarray:
        if self._input_sharding is None:
            observation = jax.tree.map(jnp.asarray, observation)
        else:
            observation = jax.tree.map(
                lambda value: jax.make_array_from_process_local_data(self._input_sharding, value),
                observation,
            )

        self._rng, sample_rng = jax.random.split(self._rng)
        mesh_context = _sharding.set_mesh(self._mesh) if self._mesh is not None else contextlib.nullcontext()
        with mesh_context:
            actions = self._sample(model_state, sample_rng, observation)
        return np.asarray(jax.device_get(actions), dtype=np.float32)


class ResidualTargetBuilder:
    """Build normalized residual action chunks from transformed dataset samples."""

    def __init__(
        self,
        transform: Callable[[dict], dict],
        rollout: BaseActionRolloutFn,
        *,
        batch_size: int,
        action_horizon: int,
        action_dim: int,
    ):
        if batch_size <= 0:
            raise ValueError("Residual target batch size must be positive.")
        self._transform = transform
        self._rollout = rollout
        self._batch_size = batch_size
        self._target_shape = (action_horizon, action_dim)

    @property
    def target_shape(self) -> tuple[int, int]:
        return self._target_shape

    def build(
        self,
        model_state: nnx.State,
        item_getter: Callable[[int], dict],
        indices: Sequence[int],
        *,
        destination: np.ndarray | None = None,
        source_name: str = "dataset",
    ) -> np.ndarray:
        num_items = len(indices)
        if destination is None:
            destination = np.empty((num_items, *self._target_shape), dtype=np.float32)
        if destination.shape != (num_items, *self._target_shape):
            raise ValueError(
                f"Residual target destination has shape {destination.shape}; "
                f"expected {(num_items, *self._target_shape)}."
            )
        if num_items == 0:
            return destination

        started_at = time.monotonic()
        total_batches = (num_items + self._batch_size - 1) // self._batch_size
        for batch_number, start in enumerate(range(0, num_items, self._batch_size), start=1):
            stop = min(start + self._batch_size, num_items)
            items = [self._prepare_item(item_getter(int(indices[offset]))) for offset in range(start, stop)]
            actual_batch_size = len(items)
            if actual_batch_size < self._batch_size:
                items.extend([items[-1]] * (self._batch_size - actual_batch_size))

            batch = jax.tree.map(
                lambda *values: np.stack([np.asarray(value) for value in values], axis=0),
                *items,
            )
            ground_truth_actions = np.asarray(batch["actions"], dtype=np.float32)
            base_actions = self._rollout(model_state, _model.Observation.from_dict(batch))
            if base_actions.shape != ground_truth_actions.shape:
                raise ValueError(
                    f"Base rollout returned shape {base_actions.shape}; expected {ground_truth_actions.shape}."
                )
            residual_targets = ground_truth_actions - base_actions
            destination[start:stop] = residual_targets[:actual_batch_size]

            if batch_number in (1, total_batches) or batch_number % 10 == 0:
                elapsed = max(time.monotonic() - started_at, 1e-6)
                logging.info(
                    "Residual targets %s: %d/%d samples (%.1f samples/s)",
                    source_name,
                    stop,
                    num_items,
                    stop / elapsed,
                )

        return destination

    def load_or_build(
        self,
        cache_path: Path,
        model_state: nnx.State,
        item_getter: Callable[[int], dict],
        num_items: int,
        *,
        source_name: str,
    ) -> np.ndarray:
        expected_shape = (num_items, *self._target_shape)
        if cache_path.exists():
            try:
                cached = np.load(cache_path, mmap_mode="r")
            except (OSError, ValueError):
                logging.warning("Ignoring unreadable residual target cache: %s", cache_path)
            else:
                if cached.shape == expected_shape and cached.dtype == np.float32:
                    logging.info("Loaded residual target cache %s with shape %s", cache_path, cached.shape)
                    return cached
                logging.warning(
                    "Ignoring residual target cache %s with shape=%s dtype=%s; expected shape=%s dtype=float32",
                    cache_path,
                    cached.shape,
                    cached.dtype,
                    expected_shape,
                )

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp")
        destination = np.lib.format.open_memmap(temp_path, mode="w+", dtype=np.float32, shape=expected_shape)
        try:
            self.build(
                model_state,
                item_getter,
                range(num_items),
                destination=destination,
                source_name=source_name,
            )
            destination.flush()
            del destination
            os.replace(temp_path, cache_path)
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise

        logging.info("Saved residual target cache to %s", cache_path)
        return np.load(cache_path, mmap_mode="r")

    def _prepare_item(self, item: dict) -> dict:
        transformed = self._transform(dict(item))
        actions = np.asarray(transformed["actions"])
        if actions.shape != self._target_shape:
            raise ValueError(f"Transformed actions have shape {actions.shape}; expected {self._target_shape}.")

        if transformed.get("wrench") is None:
            transformed["wrench"] = np.zeros((self._target_shape[0], 6), dtype=np.float32)
            transformed["wrench_mask"] = np.asarray(0, dtype=np.bool_)
        else:
            transformed["wrench_mask"] = np.asarray(1, dtype=np.bool_)
        return transformed


def make_cache_key(*parts: Any) -> str:
    digest = hashlib.sha256()
    digest.update(f"openpi-residual-target-cache-v{_CACHE_VERSION}".encode())
    for part in parts:
        digest.update(b"\0")
        digest.update(repr(part).encode())
    return digest.hexdigest()[:24]


def get_cache_path(dataset_root: str | Path, cache_key: str, cache_dir: str | Path | None = None) -> Path:
    root = Path(cache_dir).expanduser() if cache_dir else Path(dataset_root) / ".openpi_residual_targets"
    return root / f"{cache_key}.npy"
