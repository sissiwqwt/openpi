from collections.abc import Sequence
import logging
import pathlib
import time
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
import torch
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy


class Policy(BasePolicy):
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
        is_pytorch: bool = False,
    ):
        """Initialize the Policy.

        Args:
            model: The model to use for action sampling.
            rng: Random number generator key for JAX models. Ignored for PyTorch models.
            transforms: Input data transformations to apply before inference.
            output_transforms: Output data transformations to apply after inference.
            sample_kwargs: Additional keyword arguments to pass to model.sample_actions.
            metadata: Additional metadata to store with the policy.
            pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda:0").
                          Only relevant when is_pytorch=True.
            is_pytorch: Whether the model is a PyTorch model. If False, assumes JAX model.
        """
        self._model = model
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self._is_pytorch_model = is_pytorch
        self._pytorch_device = pytorch_device

        if self._is_pytorch_model:
            self._model = self._model.to(pytorch_device)
            self._model.eval()
            self._sample_actions = model.sample_actions
            if hasattr(model, "sample_actions_rtc"):
                self._sample_actions_rtc = model.sample_actions_rtc
            else:
                self._sample_actions_rtc = None
        else:
            # JAX model setup
            self._sample_actions = nnx_utils.module_jit(model.sample_actions)
            self._rng = rng or jax.random.key(0)
            if hasattr(model, "sample_actions_rtc"):
                self._sample_actions_rtc = nnx_utils.module_jit(model.sample_actions_rtc)
            else:
                self._sample_actions_rtc = None

    @override
    def infer(self, obs: dict, *, noise: np.ndarray | None = None, prefix_actions: np.ndarray | None = None, rtc_config: dict[str, float | int] | None = None) -> dict:  # type: ignore[misc]
        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._input_transform(inputs)
        if not self._is_pytorch_model:
            # Make a batch and convert to jax.Array.
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            # Convert inputs to PyTorch tensors and move to correct device
            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            sample_rng_or_pytorch_device = self._pytorch_device

        # Prepare kwargs for sample_actions or sample_actions_rtc
        sample_kwargs = dict(self._sample_kwargs)
        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)

            if noise.ndim == 2:  # If noise is (action_horizon, action_dim), add batch dimension
                noise = noise[None, ...]  # Make it (1, action_horizon, action_dim)
            sample_kwargs["noise"] = noise

        observation = _model.Observation.from_dict(inputs)
        
        # Determine which method to use based on prefix_actions and rtc_config
        use_rtc = prefix_actions is not None and rtc_config is not None
        
        if use_rtc:
            if self._sample_actions_rtc is None:
                raise ValueError("Model does not support sample_actions_rtc")
            
            # Convert prefix_actions to appropriate format
            if self._is_pytorch_model:
                prefix_actions_tensor = torch.from_numpy(np.array(prefix_actions)).to(self._pytorch_device)
            else:
                prefix_actions_tensor = jnp.asarray(prefix_actions)
            
            # Extract RTC parameters from rtc_config
            inference_delay = rtc_config.get("inference_delay")
            prefix_attention_horizon = rtc_config.get("prefix_attention_horizon")
            max_guidance_weight = rtc_config.get("max_guidance_weight")
            
            if inference_delay is None or prefix_attention_horizon is None or max_guidance_weight is None:
                raise ValueError("rtc_config must contain 'inference_delay', 'prefix_attention_horizon', and 'max_guidance_weight'")
            
            # Add RTC-specific parameters to sample_kwargs
            sample_kwargs["prefix_actions"] = prefix_actions_tensor
            sample_kwargs["inference_delay"] = inference_delay
            sample_kwargs["prefix_attention_horizon"] = prefix_attention_horizon
            sample_kwargs["max_guidance_weight"] = max_guidance_weight
            
            sample_method = self._sample_actions_rtc
        else:
            sample_method = self._sample_actions
        
        start_time = time.monotonic()
        outputs = {
            "state": inputs["state"],
            "actions": sample_method(sample_rng_or_pytorch_device, observation, **sample_kwargs),
        }
        # Include prev_state if it exists in inputs
        if "prev_state" in inputs:
            outputs["prev_state"] = inputs["prev_state"]
        model_time = time.monotonic() - start_time
        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)

        outputs = self._output_transform(outputs)
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        return outputs

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results
