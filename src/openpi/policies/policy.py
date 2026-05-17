from collections.abc import Sequence
import logging
import pathlib
import time
from typing import Any, Optional, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from openpi_client import base_policy as _base_policy
import torch
from typing_extensions import override
from scipy.spatial.transform import Rotation

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils
from openpi.training import dsl_pose_utils as dsl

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
            self._reactive_replan = None
            self._reactive_get_k_actions = None
        else:
            # JAX model setup
            self._sample_actions = nnx_utils.module_jit(model.sample_actions)
            self._rng = rng or jax.random.key(0)
            if hasattr(model, "sample_actions_rtc"):
                self._sample_actions_rtc = nnx_utils.module_jit(model.sample_actions_rtc)
            else:
                self._sample_actions_rtc = None
            self._reactive_replan = nnx_utils.module_jit(model.reactive_replan) if hasattr(model, "reactive_replan") else None
            self._reactive_get_k_actions = (
                nnx_utils.module_jit(model.reactive_get_k_actions) if hasattr(model, "reactive_get_k_actions") else None
            )

        # Store previous actions for prefix_actions functionality
        self._prev_actions: Optional[np.ndarray] = None
        # Store the observation/state (absolute pose in umi coord system) that the previous actions were conditioned on.
        # This is critical for RTC: previous actions are relative (pos+rpy) w.r.t. the *previous* base state, not the
        # current state. If we rebase them using the wrong state, the reconstructed absolute trajectory can drift
        # significantly and show counter-intuitive trends (e.g., z monotonicity flipping).
        self._prev_state_abs: Optional[np.ndarray] = None

    def reset(self) -> None:
        """Reset RTC internal state for a new episode.

        Clears cached previous actions and the absolute state they were conditioned
        on, so the next inference starts from a clean slate without stale prefix
        information from the previous episode.
        """
        self._prev_actions = None
        self._prev_state_abs = None

    def _shift_prefix_actions(self, action_chunk: np.ndarray, time_base: int) -> np.ndarray:
        """
        Shift prefix actions similar to rlbench_eval_client._shift_prefix_actions.
        This function converts all actions to relative increments from time_base,
        extracts the remainder of actions starting from time_base,
        and pads with zeros to maintain original length.

        Args:
            action_chunk: Action chunk with shape (action_horizon, action_dim)
            time_base: Index in the original chunk that corresponds to current state (max(k_robot_orig, k_gripper_orig))

        Returns:
            Shifted action chunk with same shape as input, where all actions are relative increments from time_base
        """
        if action_chunk.ndim != 2:
            raise ValueError(f"Expected action chunk with 2 dims, got shape {action_chunk.shape}")

        if time_base < 0:
            time_base = 0
        if time_base >= action_chunk.shape[0]:
            raise ValueError(
                f"time_base ({time_base}) must be less than action chunk length ({action_chunk.shape[0]})"
            )

        # Convert all actions to relative increments from time_base
        # Extract remainder starting from time_base
        remainder = action_chunk[time_base + 1:]
        # Pad zeros on the right side to maintain the original length
        pad_length = action_chunk.shape[0] - remainder.shape[0]
        if pad_length > 0:
            pad = np.zeros((pad_length, action_chunk.shape[1]), dtype=action_chunk.dtype)
            return np.concatenate([remainder, pad], axis=0)
        else:
            return remainder

    @override
    def infer(self, obs: dict, *, noise: np.ndarray | None = None, time_base: int | None = None,
              rtc_config: dict[str, float | int] | None = None) -> dict:  # type: ignore[misc]
        # Make a copy since transformations may modify the inputs in place.
        # Store original obs for later use in prefix_actions processing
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

        # Determine which method to use based on time_base and rtc_config
        use_rtc = time_base is not None and rtc_config is not None

        # Prepare prefix_actions if time_base is provided and we have previous actions
        prefix_actions: Optional[np.ndarray] = None
        if use_rtc and self._prev_actions is not None:
            prefix_actions = np.asarray(self._prev_actions)
            if prefix_actions.ndim == 1:
                prefix_actions = prefix_actions[None, ...]

            # Map original obs (absolute) for reuse
            rtc_inputs = jax.tree.map(lambda x: x, obs)
            state_ref = np.asarray(rtc_inputs["observation/state"])

            # IMPORTANT:
            # `self._prev_actions` are relative (pos+rpy) actions conditioned on the *previous* observation/state
            # (because training uses UmiZeroStateAndRealRelativeActions). To create a consistent absolute trajectory,
            # we must first "de-relative" them using the *previous* base, then re-relative them to the *current* state.
            base_state_abs = self._prev_state_abs if self._prev_state_abs is not None else state_ref
            base_state_abs = np.asarray(base_state_abs)
            if base_state_abs.ndim > 1:
                base_state_abs = base_state_abs[0]
            if state_ref.ndim > 1:
                state_ref = state_ref[0]

            # Build base pose mats from absolute state (pos + axis-angle).
            # - `base_state_abs`: base that the stored prefix_actions were defined against.
            # - `state_ref`: current base that the model inference should be conditioned on.
            base_left_pose_mat = dsl.pose_to_mat(base_state_abs[:6])
            # base_right_pose_mat = dsl.pose_to_mat(base_state_abs[7:13])
            if base_left_pose_mat.ndim == 3:
                base_left_pose_mat = base_left_pose_mat[0]
            # if base_right_pose_mat.ndim == 3:
            #     base_right_pose_mat = base_right_pose_mat[0]

            # Vectorized relative->absolute pose conversion for the entire prefix block
            left_rel_pos, left_rel_rpy, left_grip = prefix_actions[..., :3], prefix_actions[..., 3:6], prefix_actions[
                ..., 6:7]
            # right_rel_pos, right_rel_rpy, right_grip = prefix_actions[..., 7:10], prefix_actions[..., 10:13], \
            # prefix_actions[..., 13:14]

            left_rel_mat = np.zeros(prefix_actions.shape[:-1] + (4, 4), dtype=prefix_actions.dtype)
            left_rel_mat[..., :3, :3] = Rotation.from_euler("xyz", left_rel_rpy, degrees=False).as_matrix()
            left_rel_mat[..., :3, 3] = left_rel_pos
            left_rel_mat[..., 3, 3] = 1.0

            # right_rel_mat = np.zeros(prefix_actions.shape[:-1] + (4, 4), dtype=prefix_actions.dtype)
            # right_rel_mat[..., :3, :3] = Rotation.from_euler("xyz", right_rel_rpy, degrees=False).as_matrix()
            # right_rel_mat[..., :3, 3] = right_rel_pos
            # right_rel_mat[..., 3, 3] = 1.0

            base_left = np.broadcast_to(base_left_pose_mat, left_rel_mat.shape)
            # base_right = np.broadcast_to(base_right_pose_mat, right_rel_mat.shape)

            left_abs_mat = dsl.convert_pose_mat_rep(left_rel_mat, base_left, pose_rep="relative", backward=True)
            # right_abs_mat = dsl.convert_pose_mat_rep(right_rel_mat, base_right, pose_rep="relative", backward=True)

            left_abs_pose = dsl.mat_to_pose(left_abs_mat)
            # right_abs_pose = dsl.mat_to_pose(right_abs_mat)
            prefix_actions_abs = np.concatenate([left_abs_pose, left_grip], axis=-1)
            # Ensure a batch dimension so downstream transforms (e.g., AsyncBiFlexivInputs)
            # can index batch->time->dim consistently.
            # if prefix_actions_abs.ndim == 2:
            #     prefix_actions_abs = prefix_actions_abs[None, ...]

            rtc_inputs["actions"] = prefix_actions_abs
            # Keep the current absolute reference with batch so the input transforms compute "real relative" actions
            # in the same way as training (relative to the current observation/state).
            rtc_inputs["observation/state"] = state_ref
            rtc_inputs = self._input_transform(rtc_inputs)
            prefix_actions = rtc_inputs["actions"]
            prefix_actions = self._shift_prefix_actions(prefix_actions, time_base)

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
                raise ValueError(
                    "rtc_config must contain 'inference_delay', 'prefix_attention_horizon', and 'max_guidance_weight'")

            # Add RTC-specific parameters to sample_kwargs
            sample_kwargs_rtc = dict(sample_kwargs)
            sample_kwargs_rtc["prefix_actions"] = prefix_actions_tensor
            sample_kwargs_rtc["inference_delay"] = inference_delay
            sample_kwargs_rtc["prefix_attention_horizon"] = prefix_attention_horizon
            sample_kwargs_rtc["max_guidance_weight"] = max_guidance_weight

            # Call both methods for comparison
            start_time = time.monotonic()
            actions_rtc = self._sample_actions_rtc(sample_rng_or_pytorch_device, observation, **sample_kwargs_rtc)
            model_time = time.monotonic() - start_time
            outputs = {
                "state": inputs["state"],
                "actions": actions_rtc,  # Use RTC actions as the main output
            }
            outputs2 = {
                "state": inputs["state"],
                "actions": prefix_actions,
            }

        else:
            sample_method = self._sample_actions
            start_time = time.monotonic()
            outputs = {
                "state": inputs["state"],
                "actions": sample_method(sample_rng_or_pytorch_device, observation, **sample_kwargs),
            }
            model_time = time.monotonic() - start_time

        # Include prev_state if it exists in inputs
        if "prev_state" in inputs:
            outputs["prev_state"] = inputs["prev_state"]

        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)

        # Save actions before output transform for next iteration's prefix_actions

        outputs = self._output_transform(outputs)
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        if use_rtc and prefix_actions is not None and time_base != 0:
            outputs2 = self._output_transform(outputs2)
            outputs["prefix_actions"] = outputs2["actions"]
        # Plot comparison if use_rtc is True
        # if use_rtc and prefix_actions is not None and time_base != 0:
        #     # Fire-and-forget plotting to avoid blocking inference
        #     def _plot_async() -> None:
        #         inference_plot_dir = pathlib.Path("./inference_plot")
        #         inference_plot_dir.mkdir(parents=True, exist_ok=True)
        #         save_path = inference_plot_dir / f"trajectory_comparison_{int(time.time() * 1e6)}_time_base_{time_base}.png"
        #         self._plot_three_trajectory_comparison(
        #             prefix_actions=outputs.get("prefix_actions"),
        #             actions_rtc=outputs.get("actions"),
        #             time_base=time_base,
        #             save_path=str(save_path),
        #         )
        #     threading.Thread(target=_plot_async, daemon=True).start()
        if "actions" in outputs:
            actions_to_save = outputs["actions"]
            # print("actions_to_save:{}", actions_to_save[1][:3])
            # Ensure 2D shape (action_horizon, action_dim)
            self._prev_actions = actions_to_save.copy()
            # Cache the absolute state that these actions were conditioned on (for RTC rebasing).
            try:
                self._prev_state_abs = np.asarray(obs["observation/state"]).copy()
            except Exception:
                self._prev_state_abs = None

        return outputs

    def reactive_replan(self, obs: dict, *, num_steps: int = 10) -> dict:
        if self._is_pytorch_model or self._reactive_replan is None:
            raise ValueError("Reactive replan is only supported for JAX policy models.")

        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._input_transform(inputs)
        inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
        observation = _model.Observation.from_dict(inputs)
        action_horizon, prefix_tokens, prefix_mask, prefix_ar_mask, dt, kv_cache, action_dim = self._reactive_replan(
            observation, num_steps=num_steps
        )
        self._rng, noise_rng = jax.random.split(self._rng)
        noise = jax.random.normal(noise_rng, (1, int(action_horizon), int(action_dim)))
        self._rng, reac_noise_rng = jax.random.split(self._rng)
        reac_noise = jax.random.normal(reac_noise_rng, (1, int(action_horizon), int(action_dim)))
        return {
            "action_horizon": int(action_horizon),
            "action_dim": int(action_dim),
            "prefix_tokens": prefix_tokens,
            "prefix_mask": prefix_mask,
            "prefix_ar_mask": prefix_ar_mask,
            "dt": dt,
            "kv_cache": kv_cache,
            "noise": noise,
            "reac_noise": reac_noise,
            "sequence_id": int(obs.get("sequence_id", 0)),
        }

    def reactive_get_k_actions(
        self,
        *,
        obs: dict,
        k: int,
        wrench: np.ndarray | None = None,
        noise,
        reac_noise,
        prefix_tokens,
        prefix_mask,
        prefix_ar_mask,
        dt,
        kv_cache,
        current_step: int,
        sequence_id: int = 0,
    ) -> dict:
        if self._is_pytorch_model or self._reactive_get_k_actions is None:
            raise ValueError("Reactive get_k_actions is only supported for JAX policy models.")
        if k <= 0:
            raise ValueError("k must be positive.")
        action_horizon = int(noise.shape[1])
        next_step = min(current_step + k, action_horizon)
        step_size = next_step - current_step
        if current_step >= action_horizon:
            return {"actions": None, "sequence_id": sequence_id, "next_step": current_step}

        obs = dict(obs)
        if wrench is not None:
            obs["wrench"] = wrench
        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._input_transform(inputs)
        inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
        observation = _model.Observation.from_dict(inputs)
        actions = self._reactive_get_k_actions(
            observation=observation,
            noise=noise,
            reac_noise=reac_noise,
            prefix_tokens=prefix_tokens,
            prefix_mask=prefix_mask,
            prefix_ar_mask=prefix_ar_mask,
            dt=dt,
            kv_cache=kv_cache,
        )
        outputs = {
                "state": inputs["state"],
                "actions": actions
        }
        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)

        outputs = self._output_transform(outputs)
        outputs["sequence_id"] = sequence_id
        outputs["next_step"] = next_step
        outputs["actions"] = outputs["actions"][current_step : next_step, :]
        last_action = np.array([outputs["actions"][-1]])
        for _ in range(action_horizon - step_size):
            outputs["actions"] = np.concatenate([outputs["actions"], last_action], axis=0)
        return outputs

    def _plot_three_trajectory_comparison(
            self,
            prefix_actions: np.ndarray,
            actions_rtc: np.ndarray,
            time_base: int,
            save_path: Optional[str] = None,
    ) -> None:
        """Plot comparison between prefix_actions, actions_rtc, and actions.

        Args:
            prefix_actions: The prefix action sequence.
            actions_rtc: The RTC predicted action sequence.
            actions: The standard predicted action sequence.
            save_path: Optional path to save the plot. If None, displays the plot.
        """

        # Handle different shapes
        def normalize_actions(act):
            if act.ndim == 3:  # (batch, horizon, action_dim)
                act = act.reshape(-1, act.shape[-1])
            elif act.ndim == 2:  # (horizon, action_dim)
                pass
            return act

        prefix_actions = normalize_actions(prefix_actions)
        actions_rtc = normalize_actions(actions_rtc)

        # Determine the actual action dimension (flexiv uses 14 DOF)
        actual_action_dim = 14

        # Truncate to actual dimension if padded
        if prefix_actions.shape[-1] > actual_action_dim:
            prefix_actions = prefix_actions[:, :actual_action_dim]
        if actions_rtc.shape[-1] > actual_action_dim:
            actions_rtc = actions_rtc[:, :actual_action_dim]

        # Find minimum length and dimension
        min_len = min(len(prefix_actions), len(actions_rtc))
        min_action_dim = min(
            prefix_actions.shape[-1],
            actions_rtc.shape[-1],
            50,
        )

        # Truncate to same length and dimension
        prefix_actions_to_compare = prefix_actions[:min_len, :min_action_dim]
        actions_rtc_to_compare = actions_rtc[:min_len, :min_action_dim]

        # Convert to numpy arrays if they're tensors
        def to_numpy(arr):
            if hasattr(arr, 'detach'):  # PyTorch tensor
                return arr.detach().cpu().numpy()
            elif hasattr(arr, 'device'):  # JAX array
                return np.array(arr)
            else:
                return np.array(arr)

        prefix_actions_to_compare = to_numpy(prefix_actions_to_compare)
        actions_rtc_to_compare = to_numpy(actions_rtc_to_compare)

        # Create subplots for each action dimension
        fig, axes = plt.subplots(4, 4, figsize=(16, 12))
        axes = axes.flatten()

        for i in range(min(min_action_dim, len(axes))):
            ax = axes[i]

            # Plot three trajectories
            ax.plot(
                prefix_actions_to_compare[:, i],
                label='Prefix Actions',
                linewidth=2,
                alpha=0.8,
                color='blue',
            )
            ax.plot(
                actions_rtc_to_compare[:, i],
                label='Actions RTC',
                linewidth=2,
                alpha=0.8,
                color='red',
                linestyle='--',
            )
            ax.set_ylabel(f'Dim {i}')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

        # Hide unused subplots
        for i in range(14, len(axes)):
            axes[i].set_visible(False)

        axes[-4].set_xlabel('Time Step')
        plt.suptitle(f'Prefix Actions vs Actions RTC, time_base={time_base}', fontsize=14, fontweight='bold')
        plt.tight_layout()

        if save_path:
            # Ensure the directory exists
            save_path_obj = pathlib.Path(save_path)
            save_path_obj.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logging.info(f"Saved trajectory comparison to {save_path}")
        else:
            plt.show()
        plt.close()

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