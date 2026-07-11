from collections.abc import Sequence
import logging
import pathlib
import threading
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
        else:
            # JAX model setup
            self._sample_actions = nnx_utils.module_jit(model.sample_actions)
            self._rng = rng or jax.random.key(0)
            if hasattr(model, "sample_actions_rtc"):
                self._sample_actions_rtc = nnx_utils.module_jit(model.sample_actions_rtc)
            else:
                self._sample_actions_rtc = None

        # Store previous actions for prefix_actions functionality
        self._prev_actions: Optional[np.ndarray] = None
        # Store the observation/state (absolute pose in umi coord system) that the previous actions were conditioned on.
        # This is critical for RTC: previous actions are relative (pos+rpy) w.r.t. the *previous* base state, not the
        # current state. If we rebase them using the wrong state, the reconstructed absolute trajectory can drift
        # significantly and show counter-intuitive trends (e.g., z monotonicity flipping).
        self._prev_state_abs: Optional[np.ndarray] = None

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
        # UMI dual-arm pipeline uses a flat "state" key and 16-dim ABSOLUTE
        # (pos3+quat4+grip1)x2 prev_actions, unlike the async_biflexiv path (14-dim
        # pos+rpy relative + "observation/state"). Its prev_actions are already
        # absolute, so we skip the pos+rpy de-relativization and feed the absolute
        # prefix straight through the input transform, which relativizes it to the
        # current state and normalizes exactly like training.
        _umi_rtc = (
            use_rtc
            and self._prev_actions is not None
            and "observation/state" not in obs
            and "state" in obs
        )
        if _umi_rtc:
            prefix_actions = np.asarray(self._prev_actions, dtype=np.float64)
            if prefix_actions.ndim == 1:
                prefix_actions = prefix_actions[None, ...]
            if prefix_actions.ndim == 3:
                prefix_actions = prefix_actions[0]
            rtc_inputs = jax.tree.map(lambda x: x, obs)
            # UmiDualArmInputs expects RAW-width actions (the 7 ego dims are dropped
            # by _raw23_to_pose16); pad the 16-dim absolute prefix up to the raw state
            # width with zeros so the input transform can slice it back to 16 dims.
            raw_dim = int(np.asarray(rtc_inputs["state"]).shape[-1])
            pad_dim = raw_dim - prefix_actions.shape[-1]
            if pad_dim > 0:
                prefix_actions = np.concatenate(
                    [prefix_actions, np.zeros((prefix_actions.shape[0], pad_dim), dtype=prefix_actions.dtype)],
                    axis=-1,
                )
            rtc_inputs["actions"] = prefix_actions
            rtc_inputs = self._input_transform(rtc_inputs)
            prefix_actions = np.asarray(rtc_inputs["actions"])
            if prefix_actions.ndim == 3:
                prefix_actions = prefix_actions[0]
            prefix_actions = self._shift_prefix_actions(prefix_actions, time_base)
        elif use_rtc and self._prev_actions is not None:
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
            base_right_pose_mat = dsl.pose_to_mat(base_state_abs[7:13])
            if base_left_pose_mat.ndim == 3:
                base_left_pose_mat = base_left_pose_mat[0]
            if base_right_pose_mat.ndim == 3:
                base_right_pose_mat = base_right_pose_mat[0]

            # Vectorized relative->absolute pose conversion for the entire prefix block
            left_rel_pos, left_rel_rpy, left_grip = prefix_actions[..., :3], prefix_actions[..., 3:6], prefix_actions[
                ..., 6:7]
            right_rel_pos, right_rel_rpy, right_grip = prefix_actions[..., 7:10], prefix_actions[..., 10:13], \
            prefix_actions[..., 13:14]

            left_rel_mat = np.zeros(prefix_actions.shape[:-1] + (4, 4), dtype=prefix_actions.dtype)
            left_rel_mat[..., :3, :3] = Rotation.from_euler("xyz", left_rel_rpy, degrees=False).as_matrix()
            left_rel_mat[..., :3, 3] = left_rel_pos
            left_rel_mat[..., 3, 3] = 1.0

            right_rel_mat = np.zeros(prefix_actions.shape[:-1] + (4, 4), dtype=prefix_actions.dtype)
            right_rel_mat[..., :3, :3] = Rotation.from_euler("xyz", right_rel_rpy, degrees=False).as_matrix()
            right_rel_mat[..., :3, 3] = right_rel_pos
            right_rel_mat[..., 3, 3] = 1.0

            base_left = np.broadcast_to(base_left_pose_mat, left_rel_mat.shape)
            base_right = np.broadcast_to(base_right_pose_mat, right_rel_mat.shape)

            left_abs_mat = dsl.convert_pose_mat_rep(left_rel_mat, base_left, pose_rep="relative", backward=True)
            right_abs_mat = dsl.convert_pose_mat_rep(right_rel_mat, base_right, pose_rep="relative", backward=True)

            left_abs_pose = dsl.mat_to_pose(left_abs_mat)
            right_abs_pose = dsl.mat_to_pose(right_abs_mat)
            prefix_actions_abs = np.concatenate([left_abs_pose, left_grip, right_abs_pose, right_grip], axis=-1)
            # Ensure a batch dimension so downstream transforms (e.g., AsyncBiFlexivInputs)
            # can index batch->time->dim consistently.
            if prefix_actions_abs.ndim == 2:
                prefix_actions_abs = prefix_actions_abs[None, ...]

            rtc_inputs["actions"] = prefix_actions_abs
            # Keep the current absolute reference with batch so the input transforms compute "real relative" actions
            # in the same way as training (relative to the current observation/state).
            rtc_inputs["observation/state"] = state_ref
            rtc_inputs = self._input_transform(rtc_inputs)
            prefix_actions = rtc_inputs["actions"]
            prefix_actions = self._shift_prefix_actions(prefix_actions, time_base)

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
            # Optional debug-only prefix trajectory (not consumed downstream; the
            # plotting below is disabled). Unlike `outputs`, `outputs2` was never
            # de-batched, so its state is still batched (1, D) while its actions are
            # already 2D. Feeding a batched state into the output transform makes the
            # per-arm base pose keep a leading axis and broadcast against the (T,4,4)
            # action mats (e.g. UmiDualArmOutputs -> (1, T, 3, 3), which scipy rejects).
            # De-batch here, and never let this non-essential step crash real inference.
            try:
                state2 = outputs2["state"]
                if hasattr(state2, "detach"):
                    state2 = state2.detach().cpu()
                state2 = np.asarray(state2)
                if state2.ndim >= 2:
                    state2 = state2[0]
                acts2 = outputs2["actions"]
                if hasattr(acts2, "detach"):
                    acts2 = acts2.detach().cpu()
                acts2 = np.asarray(acts2)
                if acts2.ndim == 3:
                    acts2 = acts2[0]
                outputs2 = self._output_transform({"state": state2, "actions": acts2})
                outputs["prefix_actions"] = outputs2["actions"]
            except Exception:
                pass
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
