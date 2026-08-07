import os
from pathlib import Path

import flax.linen as nn
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

import openpi.models.gemma as _gemma
from openpi.shared import array_typing as at
import openpi.shared.jax_debug as _jax_debug

_MASK_IMAGE_PATH = Path(os.environ.get("OPENPI_RESIDUAL_CROSS_ATTN_MASK_PATH", "residual_cross_attn_mask.png"))


def _save_residual_cross_attn_mask(mask: np.ndarray) -> None:
    """Save one residual cross-attention mask received from a JAX callback."""

    _MASK_IMAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
    image_array = np.where(np.asarray(mask, dtype=bool), 0, 255).astype(np.uint8)
    Image.fromarray(image_array, mode="L").save(_MASK_IMAGE_PATH)


def make_residual_cross_attn_mask(prefix_mask, wrench_mask, action_horizon: int):
    prefix_attn = jnp.broadcast_to(
        prefix_mask[:, None, :],
        (prefix_mask.shape[0], action_horizon, prefix_mask.shape[1]),
    )
    action_idx = jnp.arange(action_horizon)[:, None]
    wrench_idx = jnp.arange(action_horizon)[None, :]
    wrench_attn = wrench_idx <= action_idx
    wrench_attn = jnp.broadcast_to(wrench_attn[None, :, :], (prefix_mask.shape[0], action_horizon, action_horizon))
    wrench_attn = jnp.logical_and(wrench_attn, wrench_mask[:, None, None])
    cross_attn_mask = jnp.concatenate([prefix_attn, wrench_attn], axis=-1)[:, None, :, :]
    if _jax_debug.enabled():
        jax.debug.callback(_save_residual_cross_attn_mask, cross_attn_mask[0, 0])
    return cross_attn_mask


def _posemb_sincos(pos: at.Real[at.Array, " b"], embedding_dim: int, min_period: float, max_period: float):
    if embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")
    fraction = jnp.linspace(0.0, 1.0, embedding_dim // 2)
    period = min_period * (max_period / min_period) ** fraction
    sinusoid_input = jnp.einsum(
        "i,j->ij",
        pos,
        1.0 / period * 2 * jnp.pi,
        precision=jax.lax.Precision.HIGHEST,
    )
    return jnp.concatenate([jnp.sin(sinusoid_input), jnp.cos(sinusoid_input)], axis=-1)


class _LinenResidualPolicy(nn.Module):
    action_dim: int
    action_horizon: int
    width: int
    mlp_dim: int
    cross_config: _gemma.Config
    dtype: str

    @nn.compact
    def __call__(self, prefix, prefix_mask, wrench_memory, wrench_mask, noisy_actions, timestep):
        dtype = jnp.dtype(self.dtype)

        action_tokens = nn.Dense(self.width, dtype=dtype, name="action_in_proj")(noisy_actions)
        time_emb = _posemb_sincos(timestep, self.width, min_period=4e-3, max_period=4.0)
        time_emb = nn.Dense(self.width, dtype=dtype, name="time_mlp_in")(time_emb)
        time_emb = nn.swish(time_emb)
        time_emb = nn.Dense(self.width, dtype=dtype, name="time_mlp_out")(time_emb)
        time_emb = nn.swish(time_emb)
        action_tokens = action_tokens + time_emb[:, None, :]

        prefix_context = nn.Dense(self.width, dtype=dtype, name="prefix_proj")(prefix)
        context = jnp.concatenate([prefix_context, wrench_memory.astype(dtype)], axis=1)

        query_positions = jnp.broadcast_to(jnp.arange(self.action_horizon, dtype=jnp.int32), noisy_actions.shape[:2])
        prefix_positions = jnp.maximum(jnp.cumsum(prefix_mask.astype(jnp.int32), axis=1) - 1, 0)
        wrench_positions = jnp.broadcast_to(jnp.arange(self.action_horizon, dtype=jnp.int32), noisy_actions.shape[:2])
        context_positions = jnp.concatenate([prefix_positions, wrench_positions], axis=1)
        cross_attn_mask = make_residual_cross_attn_mask(prefix_mask, wrench_mask, self.action_horizon)

        normed_query, _ = _gemma.RMSNorm(name="pre_cross_attention_norm_query")(action_tokens, None)
        normed_context, _ = _gemma.RMSNorm(name="pre_cross_attention_norm_context")(context, None)
        cross_out = _gemma.CrossAttention(cross_config=self.cross_config, name="cross_attn")(
            [normed_query, normed_context],
            [query_positions, context_positions],
            cross_attn_mask,
        )
        action_tokens = action_tokens + cross_out

        hidden, _ = _gemma.RMSNorm(name="pre_mlp_norm")(action_tokens, None)
        hidden = nn.Dense(self.mlp_dim, dtype=dtype, name="mlp_in")(hidden)
        hidden = nn.gelu(hidden)
        hidden = nn.Dense(self.width, dtype=dtype, name="mlp_out")(hidden)
        action_tokens = action_tokens + hidden

        return nn.Dense(
            self.action_dim,
            dtype=dtype,
            kernel_init=nn.initializers.zeros,
            bias_init=nn.initializers.zeros,
            name="action_out_proj",
        )(action_tokens)

    def init(self, prefix_width: int):
        self(
            jnp.zeros((1, 1, prefix_width), dtype=jnp.dtype(self.dtype)),
            jnp.ones((1, 1), dtype=jnp.bool_),
            jnp.zeros((1, self.action_horizon, self.width), dtype=jnp.dtype(self.dtype)),
            jnp.ones((1,), dtype=jnp.bool_),
            jnp.zeros((1, self.action_horizon, self.action_dim), dtype=jnp.float32),
            jnp.ones((1,), dtype=jnp.float32),
        )


def ResidualPolicy(
    *,
    action_dim: int,
    action_horizon: int,
    width: int,
    mlp_dim: int,
    cross_config: _gemma.Config,
    dtype: str,
):
    linen_mod = _LinenResidualPolicy(
        action_dim=action_dim,
        action_horizon=action_horizon,
        width=width,
        mlp_dim=mlp_dim,
        cross_config=cross_config,
        dtype=dtype,
    )
    return nnx_bridge.ToNNX(linen_mod)
