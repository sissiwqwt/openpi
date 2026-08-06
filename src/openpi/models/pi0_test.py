import flax.nnx as nnx
import jax
import jax.numpy as jnp

import openpi.models.pi0_config as _pi0_config
from openpi.models.pi0 import save_attn_mask
from openpi.models import residual_policy as _residual_policy


def _get_frozen_state(config: _pi0_config.Pi0Config) -> nnx.State:
    abstract_model = nnx.eval_shape(config.create, jax.random.key(0))

    freeze_filter = config.get_freeze_filter()
    return nnx.state(abstract_model, nnx.All(nnx.Param, freeze_filter)).flat_state()


def test_pi0_full_finetune():
    config = _pi0_config.Pi0Config()
    state = _get_frozen_state(config)
    assert len(state) == 0


def test_pi0_gemma_lora():
    config = _pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora")
    state = _get_frozen_state(config)
    assert len(state) == 9
    assert all("lora" not in p for p in state)
    assert all("llm" in p for p in state)
    assert all("_1" not in p for p in state)


def test_pi0_action_expert_lora():
    config = _pi0_config.Pi0Config(action_expert_variant="gemma_300m_lora")
    state = _get_frozen_state(config)
    # excluding embedder, rest of the params should be same as gemma_lora.
    assert len(state) == 8
    assert all("lora" not in p for p in state)
    assert all("llm" in p for p in state)
    # all frozen params should have _1 in their path since it's the action expert.
    assert all(any("_1" in p for p in path) for path in state)


def test_pi0_all_lora():
    config = _pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora")
    state = _get_frozen_state(config)
    # sum of gemma_lora and action_expert_lora's frozen params.
    assert len(state) == 17
    assert all("lora" not in p for p in state)
    assert all("llm" in p for p in state)


def test_pi0_residual_policy_freeze_filter():
    config = _pi0_config.Pi0Config(
        pi05=True,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        cross_attention_config="dummy",
        action_horizon=4,
        action_dim=8,
        use_state=False,
        residual_policy_in_use=True,
    )
    abstract_model = nnx.eval_shape(config.create, jax.random.key(0))
    freeze_filter = config.get_freeze_filter()
    frozen_state = nnx.state(abstract_model, nnx.All(nnx.Param, freeze_filter)).flat_state()
    trainable_state = nnx.state(abstract_model, nnx.All(nnx.Param, nnx.Not(freeze_filter))).flat_state()

    assert all("residual_policy" not in path for path in frozen_state)
    assert any("residual_policy" in path and "wrench_gru" in path for path in trainable_state)
    assert any("residual_policy" in path and "core" in path for path in trainable_state)
    assert all("residual_policy" in path for path in trainable_state)


def test_residual_cross_attn_mask():
    prefix_mask = jnp.array([[True, True, False]])
    wrench_mask = jnp.array([True])
    mask = _residual_policy.make_residual_cross_attn_mask(prefix_mask, wrench_mask, action_horizon=4)

    assert mask.shape == (1, 1, 4, 7)
    assert mask[0, 0, 0].tolist() == [True, True, False, True, False, False, False]
    assert mask[0, 0, 3].tolist() == [True, True, False, True, True, True, True]
    save_attn_mask(mask[0, 0], file_path="residual_cross_attn_mask.png")

    no_wrench_mask = _residual_policy.make_residual_cross_attn_mask(
        prefix_mask, jnp.array([False]), action_horizon=4
    )
    assert no_wrench_mask[0, 0, 3].tolist() == [True, True, False, False, False, False, False]
