import flax.nnx as nnx
import jax
import jax.numpy as jnp

import openpi.models.pi0_config as _pi0_config
from openpi.models.pi0 import save_attn_mask
from openpi.models import residual_policy as _residual_policy
import openpi.shared.nnx_utils as nnx_utils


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


def test_residual_state_update_only_touches_residual_subtree():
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
    model_a = config.create(jax.random.key(0))
    model_b = config.create(jax.random.key(1))
    residual_filter = nnx.All(nnx.Param, nnx_utils.PathRegex(".*residual_policy.*"))
    base_filter = nnx.All(nnx.Param, nnx.Not(residual_filter))

    base_before = nnx.state(model_a, base_filter).flat_state()
    residual_state = nnx.state(model_a).filter(residual_filter)
    residual_state.replace_by_pure_dict(nnx.state(model_b).filter(residual_filter).to_pure_dict())
    base_after = nnx.state(model_a, base_filter).flat_state()

    assert base_before.keys() == base_after.keys()
    for key in base_before:
        assert jnp.array_equal(base_before[key].value, base_after[key].value)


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


def test_residual_wrench_gru_is_causal():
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
    model = config.create(jax.random.key(0))
    wrench = jnp.arange(24, dtype=jnp.float32).reshape(1, 4, 6) / 10
    future_changed = wrench.at[:, 3, :].add(1_000)

    memory = model.residual_policy.wrench_gru(wrench)
    changed_memory = model.residual_policy.wrench_gru(future_changed)

    assert jnp.array_equal(memory[:, :3], changed_memory[:, :3])
    assert not jnp.array_equal(memory[:, 3], changed_memory[:, 3])


def test_residual_action_is_causal_with_respect_to_wrench():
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
    model = config.create(jax.random.key(0))
    core = model.residual_policy.core
    core.action_out_proj["kernel"].value = jax.random.normal(
        jax.random.key(1), core.action_out_proj["kernel"].value.shape
    )
    cross_out = core.cross_attn["cross_attn_vec_einsum"]["w"]
    cross_out.value = jax.random.normal(jax.random.key(4), cross_out.value.shape)

    prefix_width = core.prefix_proj["kernel"].value.shape[0]
    prefix = jax.random.normal(jax.random.key(2), (1, 3, prefix_width))
    prefix_mask = jnp.array([[True, True, False]])
    wrench = jnp.arange(24, dtype=jnp.float32).reshape(1, 4, 6) / 10
    future_changed = wrench.at[:, 3, :].add(1_000)
    noisy_actions = jax.random.normal(jax.random.key(3), (1, 4, config.action_dim))
    timestep = jnp.array([0.5])

    def residual_actions(wrench_sequence):
        memory = model.residual_policy.wrench_gru(wrench_sequence)
        return core(
            prefix,
            prefix_mask,
            memory,
            jnp.array([True]),
            noisy_actions,
            timestep,
        )

    actions = residual_actions(wrench)
    changed_actions = residual_actions(future_changed)

    assert jnp.array_equal(actions[:, :3], changed_actions[:, :3])
    assert not jnp.array_equal(actions[:, 3], changed_actions[:, 3])


def test_residual_loss_uses_flow_matching_velocity_target():
    key = jax.random.key(11)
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
    model = config.create(key)
    actions = jnp.ones((1, config.action_horizon, config.action_dim), dtype=jnp.float32)
    observation = config.fake_obs(1)

    # The residual output projection is zero initialized, so the first loss is
    # exactly the squared flow-matching velocity target, noise - residual_target.
    loss = model.compute_loss(key, observation, actions)
    _, noise_rng, _ = jax.random.split(key, 3)
    expected = jnp.mean(jnp.square(jax.random.normal(noise_rng, actions.shape) - actions), axis=-1)
    assert jnp.allclose(loss, expected)
