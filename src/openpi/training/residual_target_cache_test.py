import numpy as np

from openpi.training.residual_target_cache import ResidualTargetBuilder


def _identity_transform(item: dict) -> dict:
    return item


class _FakeRollout:
    def __init__(self, base_value: float):
        self.base_value = base_value
        self.calls = 0

    def __call__(self, model_state, observation):
        del model_state
        self.calls += 1
        batch_size = observation.state.shape[0]
        return np.full((batch_size, 2, 3), self.base_value, dtype=np.float32)


def _item(index: int) -> dict:
    return {
        "image": {"left_wrist_0_rgb": np.zeros((2, 2, 3), dtype=np.float32)},
        "image_mask": {"left_wrist_0_rgb": np.asarray(1, dtype=np.bool_)},
        "state": np.asarray([index, index + 1], dtype=np.float32),
        "actions": np.full((2, 3), index + 1, dtype=np.float32),
    }


def test_residual_target_builder_builds_ground_truth_minus_base():
    rollout = _FakeRollout(base_value=0.25)
    builder = ResidualTargetBuilder(_identity_transform, rollout, batch_size=2, action_horizon=2, action_dim=3)

    targets = builder.build(None, _item, range(3))

    np.testing.assert_allclose(targets[0], 0.75)
    np.testing.assert_allclose(targets[1], 1.75)
    np.testing.assert_allclose(targets[2], 2.75)
    assert rollout.calls == 2


def test_residual_target_builder_reuses_valid_cache(tmp_path):
    cache_path = tmp_path / "targets.npy"
    first_rollout = _FakeRollout(base_value=0.5)
    builder = ResidualTargetBuilder(_identity_transform, first_rollout, batch_size=2, action_horizon=2, action_dim=3)
    first = builder.load_or_build(cache_path, None, _item, 3, source_name="offline:test")

    second_rollout = _FakeRollout(base_value=999.0)
    second_builder = ResidualTargetBuilder(
        _identity_transform, second_rollout, batch_size=2, action_horizon=2, action_dim=3
    )
    second = second_builder.load_or_build(cache_path, None, _item, 3, source_name="offline:test")

    np.testing.assert_allclose(first, second)
    assert second_rollout.calls == 0
    assert second.dtype == np.float32
