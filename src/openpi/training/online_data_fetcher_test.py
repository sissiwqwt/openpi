"""
Tests for local LeRobot-backed online data fetching.

Author: zimo wen
"""

import shutil
import uuid
from pathlib import Path

import numpy as np
import pytest
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

from openpi.training import data_loader as _data_loader
from openpi.training.online_data_fetcher import OnlineDataFetcher


FEATURES = {
    "state": {"dtype": "float32", "shape": (2,), "names": ["state"]},
    "actions": {"dtype": "float32", "shape": (2,), "names": ["actions"]},
}

IMAGE_FEATURES = {
    "left_wrist_img": {"dtype": "image", "shape": (4, 5, 3), "names": ["height", "width", "channel"]},
    "state": {"dtype": "float32", "shape": (2,), "names": ["state"]},
    "actions": {"dtype": "float32", "shape": (2,), "names": ["actions"]},
}


def _create_lerobot_dataset(
    dataset_root: Path,
    frames: list[np.ndarray | dict[str, np.ndarray]],
    task: str,
    *,
    features: dict | None = None,
) -> None:
    features = features or FEATURES
    dataset = LeRobotDataset.create(
        repo_id=dataset_root.name,
        root=dataset_root,
        robot_type="testbot",
        fps=10,
        features=features,
        image_writer_threads=0,
        image_writer_processes=0,
    )
    for frame in frames:
        if isinstance(frame, dict):
            frame_dict = {key: value for key, value in frame.items()}
        else:
            frame_dict = {
                "state": frame.astype(np.float32),
                "actions": frame.astype(np.float32),
            }
        dataset.add_frame(
            {
                **frame_dict,
                "task": task,
            }
        )
    dataset.save_episode()


def test_fetch_local_lerobot_datasets_and_append_to_hybrid_dataset(monkeypatch, tmp_path):
    offline_repo_id = f"test-offline-{uuid.uuid4().hex}"
    online_repo_id = f"test-online-{uuid.uuid4().hex}"
    lerobot_home = tmp_path / "hf_lerobot_home"
    lerobot_home.mkdir()
    monkeypatch.setattr("lerobot.common.datasets.lerobot_dataset.HF_LEROBOT_HOME", lerobot_home)
    monkeypatch.setattr("openpi.training.data_loader.HF_LEROBOT_HOME", lerobot_home)
    offline_root = lerobot_home / offline_repo_id
    online_root = lerobot_home / online_repo_id
    local_root = tmp_path / "local_lerobot_root"
    local_root.mkdir()

    try:
        _create_lerobot_dataset(
            offline_root,
            [np.array([0.0, 1.0], dtype=np.float32), np.array([1.0, 2.0], dtype=np.float32)],
            task="offline-task",
        )
        _create_lerobot_dataset(
            local_root / "episode_a",
            [np.array([10.0, 11.0], dtype=np.float32), np.array([12.0, 13.0], dtype=np.float32)],
            task="online-a",
        )
        _create_lerobot_dataset(
            local_root / "episode_b",
            [np.array([20.0, 21.0], dtype=np.float32)],
            task="online-b",
        )

        def _unexpected_requests(*args, **kwargs):
            raise AssertionError("Local-only fetch should not call datacloud")

        monkeypatch.setattr("openpi.training.online_data_fetcher.requests.post", _unexpected_requests)

        fetcher = OnlineDataFetcher(
            datacloud_endpoint="",
            identifier="",
            local_lerobot_data_root=str(local_root),
            robot_type="single_iphone_flexiv",
            fps=10,
            features=FEATURES,
        )

        episodes = fetcher.fetch_new_episodes()
        assert episodes is not None
        assert len(episodes) == 2
        assert episodes[0]["task"] == "online-a"
        assert episodes[1]["task"] == "online-b"
        assert episodes[0]["state"].shape == (2, 2)
        assert episodes[1]["actions"].shape == (1, 2)

        hybrid_dataset = _data_loader.HybridDataset(
            offline_repo_id=offline_repo_id,
            online_repo_id=online_repo_id,
            action_horizon=2,
            robot_type="single_iphone_flexiv",
            fps=10,
            features=FEATURES,
        )
        hybrid_dataset.append_episodes(episodes)

        assert hybrid_dataset.online_episodes_count == 2
        assert hybrid_dataset.online_len == 3
        assert hybrid_dataset.offline_len == 2

        online_item = hybrid_dataset.get_item_by_source(True, 0)
        assert set(["state", "actions"]).issubset(online_item.keys())

        assert fetcher.fetch_new_episodes() is None
    finally:
        shutil.rmtree(offline_root, ignore_errors=True)
        shutil.rmtree(online_root, ignore_errors=True)


def test_fetch_local_lerobot_image_dataset_and_append_to_hybrid_dataset(monkeypatch, tmp_path):
    offline_repo_id = f"test-offline-image-{uuid.uuid4().hex}"
    online_repo_id = f"test-online-image-{uuid.uuid4().hex}"
    lerobot_home = tmp_path / "hf_lerobot_home"
    lerobot_home.mkdir()
    monkeypatch.setattr("lerobot.common.datasets.lerobot_dataset.HF_LEROBOT_HOME", lerobot_home)
    monkeypatch.setattr("openpi.training.data_loader.HF_LEROBOT_HOME", lerobot_home)
    offline_root = lerobot_home / offline_repo_id
    online_root = lerobot_home / online_repo_id
    local_root = tmp_path / "local_lerobot_root"
    local_root.mkdir()

    image_a = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
    image_b = np.flip(image_a, axis=1).copy()

    try:
        _create_lerobot_dataset(
            offline_root,
            [
                {
                    "left_wrist_img": image_a,
                    "state": np.array([0.0, 1.0], dtype=np.float32),
                    "actions": np.array([1.0, 2.0], dtype=np.float32),
                }
            ],
            task="offline-task",
            features=IMAGE_FEATURES,
        )
        _create_lerobot_dataset(
            local_root / "episode_a",
            [
                {
                    "left_wrist_img": image_b,
                    "state": np.array([10.0, 11.0], dtype=np.float32),
                    "actions": np.array([12.0, 13.0], dtype=np.float32),
                }
            ],
            task="online-a",
            features=IMAGE_FEATURES,
        )

        def _unexpected_requests(*args, **kwargs):
            raise AssertionError("Local-only fetch should not call datacloud")

        monkeypatch.setattr("openpi.training.online_data_fetcher.requests.post", _unexpected_requests)

        fetcher = OnlineDataFetcher(
            datacloud_endpoint="",
            identifier="",
            local_lerobot_data_root=str(local_root),
            robot_type="single_iphone_flexiv",
            fps=10,
            features=IMAGE_FEATURES,
        )

        episodes = fetcher.fetch_new_episodes()
        assert episodes is not None
        assert len(episodes) == 1
        assert episodes[0]["left_wrist_img"].shape == (1, 3, 4, 5)

        hybrid_dataset = _data_loader.HybridDataset(
            offline_repo_id=offline_repo_id,
            online_repo_id=online_repo_id,
            action_horizon=2,
            robot_type="single_iphone_flexiv",
            fps=10,
            features=IMAGE_FEATURES,
        )
        hybrid_dataset.append_episodes(episodes)

        assert hybrid_dataset.online_episodes_count == 1
        online_item = hybrid_dataset.get_item_by_source(True, 0)
        assert tuple(online_item["left_wrist_img"].shape) == (3, 4, 5)
        assert fetcher.fetch_new_episodes() is None
    finally:
        shutil.rmtree(offline_root, ignore_errors=True)
        shutil.rmtree(online_root, ignore_errors=True)
