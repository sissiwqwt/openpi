#!/usr/bin/env python3
"""Split a LeRobot dataset into offline/online subsets for online-train smoke tests.

This script is intentionally opinionated for the current towel dataset workflow:

- source dataset: an existing LeRobot dataset on local disk
- offline split: one LeRobot dataset containing the first N episodes
- online split: one LeRobot dataset per episode for the remaining episodes
- watch root: an empty directory where online episode datasets can later be moved

The online fetcher in this repo scans only the immediate child directories under
`local_lerobot_data_root`, so generating one child dataset per episode makes it
easy to simulate "new data arrives later" by moving those directories one by one
into the watch root.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

# Avoid read-only cache issues before importing libraries that pull in `datasets`.
os.environ.setdefault("HF_DATASETS_CACHE", "/tmp/hf_datasets_cache")

import numpy as np
import torch
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.common.datasets.utils import DEFAULT_FEATURES


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _image_to_hwc_uint8(image: Any) -> np.ndarray:
    """Convert a LeRobot-loaded image tensor/array to HWC uint8 for add_frame()."""
    if isinstance(image, torch.Tensor):
        image = image.cpu().numpy()
    elif not isinstance(image, np.ndarray):
        image = np.asarray(image)

    if image.ndim != 3:
        raise ValueError(f"Expected image with 3 dims, got shape={image.shape}")

    # Source LeRobot samples are commonly CHW float tensors. Convert to HWC uint8.
    if image.shape[0] in (1, 3) and image.shape[-1] not in (1, 3):
        image = np.transpose(image, (1, 2, 0))

    if image.dtype != np.uint8:
        # LeRobot image tensors are typically float32 in [0, 1].
        if np.issubdtype(image.dtype, np.floating):
            image = np.clip(image * 255.0, 0, 255).astype(np.uint8)
        else:
            image = image.astype(np.uint8)

    return image


def _array_to_numpy(value: Any, *, dtype: np.dtype | None = None) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.cpu().numpy()
    else:
        value = np.asarray(value)
    if dtype is not None and value.dtype != dtype:
        value = value.astype(dtype)
    return value


def _build_frame(item: dict[str, Any], feature_names: list[str]) -> dict[str, Any]:
    frame: dict[str, Any] = {}
    for name in feature_names:
        value = item[name]
        if name.endswith("_img"):
            frame[name] = _image_to_hwc_uint8(value)
        else:
            frame[name] = _array_to_numpy(value)
    frame["task"] = item["task"]
    return frame


def _create_dataset(root: Path, repo_id: str, robot_type: str, fps: int, features: dict[str, Any]) -> LeRobotDataset:
    _ensure_parent(root)
    return LeRobotDataset.create(
        repo_id=repo_id,
        root=root,
        robot_type=robot_type,
        fps=fps,
        features=features,
        image_writer_threads=0,
        image_writer_processes=0,
    )


def split_dataset(
    source_repo_id: str,
    source_root: Path,
    output_base: Path,
    offline_repo_id: str,
    offline_episodes: int,
) -> dict[str, Any]:
    if not source_root.exists():
        raise FileNotFoundError(f"Source dataset root does not exist: {source_root}")

    source_meta = LeRobotDatasetMetadata(source_repo_id, root=source_root)
    total_episodes = int(source_meta.total_episodes)
    if total_episodes <= 1:
        raise ValueError(f"Source dataset has too few episodes: {total_episodes}")
    if offline_episodes <= 0 or offline_episodes >= total_episodes:
        raise ValueError(
            f"offline_episodes must be in [1, total_episodes-1]. "
            f"Got offline_episodes={offline_episodes}, total_episodes={total_episodes}."
        )

    online_episode_ids = list(range(offline_episodes, total_episodes))
    output_base.mkdir(parents=True, exist_ok=True)

    offline_root = output_base / "hf_lerobot_home" / offline_repo_id
    online_pool_root = output_base / "online_pool"
    watch_root = output_base / "watch_root"
    summary_path = output_base / "split_summary.json"

    source_dataset = LeRobotDataset(source_repo_id, root=source_root)
    feature_names = [name for name in source_meta.features.keys() if name not in DEFAULT_FEATURES]
    features = {name: source_meta.features[name] for name in feature_names}

    offline_dataset = _create_dataset(
        root=offline_root,
        repo_id=offline_repo_id,
        robot_type=source_meta.robot_type,
        fps=source_meta.fps,
        features=features,
    )

    current_episode: int | None = None
    current_online_dataset: LeRobotDataset | None = None
    current_is_offline = False
    written_offline_episodes = 0
    written_online_episodes = 0

    def flush_current_episode() -> None:
        nonlocal current_online_dataset, current_is_offline
        nonlocal written_offline_episodes, written_online_episodes
        if current_episode is None:
            return
        if current_is_offline:
            offline_dataset.save_episode()
            written_offline_episodes += 1
        else:
            assert current_online_dataset is not None
            current_online_dataset.save_episode()
            written_online_episodes += 1
            current_online_dataset = None

    for idx in range(len(source_dataset)):
        item = source_dataset[idx]
        episode_index = int(_array_to_numpy(item["episode_index"]).item())

        if current_episode is None:
            current_episode = episode_index
            current_is_offline = episode_index < offline_episodes
            if not current_is_offline:
                episode_dir = online_pool_root / f"ep_{episode_index:03d}"
                current_online_dataset = _create_dataset(
                    root=episode_dir,
                    repo_id=episode_dir.name,
                    robot_type=source_meta.robot_type,
                    fps=source_meta.fps,
                    features=features,
                )
        elif episode_index != current_episode:
            flush_current_episode()
            current_episode = episode_index
            current_is_offline = episode_index < offline_episodes
            if not current_is_offline:
                episode_dir = online_pool_root / f"ep_{episode_index:03d}"
                current_online_dataset = _create_dataset(
                    root=episode_dir,
                    repo_id=episode_dir.name,
                    robot_type=source_meta.robot_type,
                    fps=source_meta.fps,
                    features=features,
                )

        frame = _build_frame(item, feature_names)
        if current_is_offline:
            offline_dataset.add_frame(frame)
        else:
            assert current_online_dataset is not None
            current_online_dataset.add_frame(frame)

    flush_current_episode()
    watch_root.mkdir(parents=True, exist_ok=True)

    offline_meta = LeRobotDatasetMetadata(offline_repo_id, root=offline_root)
    summary = {
        "source_repo_id": source_repo_id,
        "source_root": str(source_root),
        "source_total_episodes": total_episodes,
        "source_total_frames": int(source_meta.total_frames),
        "offline_repo_id": offline_repo_id,
        "offline_root": str(offline_root),
        "offline_total_episodes": int(offline_meta.total_episodes),
        "offline_total_frames": int(offline_meta.total_frames),
        "offline_episode_ids": list(range(offline_episodes)),
        "online_pool_root": str(online_pool_root),
        "online_episode_ids": online_episode_ids,
        "online_dataset_dirs": [str(online_pool_root / f"ep_{ep:03d}") for ep in online_episode_ids],
        "watch_root": str(watch_root),
        "robot_type": source_meta.robot_type,
        "fps": int(source_meta.fps),
        "feature_names": feature_names,
        "written_offline_episodes": written_offline_episodes,
        "written_online_episodes": written_online_episodes,
        "how_to_use": {
            "set_hf_lerobot_home": str(output_base / "hf_lerobot_home"),
            "set_local_lerobot_data_root": str(watch_root),
            "move_online_example": f"mv {online_pool_root / 'ep_080'} {watch_root / 'ep_080'}",
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Split a LeRobot dataset into offline/online subsets.")
    parser.add_argument(
        "--source-repo-id",
        default="flexiv/towelv10_200",
        help="Source repo id label used by LeRobotDataset.",
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path("/home/zimo/.cache/huggingface/lerobot/flexiv/towelv10_200"),
        help="Absolute path to the source LeRobot dataset root.",
    )
    parser.add_argument(
        "--output-base",
        type=Path,
        default=Path("/mnt/workspace/users/zimo/openpi/.towel_80_20_split"),
        help="Writable output base directory for the split datasets.",
    )
    parser.add_argument(
        "--offline-repo-id",
        default="flexiv/towelv10_200",
        help="Offline repo id to use for the split output. Keeping the same repo id preserves config compatibility.",
    )
    parser.add_argument(
        "--offline-episodes",
        type=int,
        default=80,
        help="Number of earliest episodes to place into the offline dataset.",
    )
    args = parser.parse_args()

    summary = split_dataset(
        source_repo_id=args.source_repo_id,
        source_root=args.source_root,
        output_base=args.output_base,
        offline_repo_id=args.offline_repo_id,
        offline_episodes=args.offline_episodes,
    )

    print("[DONE] 80/20 split finished.")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
