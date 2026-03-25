import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model
from openpi_client import image_tools


def make_umi2_example() -> dict:
    return {
        "observation/state": np.random.rand(8),
        # "observation/left_wrist_image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/right_wrist_image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "prompt": "do something",
    }


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    # if not 224x224, resize to 224x224
    if image.shape[0] != 224 or image.shape[1] != 224:
        image = np.asarray(image_tools.resize_with_pad(image, 224, 224))
    return image


@dataclasses.dataclass(frozen=True)
class UMI2SingleInputs(transforms.DataTransformFn):
    # Determines which model will be used.
    # Do not change this for your own dataset.
    model_type: _model.ModelType
    action_horizon: int = 16
    def __call__(self, data: dict) -> dict:
        # left_wrist_image = _parse_image(data["observation/left_wrist_image"])
        right_wrist_image = _parse_image(data["observation/right_wrist_image"])

        # Create inputs dict. Do not change the keys in the dict below.
        inputs = {
            "state": data["observation/state"],
            "image": {
                "base_0_rgb": np.zeros_like(right_wrist_image),
                "left_wrist_0_rgb": np.zeros_like(right_wrist_image),
                "right_wrist_0_rgb": right_wrist_image,
            },
            "image_mask": {
                "base_0_rgb": np.False_,
                "left_wrist_0_rgb": np.False_,
                "right_wrist_0_rgb": np.True_,
            },
        }

        if "actions" in data:
            actions = data["actions"][:self.action_horizon]
            inputs["actions"] = actions

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class UMI2SingleOutputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        actions = np.asarray(data["actions"])
        if "value" in data and data["value"] is not None:
            value = np.asarray(data["value"][..., 0])
            return {"actions": actions, "value": value}
        return {"actions": actions}
