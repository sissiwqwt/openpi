"""See _CONFIGS for the list of available configs."""

import abc
from collections.abc import Sequence
import dataclasses
import difflib
import logging
import pathlib
from typing import Any, Literal, Protocol, TypeAlias

import etils.epath as epath
import flax.nnx as nnx
from typing_extensions import override
import tyro

import openpi.models.model as _model
import openpi.models.pi0_config as pi0_config
import openpi.models.pi0_fast as pi0_fast
import openpi.models.tokenizer as _tokenizer
import openpi.policies.aloha_policy as aloha_policy
import openpi.policies.bimanual_flexiv_policy as bimanual_flexiv_policy
import openpi.policies.async_biflexiv_policy as async_biflexiv_policy
import openpi.policies.umi2_policy as umi2_policy
import openpi.policies.droid_policy as droid_policy
import openpi.policies.libero_policy as libero_policy
import openpi.shared.download as _download
import openpi.shared.normalize as _normalize
import openpi.training.droid_rlds_dataset as droid_rlds_dataset
import openpi.training.misc.roboarena_config as roboarena_config
import openpi.training.optimizer as _optimizer
import openpi.training.weight_loaders as weight_loaders
import openpi.transforms as _transforms
import openpi.training.dsl_pose_utils as dsl
import openpi.policies.jaka_policy as jaka_policy

ModelType: TypeAlias = _model.ModelType
# Work around a tyro issue with using nnx.filterlib.Filter directly.
Filter: TypeAlias = nnx.filterlib.Filter


@dataclasses.dataclass(frozen=True)
class AssetsConfig:
    """Determines the location of assets (e.g., norm stats) that will be used to set up the data pipeline.

    These assets will be replicated inside the checkpoint under the `assets/asset_id` directory.

    This can be used to load assets from a different checkpoint (e.g., base model checkpoint) or some other
    centralized location. For example, to load the norm stats for the Trossen robot from the base model checkpoint
    during fine-tuning, use:

    ```
    AssetsConfig(
        assets_dir="gs://openpi-assets/checkpoints/pi0_base/assets",
        asset_id="trossen",
    )
    ```
    """

    # Assets directory. If not provided, the config assets_dirs will be used. This is useful to load assets from
    # a different checkpoint (e.g., base model checkpoint) or some other centralized location.
    assets_dir: str | None = None

    # Asset id. If not provided, the repo id will be used. This allows users to reference assets that describe
    # different robot platforms.
    asset_id: str | None = None


@dataclasses.dataclass(frozen=True)
class DataConfig:
    # LeRobot repo id. If None, fake data will be created.
    repo_id: str | None = None
    # Directory within the assets directory containing the data assets.
    asset_id: str | None = None
    # Contains precomputed normalization stats. If None, normalization will not be performed.
    norm_stats: dict[str, _transforms.NormStats] | None = None

    # Used to adopt the inputs from a dataset specific format to a common format
    # which is expected by the data transforms.
    repack_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Data transforms, typically include robot specific transformations. Will be applied
    # before the data is normalized. See `model.Observation` and `model.Actions` to learn about the
    # normalized data.
    data_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Model specific transforms. Will be applied after the data is normalized.
    model_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    use_quantile_norm: bool = False

    # Names of keys that will be used by the data loader to generate the action sequence. The length of the
    # sequence is defined by the `action_horizon` field in the model config. This should be adjusted if your
    # LeRobot dataset is using different keys to represent the action.
    action_sequence_keys: Sequence[str] = ("actions",)

    # If true, will use the LeRobot dataset task to define the prompt.
    prompt_from_task: bool = False

    # Only used for RLDS data loader (ie currently only used for DROID).
    rlds_data_dir: str | None = None
    # Action space for DROID dataset.
    action_space: droid_rlds_dataset.DroidActionSpace | None = None
    # Path to the data filter file for DROID dataset
    filter_dict_path: str | None = None


class GroupFactory(Protocol):
    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        """Create a group."""


@dataclasses.dataclass(frozen=True)
class ModelTransformFactory(GroupFactory):
    """Creates model transforms for standard pi0 models."""

    # If provided, will determine the default prompt that be used by the model.
    default_prompt: str | None = None

    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        match model_config.model_type:
            case _model.ModelType.PI0:
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizePrompt(
                            _tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                        ),
                        _transforms.PadStatesAndActions(model_config.action_dim),
                    ],
                )
            case _model.ModelType.PI05:
                assert isinstance(model_config, pi0_config.Pi0Config)
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizePrompt(
                            _tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                            discrete_state_input=model_config.discrete_state_input,
                        ),
                        _transforms.PadStatesAndActions(model_config.action_dim),
                    ],
                )
            case _model.ModelType.PI0_FAST:
                tokenizer_cls = (
                    _tokenizer.FASTTokenizer
                    if model_config.fast_model_tokenizer is None
                    else model_config.fast_model_tokenizer
                )
                tokenizer_kwargs = (
                    {} if model_config.fast_model_tokenizer_kwargs is None else model_config.fast_model_tokenizer_kwargs
                )
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizeFASTInputs(
                            tokenizer_cls(model_config.max_token_len, **tokenizer_kwargs),
                        ),
                    ],
                    outputs=[
                        _transforms.ExtractFASTActions(
                            tokenizer_cls(model_config.max_token_len, **tokenizer_kwargs),
                            action_horizon=model_config.action_horizon,
                            action_dim=model_config.action_dim,
                        )
                    ],
                )


@dataclasses.dataclass(frozen=True)
class DataConfigFactory(abc.ABC):
    # The LeRobot repo id.
    repo_id: str = tyro.MISSING
    # Determines how the assets will be loaded.
    assets: AssetsConfig = dataclasses.field(default_factory=AssetsConfig)
    # Base config that will be updated by the factory.
    base_config: tyro.conf.Suppress[DataConfig | None] = None

    @abc.abstractmethod
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        """Create a data config."""

    def create_base_config(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repo_id = self.repo_id if self.repo_id is not tyro.MISSING else None
        asset_id = self.assets.asset_id or repo_id
        return dataclasses.replace(
            self.base_config or DataConfig(),
            repo_id=repo_id,
            asset_id=asset_id,
            norm_stats=self._load_norm_stats(epath.Path(self.assets.assets_dir or assets_dirs), asset_id),
            use_quantile_norm=model_config.model_type != ModelType.PI0,
        )

    def _load_norm_stats(self, assets_dir: epath.Path, asset_id: str | None) -> dict[str, _transforms.NormStats] | None:
        if asset_id is None:
            return None
        try:
            data_assets_dir = str(assets_dir / asset_id)
            norm_stats = _normalize.load(_download.maybe_download(data_assets_dir))
            logging.info(f"Loaded norm stats from {data_assets_dir}")
            return norm_stats
        except FileNotFoundError:
            logging.info(f"Norm stats not found in {data_assets_dir}, skipping.")
        return None


@dataclasses.dataclass(frozen=True)
class FakeDataConfig(DataConfigFactory):
    repo_id: str = "fake"

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        return DataConfig(repo_id=self.repo_id)


@dataclasses.dataclass(frozen=True)
class SimpleDataConfig(DataConfigFactory):
    # Factory for the data transforms.
    data_transforms: tyro.conf.Suppress[GroupFactory] = dataclasses.field(default_factory=GroupFactory)
    # Factory for the model transforms.
    model_transforms: tyro.conf.Suppress[GroupFactory] = dataclasses.field(default_factory=ModelTransformFactory)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            data_transforms=self.data_transforms(model_config),
            model_transforms=self.model_transforms(model_config),
        )


@dataclasses.dataclass(frozen=True)
class LeRobotAsyncBiFlexivDataConfig(DataConfigFactory):

    extra_delta_transform: bool = True

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig, *args, **kwargs) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/left_wrist_image": "left_wrist_image",
                        "observation/right_wrist_image": "right_wrist_image",
                        "observation/state": "state",
                        "actions": "actions",
                        "prompt": "task",
                    }
                )
            ]
        )
        data_transforms = _transforms.Group(
            inputs=[async_biflexiv_policy.AsyncBiFlexivInputs(model_type=model_config.model_type)],
            outputs=[async_biflexiv_policy.AsyncBiFlexivOutputs()],
        )
        model_transforms = ModelTransformFactory()(model_config)
        if self.extra_delta_transform:
            delta_action_mask = _transforms.make_bool_mask(6, -1, 6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.UmiZeroStateAndRealRelativeActions(delta_action_mask)], # Use UmiZeroStateAndRealRelativeActions to convert state and actions to zero state and real relative actions space
                outputs=[_transforms.UmiIdentityActions(delta_action_mask)], # Use UmiAbsoluteActions to convert delta state and actions space to absolute state and actions space
            )
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotUMI2SingleDataConfig(DataConfigFactory):

    extra_delta_transform: bool = True

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig, *args, **kwargs) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        # "observation/left_wrist_image": "left_wrist_image",
                        "observation/right_wrist_image": "observation.images.wrist_image_1",
                        "observation/state": "observation.state",
                        "actions": "action",
                        "prompt": "task",
                    }
                )
            ]
        )
        data_transforms = _transforms.Group(
            inputs=[umi2_policy.UMI2SingleInputs(model_type=model_config.model_type)],
            outputs=[umi2_policy.UMI2SingleOutputs()],
        )
        model_transforms = ModelTransformFactory()(model_config)
        if self.extra_delta_transform:
            delta_action_mask = _transforms.make_bool_mask(7, -1, 7, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.Umi2SingleZeroStateAndRealRelativeActions(delta_action_mask)], # Use UmiZeroStateAndRealRelativeActions to convert state and actions to zero state and real relative actions space
                outputs=[_transforms.UmiIdentityActions(delta_action_mask)], # Use UmiAbsoluteActions to convert delta state and actions space to absolute state and actions space
            )
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=["action"]
        )


@dataclasses.dataclass(frozen=True)
class LeRobotUMI2SingleDataConfig(DataConfigFactory):

    extra_delta_transform: bool = True

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig, *args, **kwargs) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        # "observation/left_wrist_image": "left_wrist_image",
                        "observation/right_wrist_image": "observation.images.wrist_image_1",
                        "observation/state": "observation.state",
                        "actions": "action",
                        "prompt": "task",
                    }
                )
            ]
        )
        data_transforms = _transforms.Group(
            inputs=[umi2_policy.UMI2SingleInputs(model_type=model_config.model_type)],
            outputs=[umi2_policy.UMI2SingleOutputs()],
        )
        model_transforms = ModelTransformFactory()(model_config)
        if self.extra_delta_transform:
            delta_action_mask = _transforms.make_bool_mask(7, -1, 7, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.Umi2SingleZeroStateAndRealRelativeActions(delta_action_mask)], # Use UmiZeroStateAndRealRelativeActions to convert state and actions to zero state and real relative actions space
                outputs=[_transforms.UmiIdentityActions(delta_action_mask)], # Use UmiAbsoluteActions to convert delta state and actions space to absolute state and actions space
            )
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=["action"]
        )


@dataclasses.dataclass(frozen=True)
class LeRobotMyDataValueConfig(DataConfigFactory):
    """
    This config is used to configure transforms that are applied at various parts of the data pipeline.
    For your own dataset, you can copy this class and modify the transforms to match your dataset based on the
    comments below.
    """

    extra_delta_transform: bool = False
    extra_value_transform: bool = False
    umi_state_action_transform: bool = False
    bimanual_robot: bool = False
    n_bins: int = 256

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        # The repack transform is *only* applied to the data coming from the dataset,
        # and *not* during inference. We can use it to make inputs from the dataset look
        # as close as possible to those coming from the inference environment (e.g. match the keys).
        # Below, we match the keys in the dataset (which we defined in the data conversion script) to
        # the keys we use in our inference pipeline (defined in the inference script for libero).
        # For your own dataset, first figure out what keys your environment passes to the policy server
        # and then modify the mappings below so your dataset's keys get matched to those target keys.
        # The repack transform simply remaps key names here.
        if self.bimanual_robot:
            repack_transform = _transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "observation/left_wrist_image": "left_wrist_image",
                            "observation/right_wrist_image": "right_wrist_image",
                            "observation/state": "state",
                            "actions": "actions",
                            "prompt": "prompt",
                            "value": "value",
                        }
                    )
                ]
            )
        else:
            raise NotImplementedError("Only bimanual robot is supported for now")

        # The data transforms are applied to the data coming from the dataset *and* during inference.
        # Below, we define the transforms for data going into the model (``inputs``) and the transforms
        # for data coming out of the model (``outputs``) (the latter is only used during inference).
        # We defined these transforms in `libero_policy.py`. You can check the detailed comments there for
        # how to modify the transforms to match your dataset. Once you created your own transforms, you can
        # replace the transforms below with your own.
        if self.bimanual_robot:
            data_transforms = _transforms.Group(
                inputs=[
                    _transforms.EnsureValueDim(),
                    async_biflexiv_policy.AsyncBiFlexivInputs(model_type=model_config.model_type)
                ],
                outputs=[async_biflexiv_policy.AsyncBiFlexivOutputs()],
            )
        else:
            raise NotImplementedError("Only bimanual robot is supported for now")

        # One additional data transform: pi0 models are trained on delta actions (relative to the first
        # state in each action chunk). IF your data has ``absolute`` actions (e.g. target joint angles)
        # you can uncomment the following line to convert the actions to delta actions. The only exception
        # is for the gripper actions which are always absolute.
        # In the example below, we would apply the delta conversion to the first 9 actions (EEF pose) and
        # leave the 10th action (gripper) unchanged, i.e. absolute.
        # In Libero, the raw actions in the dataset are already delta actions, so we *do not* need to
        # apply a separate delta conversion (that's why it's commented out). Choose whether to apply this
        # transform based on whether your dataset uses ``absolute`` or ``delta`` actions out of the box.

        # LIBERO already represents actions as deltas, but we have some old Pi0 checkpoints that are trained with this
        # extra delta transform.
        if self.extra_delta_transform:
            delta_action_mask = _transforms.make_bool_mask(6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.UnwrappedDeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        if self.extra_value_transform:
            data_transforms = data_transforms.push(
                inputs=[_transforms.DiscretizeValues(n_bins=self.n_bins)],
                outputs=[_transforms.SerializeValues(n_bins=self.n_bins)],
            )

        if self.umi_state_action_transform:
            delta_action_mask = _transforms.make_bool_mask(6, -1, 6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.UmiZeroStateAndRealRelativeActions(delta_action_mask)],
            )

        # Model transforms include things like tokenizing the prompt and action targets
        # You do not need to change anything here for your own dataset.
        model_transforms = ModelTransformFactory()(model_config)

        # We return all data transforms for training and inference. No need to change anything here.
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotBimanualFlexivV3DataConfig(DataConfigFactory):

    extra_delta_transform: bool = True

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig, *args, **kwargs) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/left_wrist_image": "left_wrist_image",
                        "observation/right_wrist_image": "right_wrist_image",
                        "observation/state": "state",
                        "actions": "actions",
                        "prompt": "task",
                    }
                )
            ]
        )
        data_transforms = _transforms.Group(
            inputs=[bimanual_flexiv_policy.BimanualFlexivInputs(model_type=model_config.model_type)],
            outputs=[bimanual_flexiv_policy.BimanualFlexivOutputs()],
        )
        model_transforms = ModelTransformFactory()(model_config)
        if self.extra_delta_transform:
            delta_action_mask = _transforms.make_bool_mask(6, -1, 6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.UmiZeroStateAndRealRelativeActions(delta_action_mask)], # Use UmiZeroStateAndRealRelativeActions to convert state and actions to zero state and real relative actions space
                outputs=[_transforms.UmiIdentityActions(delta_action_mask)], # Use UmiAbsoluteActions to convert delta state and actions space to absolute state and actions space
            )
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )

@dataclasses.dataclass(frozen=True)
class LeRobotBimanualFlexivV2DataConfig(DataConfigFactory):

    extra_delta_transform: bool = True

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig, *args, **kwargs) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/left_wrist_image": "left_wrist_image",
                        "observation/right_wrist_image": "right_wrist_image",
                        "observation/state": "state",
                        "actions": "actions",
                        "prompt": "task",
                    }
                )
            ]
        )
        data_transforms = _transforms.Group(
            inputs=[bimanual_flexiv_policy.BimanualFlexivInputs(model_type=model_config.model_type)],
            outputs=[bimanual_flexiv_policy.BimanualFlexivOutputs()],
        )
        model_transforms = ModelTransformFactory()(model_config)
        if self.extra_delta_transform:
            delta_action_mask = _transforms.make_bool_mask(6, -1, 6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.UmiZeroStateAndRelativeActions(delta_action_mask)], # Use UmiDeltaStateAndActions to convert state and actions to delta state and actions space
                outputs=[_transforms.UmiIdentityActions(delta_action_mask)], # Use UmiAbsoluteActions to convert delta state and actions space to absolute state and actions space
            )
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )

@dataclasses.dataclass(frozen=True)
class LeRobotBimanualFlexivDataConfig(DataConfigFactory):

    extra_delta_transform: bool = True

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig, *args, **kwargs) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/left_wrist_image": "left_wrist_image",
                        "observation/right_wrist_image": "right_wrist_image",
                        "observation/state": "state",
                        # "observation/prev_state": "prev_state",
                        "actions": "actions",
                        "prompt": "task",
                    }
                )
            ]
        )
        data_transforms = _transforms.Group(
            inputs=[bimanual_flexiv_policy.BimanualFlexivInputs(model_type=model_config.model_type)],
            outputs=[bimanual_flexiv_policy.BimanualFlexivOutputs()],
        )
        model_transforms = ModelTransformFactory()(model_config)
        if self.extra_delta_transform:
            delta_action_mask = _transforms.make_bool_mask(6, -1, 6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.UmiDeltaStateAndActions(delta_action_mask)], # Use UmiDeltaStateAndActions to convert state and actions to delta state and actions space
                outputs=[_transforms.UmiAbsoluteActions(delta_action_mask)], # Use UmiAbsoluteActions to convert delta state and actions space to absolute state and actions space
            )
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotAlohaDataConfig(DataConfigFactory):
    # If true, will convert joint dimensions to deltas with respect to the current state before passing to the model.
    # Gripper dimensions will remain in absolute values.
    use_delta_joint_actions: bool = True
    # If provided, will be injected into the input data if the "prompt" key is not present.
    default_prompt: str | None = None
    # If true, this will convert the joint and gripper values from the standard Aloha space to
    # the space used by the pi internal runtime which was used to train the base model. People who
    # use standard Aloha data should set this to true.
    adapt_to_pi: bool = True

    # Repack transforms.
    repack_transforms: tyro.conf.Suppress[_transforms.Group] = dataclasses.field(
        default=_transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "images": {"cam_high": "observation.images.top"},
                        "state": "observation.state",
                        "actions": "action",
                    }
                )
            ]
        )
    )
    # Action keys that will be used to read the action sequence from the dataset.
    action_sequence_keys: Sequence[str] = ("action",)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        data_transforms = _transforms.Group(
            inputs=[aloha_policy.AlohaInputs(adapt_to_pi=self.adapt_to_pi)],
            outputs=[aloha_policy.AlohaOutputs(adapt_to_pi=self.adapt_to_pi)],
        )
        if self.use_delta_joint_actions:
            delta_action_mask = _transforms.make_bool_mask(6, -1, 6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory(default_prompt=self.default_prompt)(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=self.repack_transforms,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=self.action_sequence_keys,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotLiberoDataConfig(DataConfigFactory):
    """
    This config is used to configure transforms that are applied at various parts of the data pipeline.
    For your own dataset, you can copy this class and modify the transforms to match your dataset based on the
    comments below.
    """

    extra_delta_transform: bool = False

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        # The repack transform is *only* applied to the data coming from the dataset,
        # and *not* during inference. We can use it to make inputs from the dataset look
        # as close as possible to those coming from the inference environment (e.g. match the keys).
        # Below, we match the keys in the dataset (which we defined in the data conversion script) to
        # the keys we use in our inference pipeline (defined in the inference script for libero).
        # For your own dataset, first figure out what keys your environment passes to the policy server
        # and then modify the mappings below so your dataset's keys get matched to those target keys.
        # The repack transform simply remaps key names here.
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/image": "image",
                        "observation/wrist_image": "wrist_image",
                        "observation/state": "state",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        # The data transforms are applied to the data coming from the dataset *and* during inference.
        # Below, we define the transforms for data going into the model (``inputs``) and the transforms
        # for data coming out of the model (``outputs``) (the latter is only used during inference).
        # We defined these transforms in `libero_policy.py`. You can check the detailed comments there for
        # how to modify the transforms to match your dataset. Once you created your own transforms, you can
        # replace the transforms below with your own.
        data_transforms = _transforms.Group(
            inputs=[libero_policy.LiberoInputs(model_type=model_config.model_type)],
            outputs=[libero_policy.LiberoOutputs()],
        )

        # One additional data transform: pi0 models are trained on delta actions (relative to the first
        # state in each action chunk). IF your data has ``absolute`` actions (e.g. target joint angles)
        # you can uncomment the following line to convert the actions to delta actions. The only exception
        # is for the gripper actions which are always absolute.
        # In the example below, we would apply the delta conversion to the first 6 actions (joints) and
        # leave the 7th action (gripper) unchanged, i.e. absolute.
        # In Libero, the raw actions in the dataset are already delta actions, so we *do not* need to
        # apply a separate delta conversion (that's why it's commented out). Choose whether to apply this
        # transform based on whether your dataset uses ``absolute`` or ``delta`` actions out of the box.

        # LIBERO already represents actions as deltas, but we have some old Pi0 checkpoints that are trained with this
        # extra delta transform.
        if self.extra_delta_transform:
            delta_action_mask = _transforms.make_bool_mask(6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        # Model transforms include things like tokenizing the prompt and action targets
        # You do not need to change anything here for your own dataset.
        model_transforms = ModelTransformFactory()(model_config)

        # We return all data transforms for training and inference. No need to change anything here.
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


@dataclasses.dataclass(frozen=True)
class RLDSDroidDataConfig(DataConfigFactory):
    """
    Config for training on DROID, using RLDS data format (for efficient training on larger datasets).
    """

    rlds_data_dir: str | None = None
    action_space: droid_rlds_dataset.DroidActionSpace | None = None

    # Filtering options. Can pass a path to a dictionary that maps episodes to timestep ranges
    # to tuples denoting ranges of time steps to keep (start, end). Episodes are uniquely identified with
    # f"{recording_folderpath}--{file_path}", both of which are present in the RLDS episode metadata.
    # Path to the filter dictionary file.
    filter_dict_path: str | None = "gs://openpi-assets/droid/droid_sample_ranges_v1_0_1.json"

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/exterior_image_1_left": "observation/image",
                        "observation/wrist_image_left": "observation/wrist_image",
                        "observation/joint_position": "observation/joint_position",
                        "observation/gripper_position": "observation/gripper_position",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        data_transforms = _transforms.Group(
            inputs=[droid_policy.DroidInputs(model_type=model_config.model_type)],
            outputs=[droid_policy.DroidOutputs()],
        )

        if self.action_space == droid_rlds_dataset.DroidActionSpace.JOINT_POSITION:
            # Data loader returns absolute joint position actions -- convert to delta actions for training.
            delta_action_mask = _transforms.make_bool_mask(7, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory()(model_config)

        assert self.rlds_data_dir is not None, "Need to set rlds data dir for RLDS data loader."

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            rlds_data_dir=self.rlds_data_dir,
            action_space=self.action_space,
            filter_dict_path=self.filter_dict_path,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotDROIDDataConfig(DataConfigFactory):
    """
    Example data config for custom DROID dataset in LeRobot format.
    To convert your custom DROID dataset (<10s of hours) to LeRobot format, see examples/droid/convert_droid_data_to_lerobot.py
    """

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/exterior_image_1_left": "exterior_image_1_left",
                        "observation/exterior_image_2_left": "exterior_image_2_left",
                        "observation/wrist_image_left": "wrist_image_left",
                        "observation/joint_position": "joint_position",
                        "observation/gripper_position": "gripper_position",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )
        # We assume joint *velocity* actions, so we should *not* apply an additional delta transform.
        data_transforms = _transforms.Group(
            inputs=[droid_policy.DroidInputs(model_type=model_config.model_type)],
            outputs=[droid_policy.DroidOutputs()],
        )
        model_transforms = ModelTransformFactory()(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )

@dataclasses.dataclass(frozen=True)
class LeRobotJakaDataConfig(DataConfigFactory):
    """
    This config is used to configure transforms that are applied at various parts of the data pipeline.
    For your own dataset, you can copy this class and modify the transforms to match your dataset based on the
    comments below.
    """

    extra_delta_transform: bool = False

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "image": "image",
                        "wrist_image": "wrist_image",
                        "state": "state",
                        "actions": "actions",
                        "task": "task",
                    }
                )
            ]
        )
        data_transforms = _transforms.Group(
            inputs=[jaka_policy.JakaInputs(model_type=model_config.model_type)],
            outputs=[jaka_policy.JakaOutputs()],
        )

        if self.extra_delta_transform:
            delta_action_mask = _transforms.make_bool_mask(6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory()(model_config)

        # We return all data transforms for training and inference. No need to change anything here.
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )
@dataclasses.dataclass(frozen=True)
class TrainConfig:
    # Name of the config. Must be unique. Will be used to reference this config.
    name: tyro.conf.Suppress[str]
    # Project name.
    project_name: str = "openpi"
    # Experiment name. Will be used to name the metadata and checkpoint directories.
    exp_name: str = tyro.MISSING

    # Defines the model config. Some attributes (action_dim, action_horizon, and max_token_len) are shared by all models
    # -- see BaseModelConfig. Specific model implementations (e.g., Pi0Config) inherit from BaseModelConfig and may
    # define additional attributes.
    model: _model.BaseModelConfig = dataclasses.field(default_factory=pi0_config.Pi0Config)

    # A weight loader can optionally load (possibly partial) weights from disk after the model is initialized.
    weight_loader: weight_loaders.WeightLoader = dataclasses.field(default_factory=weight_loaders.NoOpWeightLoader)

    # Optional path to a PyTorch checkpoint to load weights from.
    pytorch_weight_path: str | None = None

    # Precision for PyTorch training.
    pytorch_training_precision: Literal["bfloat16", "float32"] = "bfloat16"

    lr_schedule: _optimizer.LRScheduleConfig = dataclasses.field(default_factory=_optimizer.CosineDecaySchedule)
    optimizer: _optimizer.OptimizerConfig = dataclasses.field(default_factory=_optimizer.AdamW)
    ema_decay: float | None = 0.99

    # Specifies which weights should be frozen.
    freeze_filter: tyro.conf.Suppress[Filter] = dataclasses.field(default_factory=nnx.Nothing)

    # Determines the data to be trained on.
    data: DataConfigFactory = dataclasses.field(default_factory=FakeDataConfig)

    # Base directory for config assets (e.g., norm stats).
    assets_base_dir: str = "./assets"
    # Base directory for checkpoints.
    checkpoint_base_dir: str = "./checkpoints"

    # Random seed that will be used by random generators during training.
    seed: int = 42
    # Global batch size.
    batch_size: int = 32
    # Number of workers to use for the data loader. Increasing this number will speed up data loading but
    # will increase memory and CPU usage.
    num_workers: int = 2
    # Number of train steps (batches) to run.
    num_train_steps: int = 30_000

    # How often (in steps) to log training metrics.
    log_interval: int = 100
    # How often (in steps) to save checkpoints.
    save_interval: int = 1000
    # How often (in steps) to plot trajectory.
    plot_interval: int = 5000
    # If set, any existing checkpoints matching step % keep_period == 0 will not be deleted.
    keep_period: int | None = 5000

    # If true, will overwrite the checkpoint directory if it already exists.
    overwrite: bool = False
    # If true, will resume training from the last checkpoint.
    resume: bool = False

    # If true, will enable wandb logging.
    wandb_enabled: bool = True

    # Used to pass metadata to the policy server.
    policy_metadata: dict[str, Any] | None = None

    # If the value is greater than 1, FSDP will be enabled and shard across number of specified devices; overall
    # device memory will be reduced but training could potentially be slower.
    # eg. if total device is 4 and fsdp devices is 2; then the model will shard to 2 devices and run
    # data parallel between 2 groups of devices.
    fsdp_devices: int = 1

    @property
    def assets_dirs(self) -> pathlib.Path:
        """Get the assets directory for this config."""
        return (pathlib.Path(self.assets_base_dir) / self.name).resolve()

    @property
    def checkpoint_dir(self) -> pathlib.Path:
        """Get the checkpoint directory for this config."""
        if not self.exp_name:
            raise ValueError("--exp_name must be set")
        return (pathlib.Path(self.checkpoint_base_dir) / self.name / self.exp_name).resolve()

    @property
    def trainable_filter(self) -> nnx.filterlib.Filter:
        """Get the filter for the trainable parameters."""
        return nnx.All(nnx.Param, nnx.Not(self.freeze_filter))

    def __post_init__(self) -> None:
        if self.resume and self.overwrite:
            raise ValueError("Cannot resume and overwrite at the same time.")

# Use `get_config` if you need to get a config by name in your 
_CONFIGS = [
    TrainConfig(
        name="pi05_0324_box_ck50",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=50, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0324_box_ck50", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),

    TrainConfig(
        name="pi05_0323_box_ck50",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=50, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0323_box_ck50", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),

    TrainConfig(
        name="pi05_0323_box_state_ck50",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=50, discrete_state_input=True, async_action_horizon=1),
        data=LeRobotAsyncBiTransformedFlexivDataConfig(
            repo_id="flexiv/0323_box_state_ck50", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),

    TrainConfig(
        name="pi05_0323_stack_bowl_ck16",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=16, discrete_state_input=False),
        data=LeRobotUMI2SingleDataConfig(
            repo_id="flexiv/stack_bowl_filtered_subset_00", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),

    TrainConfig(
        name="pi05_0319_tossing_lego_ck100",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0319_tossing_lego_ck100", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0319_box_ck100",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0319_box_ck100", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),


    TrainConfig(
        name="pi05_0317_0316_tossing_ck100",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0317+0316_tossing_ck100", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0317_new_tossing_ck100",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0317_tossing_ck100", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),

    TrainConfig(
        name="pi05_0316_tossing_ck100",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0316_tossing_ck100", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),

    TrainConfig(
        name="pi05_0316_tossing",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=50, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0316_tossing_ck50", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),

    TrainConfig(
        name="pi05_0313_lego",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=50, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0313_lego_ck50", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),

    TrainConfig(
        name="pi05_0312_snack",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=50, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0312_snack", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0310_tableware_ck50",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=50, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0310_tableware_ck50", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0310_tableware_ck100",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0310_tableware_ck100", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0305_lego_ck50_vit_open",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=50,
            discrete_state_input=False,
            async_action_horizon=1,
        ),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0305_lego_ck50",
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "/mnt/model/jiulong/openpi/checkpoints/pi05_0305_lego_ck50_frozen/"
            "exp_pi05_0305_lego_ck50_frozen/59999/params"
        ),
        pytorch_weight_path=None,
        num_train_steps=60_000,
        keep_period=30000,
        # Freeze LLM params except expert_1 (action expert), but keep ViT (`PaliGemma/img`) trainable.
        freeze_filter=nnx_utils.PathRegex(r"((?!.*_1).*PaliGemma/llm.*)"),
    ),
    TrainConfig(
        name="pi05_0305_lego_ck50_frozen",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=50,
            discrete_state_input=False,
            async_action_horizon=1,
        ),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0305_lego_ck50", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
        freeze_filter=nnx_utils.PathRegex(r"(.*PaliGemma/img.*)|((?!.*_1).*PaliGemma/llm.*)"),
    ),
    TrainConfig(
        name="pi05_0306_lego_ck50",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=50, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0306_lego_ck50", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0306_lego_ck100",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0306_lego", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0305_lego_ck100",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0305_lego", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0305_lego_chunk50",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=50, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0305_lego_chunk50", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0303+0305_lego_resample_chunk50",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=50, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0303+0305_lego_resample_chunk50", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0211+0212+0302+0304_box",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0211+0212+0302+0304_box", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0303_lego_resample_chunk50",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=50, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0303_lego_resample_chunk50", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0303_lego_chunk50",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=50, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0303_lego_chunk50", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0211+0228v3+0303_lego",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0211+0228v3+0303_lego", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0303_lego",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0303_lego", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0302_box",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0302_box", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0211+0212+0302_box",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0211+0212+0302_box", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0202+0203+0205+0211+0227+0228v1v3",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0202+0203+0205+0211+0227+0228v1v3", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0211+0227+0228_lego",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0211+0227+0228_lego", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0227v1+0228v2_lego",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0227v1+0228v2_lego", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0211+0228v3_lego",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0211+0228v3_lego", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0211+0227+0228v1_lego",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0211+0227+0228v1_lego", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0211+0227_lego",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0211+0227_lego", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0113+0114+0115+0119+0129+0211_box",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0113+0114+0115+0119+0129+0211_box", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0204+0206+0209+0210+0211+0212_box",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0204+0206+0209+0210+0211+0212_box", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0202+0203+0205+0211_lego",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0202+0203+0205+0211_lego", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0211+0212_box",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0211+0212_box", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0211_color_lego",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0211_color_lego", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0113+0114+0115+0119+0129+0210r_box_latency0",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0113+0114+0115+0119+0129+0210r_box_latency0", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0204+0206+0209+0210_box_latency0",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0204+0206+0209+0210_box_latency0", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0204+0206+0209_box_latency0",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0204+0206+0209_box_latency0", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0202+0203+0205_lego",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0202+0203+0205_lego", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0202+0203+0205_lego_latency0",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0202+0203+0205_lego_latency0", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0204+0206_box_latency0",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0204+0206_box_latency0", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0204+0206_box",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0204+0206_box", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="box_0113+0114+0115+0119+0129+0204+0206_latency0",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/box_0113+0114+0115+0119+0129+0204+0206_latency0", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=200_000,
        keep_period=50000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="box_0113+0114+0115+0119+0129+0204+0206",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/box_0113+0114+0115+0119+0129+0204+0206", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=200_000,
        keep_period=50000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0205_lego",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0205_lego", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0204_box",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0204_box", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_sort_lego_0202+0203recover",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_lego_0202+0203recover", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_sort_lego_0202+0203",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_lego_0202+0203", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0126+0128+0130_biglego_out",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0126+0128+0130_biglego_out", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0130_biglego_out",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0130_biglego_out", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0130_biglego_out_new",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0130_biglego_out_new", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0130_biglego_out_fix_offset0.01",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0130_biglego_out_fix", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0130_biglego_out_fix_offset0",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0130_biglego_out_fix", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_sort_lego_1209+1216+1217+1226_noapart+0113+0114+0129",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_lego_1209+1216+1217+1226_noapart+0113+0114+0129", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_box_0113+0114+0115+0119+0129",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/box_0113+0114+0115+0119+0129", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_sort_biglego_0128_out",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_biglego_0128_out", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_sort_biglego_0126+0127+0128",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_biglego_0126+0127+0128", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_sort_biglego_0126+0127_out",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_biglego_0126+0127_out", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_sort_biglego_0126+0127",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_biglego_0126+0127", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_sort_biglego_0126_in+out",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_biglego_0126_in+out", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_sort_biglego_0126_in",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_biglego_0126_in", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_sort_lego_1209+1216+1217+1226_noapart+0113+0114_matrix",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_lego_1209+1216+1217+1226_noapart+0113+0114_matrix", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_sort_lego_0113+0114_matrix",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_lego_0113+0114_matrix", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_sort_lego_0113+0114",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_lego_0113+0114", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0120_stack_block",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0120_stack_block", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_0120_sort_tube",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/0120_sort_tube", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_box_0113+0114+0115+0119",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/box_0113+0114+0115+0119", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_sort_lego_129+1216+1217+1226_noapart+0113+0114+0116",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_lego_129+1216+1217+1226_noapart+0113+0114+0116", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_sort_lego_0113+0114+0116",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_lego_0113+0114+0116", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_sort_lego_0107+0108+0112+0113+0114+0116",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_lego_0107+0108+0112+0113+0114+0116", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=200_000,
        keep_period=50000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_sort_lego_129+1216+1217+1226_noapart+0113+0114_lr",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_lego_129+1216+1217+1226_noapart+0113+0114", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=5000,
            peak_lr=5e-5,
            decay_steps=60_000,
            decay_lr=1e-6,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_box_0113+0114+0115",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/box_0113+0114+0115", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=90_000,
        keep_period=30000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_box_0113+0114",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/box_0113+0114", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=10000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="sort_lego_129+1216+1217+1226_noapart+0113+0114",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_lego_129+1216+1217+1226_noapart+0113+0114", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=10000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_sort_lego_0113",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_lego_0113", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=10000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_sort_lego_129+1216+1217+1226_noapart+0113",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_lego_129+1216+1217+1226_noapart+0113", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=10000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_box_0113",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/box_0113", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=10000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_sort_lego_0107+0108+0109+0112",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_lego_0107+0108+0109+0112", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=10000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_sort_lego_0107+0108+0112",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_lego_0107+0108+0112", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=10000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_sort_lego_129+1216+1217+1226_noapart+0107+0108+0112",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_lego_129+1216+1217+1226_noapart+0107+0108+0112", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=10000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_sort_lego_0105+0106+0107_exchange",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_lego_0105+0106+0107_exchange", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
        keep_period=10000,    # 每10000步永久保留checkpoint
    ),
    TrainConfig(
        name="pi05_flexiv_bimanual_umi_value_expert",
        model=pi0_config.Pi0ValueExpertConfig(pi05=True, action_horizon=100, discrete_state_input=False, \
            discrete_value=False, n_bins=256),
        data=LeRobotMyDataValueConfig(
            repo_id="flexiv/sort_lego_0104_openbox_value",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
            extra_value_transform=False,
            umi_state_action_transform=True,
            bimanual_robot=True,
            n_bins=256,
        ),
        batch_size=64,
        num_workers=4,
        # prefetch_size=4,
        # device_prefetch=True,
        # pin_memory=True,
        # prefetch_factor=2,
        # persistent_workers=True,
        save_interval=5000,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.Pi05ValueExpertWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=40_000,
        freeze_filter=pi0_config.Pi0ValueExpertConfig(pi05=True, action_horizon=100, discrete_state_input=False, \
            discrete_value=False, n_bins=256).get_freeze_filter(),
        fsdp_devices=2,
    ),
    TrainConfig(
        name="pi05_sort_lego_129+1216+1217+1226_noapart+0104no60",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_lego_129+1216+1217+1226_noapart+0104no60",  # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi05_sort_lego_129+1216+1217+1226_noapart+1230",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_lego_129+1216+1217+1226_noapart+1230",  # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi05_sort_lego_129+1216+1217+1226_noapart+0104all+openbox",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_lego_129+1216+1217+1226_noapart+0104all+openbox",  # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi05_sort_lego_129+1216+1217+1226_noapart",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_lego_129+1216+1217+1226_noapart",  # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi05_sort_lego_129+1216+1217+1219+1226_all",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_lego_129+1216+1217+1219+1226_all",  # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=100_000,
    ),
    TrainConfig(
        name="pi05_jaka_rel_joint",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_dim=16,  # pi05 is trained with 32-dim actions
            action_horizon=50,
        ),
        data=LeRobotJakaDataConfig(
            repo_id="/mnt/model/wlz/real_stack_purple_toy_joint_old",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=True,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        num_train_steps=30_000,
        batch_size=32,
    ),
    TrainConfig(
        name="pi05_jaka_abs_joint",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_dim=16,  # pi05 is trained with 32-dim actions
            action_horizon=50,
        ),
        data=LeRobotJakaDataConfig(
            repo_id="/mnt/model/wlz/real_stack_purple_toy_joint_old",
            base_config=DataConfig(prompt_from_task=True),
            # extra_delta_transform=True,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        num_train_steps=30_000,
        batch_size=32,
    ),
    TrainConfig(
        name="pi05_sort_lego_1128",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_lego_1128", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi05_sort_tubes_1128",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_tubes_1128", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
    ),
    TrainConfig(
        name="pi05_sort_tubes_1127",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_tubes_1127", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
    ),
    TrainConfig(
        name="pi05_sort_tubes_1126",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_tubes_1126", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=60_000,
    ),
    TrainConfig(
        name="pi05_sort_tubes_1125",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_tubes_1125", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi05_sort_tubes_1124",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_tubes_1124", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi05_sort_tubes_1122",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/sort_tubes_1121", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi05_pick_merged_test_1117",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/merged_060811_1", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi05_pick_merged_test",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/merged_test", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi05_pick_merge_1113",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/pick_tubes_merge_1113_1", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi05_pick_merge_1112",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/pick_tubes_merge_1112", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi05_place1111",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/pick_tubes_1111", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi05_place1107_debug",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/pick_tubes_1106", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi05_place1106",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/pick_tubes_1106", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi05_place1105",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/pick_tubes_1105", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi05_place1104",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/pick_two_tubes_1104", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi05_place1103",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/pick_1103_debug", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi05_place1102",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=100, discrete_state_input=False, async_action_horizon=1),
        data=LeRobotAsyncBiFlexivDataConfig(
            repo_id="flexiv/cubes1102", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=32,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi0_place1021",
        model=pi0_config.Pi0Config(pi05=False, action_horizon=40, discrete_state_input=False),
        data=LeRobotBimanualFlexivV3DataConfig(
            repo_id="flexiv/place_1021", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=64,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi05_place1021",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=40, discrete_state_input=False),
        data=LeRobotBimanualFlexivV3DataConfig(
            repo_id="flexiv/place_1021", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=64,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
        TrainConfig(
        name="pi05_place1020",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=40, discrete_state_input=False),
        data=LeRobotBimanualFlexivV2DataConfig(
            repo_id="flexiv/place_block", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=64,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi05_pick_1015merged",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=40, discrete_state_input=False),
        data=LeRobotBimanualFlexivDataConfig(
            repo_id="flexiv/pick_1015merged", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=64,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    # Inference Aloha configs.
    #
    TrainConfig(
        name="pi05_umi_1010all_server",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=40, discrete_state_input=False),
        data=LeRobotBimanualFlexivDataConfig(
            repo_id="flexiv/umi_1010all_server", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=64,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi05_pick1010all",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False),
        data=LeRobotBimanualFlexivDataConfig(
            repo_id="flexiv/pick_1010all", # change name here
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=True,
        ),
        batch_size=64,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi05_flexiv_pick_from_old_processing",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False),
        data=LeRobotBimanualFlexivDataConfig(
            repo_id="flexiv/pick_dolls_debug",
            base_config=DataConfig(prompt_from_task=False),
            extra_delta_transform=False,
        ),
        batch_size=64,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi0_aloha",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    TrainConfig(
        name="pi05_aloha",
        model=pi0_config.Pi0Config(pi05=True),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    TrainConfig(
        name="pi0_aloha_towel",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
            default_prompt="fold the towel",
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    TrainConfig(
        name="pi0_aloha_tupperware",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
            default_prompt="open the tupperware and put the food on the plate",
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    #
    # Inference DROID configs.
    #
    TrainConfig(
        name="pi0_droid",
        model=pi0_config.Pi0Config(action_horizon=10),
        data=SimpleDataConfig(
            assets=AssetsConfig(asset_id="droid"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[droid_policy.DroidInputs(model_type=ModelType.PI0)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
            ),
        ),
    ),
    TrainConfig(
        name="pi0_fast_droid",
        model=pi0_fast.Pi0FASTConfig(action_dim=8, action_horizon=10),
        data=SimpleDataConfig(
            assets=AssetsConfig(asset_id="droid"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[droid_policy.DroidInputs(model_type=ModelType.PI0_FAST)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
            ),
        ),
    ),
    TrainConfig(
        name="pi05_droid",
        model=pi0_config.Pi0Config(action_horizon=15, pi05=True),
        data=SimpleDataConfig(
            assets=AssetsConfig(asset_id="droid"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[droid_policy.DroidInputs(model_type=ModelType.PI05)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
            ),
        ),
    ),
    #
    # Fine-tuning Libero configs.
    #
    # These train configs define the hyperparameters for fine-tuning the base model on your own dataset.
    # They are used to define key elements like the dataset you are training on, the base checkpoint you
    # are using, and other hyperparameters like how many training steps to run or what learning rate to use.
    # For your own dataset, you can copy this class and modify the dataset name, and data transforms based on
    # the comments below.
    TrainConfig(
        # Change the name to reflect your model and dataset.
        name="pi0_libero",
        # Here you define the model config -- In this example we use pi0 as the model
        # architecture and perform *full* finetuning. in the examples below we show how to modify
        # this to perform *low-memory* (LORA) finetuning and use pi0-FAST as an alternative architecture.
        model=pi0_config.Pi0Config(),
        # Here you define the dataset you are training on. In this example we use the Libero
        # dataset. For your own dataset, you can change the repo_id to point to your dataset.
        # Also modify the DataConfig to use the new config you made for your dataset above.
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(
                # This flag determines whether we load the prompt (i.e. the task instruction) from the
                # ``task`` field in the LeRobot dataset. If set to True, the prompt will show up in
                # a field called ``prompt`` in the input dict. The recommended setting is True.
                prompt_from_task=True,
            ),
            extra_delta_transform=True,
        ),
        # Here you define which pre-trained checkpoint you want to load to initialize the model.
        # This should match the model config you chose above -- i.e. in this case we use the pi0 base model.
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        # Below you can define other hyperparameters like the learning rate, number of training steps, etc.
        # Check the base TrainConfig class for a full list of available hyperparameters.
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi0_libero_low_mem_finetune",
        # Here is an example of loading a pi0 model for LoRA fine-tuning.
        model=pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=True,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=30_000,
        # The freeze filter defines which parameters should be frozen during training.
        # We have a convenience function in the model config that returns the default freeze filter
        # for the given model config for LoRA finetuning. Just make sure it matches the model config
        # you chose above.
        freeze_filter=pi0_config.Pi0Config(
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        # Turn off EMA for LoRA finetuning.
        ema_decay=None,
    ),
    TrainConfig(
        name="pi0_fast_libero",
        # Here is an example of loading a pi0-FAST model for full finetuning.
        # Modify action_dim and action_horizon to match your dataset (action horizon is equal to
        # the desired action chunk length).
        # The max_token_len is the maximum number of (non-image) tokens the model can handle.
        # This includes the tokenized prompt, proprioceptive state, and (FAST-tokenized) action tokens.
        # Choosing this value too small may chop off tokens at the end of your sequence (the code will throw
        # a warning), while choosing it too large will waste memory (since we pad each batch element to the
        # max_token_len). A good rule of thumb is to use approx 180 for single-arm robots, and approx 250 for
        # two-arm robots. Generally, err on the lower side here first, and potentially increase the value if
        # you see many warnings being thrown during training.
        model=pi0_fast.Pi0FASTConfig(action_dim=7, action_horizon=10, max_token_len=180),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=True,
        ),
        # Note that we load the pi0-FAST base model checkpoint here.
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_fast_base/params"),
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi0_fast_libero_low_mem_finetune",
        # Here is an example of loading a pi0-FAST model for LoRA finetuning.
        # For setting action_dim, action_horizon, and max_token_len, see the comments above.
        model=pi0_fast.Pi0FASTConfig(
            action_dim=7, action_horizon=10, max_token_len=180, paligemma_variant="gemma_2b_lora"
        ),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=True,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_fast_base/params"),
        num_train_steps=30_000,
        # Again, make sure to match the model config above when extracting the freeze filter
        # that specifies which parameters should be frozen during LoRA finetuning.
        freeze_filter=pi0_fast.Pi0FASTConfig(
            action_dim=7, action_horizon=10, max_token_len=180, paligemma_variant="gemma_2b_lora"
        ).get_freeze_filter(),
        # Turn off EMA for LoRA finetuning.
        ema_decay=None,
    ),
    TrainConfig(
        name="pi05_libero",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
        ),
        batch_size=256,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    #
    # Fine-tuning Aloha configs.
    #
    # This is a test config that is used to illustate how train on a custom LeRobot dataset.
    # For instuctions on how to convert and train on your own Aloha dataset see examples/aloha_real/README.md
    TrainConfig(
        name="pi0_aloha_pen_uncap",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            repo_id="physical-intelligence/aloha_pen_uncap_diverse",
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi0_base/assets",
                asset_id="trossen",
            ),
            default_prompt="uncap the pen",
            repack_transforms=_transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "cam_high": "observation.images.cam_high",
                                "cam_left_wrist": "observation.images.cam_left_wrist",
                                "cam_right_wrist": "observation.images.cam_right_wrist",
                            },
                            "state": "observation.state",
                            "actions": "action",
                        }
                    )
                ]
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=20_000,
    ),
    TrainConfig(
        name="pi05_aloha_pen_uncap",
        model=pi0_config.Pi0Config(pi05=True),
        data=LeRobotAlohaDataConfig(
            repo_id="physical-intelligence/aloha_pen_uncap_diverse",
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_base/assets",
                asset_id="trossen",
            ),
            default_prompt="uncap the pen",
            repack_transforms=_transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "cam_high": "observation.images.cam_high",
                                "cam_left_wrist": "observation.images.cam_left_wrist",
                                "cam_right_wrist": "observation.images.cam_right_wrist",
                            },
                            "state": "observation.state",
                            "actions": "action",
                        }
                    )
                ]
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        num_train_steps=20_000,
        batch_size=64,
    ),
    #
    # Fine-tuning DROID configs.
    #
    TrainConfig(
        # This config is for fine-tuning pi0-FAST-base on the *full* DROID dataset.
        # We use RLDS data loading to make training on this large dataset tractable.
        # For fine-tuning on your own DROID dataset, see below.
        name="pi0_fast_full_droid_finetune",
        model=pi0_fast.Pi0FASTConfig(
            action_dim=8,
            action_horizon=16,
            max_token_len=180,
        ),
        data=RLDSDroidDataConfig(
            repo_id="droid",
            # Set this to the path to your DROID RLDS dataset (the parent directory of the `droid` directory).
            rlds_data_dir="<path_to_droid_rlds_dataset>",
            action_space=droid_rlds_dataset.DroidActionSpace.JOINT_POSITION,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_fast_base/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        num_train_steps=100_000,  # 100k steps should be sufficient, takes ~2 days on 8x H100s
        batch_size=256,
        log_interval=100,
        save_interval=5000,
        keep_period=20_000,
        num_workers=0,  # Important: RLDS DataLoader requires num_workers=0, handles multi-processing internally
    ),
    TrainConfig(
        # This config is for fine-tuning pi05 on the *full* DROID dataset.
        # We use RLDS data loading to make training on this large dataset tractable.
        # For fine-tuning on your own DROID dataset, see below.
        name="pi05_full_droid_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_dim=32,
            action_horizon=16,
        ),
        data=RLDSDroidDataConfig(
            repo_id="droid",
            # Set this to the path to your DROID RLDS dataset (the parent directory of the `droid` directory).
            rlds_data_dir="/mnt/pi-data/kevin",
            action_space=droid_rlds_dataset.DroidActionSpace.JOINT_POSITION,
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_base/assets/",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        num_train_steps=100_000,
        batch_size=256,
        log_interval=100,
        save_interval=5000,
        keep_period=10_000,
        num_workers=0,  # Important: RLDS DataLoader requires num_workers=0, handles multi-processing internally
    ),
    TrainConfig(
        # This config is for fine-tuning pi05-DROID on a custom (smaller) DROID dataset.
        # Here, we use LeRobot data format (like for all other fine-tuning examples)
        # To convert your custom DROID dataset (<10s of hours) to LeRobot format, see examples/droid/convert_droid_data_to_lerobot.py
        name="pi05_droid_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_dim=32,  # pi05 is trained with 32-dim actions
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            # Replace with your custom DROID LeRobot dataset repo id.
            repo_id="your_hf_username/my_droid_dataset",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(
                # Important: reuse the original DROID norm stats during fine-tuning!
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
    ),
    #
    # ALOHA Sim configs. This config is used to demonstrate how to train on a simple simulated environment.
    #
    TrainConfig(
        name="pi0_aloha_sim",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            repo_id="lerobot/aloha_sim_transfer_cube_human",
            default_prompt="Transfer cube",
            use_delta_joint_actions=False,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=20_000,
    ),
    #
    # Debugging configs.
    #
    TrainConfig(
        name="debug",
        data=FakeDataConfig(),
        batch_size=2,
        model=pi0_config.Pi0Config(paligemma_variant="dummy", action_expert_variant="dummy"),
        save_interval=100,
        overwrite=True,
        exp_name="debug",
        num_train_steps=10,
        wandb_enabled=False,
    ),
    TrainConfig(
        name="debug_restore",
        data=FakeDataConfig(),
        batch_size=2,
        model=pi0_config.Pi0Config(paligemma_variant="dummy", action_expert_variant="dummy"),
        weight_loader=weight_loaders.CheckpointWeightLoader("./checkpoints/debug/debug/9/params"),
        overwrite=True,
        exp_name="debug",
        num_train_steps=10,
        wandb_enabled=False,
    ),
    TrainConfig(
        name="debug_pi05",
        model=pi0_config.Pi0Config(pi05=True, paligemma_variant="dummy", action_expert_variant="dummy"),
        data=FakeDataConfig(),
        batch_size=2,
        num_train_steps=10,
        overwrite=True,
        exp_name="debug_pi05",
        wandb_enabled=False,
    ),

    #
    # RoboArena configs.
    #
    *roboarena_config.get_roboarena_configs(),
]

if len({config.name for config in _CONFIGS}) != len(_CONFIGS):
    raise ValueError("Config names must be unique.")
_CONFIGS_DICT = {config.name: config for config in _CONFIGS}


def cli() -> TrainConfig:
    return tyro.extras.overridable_config_cli({k: (k, v) for k, v in _CONFIGS_DICT.items()})


def get_config(config_name: str) -> TrainConfig:
    """Get a config by name."""
    if config_name not in _CONFIGS_DICT:
        closest = difflib.get_close_matches(config_name, _CONFIGS_DICT.keys(), n=1, cutoff=0.0)
        closest_str = f" Did you mean '{closest[0]}'? " if closest else ""
        raise ValueError(f"Config '{config_name}' not found.{closest_str}")

    return _CONFIGS_DICT[config_name]
