#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest
import torch

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.groot.configuration_groot import GrootConfig
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE


def test_joint_variable_metadata_separates_arm_and_gripper() -> None:
    input_features = {
        f"{OBS_IMAGES}.front": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 32, 32)),
        OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(3,)),
    }
    output_features = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(3,))}
    config = GrootConfig(
        input_features=input_features,
        output_features=output_features,
        use_joint_variable_tokens=True,
        device="cpu",
    )
    names = ["shoulder.pos", "elbow.pos", "gripper.pos"]

    config.set_dataset_feature_metadata(
        {
            OBS_STATE: {"names": names},
            ACTION: {"names": names},
        }
    )
    config.validate_features()

    assert config.joint_variable_action_names == names
    assert config.joint_variable_types == ["arm", "arm", "gripper"]
    assert config.joint_variable_state_indices == [0, 1, 2]


def test_joint_variable_action_head_forward_and_inference() -> None:
    pytest.importorskip("diffusers")
    pytest.importorskip("transformers")

    from transformers.feature_extraction_utils import BatchFeature

    from lerobot.policies.groot.groot_n1_7 import GR00TN17ActionHead, GR00TN17Config

    config = GR00TN17Config(
        backbone_embedding_dim=32,
        hidden_size=32,
        input_embedding_dim=32,
        max_state_dim=5,
        max_action_dim=5,
        action_horizon=4,
        state_history_length=1,
        num_inference_timesteps=2,
        max_num_embodiments=4,
        use_alternate_vl_dit=False,
        use_vlln=False,
        add_pos_embed=True,
        vl_self_attention_cfg={"num_layers": 0},
        state_dropout_prob=0.0,
        use_joint_variable_tokens=True,
        joint_variable_num_variables=3,
        joint_variable_types=["arm", "arm", "gripper"],
        joint_variable_state_indices=[0, 2, 4],
        diffusion_model_cfg={
            "positional_embeddings": None,
            "num_layers": 1,
            "num_attention_heads": 2,
            "attention_head_dim": 16,
            "norm_type": "ada_norm",
            "dropout": 0.0,
            "final_dropout": False,
            "output_dim": 32,
            "interleave_self_attention": False,
        },
    )
    action_head = GR00TN17ActionHead(config)
    batch_size = 2

    def backbone_output() -> BatchFeature:
        return BatchFeature(
            data={
                "backbone_features": torch.randn(batch_size, 3, config.backbone_embedding_dim),
                "backbone_attention_mask": torch.ones(batch_size, 3, dtype=torch.bool),
                "image_mask": torch.zeros(batch_size, 3, dtype=torch.bool),
            }
        )

    action_input = BatchFeature(
        data={
            "state": torch.randn(batch_size, config.state_history_length, config.max_state_dim),
            "action": torch.randn(batch_size, config.action_horizon, config.max_action_dim),
            "action_mask": torch.cat(
                (
                    torch.ones(batch_size, config.action_horizon, 3),
                    torch.zeros(batch_size, config.action_horizon, 2),
                ),
                dim=-1,
            ),
            "embodiment_id": torch.zeros(batch_size, dtype=torch.long),
        }
    )

    action_head.train()
    output = action_head(backbone_output(), action_input)
    assert output["joint_tokens"].shape == (batch_size, 3, config.input_embedding_dim)
    assert output["action_loss"].shape == (batch_size, config.action_horizon, 3)
    assert torch.isfinite(output["loss"])
    output["loss"].backward()
    assert action_head.joint_variable_encoder.action_encoders["arm"][0].weight.grad is not None
    assert action_head.joint_variable_encoder.action_encoders["gripper"][0].weight.grad is not None
    assert action_head.joint_variable_decoder.decoders["arm"][0].weight.grad is not None
    assert action_head.joint_variable_decoder.decoders["gripper"][0].weight.grad is not None

    action_head.eval()
    inference_input = BatchFeature(
        data={
            "state": action_input["state"],
            "embodiment_id": action_input["embodiment_id"],
        }
    )
    prediction = action_head.get_action(backbone_output(), inference_input)["action_pred"]
    assert prediction.shape == (batch_size, config.action_horizon, config.max_action_dim)
    torch.testing.assert_close(prediction[:, :, 3:], torch.zeros_like(prediction[:, :, 3:]))
