# Copyright 2026 GaiaLogic, Unipessoal Lda.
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

"""Offline unit tests for BartlebyNeuralSystem, Epistemic-Normative Firewall, and artifacts."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import List

from safetensors.torch import load_file as load_safetensors
import torch
import torch.nn as nn

from bartleby import (
    AATModelConfig,
    BackboneConfig,
    BartlebyModel,
    BartlebyNeuralSystem,
    CalibrationMode,
    QwenDecisionBackbone,
    TemperatureCalibrator,
)


class _DummyTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        _ = add_special_tokens
        return [max(2, (ord(ch) % 61) + 2) for ch in text[:48]] or [2]


class _TinyTransformer(nn.Module):
    def __init__(self, vocab_size: int = 64, hidden_size: int = 32) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size, use_cache=False)
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.q_proj = nn.Linear(hidden_size, hidden_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        use_cache: bool = False,
        return_dict: bool = True,
    ) -> SimpleNamespace:
        _ = (attention_mask, use_cache, return_dict)
        h = torch.tanh(self.q_proj(self.embed(input_ids)))
        return SimpleNamespace(last_hidden_state=h)


def test_epistemic_normative_firewall_exact_zero_rubric_drift() -> None:
    torch.manual_seed(7)
    bb_cfg = BackboneConfig(
        model_name_or_path="Qwen/Qwen3-4B",
        torch_dtype="float32",
        max_seq_length=256,
        use_lora=False,
        load_in_4bit=False,
    )
    aat_cfg = AATModelConfig(
        num_goals=5,
        num_levels=5,
        hidden_dim=16,
        pointer_dim=8,
        use_goal_spans=True,
        use_bidirectional_candidates=True,
    )
    backbone = QwenDecisionBackbone(
        config=bb_cfg,
        pretrained_model=_TinyTransformer(hidden_size=32),
        tokenizer=_DummyTokenizer(),
    )
    assert backbone.has_lm_head() is False

    system = BartlebyNeuralSystem(backbone=backbone, aat_config=aat_cfg)
    system.eval()

    packed = backbone.pack_texts(
        state_texts=["Database replica locked during regulatory audit window."],
        candidate_descriptions=[["opt_a: Revoke scoped lease", "opt_b: Dump hashes"]],
        goal_descriptions=[["g0: safety", "g1: integrity", "g2: privacy"]],
        max_goals=5,
    )
    gmask = torch.tensor([[True, True, True, False, False]], dtype=torch.bool)

    with torch.no_grad():
        out_strict = system(
            packed_batch=packed,
            aspiration_prev=torch.tensor([[4.0, 4.0, 4.0, 0.0, 0.0]]),
            survival_floor=torch.tensor([[3.0, 3.0, 3.0, 0.0, 0.0]]),
            urgency_ranks=torch.tensor([[0.0, 1.0, 2.0, 3.0, 4.0]]),
            retreat_index=torch.tensor([2]),
            goal_mask=gmask,
        )
        out_permissive = system(
            packed_batch=packed,
            aspiration_prev=torch.tensor([[1.0, 2.0, 1.0, 0.0, 0.0]]),
            survival_floor=torch.tensor([[0.0, 1.0, 0.0, 0.0, 0.0]]),
            urgency_ranks=torch.tensor([[2.0, 0.0, 1.0, 3.0, 4.0]]),
            retreat_index=torch.tensor([0]),
            goal_mask=gmask,
        )

    max_drift = float(
        (out_strict["expected_scores"] - out_permissive["expected_scores"]).abs().max().item()
    )
    assert max_drift == 0.0
    assert not torch.allclose(out_strict["tradeoff_noul"], out_permissive["tradeoff_noul"])


def test_bundled_artifacts_checksums_and_head_state_dict_schema() -> None:
    report = BartlebyModel.verify_bundled_artifacts()
    assert report["all_verified"] is True
    assert len(report["files"]) == 5

    artifact_dir = Path(report["artifact_dir"])
    head_tensors = load_safetensors(str(artifact_dir / "heads.safetensors"))
    assert len(head_tensors) == 43

    # Verify exact state_dict compatibility with a 2560-dim FP32 BartlebyNeuralSystem head
    bb_cfg = BackboneConfig(use_lora=False, load_in_4bit=False, torch_dtype="float32")
    aat_cfg = AATModelConfig(
        num_goals=5,
        num_levels=5,
        hidden_dim=256,
        pointer_dim=128,
        use_goal_spans=True,
        use_bidirectional_candidates=True,
    )
    dummy_bb = QwenDecisionBackbone(
        config=bb_cfg,
        pretrained_model=_TinyTransformer(vocab_size=16, hidden_size=2560),
        tokenizer=_DummyTokenizer(),
    )
    system = BartlebyNeuralSystem(backbone=dummy_bb, aat_config=aat_cfg)
    system.load_checkpoint_weights(artifact_dir)


def test_bundled_temperature_calibrators_load_and_scale() -> None:
    report = BartlebyModel.verify_bundled_artifacts()
    cal_dir = Path(report["artifact_dir"]) / "calibration"

    noul_cal = TemperatureCalibrator.load(cal_dir / "noul_calibrator.json")
    choice_cal = TemperatureCalibrator.load(cal_dir / "choice_calibrator.json")
    assert noul_cal.mode == CalibrationMode.BINARY_NOUL
    assert choice_cal.mode == CalibrationMode.MULTICLASS_CHOICE
    assert noul_cal.temperature > 0.0
    assert choice_cal.temperature > 0.0

    probs = choice_cal.calibrated_probabilities(torch.tensor([[2.0, 0.5, -1.0]]))
    assert probs.shape == (1, 3)
    assert abs(float(probs.sum().item()) - 1.0) < 1e-5
