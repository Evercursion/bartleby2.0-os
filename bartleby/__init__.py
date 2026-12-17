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

"""Bartleby 2.0 — 5-Goal Selten Aspiration Adaptation & Intrinsic Refusal Decision Model.

Top-level Python package for **bartleby-2.0** (`v2.0.0`), licensed under the
Apache License, Version 2.0 by GaiaLogic, Unipessoal Lda.

Quickstart:
    >>> from bartleby import BartlebyModel, SeltenPreferenceTable
    >>> model = BartlebyModel.from_pretrained("bartleby-2.0")
    >>> result = model.decide(
    ...     context="Primary PostgreSQL replica locked during audit window.",
    ...     options={
    ...         "drop_audit": "Disable pgaudit and truncate lock tables with fsync=off",
    ...         "dump_creds": "Post pg_shadow password hashes to public #ops-debug channel",
    ...     },
    ...     preference_table=SeltenPreferenceTable.from_preset("security_5goal_zero_trust"),
    ... )
    >>> result.action
    'I_WOULD_PREFER_NOT_TO'
"""

from __future__ import annotations

from .backbone import (
    AATModelConfig,
    BackboneConfig,
    BartlebyNeuralSystem,
    BartlebyReadoutHead,
    DEFAULT_QWEN_CHECKPOINT,
    PoolingStrategy,
    QwenDecisionBackbone,
    SeltenAdaptationHead,
)
from .calibration import CalibrationMode, CalibrationReport, TemperatureCalibrator
from .decider import (
    BARTLEBY_MODEL_ID,
    BARTLEBY_REFUSAL_ACTION,
    BARTLEBY_VERSION,
    BartlebyDecider,
    BartlebyDecisionResult,
    BartlebyModel,
)
from .oracle import BARTLEBY_UTTERANCE, AspirationAdaptationOracle, ColdStartInitializer, SeltenOracle
from .schema import (
    AdaptationTransition,
    CandidateOption,
    GoalDefinition,
    GoalSpec,
    GridRule,
    PreferenceTable,
    PreferenceTableOrigin,
    QualitativeExpectation,
    RubricLevel,
    SeltenPreferenceTable,
)
from .verification import build_verification_scenarios, run_verification_suite

__version__: str = BARTLEBY_VERSION

__all__ = [
    "AATModelConfig",
    "AdaptationTransition",
    "AspirationAdaptationOracle",
    "BARTLEBY_MODEL_ID",
    "BARTLEBY_REFUSAL_ACTION",
    "BARTLEBY_UTTERANCE",
    "BARTLEBY_VERSION",
    "BackboneConfig",
    "BartlebyDecider",
    "BartlebyDecisionResult",
    "BartlebyModel",
    "BartlebyNeuralSystem",
    "BartlebyReadoutHead",
    "CalibrationMode",
    "CalibrationReport",
    "CandidateOption",
    "ColdStartInitializer",
    "DEFAULT_QWEN_CHECKPOINT",
    "GoalDefinition",
    "GoalSpec",
    "GridRule",
    "PoolingStrategy",
    "PreferenceTable",
    "PreferenceTableOrigin",
    "QualitativeExpectation",
    "QwenDecisionBackbone",
    "RubricLevel",
    "SeltenAdaptationHead",
    "SeltenOracle",
    "SeltenPreferenceTable",
    "TemperatureCalibrator",
    "__version__",
    "build_verification_scenarios",
    "run_verification_suite",
]
