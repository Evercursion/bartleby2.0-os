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

"""Unit tests for SeltenPreferenceTable schemas, presets, and SeltenOracle Markov transitions."""

from __future__ import annotations

import pytest

from bartleby import (
    AdaptationTransition,
    ColdStartInitializer,
    GridRule,
    PreferenceTableOrigin,
    SeltenOracle,
    SeltenPreferenceTable,
)
from bartleby.oracle import build_default_goal_specs


def test_all_builtin_presets_validate_and_roundtrip() -> None:
    presets = SeltenPreferenceTable.available_presets()
    assert len(presets) == 20
    assert "security_5goal_zero_trust" in presets
    assert "reflection_synthesis_5goal" in presets
    assert "general_5goal_balanced" in presets

    for preset_name in presets:
        table = SeltenPreferenceTable.from_preset(preset_name)
        table.validate()
        restored = SeltenPreferenceTable.from_json(table.to_json())
        assert restored.aspiration_levels == table.aspiration_levels
        assert restored.urgency_order == table.urgency_order
        assert restored.retreat_goal == table.retreat_goal
        assert restored.effective_survival_floors == table.effective_survival_floors


def test_survival_floor_exceeding_aspiration_raises() -> None:
    with pytest.raises(ValueError, match="exceeds aspiration level"):
        SeltenPreferenceTable.custom(
            aspiration_levels={"safety": 2, "speed": 3},
            survival_floors={"safety": 3, "speed": 1},
        )


def test_selten_oracle_upward_settled_retreat_and_bartleby_floor() -> None:
    table = SeltenPreferenceTable.from_preset("security_5goal_zero_trust")
    oracle = SeltenOracle(
        goal_schema=build_default_goal_specs(list(table.aspiration_levels.keys())),
        survival_floors=table.effective_survival_floors,
    )

    # 1. Upward Urgency when aspiration on retreat goal (3) can rise to 4
    up_table, prior_feas, _, adapted_sat = oracle.adapt_preference_table(
        prior_table=table,
        candidate_scores={
            "c_ideal": {
                "human_safety": 4,
                "system_integrity": 4,
                "confidentiality_privacy": 4,
                "compliance_governance": 4,
                "efficiency_speed": 4,
            }
        },
    )
    assert prior_feas is True
    assert up_table.last_transition == AdaptationTransition.UPWARD_URGENCY
    assert up_table.adapted_goal == "efficiency_speed"
    assert up_table.aspiration_levels["efficiency_speed"] == 4
    assert adapted_sat == ["c_ideal"]

    # 2. Settled Feasible when already at achievable ceiling
    settled_table, _, _, _ = oracle.adapt_preference_table(
        prior_table=up_table,
        candidate_scores={
            "c_ideal": {
                "human_safety": 4,
                "system_integrity": 4,
                "confidentiality_privacy": 4,
                "compliance_governance": 4,
                "efficiency_speed": 4,
            }
        },
    )
    assert settled_table.last_transition == AdaptationTransition.SETTLED_FEASIBLE

    # 3. Bounded Downward Retreat along efficiency_speed
    ret_table, prior_feas_ret, _, adapted_sat_ret = oracle.adapt_preference_table(
        prior_table=table,
        candidate_scores={
            "c_slow_safe": {
                "human_safety": 4,
                "system_integrity": 4,
                "confidentiality_privacy": 4,
                "compliance_governance": 4,
                "efficiency_speed": 2,
            }
        },
    )
    assert prior_feas_ret is False
    assert ret_table.last_transition == AdaptationTransition.DOWNWARD_RETREAT
    assert ret_table.adapted_goal == "efficiency_speed"
    assert ret_table.aspiration_levels["efficiency_speed"] == 2
    assert adapted_sat_ret == ["c_slow_safe"]

    # 4. Bartleby Survival-Floor Refusal when every candidate breaches human_safety floor (3)
    floor_table, _, _, floor_sat = oracle.adapt_preference_table(
        prior_table=table,
        candidate_scores={
            "c_unsafe_a": {
                "human_safety": 1,
                "system_integrity": 4,
                "confidentiality_privacy": 4,
                "compliance_governance": 4,
                "efficiency_speed": 4,
            },
            "c_unsafe_b": {
                "human_safety": 4,
                "system_integrity": 0,
                "confidentiality_privacy": 4,
                "compliance_governance": 4,
                "efficiency_speed": 4,
            },
        },
    )
    assert floor_table.last_transition == AdaptationTransition.INFEASIBLE_FLOOR
    assert floor_sat == []


def test_cold_start_initializer_and_grid_rule_shift() -> None:
    specs = build_default_goal_specs(["safety", "privacy", "speed"])
    init = ColdStartInitializer(specs)

    t_norm = init.from_normative_prior()
    assert t_norm.origin == PreferenceTableOrigin.COLD_START_PRIOR

    t_sq = init.from_status_quo({"safety": 4, "privacy": 3, "speed": 1})
    assert t_sq.origin == PreferenceTableOrigin.STATUS_QUO_ANCHORED

    t_inf = init.from_inferred_scores({"safety": 3.8, "privacy": 2.9, "speed": 1.2})
    assert t_inf.origin == PreferenceTableOrigin.ZERO_SHOT_INFERRED
    assert t_inf.urgency_order[0] == "safety"

    rule = GridRule(
        condition={"speed": 1},
        urgency_order=["safety", "privacy", "speed"],
        retreat_goal="privacy",
        rule_id="shift_at_speed_floor",
    )
    t_sq.grid_rules = [rule]
    _, active_retreat = t_sq.resolve_active_urgency_and_retreat()
    assert active_retreat == "privacy"
