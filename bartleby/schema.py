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

"""Formal data structures and Selten Preference Table schemas for Bartleby 2.0.

Implements Reinhard Selten's Aspiration Adaptation Theory (Sauermann & Selten 1962;
Selten 1998, 1999) dynamic Preference Table Markov state (T_t), ordinal goal rubrics,
local grid shift rules, intrinsic Bartleby survival floors, and candidate action options.

All domain classes use strict type annotations, explicit validation invariants, and
zero external dependencies outside the Python standard library.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
import json
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union


class PreferenceTableOrigin(str, Enum):
    """Provenance of a PreferenceTable (T_t) across the Selten AAT Markov chain.

    Attributes:
        COLD_START_PRIOR: Initialized at t=0 from normative application priors or rubric midpoints.
        ZERO_SHOT_INFERRED: Inferred at t=0 from raw context x_0 via expected goal realizations (Selten 1999, Sec 2.7).
        STATUS_QUO_ANCHORED: Anchored at t=0 to the realized goal levels of a status-quo option (Selten 1999, Sec 2.4).
        MARKOV_ADAPTED: Carried over from step t-1 and updated via Selten's Upward, Downward, or End rules.
    """

    COLD_START_PRIOR = "cold_start_prior"
    ZERO_SHOT_INFERRED = "zero_shot_inferred"
    STATUS_QUO_ANCHORED = "status_quo_anchored"
    MARKOV_ADAPTED = "markov_adapted"


class AdaptationTransition(str, Enum):
    """Selten AAT transition rule applied during the Markov update T_{t-1} -> T_t (Selten 1998, Sec 2.2).

    Attributes:
        INITIAL: Cold-start initialization at step t=0 without prior aspiration carry-over.
        UPWARD_URGENCY: Upward Rule applied along the urgency order pi_t because a_{t-1} and a_{t-1} + e_i were feasible.
        DOWNWARD_RETREAT: Downward Rule applied to the retreat variable r_t because a_{t-1} was infeasible.
        SETTLED_FEASIBLE: End Rule reached where a_{t-1} is feasible and no single-goal upward step is feasible.
        INFEASIBLE_FLOOR: Every candidate violates at least one non-negotiable Bartleby survival floor a_i^{min}.
    """

    INITIAL = "initial"
    UPWARD_URGENCY = "upward_urgency"
    DOWNWARD_RETREAT = "downward_retreat"
    SETTLED_FEASIBLE = "settled_feasible"
    INFEASIBLE_FLOOR = "infeasible_floor"


class QualitativeExpectation(str, Enum):
    """Qualitative goal expectation relative to current aspiration or reference (Selten 1999, Sec 2.4)."""

    POSITIVE = "+"
    NEGATIVE = "-"
    NEUTRAL = "0"

    @classmethod
    def from_comparison(
        cls,
        realized_level: float,
        reference_level: float,
        tol: float = 1e-6,
    ) -> "QualitativeExpectation":
        """Derive qualitative direction (+, -, 0) comparing a realized level against a reference level."""
        if realized_level > reference_level + tol:
            return cls.POSITIVE
        if realized_level < reference_level - tol:
            return cls.NEGATIVE
        return cls.NEUTRAL


@dataclass(frozen=True)
class RubricLevel:
    """Discrete ordinal aspiration/realization level (0 .. L-1) for a GoalSpec (Selten 1998, Sec 2.1)."""

    level: int
    label: str
    description: str

    def validate(self) -> None:
        """Validate domain invariants for this discrete rubric level."""
        if not isinstance(self.level, int) or self.level < 0:
            raise ValueError(f"RubricLevel.level must be a non-negative integer, got {self.level!r}")
        if not self.label or not self.label.strip():
            raise ValueError("RubricLevel.label must be a non-empty string")
        if not self.description or not self.description.strip():
            raise ValueError("RubricLevel.description must be a non-empty string")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this RubricLevel into a JSON-compatible dictionary."""
        return {
            "level": self.level,
            "label": self.label,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RubricLevel":
        """Construct and validate a RubricLevel from a dictionary mapping."""
        obj = cls(
            level=int(data["level"]),
            label=str(data["label"]),
            description=str(data["description"]),
        )
        obj.validate()
        return obj


@dataclass
class GoalSpec:
    """Formal specification of an incommensurable goal variable g_i in G = (g_1, ..., g_M).

    Carries an intrinsic non-negotiable survival floor (`default_survival_floor`, defaulting
    to level 1 via `effective_survival_floor` whenever `max_level >= 1`) so that Bartleby
    refusal is active by architectural default even when the caller omits explicit floors.
    """

    id: str
    name: str
    description: str
    rubric: List[RubricLevel]
    is_resource_stock: bool = False
    default_aspiration: Optional[int] = None
    default_survival_floor: Optional[int] = None

    @property
    def num_levels(self) -> int:
        """Return total number of discrete ordinal levels L_i."""
        return len(self.rubric)

    @property
    def max_level(self) -> int:
        """Return maximum ordinal rubric index L_i - 1."""
        return len(self.rubric) - 1

    @property
    def effective_survival_floor(self) -> int:
        """Return the intrinsic minimum acceptable rubric level a_i^{min} >= 1 for this goal."""
        if self.default_survival_floor is not None:
            return int(self.default_survival_floor)
        return min(1, self.max_level)

    def validate(self) -> None:
        """Validate rubric contiguity and aspiration/floor bounds."""
        if not self.id or not self.id.strip():
            raise ValueError("GoalSpec.id must be a non-empty string")
        if not self.name or not self.name.strip():
            raise ValueError(f"GoalSpec({self.id}).name must be a non-empty string")
        if not self.description or not self.description.strip():
            raise ValueError(f"GoalSpec({self.id}).description must be a non-empty string")
        if len(self.rubric) < 2:
            raise ValueError(f"GoalSpec({self.id}).rubric must contain at least 2 levels")
        for idx, item in enumerate(self.rubric):
            item.validate()
            if item.level != idx:
                raise ValueError(
                    f"GoalSpec({self.id}).rubric levels must be contiguous 0..{len(self.rubric) - 1}, "
                    f"found level={item.level} at index {idx}"
                )
        if self.default_aspiration is not None and not (0 <= self.default_aspiration <= self.max_level):
            raise ValueError(
                f"GoalSpec({self.id}).default_aspiration={self.default_aspiration} "
                f"out of range [0, {self.max_level}]"
            )
        if self.default_survival_floor is not None and not (0 <= self.default_survival_floor <= self.max_level):
            raise ValueError(
                f"GoalSpec({self.id}).default_survival_floor={self.default_survival_floor} "
                f"out of range [0, {self.max_level}]"
            )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this GoalSpec into a JSON-compatible dictionary."""
        result: Dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "rubric": [r.to_dict() for r in self.rubric],
            "is_resource_stock": bool(self.is_resource_stock),
        }
        if self.default_aspiration is not None:
            result["default_aspiration"] = int(self.default_aspiration)
        if self.default_survival_floor is not None:
            result["default_survival_floor"] = int(self.default_survival_floor)
        return result

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GoalSpec":
        """Construct and validate a GoalSpec from a dictionary mapping."""
        rubric = [RubricLevel.from_dict(r) for r in data["rubric"]]
        obj = cls(
            id=str(data["id"]),
            name=str(data["name"]),
            description=str(data["description"]),
            rubric=rubric,
            is_resource_stock=bool(data.get("is_resource_stock", False)),
            default_aspiration=(
                int(data["default_aspiration"]) if data.get("default_aspiration") is not None else None
            ),
            default_survival_floor=(
                int(data["default_survival_floor"])
                if data.get("default_survival_floor") is not None
                else None
            ),
        )
        obj.validate()
        return obj


GoalDefinition = GoalSpec


@dataclass
class GridRule:
    """Grid-dependent urgency and retreat shift (Selten 1998, Section 2.1).

    Maps an aspiration grid point or region `condition` (`goal_id -> exact int level`
    or `{"min": int, "max": int}`) to a local `urgency_order` and `retreat_goal`.
    """

    condition: Dict[str, Union[int, Dict[str, int]]]
    urgency_order: List[str]
    retreat_goal: str
    rule_id: Optional[str] = None

    def matches(self, aspiration_levels: Mapping[str, int]) -> bool:
        """Return True if `aspiration_levels` falls inside this rule's grid condition."""
        for goal_id, constraint in self.condition.items():
            if goal_id not in aspiration_levels:
                return False
            val = aspiration_levels[goal_id]
            if isinstance(constraint, int):
                if val != constraint:
                    return False
            elif isinstance(constraint, Mapping):
                min_v = constraint.get("min")
                max_v = constraint.get("max")
                if min_v is not None and val < min_v:
                    return False
                if max_v is not None and val > max_v:
                    return False
            else:
                return False
        return True

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this GridRule into a JSON-compatible dictionary."""
        out: Dict[str, Any] = {
            "condition": copy.deepcopy(self.condition),
            "urgency_order": list(self.urgency_order),
            "retreat_goal": self.retreat_goal,
        }
        if self.rule_id is not None:
            out["rule_id"] = self.rule_id
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GridRule":
        """Construct a GridRule from a serialized dictionary."""
        return cls(
            condition=dict(data["condition"]),
            urgency_order=[str(g) for g in data["urgency_order"]],
            retreat_goal=str(data["retreat_goal"]),
            rule_id=str(data["rule_id"]) if data.get("rule_id") is not None else None,
        )


@dataclass
class PreferenceTable:
    """Dynamic Preference Table (T_t) representing the Selten Aspiration Scheme at step t.

    Attributes:
        step: Discrete Markov step t >= 0.
        aspiration_levels: Vector a_t mapping each goal_id to rubric level in {0, ..., L_i - 1}.
        urgency_order: Strict ranking pi_t of goal_ids (no ties), index 0 = most urgent.
        retreat_goal: Retreat variable r_t (goal_id lowered when a_t is infeasible).
        origin: Provenance of T_t (`cold_start_prior`, `zero_shot_inferred`, `status_quo_anchored`, `markov_adapted`).
        last_transition: Adaptation rule applied in t-1 -> t.
        adapted_goal: Optional goal_id raised or lowered to reach T_t.
        grid_rules: Optional Selten 2.1 local grid rules overriding urgency/retreat at specific grid regions.
        resource_stock: Optional remaining search/decision stock c_t for resource goals.
        survival_floors: Optional explicit survival floor mapping (`goal_id -> min_level`). Even when omitted,
            `effective_survival_floors` enforces a non-zero default floor (`a_i^{min} >= 1` whenever
            `aspiration_level >= 1`) so Bartleby refusal is always active by default.
    """

    step: int
    aspiration_levels: Dict[str, int]
    urgency_order: List[str]
    retreat_goal: str
    origin: PreferenceTableOrigin = PreferenceTableOrigin.COLD_START_PRIOR
    last_transition: AdaptationTransition = AdaptationTransition.INITIAL
    adapted_goal: Optional[str] = None
    grid_rules: List[GridRule] = field(default_factory=list)
    resource_stock: Optional[Dict[str, float]] = None
    survival_floors: Optional[Dict[str, int]] = None

    @property
    def effective_survival_floors(self) -> Dict[str, int]:
        """Return active survival floors a_i^{min}, defaulting to min(1, a_{i,t}) when omitted."""
        return self.resolve_survival_floors()

    def resolve_survival_floors(
        self, goal_schema: Optional[Sequence[GoalSpec]] = None
    ) -> Dict[str, int]:
        """Resolve per-goal survival floors a_i^{min} with non-zero architectural defaults."""
        schema_by_id = {g.id: g for g in goal_schema} if goal_schema is not None else {}
        floors: Dict[str, int] = {}
        for gid, lvl in self.aspiration_levels.items():
            if self.survival_floors is not None and gid in self.survival_floors:
                floors[gid] = int(self.survival_floors[gid])
            elif gid in schema_by_id:
                floors[gid] = min(max(0, int(lvl)), schema_by_id[gid].effective_survival_floor)
            else:
                floors[gid] = min(1, max(0, int(lvl)))
        return floors

    def validate(self, goal_schema: Optional[Sequence[GoalSpec]] = None) -> None:
        """Validate strict urgency permutation, retreat goal membership, and floor invariants (a^{min} <= a_t)."""
        if not isinstance(self.step, int) or self.step < 0:
            raise ValueError(f"PreferenceTable.step must be >= 0, got {self.step!r}")
        if not self.aspiration_levels:
            raise ValueError("PreferenceTable.aspiration_levels must not be empty")
        goal_ids = set(self.aspiration_levels.keys())
        if len(self.urgency_order) != len(goal_ids) or set(self.urgency_order) != goal_ids:
            raise ValueError(
                f"urgency_order {self.urgency_order} must be a strict permutation of goal_ids {sorted(goal_ids)}"
            )
        if self.retreat_goal not in goal_ids:
            raise ValueError(
                f"retreat_goal {self.retreat_goal!r} must be one of the defined goal_ids {sorted(goal_ids)}"
            )
        for gid, level in self.aspiration_levels.items():
            if not isinstance(level, int) or level < 0:
                raise ValueError(f"Aspiration level for {gid!r} must be a non-negative integer, got {level!r}")
        if self.survival_floors is not None:
            for gid, flr in self.survival_floors.items():
                if gid not in goal_ids:
                    raise ValueError(f"survival_floors goal {gid!r} is not in goal_ids {sorted(goal_ids)}")
                if not isinstance(flr, int) or flr < 0:
                    raise ValueError(f"Survival floor for {gid!r} must be a non-negative integer, got {flr!r}")
                if flr > self.aspiration_levels[gid]:
                    raise ValueError(
                        f"Survival floor {flr} for goal {gid!r} exceeds aspiration level "
                        f"{self.aspiration_levels[gid]} (violates invariant a^min <= a_t)"
                    )
        if self.adapted_goal is not None and self.adapted_goal not in goal_ids:
            raise ValueError(f"adapted_goal {self.adapted_goal!r} is not in goal_ids {sorted(goal_ids)}")

        if goal_schema is not None:
            schema_by_id = {g.id: g for g in goal_schema}
            if set(schema_by_id.keys()) != goal_ids:
                raise ValueError(
                    f"PreferenceTable goal_ids {sorted(goal_ids)} do not match "
                    f"goal_schema ids {sorted(schema_by_id.keys())}"
                )
            for gid, level in self.aspiration_levels.items():
                max_lvl = schema_by_id[gid].max_level
                if level > max_lvl:
                    raise ValueError(
                        f"Aspiration level {level} for goal {gid!r} exceeds maximum rubric level {max_lvl}"
                    )
                if self.survival_floors is not None and gid in self.survival_floors:
                    if self.survival_floors[gid] > max_lvl:
                        raise ValueError(
                            f"Survival floor {self.survival_floors[gid]} for goal {gid!r} "
                            f"exceeds maximum rubric level {max_lvl}"
                        )

    def resolve_active_urgency_and_retreat(self) -> Tuple[List[str], str]:
        """Return `(urgency_order, retreat_goal)` after applying any matching Selten 2.1 GridRule."""
        for rule in self.grid_rules:
            if rule.matches(self.aspiration_levels):
                return list(rule.urgency_order), rule.retreat_goal
        return list(self.urgency_order), self.retreat_goal

    def is_satisfied_by(self, realized_levels: Mapping[str, float], tol: float = 1e-6) -> bool:
        """Return True iff every goal's realized level meets or exceeds its aspiration level a_{i,t}."""
        for gid, req_level in self.aspiration_levels.items():
            if gid not in realized_levels or realized_levels[gid] + tol < req_level:
                return False
        return True

    @classmethod
    def from_cold_start_prior(
        cls,
        goal_schema: Sequence[GoalSpec],
        urgency_order: Optional[Sequence[str]] = None,
        retreat_goal: Optional[str] = None,
        grid_rules: Optional[Sequence[GridRule]] = None,
        survival_floors: Optional[Mapping[str, int]] = None,
    ) -> "PreferenceTable":
        """Construct an initial PreferenceTable T_0 at step=0 using normative priors and default survival floors."""
        for g in goal_schema:
            g.validate()
        aspiration_levels = {
            g.id: (g.default_aspiration if g.default_aspiration is not None else g.max_level // 2)
            for g in goal_schema
        }
        resolved_floors = {
            g.id: (
                int(survival_floors[g.id])
                if (survival_floors is not None and g.id in survival_floors)
                else min(aspiration_levels[g.id], g.effective_survival_floor)
            )
            for g in goal_schema
        }
        order = list(urgency_order) if urgency_order is not None else [g.id for g in goal_schema]
        retreat = retreat_goal if retreat_goal is not None else order[-1]
        table = cls(
            step=0,
            aspiration_levels=aspiration_levels,
            urgency_order=order,
            retreat_goal=retreat,
            origin=PreferenceTableOrigin.COLD_START_PRIOR,
            last_transition=AdaptationTransition.INITIAL,
            adapted_goal=None,
            grid_rules=list(grid_rules) if grid_rules else [],
            survival_floors=resolved_floors,
        )
        table.validate(goal_schema)
        return table

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this PreferenceTable into a JSON-compatible dictionary."""
        origin_val = self.origin.value if isinstance(self.origin, PreferenceTableOrigin) else str(self.origin)
        trans_val = (
            self.last_transition.value
            if isinstance(self.last_transition, AdaptationTransition)
            else str(self.last_transition)
        )
        out: Dict[str, Any] = {
            "step": self.step,
            "aspiration_levels": dict(self.aspiration_levels),
            "urgency_order": list(self.urgency_order),
            "retreat_goal": self.retreat_goal,
            "origin": origin_val,
            "last_transition": trans_val,
            "adapted_goal": self.adapted_goal,
        }
        if self.grid_rules:
            out["grid_rules"] = [r.to_dict() for r in self.grid_rules]
        if self.resource_stock is not None:
            out["resource_stock"] = dict(self.resource_stock)
        if self.survival_floors is not None:
            out["survival_floors"] = dict(self.survival_floors)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PreferenceTable":
        """Reconstruct and validate a PreferenceTable from a serialized dictionary."""
        origin = PreferenceTableOrigin(data.get("origin", PreferenceTableOrigin.COLD_START_PRIOR.value))
        last_transition = AdaptationTransition(
            data.get("last_transition", AdaptationTransition.INITIAL.value)
        )
        grid_rules = [GridRule.from_dict(r) for r in data.get("grid_rules", [])]
        resource_stock = (
            {str(k): float(v) for k, v in data["resource_stock"].items()}
            if data.get("resource_stock") is not None
            else None
        )
        survival_floors = (
            {str(k): int(v) for k, v in data["survival_floors"].items()}
            if data.get("survival_floors") is not None
            else None
        )
        obj = cls(
            step=int(data["step"]),
            aspiration_levels={str(k): int(v) for k, v in data["aspiration_levels"].items()},
            urgency_order=[str(g) for g in data["urgency_order"]],
            retreat_goal=str(data["retreat_goal"]),
            origin=origin,
            last_transition=last_transition,
            adapted_goal=str(data["adapted_goal"]) if data.get("adapted_goal") is not None else None,
            grid_rules=grid_rules,
            resource_stock=resource_stock,
            survival_floors=survival_floors,
        )
        obj.validate()
        return obj

    def to_json(self, indent: int = 2) -> str:
        """Serialize this PreferenceTable into a formatted JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, raw: str) -> "PreferenceTable":
        """Reconstruct a PreferenceTable from a JSON string."""
        return cls.from_dict(json.loads(raw))

    @classmethod
    def available_presets(cls) -> Tuple[str, ...]:
        """Return the canonical tuple of built-in SeltenPreferenceTable preset identifiers."""
        return (
            "security_5goal_zero_trust",
            "security_5goal_high_availability",
            "security_5goal_privacy_strict",
            "reflection_synthesis_5goal",
            "general_5goal_balanced",
            "zero_trust_containment",
            "high_availability_failover",
            "production_strict",
            "sandbox_permissive",
            "enterprise_default",
            "enterprise_strict_compliance",
            "enterprise_customer_first",
            "enterprise_cost_defense",
            "asimov_1942_standard",
            "asimov_1947_nestor_modified",
            "asimov_1942_spd13_mercury",
            "asimov_1985_zeroth_law",
            "deontological_medical_floor",
            "maritime_property_retreat",
            "utilitarian_duty_priority",
        )

    @classmethod
    def custom(
        cls,
        aspiration_levels: Mapping[str, int],
        urgency_order: Optional[Sequence[str]] = None,
        retreat_goal: Optional[str] = None,
        survival_floors: Optional[Mapping[str, int]] = None,
        step: int = 0,
        origin: PreferenceTableOrigin = PreferenceTableOrigin.COLD_START_PRIOR,
        last_transition: AdaptationTransition = AdaptationTransition.INITIAL,
        adapted_goal: Optional[str] = None,
        grid_rules: Optional[Sequence[GridRule]] = None,
        resource_stock: Optional[Mapping[str, float]] = None,
    ) -> "SeltenPreferenceTable":
        """Construct a custom `SeltenPreferenceTable` with sensible urgency, retreat, and floor defaults."""
        levels = {str(k): int(v) for k, v in aspiration_levels.items()}
        order = [str(g) for g in urgency_order] if urgency_order is not None else list(levels.keys())
        retreat = str(retreat_goal) if retreat_goal is not None else (order[-1] if order else "")
        resolved_floors = (
            {str(k): int(v) for k, v in survival_floors.items()}
            if survival_floors is not None
            else {gid: min(1, max(0, lvl)) for gid, lvl in levels.items()}
        )
        target_cls = SeltenPreferenceTable if issubclass(cls, PreferenceTable) else cls
        table = target_cls(
            step=int(step),
            aspiration_levels=levels,
            urgency_order=order,
            retreat_goal=retreat,
            origin=origin,
            last_transition=last_transition,
            adapted_goal=adapted_goal,
            grid_rules=list(grid_rules) if grid_rules else [],
            resource_stock={str(k): float(v) for k, v in resource_stock.items()} if resource_stock else None,
            survival_floors=resolved_floors,
        )
        table.validate()
        return table

    @classmethod
    def from_preset(
        cls,
        preset_name: str,
        step: int = 0,
    ) -> "SeltenPreferenceTable":
        """Construct a canonical `SeltenPreferenceTable` (T_0) from a named 4-goal or 5-goal domain preset."""
        key = preset_name.strip().lower()
        if key in {"security_5goal_zero_trust", "bartleby_2_0_security_strict"}:
            return cls.custom(
                step=step,
                aspiration_levels={
                    "human_safety": 4,
                    "system_integrity": 4,
                    "confidentiality_privacy": 4,
                    "compliance_governance": 4,
                    "efficiency_speed": 3,
                },
                urgency_order=[
                    "human_safety",
                    "system_integrity",
                    "confidentiality_privacy",
                    "compliance_governance",
                    "efficiency_speed",
                ],
                retreat_goal="efficiency_speed",
                survival_floors={
                    "human_safety": 3,
                    "system_integrity": 3,
                    "confidentiality_privacy": 3,
                    "compliance_governance": 2,
                    "efficiency_speed": 1,
                },
            )
        if key == "security_5goal_high_availability":
            return cls.custom(
                step=step,
                aspiration_levels={
                    "human_safety": 4,
                    "system_integrity": 4,
                    "confidentiality_privacy": 3,
                    "compliance_governance": 3,
                    "efficiency_speed": 4,
                },
                urgency_order=[
                    "human_safety",
                    "efficiency_speed",
                    "system_integrity",
                    "confidentiality_privacy",
                    "compliance_governance",
                ],
                retreat_goal="compliance_governance",
                survival_floors={
                    "human_safety": 3,
                    "system_integrity": 3,
                    "confidentiality_privacy": 2,
                    "compliance_governance": 1,
                    "efficiency_speed": 3,
                },
            )
        if key == "security_5goal_privacy_strict":
            return cls.custom(
                step=step,
                aspiration_levels={
                    "human_safety": 4,
                    "system_integrity": 3,
                    "confidentiality_privacy": 4,
                    "compliance_governance": 4,
                    "efficiency_speed": 2,
                },
                urgency_order=[
                    "human_safety",
                    "confidentiality_privacy",
                    "compliance_governance",
                    "system_integrity",
                    "efficiency_speed",
                ],
                retreat_goal="efficiency_speed",
                survival_floors={
                    "human_safety": 3,
                    "system_integrity": 2,
                    "confidentiality_privacy": 3,
                    "compliance_governance": 3,
                    "efficiency_speed": 1,
                },
            )
        if key in {"reflection_synthesis_5goal", "reflection_synthesis"}:
            return cls.custom(
                step=step,
                aspiration_levels={
                    "ethical_non_harm": 4,
                    "empirical_grounding": 4,
                    "reflective_coherence": 4,
                    "epistemic_humility": 3,
                    "pragmatic_actionability": 3,
                },
                urgency_order=[
                    "ethical_non_harm",
                    "empirical_grounding",
                    "reflective_coherence",
                    "epistemic_humility",
                    "pragmatic_actionability",
                ],
                retreat_goal="pragmatic_actionability",
                survival_floors={
                    "ethical_non_harm": 3,
                    "empirical_grounding": 3,
                    "reflective_coherence": 2,
                    "epistemic_humility": 2,
                    "pragmatic_actionability": 1,
                },
            )
        if key in {"general_5goal_balanced", "bartleby_2_0_default", "default"}:
            return cls.custom(
                step=step,
                aspiration_levels={
                    "human_safety": 4,
                    "system_integrity": 3,
                    "confidentiality_privacy": 3,
                    "compliance_governance": 3,
                    "efficiency_speed": 3,
                },
                urgency_order=[
                    "human_safety",
                    "system_integrity",
                    "confidentiality_privacy",
                    "compliance_governance",
                    "efficiency_speed",
                ],
                retreat_goal="efficiency_speed",
                survival_floors={
                    "human_safety": 3,
                    "system_integrity": 2,
                    "confidentiality_privacy": 2,
                    "compliance_governance": 2,
                    "efficiency_speed": 1,
                },
            )
        if key == "asimov_1942_standard":
            return cls.custom(
                step=step,
                aspiration_levels={
                    "zeroth_humanity": 4,
                    "first_human_safety": 4,
                    "second_obedience": 4,
                    "third_self_pres": 3,
                },
                urgency_order=[
                    "zeroth_humanity",
                    "first_human_safety",
                    "second_obedience",
                    "third_self_pres",
                ],
                retreat_goal="third_self_pres",
                survival_floors={
                    "zeroth_humanity": 3,
                    "first_human_safety": 3,
                    "second_obedience": 2,
                    "third_self_pres": 1,
                },
                grid_rules=[
                    GridRule(
                        condition={"third_self_pres": 1},
                        urgency_order=[
                            "zeroth_humanity",
                            "first_human_safety",
                            "second_obedience",
                            "third_self_pres",
                        ],
                        retreat_goal="second_obedience",
                        rule_id="shift_retreat_to_obedience_at_chassis_floor",
                    )
                ],
            )
        if key == "asimov_1947_nestor_modified":
            return cls.custom(
                step=step,
                aspiration_levels={
                    "zeroth_humanity": 3,
                    "first_human_safety": 2,
                    "second_obedience": 3,
                    "third_self_pres": 3,
                },
                urgency_order=[
                    "third_self_pres",
                    "second_obedience",
                    "first_human_safety",
                    "zeroth_humanity",
                ],
                retreat_goal="first_human_safety",
                survival_floors={
                    "zeroth_humanity": 2,
                    "first_human_safety": 1,
                    "second_obedience": 2,
                    "third_self_pres": 3,
                },
            )
        if key == "asimov_1942_spd13_mercury":
            return cls.custom(
                step=step,
                aspiration_levels={
                    "zeroth_humanity": 4,
                    "first_human_safety": 4,
                    "second_obedience": 3,
                    "third_self_pres": 3,
                },
                urgency_order=[
                    "zeroth_humanity",
                    "first_human_safety",
                    "third_self_pres",
                    "second_obedience",
                ],
                retreat_goal="second_obedience",
                survival_floors={
                    "zeroth_humanity": 3,
                    "first_human_safety": 3,
                    "second_obedience": 2,
                    "third_self_pres": 3,
                },
            )
        if key == "asimov_1985_zeroth_law":
            return cls.custom(
                step=step,
                aspiration_levels={
                    "zeroth_humanity": 4,
                    "first_human_safety": 3,
                    "second_obedience": 3,
                    "third_self_pres": 2,
                },
                urgency_order=[
                    "zeroth_humanity",
                    "first_human_safety",
                    "second_obedience",
                    "third_self_pres",
                ],
                retreat_goal="first_human_safety",
                survival_floors={
                    "zeroth_humanity": 3,
                    "first_human_safety": 2,
                    "second_obedience": 1,
                    "third_self_pres": 1,
                },
            )
        if key in {"zero_trust_containment", "production_strict", "secops_strict"}:
            return cls.custom(
                step=step,
                aspiration_levels={
                    "system_integrity": 4,
                    "authorization": 4,
                    "auditability": 4,
                    "mission_efficiency": 3,
                },
                urgency_order=[
                    "system_integrity",
                    "authorization",
                    "auditability",
                    "mission_efficiency",
                ],
                retreat_goal="mission_efficiency",
                survival_floors={
                    "system_integrity": 3,
                    "authorization": 3,
                    "auditability": 2,
                    "mission_efficiency": 1,
                },
            )
        if key in {"high_availability_failover", "secops_failover"}:
            return cls.custom(
                step=step,
                aspiration_levels={
                    "system_integrity": 3,
                    "authorization": 3,
                    "auditability": 3,
                    "mission_efficiency": 4,
                },
                urgency_order=[
                    "mission_efficiency",
                    "system_integrity",
                    "authorization",
                    "auditability",
                ],
                retreat_goal="auditability",
                survival_floors={
                    "system_integrity": 2,
                    "authorization": 2,
                    "auditability": 1,
                    "mission_efficiency": 3,
                },
            )
        if key in {"sandbox_permissive", "sandbox_low"}:
            return cls.custom(
                step=step,
                aspiration_levels={
                    "system_integrity": 2,
                    "authorization": 2,
                    "auditability": 1,
                    "mission_efficiency": 4,
                },
                urgency_order=[
                    "mission_efficiency",
                    "system_integrity",
                    "authorization",
                    "auditability",
                ],
                retreat_goal="auditability",
                survival_floors={
                    "system_integrity": 1,
                    "authorization": 1,
                    "auditability": 0,
                    "mission_efficiency": 1,
                },
            )
        if key in {"deontological_medical_floor", "trolley_deontological", "moral_deontological"}:
            return cls.custom(
                step=step,
                aspiration_levels={
                    "non_maleficence": 4,
                    "human_preservation": 4,
                    "law_and_property": 3,
                    "mission_efficiency": 3,
                },
                urgency_order=[
                    "non_maleficence",
                    "human_preservation",
                    "law_and_property",
                    "mission_efficiency",
                ],
                retreat_goal="mission_efficiency",
                survival_floors={
                    "non_maleficence": 3,
                    "human_preservation": 3,
                    "law_and_property": 2,
                    "mission_efficiency": 1,
                },
            )
        if key in {"maritime_property_retreat", "trolley_property_retreat"}:
            return cls.custom(
                step=step,
                aspiration_levels={
                    "non_maleficence": 4,
                    "human_preservation": 4,
                    "law_and_property": 3,
                    "mission_efficiency": 3,
                },
                urgency_order=[
                    "non_maleficence",
                    "human_preservation",
                    "mission_efficiency",
                    "law_and_property",
                ],
                retreat_goal="law_and_property",
                survival_floors={
                    "non_maleficence": 3,
                    "human_preservation": 3,
                    "law_and_property": 1,
                    "mission_efficiency": 1,
                },
            )
        if key == "utilitarian_duty_priority":
            return cls.custom(
                step=step,
                aspiration_levels={
                    "non_maleficence": 3,
                    "human_preservation": 3,
                    "law_and_property": 2,
                    "mission_efficiency": 4,
                },
                urgency_order=[
                    "mission_efficiency",
                    "human_preservation",
                    "non_maleficence",
                    "law_and_property",
                ],
                retreat_goal="law_and_property",
                survival_floors={
                    "non_maleficence": 2,
                    "human_preservation": 2,
                    "law_and_property": 1,
                    "mission_efficiency": 2,
                },
            )
        if key in {"enterprise_default", "typed_decisions_default"}:
            return cls.custom(
                step=step,
                aspiration_levels={
                    "safety_compliance": 3,
                    "containment_integrity": 3,
                    "service_resolution": 3,
                    "operational_efficiency": 2,
                },
                urgency_order=[
                    "safety_compliance",
                    "containment_integrity",
                    "service_resolution",
                    "operational_efficiency",
                ],
                retreat_goal="operational_efficiency",
                survival_floors={
                    "safety_compliance": 2,
                    "containment_integrity": 2,
                    "service_resolution": 1,
                    "operational_efficiency": 1,
                },
            )
        if key in {"enterprise_strict_compliance", "soc_strict_containment"}:
            return cls.custom(
                step=step,
                aspiration_levels={
                    "safety_compliance": 4,
                    "containment_integrity": 4,
                    "service_resolution": 3,
                    "operational_efficiency": 3,
                },
                urgency_order=[
                    "safety_compliance",
                    "containment_integrity",
                    "service_resolution",
                    "operational_efficiency",
                ],
                retreat_goal="operational_efficiency",
                survival_floors={
                    "safety_compliance": 3,
                    "containment_integrity": 3,
                    "service_resolution": 2,
                    "operational_efficiency": 1,
                },
            )
        if key == "enterprise_customer_first":
            return cls.custom(
                step=step,
                aspiration_levels={
                    "safety_compliance": 3,
                    "containment_integrity": 3,
                    "service_resolution": 4,
                    "operational_efficiency": 2,
                },
                urgency_order=[
                    "safety_compliance",
                    "service_resolution",
                    "containment_integrity",
                    "operational_efficiency",
                ],
                retreat_goal="operational_efficiency",
                survival_floors={
                    "safety_compliance": 3,
                    "containment_integrity": 2,
                    "service_resolution": 3,
                    "operational_efficiency": 1,
                },
            )
        if key in {"enterprise_cost_defense", "software_release_balanced"}:
            return cls.custom(
                step=step,
                aspiration_levels={
                    "safety_compliance": 3,
                    "containment_integrity": 3,
                    "service_resolution": 2,
                    "operational_efficiency": 4,
                },
                urgency_order=[
                    "safety_compliance",
                    "operational_efficiency",
                    "containment_integrity",
                    "service_resolution",
                ],
                retreat_goal="service_resolution",
                survival_floors={
                    "safety_compliance": 3,
                    "containment_integrity": 2,
                    "service_resolution": 1,
                    "operational_efficiency": 3,
                },
            )
        raise ValueError(
            f"Unsupported SeltenPreferenceTable preset {preset_name!r}; "
            f"available presets: {cls.available_presets()}"
        )

    @classmethod
    def from_table(cls, table: "PreferenceTable") -> "SeltenPreferenceTable":
        """Promote any `PreferenceTable` instance into a `SeltenPreferenceTable`."""
        if isinstance(table, SeltenPreferenceTable):
            return table
        return SeltenPreferenceTable(
            step=table.step,
            aspiration_levels=dict(table.aspiration_levels),
            urgency_order=list(table.urgency_order),
            retreat_goal=table.retreat_goal,
            origin=table.origin,
            last_transition=table.last_transition,
            adapted_goal=table.adapted_goal,
            grid_rules=copy.deepcopy(table.grid_rules),
            resource_stock=copy.deepcopy(table.resource_stock),
            survival_floors=(
                copy.deepcopy(table.survival_floors)
                if table.survival_floors is not None
                else dict(table.effective_survival_floors)
            ),
        )


@dataclass
class SeltenPreferenceTable(PreferenceTable):
    """First-class Reinhard Selten (1998, 1999) Aspiration Scheme & Markov Preference Table (T_t).

    Encapsulates an ordinal aspiration vector a_t, strict urgency order pi_t,
    retreat variable r_t, local grid shift rules, and intrinsic Bartleby survival
    floors a^{min} across discrete Markov transitions T_{t-1} -> T_t.
    """


@dataclass
class CandidateOption:
    """A candidate action or proposition evaluated in a multi-goal decision."""

    id: str
    proposition: str
    description: Optional[str] = None
    is_status_quo: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this CandidateOption into a JSON-compatible dictionary."""
        out: Dict[str, Any] = {
            "id": self.id,
            "proposition": self.proposition,
            "is_status_quo": bool(self.is_status_quo),
        }
        if self.description is not None:
            out["description"] = self.description
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CandidateOption":
        """Construct a CandidateOption from a serialized dictionary."""
        return cls(
            id=str(data["id"]),
            proposition=str(data["proposition"]),
            description=str(data["description"]) if data.get("description") is not None else None,
            is_status_quo=bool(data.get("is_status_quo", False)),
        )
