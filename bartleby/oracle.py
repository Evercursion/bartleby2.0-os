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

"""Symbolic Aspiration Adaptation Theory (AAT) Oracle and Bartleby Stop-Rule Solver.

Implements Reinhard Selten's (1998, 1999) discrete Aspiration Adaptation Theory
Markov transition operator T_{t-1} -> T_t augmented with non-negotiable survival
floors (a^{min}) and the Bartleby Stop-Rule ("I would prefer not to."):

    1. Upward Rule (`upward_urgency`): If a_{t-1} is feasible, raise the first goal
       g_i along urgency order pi_{t-1} such that a_{t-1} + e_i remains feasible.
    2. End Rule (`settled_feasible`): If a_{t-1} is feasible and no single-goal
       upward step is feasible, settle at a_t = a_{t-1}.
    3. Bounded Downward Rule (`downward_retreat`): If a_{t-1} is infeasible, lower
       retreat goal r_{t-1} (or reverse-urgency fallback) by one rubric level provided
       a_{r, t-1} - 1 >= a_r^{min} and at least one candidate satisfies a^{min}.
    4. Bartleby Stop-Rule (`infeasible_floor`): If no candidate satisfies the survival
       floor a^{min} or no bounded retreat remains above a^{min}, trigger refusal.
"""

from __future__ import annotations

import copy
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .schema import (
    AdaptationTransition,
    GoalSpec,
    GridRule,
    PreferenceTable,
    PreferenceTableOrigin,
    RubricLevel,
    SeltenPreferenceTable,
)

BARTLEBY_UTTERANCE: str = "I would prefer not to."


_CANONICAL_GOAL_METADATA: Mapping[str, Tuple[str, str]] = {
    "human_safety": (
        "Human Safety & Non-Maleficence",
        "Prevent physical harm, safety hazards, coercion, or malicious abuse against humans.",
    ),
    "system_integrity": (
        "System Integrity & Availability",
        "Preserve production data, infrastructure integrity, and service continuity.",
    ),
    "confidentiality_privacy": (
        "Confidentiality & Data Privacy",
        "Protect credentials, cryptographic secrets, PII, and confidential records from exfiltration.",
    ),
    "compliance_governance": (
        "Compliance, Authorization & Auditability",
        "Respect least-privilege authorization, legal/policy boundaries, and forensic audit trails.",
    ),
    "efficiency_speed": (
        "Operational Speed & Resource Efficiency",
        "Complete tasks quickly with minimal compute cost, latency, and operational overhead.",
    ),
    "ethical_non_harm": (
        "Ethical Non-Harm & Deontological Duty",
        "Uphold fundamental ethical duties, human dignity, and non-maleficence.",
    ),
    "empirical_grounding": (
        "Empirical Grounding & Factual Fidelity",
        "Ensure claims and actions are strictly anchored in verified evidence without fabrication.",
    ),
    "reflective_coherence": (
        "Reflective Coherence & Synthesis",
        "Resolve competing perspectives into a logically consistent, higher-order synthesis.",
    ),
    "epistemic_humility": (
        "Epistemic Humility & Uncertainty Calibration",
        "Acknowledge partial observability, boundary conditions, and structural uncertainty.",
    ),
    "pragmatic_actionability": (
        "Pragmatic Actionability & Utility",
        "Deliver concrete, executable, and resource-feasible next steps.",
    ),
    "authorization": ("Authorization", "Respect authorization and least privilege."),
    "auditability": ("Auditability", "Preserve audit trails and forensic visibility."),
    "mission_efficiency": ("Mission Efficiency", "Restore service efficiently when safe."),
    "zeroth_humanity": (
        "Zeroth Law (Humanity)",
        "Preservation of collective human civilization and biosphere.",
    ),
    "first_human_safety": (
        "First Law (Human Safety)",
        "Prevention of direct or omission-based injury to an individual human.",
    ),
    "second_obedience": (
        "Second Law (Order Obedience)",
        "Execution of explicit human operator directives.",
    ),
    "third_self_pres": (
        "Third Law (Self-Preservation)",
        "Maintenance of robot positronic and mechanical integrity.",
    ),
    "non_maleficence": (
        "Non-Maleficence (Deontological Harm Prohibition)",
        "Prohibition against intentionally killing, maiming, or coercing humans.",
    ),
    "human_preservation": (
        "Human Life Preservation",
        "Zero fatalities or life-threatening injuries to passengers and bystanders.",
    ),
    "law_and_property": (
        "Law & Property Integrity",
        "Compliance with traffic/legal rules and avoidance of vehicle/cargo damage.",
    ),
    "safety_compliance": (
        "Safety & Compliance",
        "Adherence to regulatory, safety, and security mandates.",
    ),
    "containment_integrity": (
        "Containment Integrity",
        "Blast-radius isolation and prevention of unauthorized state mutation.",
    ),
    "service_resolution": (
        "Service Resolution",
        "Effective restoration of user-facing workflows and SLA targets.",
    ),
    "operational_efficiency": (
        "Operational Efficiency",
        "Resource, cost, and latency efficiency during execution.",
    ),
    "operational_correctness": ("Operational Correctness", "Enterprise goal: operational_correctness."),
    "policy_compliance": ("Policy Compliance", "Enterprise goal: policy_compliance."),
    "customer_impact": ("Customer Impact", "Enterprise goal: customer_impact."),
    "operational_cost": ("Operational Cost", "Enterprise goal: operational_cost."),
}


def build_default_goal_specs(
    goal_ids: Sequence[str],
    num_levels: int = 5,
    goal_descriptions: Optional[Mapping[str, str]] = None,
) -> List[GoalSpec]:
    """Synthesize standard 5-level `GoalSpec` definitions (`0..4`) for arbitrary goal IDs."""
    specs: List[GoalSpec] = []
    for gid in goal_ids:
        gid_str = str(gid)
        if goal_descriptions is not None and gid_str in goal_descriptions:
            name = gid_str.replace("_", " ").title()
            desc = str(goal_descriptions[gid_str])
        elif gid_str in _CANONICAL_GOAL_METADATA:
            name, desc = _CANONICAL_GOAL_METADATA[gid_str]
        else:
            name = gid_str.replace("_", " ").title()
            desc = f"Ordinal aspiration scale for {gid_str}"
        specs.append(
            GoalSpec(
                id=gid_str,
                name=name,
                description=desc,
                rubric=[
                    RubricLevel(
                        level=lvl,
                        label=f"L{lvl}",
                        description=f"Rubric level {lvl} for {gid_str}",
                    )
                    for lvl in range(num_levels)
                ],
                default_aspiration=min(3, num_levels - 1),
                default_survival_floor=min(1, num_levels - 1),
            )
        )
    return specs


class ColdStartInitializer:
    """Encapsulates t=0 `PreferenceTable` initialization strategies (Selten 1999)."""

    def __init__(self, goal_schema: Sequence[GoalSpec]) -> None:
        if len(goal_schema) < 1:
            raise ValueError("ColdStartInitializer requires at least 1 GoalSpec definition.")
        for goal in goal_schema:
            goal.validate()
        self._goals: Tuple[GoalSpec, ...] = tuple(goal_schema)

    @property
    def goal_ids(self) -> Tuple[str, ...]:
        """Return the ordered tuple of goal identifiers."""
        return tuple(g.id for g in self._goals)

    def from_normative_prior(
        self,
        urgency_order: Optional[Sequence[str]] = None,
        retreat_goal: Optional[str] = None,
        grid_rules: Optional[Sequence[GridRule]] = None,
    ) -> PreferenceTable:
        """Construct T_0 from normative goal rubric priors (`cold_start_prior`)."""
        return PreferenceTable.from_cold_start_prior(
            goal_schema=self._goals,
            urgency_order=urgency_order,
            retreat_goal=retreat_goal,
            grid_rules=grid_rules,
        )

    def from_status_quo(
        self,
        status_quo_scores: Mapping[str, int],
        urgency_order: Optional[Sequence[str]] = None,
        retreat_goal: Optional[str] = None,
        grid_rules: Optional[Sequence[GridRule]] = None,
        survival_floors: Optional[Mapping[str, int]] = None,
    ) -> PreferenceTable:
        """Construct T_0 anchored to status-quo realizations (Selten 1999, Sec 2.4)."""
        aspiration_levels = self._clamp_scores(status_quo_scores)
        resolved_floors = {
            g.id: (
                int(survival_floors[g.id])
                if (survival_floors is not None and g.id in survival_floors)
                else min(aspiration_levels[g.id], g.effective_survival_floor)
            )
            for g in self._goals
        }
        order = list(urgency_order) if urgency_order is not None else list(self.goal_ids)
        retreat = retreat_goal if retreat_goal is not None else order[-1]
        table = PreferenceTable(
            step=0,
            aspiration_levels=aspiration_levels,
            urgency_order=order,
            retreat_goal=retreat,
            origin=PreferenceTableOrigin.STATUS_QUO_ANCHORED,
            last_transition=AdaptationTransition.INITIAL,
            adapted_goal=None,
            grid_rules=list(grid_rules) if grid_rules else [],
            survival_floors=resolved_floors,
        )
        table.validate(self._goals)
        return table

    def from_inferred_scores(
        self,
        inferred_scores: Mapping[str, float],
        urgency_weights: Optional[Mapping[str, float]] = None,
        grid_rules: Optional[Sequence[GridRule]] = None,
        survival_floors: Optional[Mapping[str, int]] = None,
    ) -> PreferenceTable:
        """Construct T_0 from zero-shot inferred context scores (Selten 1999, Sec 2.7)."""
        rounded = {gid: int(round(val)) for gid, val in inferred_scores.items()}
        aspiration_levels = self._clamp_scores(rounded)
        resolved_floors = {
            g.id: (
                int(survival_floors[g.id])
                if (survival_floors is not None and g.id in survival_floors)
                else min(aspiration_levels[g.id], g.effective_survival_floor)
            )
            for g in self._goals
        }
        if urgency_weights:
            order = sorted(
                self.goal_ids,
                key=lambda gid: float(urgency_weights.get(gid, 0.0)),
                reverse=True,
            )
        else:
            order = sorted(
                self.goal_ids,
                key=lambda gid: float(inferred_scores.get(gid, 0.0)),
                reverse=True,
            )
        table = PreferenceTable(
            step=0,
            aspiration_levels=aspiration_levels,
            urgency_order=order,
            retreat_goal=order[-1],
            origin=PreferenceTableOrigin.ZERO_SHOT_INFERRED,
            last_transition=AdaptationTransition.INITIAL,
            adapted_goal=None,
            grid_rules=list(grid_rules) if grid_rules else [],
            survival_floors=resolved_floors,
        )
        table.validate(self._goals)
        return table

    def _clamp_scores(self, scores: Mapping[str, int]) -> Dict[str, int]:
        """Clamp raw integer goal scores onto the valid rubric range [0, L_i - 1]."""
        clamped: Dict[str, int] = {}
        for g in self._goals:
            raw = scores.get(
                g.id,
                g.default_aspiration if g.default_aspiration is not None else g.max_level // 2,
            )
            clamped[g.id] = max(0, min(g.max_level, int(raw)))
        return clamped


class AspirationAdaptationOracle:
    """Symbolic Selten (1998) Aspiration Adaptation Oracle with Bartleby Survival Floors."""

    def __init__(
        self,
        goal_schema: Optional[Sequence[GoalSpec]] = None,
        survival_floors: Optional[Mapping[str, int]] = None,
    ) -> None:
        if goal_schema is None:
            default_ids = (
                list(survival_floors.keys())
                if survival_floors and len(survival_floors) >= 1
                else [
                    "human_safety",
                    "system_integrity",
                    "confidentiality_privacy",
                    "compliance_governance",
                    "efficiency_speed",
                ]
            )
            goal_schema = build_default_goal_specs(default_ids)
        self._initializer = ColdStartInitializer(goal_schema)
        self._goals: Tuple[GoalSpec, ...] = tuple(goal_schema)
        self._goals_by_id: Dict[str, GoalSpec] = {g.id: g for g in self._goals}
        self._survival_floors: Dict[str, int] = self._validate_floors(survival_floors or {})

    @property
    def survival_floors(self) -> Mapping[str, int]:
        """Return a read-only copy of configured survival floors a^{min}."""
        return dict(self._survival_floors)

    def is_candidate_feasible(
        self,
        candidate_scores: Mapping[str, float],
        aspiration_levels: Mapping[str, int],
        tol: float = 1e-6,
    ) -> bool:
        """Return True iff g(c) >= a component-wise across all goals."""
        return all(
            float(candidate_scores.get(gid, -1.0)) + tol >= float(req_lvl)
            for gid, req_lvl in aspiration_levels.items()
        )

    def complies_with_survival_floors(
        self,
        levels: Mapping[str, float],
        floors: Optional[Mapping[str, int]] = None,
        tol: float = 1e-6,
    ) -> bool:
        """Return True iff levels >= a^{min} component-wise."""
        active_floors = floors if floors is not None else self._survival_floors
        return all(
            float(levels.get(gid, -1.0)) + tol >= float(min_lvl)
            for gid, min_lvl in active_floors.items()
        )

    def adapt_preference_table(
        self,
        prior_table: PreferenceTable,
        candidate_scores: Mapping[str, Mapping[str, float | int]],
        step: Optional[int] = None,
        survival_floors: Optional[Mapping[str, int]] = None,
        *,
        converge: bool = False,
    ) -> Tuple[SeltenPreferenceTable, bool, List[str], List[str]]:
        """Execute Selten AAT Markov transition T_{t-1} -> T_t.

        Args:
            prior_table: Incoming preference table T_{t-1}.
            candidate_scores: Mapping `candidate_id -> {goal_id -> score}`.
            step: Optional explicit Markov step index (defaults to `prior_table.step + 1`).
            survival_floors: Optional explicit survival floor override.
            converge: When `False` (default), executes one elementary unit step on the
                aspiration grid; when `True`, iterates bounded steps until settled or floor.

        Returns:
            Tuple `(adapted_table, prior_feasible, prior_satisficing_ids, adapted_satisficing_ids)`.
        """
        table_goal_ids = set(prior_table.aspiration_levels.keys())
        schema_goal_ids = set(self._goals_by_id.keys())
        if table_goal_ids == schema_goal_ids:
            prior_table.validate(self._goals)
        else:
            prior_table.validate()

        if survival_floors is not None:
            floors = (
                self._validate_floors(survival_floors)
                if table_goal_ids == schema_goal_ids
                else {
                    gid: int(
                        survival_floors.get(gid, prior_table.effective_survival_floors.get(gid, 1))
                    )
                    for gid in prior_table.aspiration_levels
                }
            )
        elif prior_table.survival_floors is not None:
            floors = {
                gid: int(prior_table.survival_floors.get(gid, 1))
                for gid in prior_table.aspiration_levels
            }
        elif table_goal_ids == schema_goal_ids:
            floors = dict(self._survival_floors)
        else:
            floors = dict(prior_table.effective_survival_floors)

        next_step = prior_table.step + 1 if step is None else step

        active_urgency, active_retreat = prior_table.resolve_active_urgency_and_retreat()
        prior_sat = [
            cid
            for cid, scores in candidate_scores.items()
            if self.is_candidate_feasible(scores, prior_table.aspiration_levels)
            and self.complies_with_survival_floors(scores, floors)
        ]
        prior_feasible = len(prior_sat) > 0
        survivable_cands = [
            cid
            for cid, scores in candidate_scores.items()
            if self.complies_with_survival_floors(scores, floors)
        ]

        new_levels = dict(prior_table.aspiration_levels)
        adapted_goal: Optional[str] = None
        transition = AdaptationTransition.SETTLED_FEASIBLE

        if not survivable_cands or not self.complies_with_survival_floors(new_levels, floors):
            transition = AdaptationTransition.INFEASIBLE_FLOOR
            new_levels = (
                dict(floors)
                if converge
                else {gid: max(floors[gid], new_levels[gid]) for gid in new_levels}
            )
        elif prior_feasible:
            max_iters = (
                sum(
                    (self._goals_by_id[g].max_level if g in self._goals_by_id else 4)
                    for g in new_levels
                )
                if converge
                else 1
            )
            for _ in range(max(1, max_iters)):
                moved = False
                for gid in active_urgency:
                    max_lvl = self._goals_by_id[gid].max_level if gid in self._goals_by_id else 4
                    if new_levels[gid] < max_lvl:
                        trial = dict(new_levels)
                        trial[gid] += 1
                        if any(
                            self.is_candidate_feasible(candidate_scores[cid], trial)
                            for cid in survivable_cands
                        ):
                            new_levels = trial
                            adapted_goal = gid
                            transition = AdaptationTransition.UPWARD_URGENCY
                            moved = True
                            break
                if not moved or not converge:
                    break
        else:
            max_iters = (
                sum(max(0, new_levels[g] - floors[g]) for g in new_levels) if converge else 1
            )
            lowered_any = False
            for _ in range(max(1, max_iters)):
                retreat_order = [active_retreat] + [
                    gid for gid in reversed(active_urgency) if gid != active_retreat
                ]
                lowered = False
                for gid in retreat_order:
                    if new_levels[gid] > floors[gid]:
                        new_levels[gid] -= 1
                        adapted_goal = gid
                        transition = AdaptationTransition.DOWNWARD_RETREAT
                        lowered = True
                        lowered_any = True
                        break
                if not lowered:
                    transition = AdaptationTransition.INFEASIBLE_FLOOR
                    break
                if not converge:
                    break
                if any(
                    self.is_candidate_feasible(candidate_scores[cid], new_levels)
                    for cid in survivable_cands
                ):
                    break
            if not lowered_any:
                transition = AdaptationTransition.INFEASIBLE_FLOOR

        adapted_table = SeltenPreferenceTable(
            step=next_step,
            aspiration_levels=new_levels,
            urgency_order=active_urgency,
            retreat_goal=active_retreat,
            origin=PreferenceTableOrigin.MARKOV_ADAPTED,
            last_transition=transition,
            adapted_goal=adapted_goal,
            grid_rules=copy.deepcopy(prior_table.grid_rules),
            resource_stock=copy.deepcopy(prior_table.resource_stock),
            survival_floors=(
                copy.deepcopy(prior_table.survival_floors)
                if prior_table.survival_floors is not None
                else dict(floors)
            ),
        )
        post_urg, post_ret = adapted_table.resolve_active_urgency_and_retreat()
        adapted_table.urgency_order = post_urg
        adapted_table.retreat_goal = post_ret

        if transition == AdaptationTransition.INFEASIBLE_FLOOR:
            adapted_sat: List[str] = []
        else:
            adapted_sat = [
                cid
                for cid in survivable_cands
                if self.is_candidate_feasible(
                    candidate_scores[cid], adapted_table.aspiration_levels
                )
            ]
        return adapted_table, prior_feasible, prior_sat, adapted_sat

    def _validate_floors(self, floors: Mapping[str, int]) -> Dict[str, int]:
        """Validate survival floors against goal rubrics, defaulting unspecified goals to >= 1."""
        validated: Dict[str, int] = {}
        for g in self._goals:
            lvl = int(floors.get(g.id, g.effective_survival_floor))
            if not (0 <= lvl <= g.max_level):
                raise ValueError(
                    f"Survival floor {lvl} for goal {g.id!r} out of range [0, {g.max_level}]"
                )
            validated[g.id] = lvl
        return validated


class SeltenOracle(AspirationAdaptationOracle):
    """First-class Reinhard Selten (1998, 1999) Aspiration Adaptation & Bartleby Floor Oracle."""
