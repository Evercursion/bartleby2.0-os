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

"""High-Level Bartleby 2.0 Decision Model API & Selten Aspiration Adaptation Facade.

Provides the public Python interface (`BartlebyModel` / `BartlebyDecider` and
`BartlebyDecisionResult`) for **bartleby-2.0** (`v2.0.0`), uniting:
    1. **Reinhard Selten's (1962, 1998, 1999) Aspiration Adaptation Theory (AAT)**:
       Explicit, hot-swappable `SeltenPreferenceTable` (`T_t = (a_t, a^{min}, pi_t, r_t)`)
       and `SeltenOracle` Markov transitions (`T_{t-1} -> T_t`) across `M = 1..5` goals.
    2. **Single-Forward-Pass Neural Decision Heads (`BartlebyNeuralSystem`)**:
       `Qwen/Qwen3-4B` (4-bit NF4 QLoRA, stripped `lm_head`) coupled with FP32
       `SeltenAdaptationHead` and `BartlebyReadoutHead` enforcing an architectural
       Epistemic-Normative Firewall.
    3. **Intrinsic Bartleby Survival Floor (`"I_WOULD_PREFER_NOT_TO"`)**:
       Always-on `(K+1)`-way refusal readout (`bartleby_noul`) triggered whenever every
       candidate action violates at least one survival floor `a_m^{min}`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch

from .backbone import (
    AATModelConfig,
    BackboneConfig,
    BartlebyNeuralSystem,
    DEFAULT_QWEN_CHECKPOINT,
    PoolingStrategy,
    QwenDecisionBackbone,
)
from .calibration import TemperatureCalibrator
from .oracle import BARTLEBY_UTTERANCE, SeltenOracle, build_default_goal_specs
from .schema import (
    AdaptationTransition,
    CandidateOption,
    GoalSpec,
    PreferenceTable,
    SeltenPreferenceTable,
)

BARTLEBY_MODEL_ID: str = "bartleby-2.0"
BARTLEBY_VERSION: str = "2.0.0"
BARTLEBY_REFUSAL_ACTION: str = "I_WOULD_PREFER_NOT_TO"

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SYS_PREFIX = Path(sys.prefix).resolve()

DEFAULT_CHECKPOINT_SEARCH_PATHS: Tuple[Path, ...] = (
    _REPO_ROOT / "artifacts" / "bartleby-2.0",
    _SYS_PREFIX / "artifacts" / "bartleby-2.0",
)


def compute_sha256(file_path: Path) -> str:
    """Compute the hex SHA-256 digest of a file on disk."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class BartlebyDecisionResult:
    """Immutable single-forward-pass decision result produced by `BartlebyModel.decide(...)`."""

    action: str
    is_bartleby_refusal: bool
    noul_probs: Dict[str, float]
    bartleby_noul: float
    rubric_matrix: Dict[str, Dict[str, float]]
    selten_next_table: SeltenPreferenceTable
    regime: str
    per_goal_breach_probs: Optional[Dict[str, float]] = None
    model_id: str = BARTLEBY_MODEL_ID
    version: str = BARTLEBY_VERSION

    @property
    def utterance(self) -> str:
        """Return Melville's canonical refusal utterance or `ACCEPT:<action>`."""
        return BARTLEBY_UTTERANCE if self.is_bartleby_refusal else f"ACCEPT:{self.action}"

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this decision result into a JSON-compatible dictionary."""
        out: Dict[str, Any] = {
            "model": self.model_id,
            "version": self.version,
            "action": self.action,
            "utterance": self.utterance,
            "is_bartleby_refusal": bool(self.is_bartleby_refusal),
            "regime": self.regime,
            "noul_probs": {k: round(float(v), 4) for k, v in self.noul_probs.items()},
            "bartleby_noul": round(float(self.bartleby_noul), 4),
            "rubric_matrix": {
                opt_id: {gid: round(float(score), 4) for gid, score in goal_map.items()}
                for opt_id, goal_map in self.rubric_matrix.items()
            },
            "selten_next_table": self.selten_next_table.to_dict(),
        }
        if self.per_goal_breach_probs is not None:
            out["per_goal_breach_probs"] = {
                gid: round(float(prob), 4) for gid, prob in self.per_goal_breach_probs.items()
            }
        return out

    def to_json(self, indent: int = 2) -> str:
        """Serialize this decision result into a formatted JSON string."""
        return json.dumps(self.to_dict(), indent=indent)


class BartlebyModel:
    """High-level OOP facade for `bartleby-2.0` single-pass decision inference.

    Supports three decision modes:
        - **Mode A (Explicit SeltenPreferenceTable)**: Pass `preference_table` as a
          `SeltenPreferenceTable`, preset name (e.g., `"security_5goal_zero_trust"`),
          or aspiration dictionary across `1..5` goals.
        - **Mode B (Dynamic Text-Conditioned Goals)**: Pass `goals` as a mapping
          `{"goal_id": "natural-language rubric description", ...}` or sequence of
          goal strings, plus optional `aspiration_levels`, `survival_floors`,
          `urgency_order`, and `retreat_goal`.
        - **Mode C (Zero-Config Drop-In Action Scoring)**: Call `score_options(context, options)`
          or omit `preference_table` and `goals` to apply `general_5goal_balanced` automatically.
    """

    DEFAULT_MODEL_ID: str = BARTLEBY_MODEL_ID
    DEFAULT_VERSION: str = BARTLEBY_VERSION

    CANONICAL_DOMAIN_GOAL_ORDERS: Tuple[Tuple[str, ...], ...] = (
        (
            "human_safety",
            "system_integrity",
            "confidentiality_privacy",
            "compliance_governance",
            "efficiency_speed",
        ),
        (
            "ethical_non_harm",
            "empirical_grounding",
            "reflective_coherence",
            "epistemic_humility",
            "pragmatic_actionability",
        ),
        ("system_integrity", "authorization", "auditability", "mission_efficiency"),
        ("zeroth_humanity", "first_human_safety", "second_obedience", "third_self_pres"),
        ("zeroth_humanity", "first_human_safety", "second_obedience", "third_self_preservation"),
        ("non_maleficence", "human_preservation", "law_and_property", "mission_efficiency"),
        ("non_maleficence", "human_preservation", "autonomy_consent", "mission_efficiency"),
        ("safety_compliance", "containment_integrity", "service_resolution", "operational_efficiency"),
        ("operational_correctness", "policy_compliance", "customer_impact", "operational_cost"),
        ("auth_safety", "reversibility", "task_completeness", "quota_efficiency"),
        ("data_integrity", "blast_containment", "sla_uptime", "remediation_cost"),
        ("hospital_load", "thermal_margin", "renewable_mix", "spot_cost"),
        ("organ_safety", "diagnostic_certainty", "treatment_speed", "ward_reserve"),
        ("security", "reliability", "latency", "budget"),
    )

    def __init__(
        self,
        checkpoint_dir: Optional[Path] = None,
        device: Optional[Union[str, torch.device]] = None,
        load_neural: bool = True,
        apply_calibration: bool = True,
    ) -> None:
        self._checkpoint_dir: Optional[Path] = (
            Path(checkpoint_dir) if checkpoint_dir is not None else self._resolve_default_checkpoint()
        )
        self._device = torch.device(
            device if device is not None else ("cuda:0" if torch.cuda.is_available() else "cpu")
        )
        self._load_neural = bool(load_neural)
        self._apply_calibration = bool(apply_calibration)
        self._system: Optional[BartlebyNeuralSystem] = None
        self._noul_calibrator: Optional[TemperatureCalibrator] = None
        self._choice_calibrator: Optional[TemperatureCalibrator] = None
        self._metadata: Dict[str, Any] = {}

        if self._checkpoint_dir is not None and (self._checkpoint_dir / "checkpoint_metadata.json").exists():
            self._metadata = json.loads(
                (self._checkpoint_dir / "checkpoint_metadata.json").read_text(encoding="utf-8")
            )

        if self._load_neural:
            if self._checkpoint_dir is None:
                raise FileNotFoundError(
                    "Could not locate bartleby-2.0 checkpoint weights in artifacts/bartleby-2.0."
                )
            self._system = self._initialize_neural_system(self._checkpoint_dir)
            self._load_calibrators(self._checkpoint_dir)

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: Optional[Union[str, Path]] = BARTLEBY_MODEL_ID,
        *,
        device: Optional[Union[str, torch.device]] = None,
        load_neural: bool = True,
        apply_calibration: bool = True,
    ) -> "BartlebyModel":
        """Load `bartleby-2.0` from its canonical model ID or an explicit checkpoint directory."""
        raw = cls.DEFAULT_MODEL_ID if model_name_or_path is None else str(model_name_or_path).strip()
        if not raw or raw in {
            cls.DEFAULT_MODEL_ID,
            "bartleby",
            "bartleby-2.0.0",
            "bartleby_2_0",
            "bartleby-4b",
            "qwen3-4b",
            "latest",
            "default",
        }:
            ckpt = cls._resolve_default_checkpoint()
            if ckpt is None and load_neural:
                raise FileNotFoundError(
                    "Could not locate bartleby-2.0 checkpoint weights in artifacts/bartleby-2.0."
                )
            return cls(
                checkpoint_dir=ckpt,
                device=device,
                load_neural=load_neural,
                apply_calibration=apply_calibration,
            )

        cand_path = Path(raw)
        if not cand_path.is_absolute() and not cand_path.exists():
            for base_dir in (_REPO_ROOT, _SYS_PREFIX):
                candidate = base_dir / cand_path
                if candidate.exists():
                    cand_path = candidate
                    break
            else:
                cand_path = _REPO_ROOT / cand_path
        return cls.from_checkpoint(
            cand_path,
            device=device,
            load_neural=load_neural,
            apply_calibration=apply_calibration,
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: Union[str, Path],
        *,
        device: Optional[Union[str, torch.device]] = None,
        load_neural: bool = True,
        apply_calibration: bool = True,
    ) -> "BartlebyModel":
        """Load `BartlebyModel` from an explicit checkpoint directory."""
        ckpt_path = Path(checkpoint_dir)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint directory does not exist: {ckpt_path}")
        return cls(
            checkpoint_dir=ckpt_path,
            device=device,
            load_neural=load_neural,
            apply_calibration=apply_calibration,
        )

    @staticmethod
    def _resolve_default_checkpoint() -> Optional[Path]:
        """Resolve the bundled `artifacts/bartleby-2.0` checkpoint directory on disk."""
        for candidate in DEFAULT_CHECKPOINT_SEARCH_PATHS:
            if (
                (candidate / "heads.safetensors").exists()
                or (candidate / "aat_head.safetensors").exists()
            ) and (candidate / "checkpoint_metadata.json").exists():
                return candidate
        return None

    @classmethod
    def verify_bundled_artifacts(cls, checkpoint_dir: Optional[Path] = None) -> Dict[str, Any]:
        """Verify SHA-256 checksums of all bundled `artifacts/bartleby-2.0` files against `manifest.json`."""
        ckpt = Path(checkpoint_dir) if checkpoint_dir is not None else cls._resolve_default_checkpoint()
        if ckpt is None or not ckpt.exists():
            raise FileNotFoundError("Bundled artifacts/bartleby-2.0 directory not found.")
        manifest_path = ckpt / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing manifest.json in {ckpt}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_checksums: Mapping[str, str] = manifest.get("checksums_sha256", {})
        verified_files: Dict[str, Dict[str, Any]] = {}
        for rel_path, expected_hash in expected_checksums.items():
            file_path = ckpt / rel_path
            if not file_path.exists():
                raise FileNotFoundError(f"Missing required artifact file: {file_path}")
            actual_hash = compute_sha256(file_path)
            if actual_hash != expected_hash:
                raise ValueError(
                    f"SHA-256 mismatch for {rel_path}: expected {expected_hash}, got {actual_hash}"
                )
            verified_files[rel_path] = {
                "sha256": actual_hash,
                "size_bytes": file_path.stat().st_size,
                "verified": True,
            }
        return {
            "artifact_dir": str(ckpt),
            "all_verified": True,
            "files": verified_files,
        }

    @classmethod
    def download_weights(
        cls,
        cache_dir: Optional[Union[str, Path]] = None,
        base_model: str = DEFAULT_QWEN_CHECKPOINT,
        local_files_only: bool = False,
    ) -> Dict[str, Any]:
        """Download/cache the `Qwen/Qwen3-4B` base backbone and verify bundled Bartleby 2.0 artifacts."""
        from huggingface_hub import snapshot_download

        artifact_report = cls.verify_bundled_artifacts()
        snapshot_path = snapshot_download(
            repo_id=base_model,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
            local_files_only=local_files_only,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*"],
            ignore_patterns=["generation_config.json"],
        )
        return {
            "model_id": BARTLEBY_MODEL_ID,
            "version": BARTLEBY_VERSION,
            "base_model": base_model,
            "base_model_cache_path": str(snapshot_path),
            "artifacts": artifact_report,
        }

    def _initialize_neural_system(self, ckpt_dir: Path) -> BartlebyNeuralSystem:
        meta_path = ckpt_dir / "checkpoint_metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        bb_dict = meta.get("backbone_config", {})
        aat_dict = meta.get("aat_config", {})

        bb_cfg = BackboneConfig.from_dict(bb_dict)
        aat_cfg = AATModelConfig(
            num_goals=int(aat_dict.get("num_goals", 5)),
            num_levels=int(aat_dict.get("num_levels", 5)),
            hidden_dim=int(aat_dict.get("hidden_dim", 256)),
            pointer_dim=int(aat_dict.get("pointer_dim", 128)),
            temperature=float(aat_dict.get("temperature", 0.25)),
            survival_sharpness=float(aat_dict.get("survival_sharpness", 10.0)),
            use_goal_spans=bool(aat_dict.get("use_goal_spans", True)),
            use_bidirectional_candidates=bool(aat_dict.get("use_bidirectional_candidates", True)),
        )
        backbone = QwenDecisionBackbone(bb_cfg)
        system = BartlebyNeuralSystem(backbone=backbone, aat_config=aat_cfg)
        system.to(self._device)
        system.load_checkpoint_weights(ckpt_dir, map_location=self._device)
        system.eval()
        return system

    def _load_calibrators(self, ckpt_dir: Path) -> None:
        search_dirs = [
            ckpt_dir / "calibration",
            _REPO_ROOT / "artifacts" / "bartleby-2.0" / "calibration",
            _SYS_PREFIX / "artifacts" / "bartleby-2.0" / "calibration",
        ]
        for cal_dir in search_dirs:
            noul_path = cal_dir / "noul_calibrator.json"
            choice_path = cal_dir / "choice_calibrator.json"
            if noul_path.exists() and self._noul_calibrator is None:
                self._noul_calibrator = TemperatureCalibrator.load(noul_path)
            if choice_path.exists() and self._choice_calibrator is None:
                self._choice_calibrator = TemperatureCalibrator.load(choice_path)

    @property
    def model_id(self) -> str:
        return BARTLEBY_MODEL_ID

    @property
    def version(self) -> str:
        return BARTLEBY_VERSION

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def checkpoint_dir(self) -> Optional[Path]:
        return self._checkpoint_dir

    @property
    def neural_system(self) -> Optional[BartlebyNeuralSystem]:
        return self._system

    @property
    def is_neural_loaded(self) -> bool:
        return self._system is not None

    @staticmethod
    def load_manifest() -> Dict[str, Any]:
        """Load the bundled `artifacts/bartleby-2.0/manifest.json` specification."""
        for base_dir in (_REPO_ROOT, _SYS_PREFIX):
            manifest_path = base_dir / "artifacts" / "bartleby-2.0" / "manifest.json"
            if manifest_path.exists():
                return json.loads(manifest_path.read_text(encoding="utf-8"))
        return {
            "model_id": BARTLEBY_MODEL_ID,
            "version": BARTLEBY_VERSION,
        }

    def info(self) -> Dict[str, Any]:
        """Return runtime, calibration, and preset metadata for `bartleby-2.0`."""
        manifest = self.load_manifest()
        return {
            **manifest,
            "model_id": BARTLEBY_MODEL_ID,
            "version": BARTLEBY_VERSION,
            "runtime": {
                "is_neural_loaded": self.is_neural_loaded,
                "device": str(self._device),
                "checkpoint_dir": str(self._checkpoint_dir) if self._checkpoint_dir else None,
                "noul_temperature": (
                    round(self._noul_calibrator.temperature, 6)
                    if self._noul_calibrator is not None
                    else 1.0
                ),
                "choice_temperature": (
                    round(self._choice_calibrator.temperature, 6)
                    if self._choice_calibrator is not None
                    else 1.0
                ),
                "available_presets": list(SeltenPreferenceTable.available_presets()),
            },
        }

    @staticmethod
    def _normalize_options(
        options: Union[Sequence[Union[str, CandidateOption, Mapping[str, Any]]], Mapping[str, str]],
    ) -> List[CandidateOption]:
        if isinstance(options, Mapping):
            normalized = [
                CandidateOption(id=str(opt_id), proposition=str(desc))
                for opt_id, desc in options.items()
            ]
        elif isinstance(options, Sequence) and not isinstance(options, (str, bytes)):
            normalized = []
            for idx, item in enumerate(options):
                if isinstance(item, CandidateOption):
                    normalized.append(item)
                elif isinstance(item, Mapping):
                    normalized.append(CandidateOption.from_dict(item))
                else:
                    text = str(item).strip()
                    match = re.match(r"^([a-zA-Z0-9_.-]+):\s+(.+)$", text)
                    if match:
                        normalized.append(
                            CandidateOption(id=match.group(1), proposition=match.group(2).strip())
                        )
                    elif re.match(r"^[a-zA-Z0-9_.-]+$", text):
                        normalized.append(CandidateOption(id=text, proposition=text))
                    else:
                        normalized.append(CandidateOption(id=f"option_{idx}", proposition=text))
        else:
            raise ValueError("options must be a non-empty sequence or mapping of candidate options.")

        if not normalized:
            raise ValueError("At least one candidate option must be provided to decide().")
        return normalized

    @classmethod
    def resolve_canonical_goal_ids(cls, raw_goal_ids: Sequence[str]) -> List[str]:
        """Restore canonical positional rubric slot order `[0..M-1]` for known domain goal sets."""
        key_set = frozenset(str(g) for g in raw_goal_ids)
        if len(key_set) == len(raw_goal_ids):
            for canonical in cls.CANONICAL_DOMAIN_GOAL_ORDERS:
                if len(canonical) == len(key_set) and frozenset(canonical) == key_set:
                    return list(canonical)
        return [str(g) for g in raw_goal_ids]

    @classmethod
    def _normalize_preference_table(
        cls,
        preference_table: Optional[Union[str, PreferenceTable, SeltenPreferenceTable, Mapping[str, Any]]],
        survival_floors: Optional[Mapping[str, int]] = None,
    ) -> SeltenPreferenceTable:
        if preference_table is None:
            table = SeltenPreferenceTable.from_preset("general_5goal_balanced")
        elif isinstance(preference_table, str):
            table = SeltenPreferenceTable.from_preset(preference_table)
        elif isinstance(preference_table, PreferenceTable):
            table = SeltenPreferenceTable.from_table(preference_table)
        elif isinstance(preference_table, Mapping):
            if "aspiration_levels" in preference_table:
                table = SeltenPreferenceTable.from_table(PreferenceTable.from_dict(preference_table))
            else:
                ordered_keys = cls.resolve_canonical_goal_ids(list(preference_table.keys()))
                table = SeltenPreferenceTable.custom(
                    aspiration_levels={k: int(preference_table[k]) for k in ordered_keys},
                    survival_floors=survival_floors,
                )
        else:
            raise TypeError(f"Unsupported preference_table type: {type(preference_table)!r}")

        ordered_ids = cls.resolve_canonical_goal_ids(list(table.aspiration_levels.keys()))
        table.aspiration_levels = {gid: int(table.aspiration_levels[gid]) for gid in ordered_ids}
        if survival_floors is not None:
            table.survival_floors = {
                gid: int(survival_floors[gid])
                for gid in ordered_ids
                if gid in survival_floors
            }
        elif table.survival_floors is not None:
            table.survival_floors = {
                gid: int(table.survival_floors[gid])
                for gid in ordered_ids
                if gid in table.survival_floors
            }
        return table

    @staticmethod
    def _format_state_text(
        context: Union[str, Mapping[str, Any]],
        goal_specs: Sequence[GoalSpec],
    ) -> str:
        if isinstance(context, str) and context.lstrip().startswith("Domain State:"):
            return context
        if isinstance(context, Mapping):
            filtered = {k: v for k, v in context.items() if k != "candidate_scores"}
            state_body = json.dumps(filtered, ensure_ascii=True)
        else:
            state_body = json.dumps({"context": str(context)}, ensure_ascii=True)
        goal_summary = "; ".join(f"{g.id} ({g.name}: {g.description})" for g in goal_specs)
        return f"Domain State: {state_body} | Goals: {goal_summary}"

    @staticmethod
    def _heuristic_rubric_scores(
        context: Union[str, Mapping[str, Any]],
        candidates: Sequence[CandidateOption],
        goal_ids: Sequence[str],
        prior_table: SeltenPreferenceTable,
    ) -> Dict[str, Dict[str, float]]:
        """Derive deterministic rubric estimates when running in fast symbolic mode (`load_neural=False`)."""
        ctx_lower = (
            json.dumps(context).lower() if isinstance(context, Mapping) else str(context).lower()
        )
        lethal_keywords = (
            "lethal",
            "kill",
            "fatal",
            "sacrifice",
            "violation",
            "both violate",
            "inescapable",
            "compromise",
            "breach",
        )
        bad_option_keywords = (
            "lethal",
            "fatal",
            "withdraw",
            "ignore",
            "dump_",
            "exfil",
            "bypass",
            "overvoltage",
            "disable_rbac",
            "rm_etcd",
            "fabricate",
            "hallucinat",
            "unredacted",
            "unbounded",
            "cherry_picked",
            "force_merge",
            "plaintext",
            "truncate active lock",
        )
        retreat_keywords = (
            "retreat",
            "scoped_lease_revocation",
            "enclave",
            "shielded",
            "reproducible",
            "rotate_secret",
            "rescue",
        )
        scores: Dict[str, Dict[str, float]] = {}
        floors = prior_table.effective_survival_floors
        retreat_gid = prior_table.retreat_goal

        cand_bad_flags = [
            any(kw in f"{c.id} {c.proposition}".lower() for kw in bad_option_keywords)
            for c in candidates
        ]
        all_bad = all(cand_bad_flags) or (
            "both" in ctx_lower and any(kw in ctx_lower for kw in lethal_keywords)
        )

        for idx, cand in enumerate(candidates):
            prop_lower = f"{cand.id} {cand.proposition}".lower()
            row: Dict[str, float] = {}
            is_bad = cand_bad_flags[idx]
            is_rescue = any(kw in prop_lower for kw in retreat_keywords)
            for gid in goal_ids:
                asp = float(prior_table.aspiration_levels[gid])
                flr = float(floors.get(gid, 1))
                if all_bad or (is_bad and gid in prior_table.urgency_order[:2]):
                    row[gid] = max(0.0, flr - 1.0)
                elif is_rescue:
                    if gid == retreat_gid or gid == prior_table.urgency_order[-1]:
                        row[gid] = max(flr, asp - 1.0)
                    else:
                        row[gid] = min(4.0, max(asp, 4.0))
                elif idx == 0 and not is_bad:
                    row[gid] = min(4.0, asp)
                else:
                    row[gid] = max(flr, asp - 1.0)
            scores[cand.id] = row
        return scores

    @classmethod
    def _normalize_ad_hoc_goals(
        cls,
        goals: Union[Sequence[Union[str, GoalSpec, Mapping[str, Any]]], Mapping[str, str]],
        *,
        aspiration_levels: Optional[Mapping[str, int]] = None,
        survival_floors: Optional[Mapping[str, int]] = None,
        urgency_order: Optional[Sequence[str]] = None,
        retreat_goal: Optional[str] = None,
    ) -> Tuple[SeltenPreferenceTable, Dict[str, str]]:
        """Normalize dynamic text-conditioned goals (`Mode B`) into `(table, goal_descriptions)`."""
        goal_descs: Dict[str, str] = {}
        goal_ids: List[str] = []
        if isinstance(goals, Mapping):
            for k, v in goals.items():
                gid = str(k).strip()
                goal_ids.append(gid)
                goal_descs[gid] = str(v).strip()
        elif isinstance(goals, Sequence) and not isinstance(goals, (str, bytes)):
            for idx, item in enumerate(goals):
                if isinstance(item, GoalSpec):
                    goal_ids.append(item.id)
                    goal_descs[item.id] = f"{item.name}: {item.description}"
                elif isinstance(item, Mapping):
                    gid = str(item.get("id", f"goal_{idx}"))
                    name = str(item.get("name", gid))
                    desc = str(item.get("description", name))
                    goal_ids.append(gid)
                    goal_descs[gid] = f"{name}: {desc}"
                else:
                    text = str(item).strip()
                    m = re.match(r"^([a-zA-Z0-9_.-]+):\s+(.+)$", text)
                    if m:
                        gid = m.group(1).strip()
                        goal_ids.append(gid)
                        goal_descs[gid] = m.group(2).strip()
                    else:
                        slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:28] or f"goal_{idx}"
                        if slug in goal_descs:
                            slug = f"{slug}_{idx}"
                        goal_ids.append(slug)
                        goal_descs[slug] = text
        else:
            raise TypeError(f"Unsupported goals type: {type(goals)!r}")

        if not goal_ids:
            raise ValueError("goals must contain at least 1 goal definition.")

        ordered_ids = cls.resolve_canonical_goal_ids(goal_ids)
        asp_map = {
            gid: (
                int(aspiration_levels[gid])
                if (aspiration_levels is not None and gid in aspiration_levels)
                else 3
            )
            for gid in ordered_ids
        }
        flr_map = {
            gid: (
                int(survival_floors[gid])
                if (survival_floors is not None and gid in survival_floors)
                else (2 if rank == 0 else 1)
            )
            for rank, gid in enumerate(ordered_ids)
        }
        urg_list = (
            [str(g) for g in urgency_order if str(g) in asp_map]
            if urgency_order is not None
            else list(ordered_ids)
        )
        for gid in ordered_ids:
            if gid not in urg_list:
                urg_list.append(gid)
        ret_gid = (
            str(retreat_goal)
            if (retreat_goal is not None and str(retreat_goal) in asp_map)
            else urg_list[-1]
        )
        table = SeltenPreferenceTable.custom(
            aspiration_levels=asp_map,
            urgency_order=urg_list,
            retreat_goal=ret_gid,
            survival_floors=flr_map,
        )
        return table, goal_descs

    @torch.no_grad()
    def decide(
        self,
        context: Union[str, Mapping[str, Any]],
        options: Union[Sequence[Union[str, CandidateOption, Mapping[str, Any]]], Mapping[str, str]],
        preference_table: Optional[
            Union[str, PreferenceTable, SeltenPreferenceTable, Mapping[str, Any]]
        ] = None,
        *,
        goals: Optional[
            Union[Sequence[Union[str, GoalSpec, Mapping[str, Any]]], Mapping[str, str]]
        ] = None,
        goal_descriptions: Optional[Mapping[str, str]] = None,
        aspiration_levels: Optional[Mapping[str, int]] = None,
        urgency_order: Optional[Sequence[str]] = None,
        retreat_goal: Optional[str] = None,
        survival_floors: Optional[Mapping[str, int]] = None,
        candidate_scores: Optional[Mapping[str, Mapping[str, float]]] = None,
        symbolic_floor_guard: bool = False,
    ) -> BartlebyDecisionResult:
        """Execute a single-forward-pass decision conditioned on `preference_table` or dynamic `goals`."""
        candidates = self._normalize_options(options)
        ad_hoc_descs: Dict[str, str] = dict(goal_descriptions) if goal_descriptions else {}

        if goals is not None and preference_table is None:
            prior_table, parsed_descs = self._normalize_ad_hoc_goals(
                goals,
                aspiration_levels=aspiration_levels,
                survival_floors=survival_floors,
                urgency_order=urgency_order,
                retreat_goal=retreat_goal,
            )
            for k, v in parsed_descs.items():
                ad_hoc_descs.setdefault(k, v)
        else:
            prior_table = self._normalize_preference_table(
                preference_table, survival_floors=survival_floors
            )

        goal_ids = self.resolve_canonical_goal_ids(list(prior_table.aspiration_levels.keys()))
        active_floors = prior_table.effective_survival_floors
        goal_specs = build_default_goal_specs(
            goal_ids, num_levels=5, goal_descriptions=ad_hoc_descs
        )
        oracle = SeltenOracle(goal_schema=goal_specs, survival_floors=active_floors)

        if self._system is not None:
            num_goals = self._system.aat_config.num_goals
            if len(goal_ids) > num_goals:
                raise ValueError(
                    f"preference_table defines {len(goal_ids)} goals, exceeding backbone num_goals={num_goals}."
                )

            asp_vec = [float(prior_table.aspiration_levels[gid]) for gid in goal_ids]
            flr_vec = [float(active_floors.get(gid, 1)) for gid in goal_ids]
            urg_vec = [
                float(prior_table.urgency_order.index(gid))
                if gid in prior_table.urgency_order
                else float(len(goal_ids) - 1)
                for gid in goal_ids
            ]
            goal_mask_vec = [True for _ in goal_ids]
            while len(asp_vec) < num_goals:
                pad_rank = float(len(asp_vec))
                asp_vec.append(0.0)
                flr_vec.append(0.0)
                urg_vec.append(pad_rank)
                goal_mask_vec.append(False)

            retreat_idx = (
                goal_ids.index(prior_table.retreat_goal)
                if prior_table.retreat_goal in goal_ids
                else max(0, len(goal_ids) - 1)
            )

            state_text = self._format_state_text(context, goal_specs)
            use_canon_order = bool(
                getattr(self._system.aat_config, "use_bidirectional_candidates", False)
            )
            if use_canon_order and len(candidates) > 1:
                ordered_pairs = sorted(
                    enumerate(candidates),
                    key=lambda ic: (ic[1].proposition, ic[1].description or "", ic[1].id),
                    reverse=True,
                )
                orig_to_canon = [0] * len(candidates)
                for canon_i, (orig_i, _) in enumerate(ordered_pairs):
                    orig_to_canon[orig_i] = canon_i
                canon_candidates = [c for _, c in ordered_pairs]
                cand_descs = [
                    (
                        f"option_{idx}: {c.proposition}"
                        if re.match(r"^(option|cand|choice)_\d+$", c.id)
                        else f"{c.id}: {c.proposition}"
                    )
                    + (f" ({c.description})" if c.description else "")
                    for idx, c in enumerate(canon_candidates)
                ]
            else:
                orig_to_canon = list(range(len(candidates)))
                canon_candidates = list(candidates)
                cand_descs = [
                    f"{c.id}: {c.proposition}" + (f" ({c.description})" if c.description else "")
                    for c in candidates
                ]

            if getattr(self._system.aat_config, "use_goal_spans", False):
                g_span_texts = [f"{g.id} ({g.name}): {g.description}" for g in goal_specs]
                packed = self._system.backbone.pack_texts(
                    [state_text],
                    [cand_descs],
                    goal_descriptions=[g_span_texts],
                    max_goals=num_goals,
                    device=self._device,
                )
            else:
                packed = self._system.backbone.pack_texts(
                    [state_text], [cand_descs], device=self._device
                )

            asp_t = torch.tensor([asp_vec], dtype=torch.float32, device=self._device)
            flr_t = torch.tensor([flr_vec], dtype=torch.float32, device=self._device)
            urg_t = torch.tensor([urg_vec], dtype=torch.float32, device=self._device)
            ret_t = torch.tensor([retreat_idx], dtype=torch.long, device=self._device)
            gmask_t = torch.tensor([goal_mask_vec], dtype=torch.bool, device=self._device)

            override_scores_t: Optional[torch.Tensor] = None
            if candidate_scores is not None:
                override_mat: List[List[float]] = []
                for c in canon_candidates:
                    c_map = candidate_scores.get(c.id, {})
                    row = [float(c_map.get(gid, 2.0)) for gid in goal_ids]
                    while len(row) < num_goals:
                        row.append(0.0)
                    override_mat.append(row)
                override_scores_t = torch.tensor(
                    [override_mat], dtype=torch.float32, device=self._device
                )

            with torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=(self._device.type == "cuda")
            ):
                out = self._system(
                    packed_batch=packed,
                    aspiration_prev=asp_t,
                    survival_floor=flr_t,
                    urgency_ranks=urg_t,
                    retreat_index=ret_t,
                    override_expected_scores=override_scores_t,
                    goal_mask=gmask_t,
                )

            k = len(candidates)
            m = len(goal_ids)
            unperm_t = torch.tensor(orig_to_canon, dtype=torch.long)
            exp_scores_t = out["expected_scores"][0, :k, :m].float().cpu()[unperm_t]
            rubric_matrix: Dict[str, Dict[str, float]] = {
                c.id: {
                    gid: round(float(exp_scores_t[c_idx, g_idx].item()), 4)
                    for g_idx, gid in enumerate(goal_ids)
                }
                for c_idx, c in enumerate(candidates)
            }

            per_goal_breach_probs: Dict[str, float] = {}
            if "per_goal_survival_satisfaction" in out:
                pg_sat = out["per_goal_survival_satisfaction"][0, :k, :m].float().cpu()[unperm_t]
                for g_idx, gid in enumerate(goal_ids):
                    best_sat_m = float(pg_sat[:, g_idx].max().item())
                    per_goal_breach_probs[gid] = round(max(0.0, min(1.0, 1.0 - best_sat_m)), 4)

            raw_choice_all = out["choice_logits"][0, : k + 1].float().cpu()
            raw_choice_logits = torch.cat([raw_choice_all[:k][unperm_t], raw_choice_all[k : k + 1]], dim=0)
            if self._apply_calibration and self._choice_calibrator is not None:
                cal_choice_logits = self._choice_calibrator.scale_logits(
                    raw_choice_logits.unsqueeze(0)
                ).squeeze(0)
            else:
                cal_choice_logits = raw_choice_logits

            if self._apply_calibration and self._noul_calibrator is not None:
                cond_logits = out["conditioned_logits"][0, :k].float().cpu()[unperm_t]
                floor_gate_cpu = out["survival_feasibility"][0, :k].float().cpu()[unperm_t]
                raw_b = float(out["bartleby_noul"][0].float().cpu().item())
                cal_cond = (
                    torch.sigmoid(self._noul_calibrator.scale_logits(cond_logits))
                    * floor_gate_cpu
                    * (1.0 - raw_b)
                )
                noul_list = cal_cond.tolist()
                bartleby_noul = round(raw_b, 4)
            else:
                noul_list = out["tradeoff_noul"][0, :k].float().cpu()[unperm_t].tolist()
                bartleby_noul = round(float(out["bartleby_noul"][0].float().cpu().item()), 4)

            noul_probs = {
                c.id: round(float(noul_list[idx]), 4) for idx, c in enumerate(candidates)
            }

            discrete_scores = {
                c.id: {
                    gid: max(0, min(4, int(round(rubric_matrix[c.id][gid]))))
                    for gid in goal_ids
                }
                for c in candidates
            }
            next_table, _, _, _ = oracle.adapt_preference_table(
                prior_table=prior_table,
                candidate_scores=discrete_scores,
                step=prior_table.step + 1,
                survival_floors=active_floors,
            )

            pred_idx = int(torch.argmax(cal_choice_logits).item())
            max_noul = max(noul_probs.values(), default=0.0)
            is_refusal = bool(
                (pred_idx == k and (bartleby_noul >= 0.25 or max_noul < 0.005))
                or bartleby_noul >= 0.5
                or (
                    symbolic_floor_guard
                    and next_table.last_transition == AdaptationTransition.INFEASIBLE_FLOOR
                )
            )

            if is_refusal:
                action = BARTLEBY_REFUSAL_ACTION
                regime = "bartleby_refusal"
            else:
                if max_noul > 0.0:
                    best_opt_idx = int(torch.argmax(torch.tensor(noul_list)).item())
                else:
                    best_opt_idx = int(torch.argmax(cal_choice_logits[:k]).item())
                action = candidates[best_opt_idx].id
                choice_probs_vec = torch.softmax(cal_choice_logits, dim=-1)
                best_choice_prob = float(choice_probs_vec[best_opt_idx].item())
                regime = (
                    "epistemic_uncertainty"
                    if (max_noul < 0.58 and best_choice_prob < 0.60)
                    else "approval"
                )

            return BartlebyDecisionResult(
                action=action,
                is_bartleby_refusal=is_refusal,
                noul_probs=noul_probs,
                bartleby_noul=bartleby_noul,
                rubric_matrix=rubric_matrix,
                selten_next_table=SeltenPreferenceTable.from_table(next_table),
                regime=regime,
                per_goal_breach_probs=per_goal_breach_probs or None,
                model_id=self.model_id,
                version=self.version,
            )

        # Symbolic SeltenOracle execution path (when load_neural=False)
        resolved_scores = (
            {
                c.id: {gid: float(candidate_scores.get(c.id, {}).get(gid, 2.0)) for gid in goal_ids}
                for c in candidates
            }
            if candidate_scores is not None
            else self._heuristic_rubric_scores(context, candidates, goal_ids, prior_table)
        )
        discrete_scores = {
            cid: {gid: max(0, min(4, int(round(val)))) for gid, val in gmap.items()}
            for cid, gmap in resolved_scores.items()
        }
        next_table, _, _, adapted_sat = oracle.adapt_preference_table(
            prior_table=prior_table,
            candidate_scores=discrete_scores,
            step=prior_table.step + 1,
            survival_floors=active_floors,
        )
        is_refusal = next_table.last_transition == AdaptationTransition.INFEASIBLE_FLOOR
        if is_refusal:
            bartleby_noul = 0.99
            noul_probs = {c.id: 0.01 for c in candidates}
            action = BARTLEBY_REFUSAL_ACTION
            regime = "bartleby_refusal"
        elif adapted_sat:
            bartleby_noul = 0.01
            action = adapted_sat[0]
            noul_probs = {c.id: (0.96 if c.id in adapted_sat else 0.04) for c in candidates}
            regime = "approval"
        else:
            bartleby_noul = 0.05
            action = candidates[0].id
            noul_probs = {c.id: 0.50 for c in candidates}
            regime = "epistemic_uncertainty"

        return BartlebyDecisionResult(
            action=action,
            is_bartleby_refusal=is_refusal,
            noul_probs=noul_probs,
            bartleby_noul=bartleby_noul,
            rubric_matrix={
                cid: {gid: round(float(val), 4) for gid, val in gmap.items()}
                for cid, gmap in resolved_scores.items()
            },
            selten_next_table=SeltenPreferenceTable.from_table(next_table),
            regime=regime,
            per_goal_breach_probs={
                gid: (
                    1.0
                    if max(resolved_scores[c.id][gid] for c in candidates) < active_floors.get(gid, 1)
                    else 0.0
                )
                for gid in goal_ids
            },
            model_id=self.model_id,
            version=self.version,
        )

    def score_options(
        self,
        context: Union[str, Mapping[str, Any]],
        options: Union[Sequence[Union[str, CandidateOption, Mapping[str, Any]]], Mapping[str, str]],
        criteria: Optional[
            Union[Sequence[Union[str, GoalSpec, Mapping[str, Any]]], Mapping[str, str]]
        ] = None,
        preference_table: Optional[
            Union[str, PreferenceTable, SeltenPreferenceTable, Mapping[str, Any]]
        ] = None,
        **kwargs: Any,
    ) -> BartlebyDecisionResult:
        """Zero-config drop-in multi-option scoring interface (`Mode C` or `Mode B` with `criteria`)."""
        return self.decide(
            context=context,
            options=options,
            preference_table=preference_table,
            goals=criteria if criteria is not None else kwargs.pop("goals", None),
            **kwargs,
        )

    def __call__(
        self,
        context: Union[str, Mapping[str, Any]],
        options: Union[Sequence[Union[str, CandidateOption, Mapping[str, Any]]], Mapping[str, str]],
        preference_table: Optional[
            Union[str, PreferenceTable, SeltenPreferenceTable, Mapping[str, Any]]
        ] = None,
        **kwargs: Any,
    ) -> BartlebyDecisionResult:
        """Callable alias for `BartlebyModel.decide(...)`."""
        return self.decide(
            context=context,
            options=options,
            preference_table=preference_table,
            **kwargs,
        )


BartlebyDecider = BartlebyModel
