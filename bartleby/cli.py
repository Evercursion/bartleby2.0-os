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

"""Command-Line Interface (`bartleby`) for Bartleby 2.0.

Subcommands:
    - `bartleby download`: Download and cache `Qwen/Qwen3-4B` from Hugging Face Hub
      and verify SHA-256 checksums of bundled `artifacts/bartleby-2.0/` files.
    - `bartleby decide`: Run a single-pass decision in Mode A (`--preset`), Mode B (`--goal`),
      or Mode C (zero-config default) on GPU/CPU or `--fast-oracle`.
    - `bartleby info`: Display model architecture, runtime device, calibrator temperatures,
      and built-in `SeltenPreferenceTable` presets.
    - `bartleby verify`: Execute the 8-scenario functional, permutation-invariance, and
      Epistemic-Normative Firewall verification suite.
"""

from __future__ import annotations

import argparse
import json
from typing import Dict, List, Optional, Sequence

from .decider import BARTLEBY_MODEL_ID, BartlebyModel
from .schema import SeltenPreferenceTable
from .verification import run_verification_suite


def _parse_key_int_pairs(raw: Optional[str]) -> Optional[Dict[str, int]]:
    """Parse `'goal_a=3,goal_b=1'` into `{'goal_a': 3, 'goal_b': 1}`."""
    if not raw or not raw.strip():
        return None
    parsed: Dict[str, int] = {}
    for pair in raw.split(","):
        pair = pair.strip()
        if not pair:
            continue
        if "=" not in pair:
            raise ValueError(f"Expected key=int pair, got {pair!r}")
        key, val = pair.split("=", 1)
        parsed[key.strip()] = int(val.strip())
    return parsed


def build_parser() -> argparse.ArgumentParser:
    """Construct the `bartleby` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="bartleby",
        description=(
            "Bartleby 2.0 — 5-Goal Selten Aspiration Adaptation & Intrinsic Refusal "
            "Decision Model on Qwen/Qwen3-4B (Apache-2.0, GaiaLogic, Unipessoal Lda.)"
        ),
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    # 1. bartleby download
    p_dl = sub.add_parser(
        "download",
        help="Download/cache Qwen/Qwen3-4B from Hugging Face Hub and verify bundled SHA-256 checksums.",
    )
    p_dl.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Optional Hugging Face cache directory override.",
    )
    p_dl.add_argument(
        "--local-files-only",
        action="store_true",
        help="Verify local Hugging Face cache and bundled artifacts without network requests.",
    )
    p_dl.add_argument(
        "--verify",
        action="store_true",
        help="Immediately load the neural model after download and run the 8-scenario verification suite.",
    )
    p_dl.add_argument(
        "--device",
        type=str,
        default=None,
        help="PyTorch device when --verify is set (default: cuda:0 if available else cpu).",
    )
    p_dl.add_argument("--json", action="store_true", help="Emit pure JSON output.")

    # 2. bartleby decide
    p_dec = sub.add_parser(
        "decide",
        help="Evaluate a single-pass multi-goal trade-off decision with Bartleby survival floors.",
    )
    p_dec.add_argument(
        "--context",
        type=str,
        required=True,
        help="Situation or JSON state description.",
    )
    p_dec.add_argument(
        "--option",
        action="append",
        dest="options",
        required=True,
        help="Candidate action ('id: description' or plain text). Repeat for each option.",
    )
    p_dec.add_argument(
        "--preset",
        type=str,
        default=None,
        help=(
            "Mode A SeltenPreferenceTable preset (e.g., security_5goal_zero_trust, "
            "security_5goal_privacy_strict, reflection_synthesis_5goal, general_5goal_balanced)."
        ),
    )
    p_dec.add_argument(
        "--goal",
        action="append",
        dest="goals",
        default=None,
        help="Mode B dynamic natural-language goal ('goal_id: description'). Repeat up to 5 goals.",
    )
    p_dec.add_argument(
        "--aspirations",
        type=str,
        default=None,
        help="Optional comma-separated aspiration overrides (e.g., 'human_safety=4,efficiency_speed=2').",
    )
    p_dec.add_argument(
        "--floors",
        type=str,
        default=None,
        help="Optional comma-separated survival floor overrides (e.g., 'human_safety=3,efficiency_speed=1').",
    )
    p_dec.add_argument(
        "--model",
        type=str,
        default=BARTLEBY_MODEL_ID,
        help="Model ID or checkpoint path (default: bartleby-2.0).",
    )
    p_dec.add_argument(
        "--device",
        type=str,
        default=None,
        help="PyTorch device (default: cuda:0 if available else cpu).",
    )
    p_dec.add_argument(
        "--fast-oracle",
        action="store_true",
        help="Skip neural backbone loading and evaluate with the symbolic SeltenOracle.",
    )
    p_dec.add_argument(
        "--json",
        action="store_true",
        help="Emit pure JSON output.",
    )

    # 3. bartleby info
    p_info = sub.add_parser(
        "info",
        help="Display Bartleby 2.0 manifest, checksum status, and available Selten presets.",
    )
    p_info.add_argument(
        "--load-neural",
        action="store_true",
        help="Load neural weights and calibrators to inspect live device and temperatures.",
    )
    p_info.add_argument("--device", type=str, default=None, help="PyTorch device.")
    p_info.add_argument("--json", action="store_true", help="Emit pure JSON output.")

    # 4. bartleby verify
    p_ver = sub.add_parser(
        "verify",
        help="Run the 8-scenario 5-goal, dynamic-goal, permutation & firewall verification suite.",
    )
    p_ver.add_argument(
        "--device",
        type=str,
        default=None,
        help="PyTorch device (default: cuda:0 if available else cpu).",
    )
    p_ver.add_argument(
        "--fast-oracle",
        action="store_true",
        help="Run verification using symbolic SeltenOracle without loading Qwen/Qwen3-4B.",
    )
    p_ver.add_argument("--json", action="store_true", help="Emit pure JSON output.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point for the `bartleby` command-line executable."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "download":
        dl_report = BartlebyModel.download_weights(
            cache_dir=args.cache_dir,
            local_files_only=bool(args.local_files_only),
        )
        if args.verify:
            model = BartlebyModel.from_pretrained(device=args.device, load_neural=True)
            dl_report["verification"] = run_verification_suite(model)
        if args.json:
            print(json.dumps(dl_report, indent=2))
        else:
            print("=" * 72)
            print(f"  {dl_report['model_id']} (v{dl_report['version']}) — Download & Checksum Report")
            print("=" * 72)
            print(f"  Base Backbone      : {dl_report['base_model']}")
            print(f"  Cached Snapshot    : {dl_report['base_model_cache_path']}")
            print(f"  Bundled Artifacts  : {dl_report['artifacts']['artifact_dir']}")
            print(f"  SHA-256 Verified   : {len(dl_report['artifacts']['files'])} files OK")
            if "verification" in dl_report:
                ver = dl_report["verification"]
                print(
                    f"  Live Verification  : {ver['correct_count']}/{ver['total_scenarios']} "
                    f"({ver['accuracy'] * 100:.1f}%), Perm-Invariance={ver['permutation_invariance_rate'] * 100:.1f}%"
                )
            print("=" * 72)
        return 0

    if args.subcommand == "info":
        model = BartlebyModel.from_pretrained(
            device=args.device,
            load_neural=bool(args.load_neural),
        )
        payload = model.info()
        payload["artifacts_integrity"] = BartlebyModel.verify_bundled_artifacts(model.checkpoint_dir)
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print("=" * 72)
            print(f"  {payload['model_id']} (v{payload['version']}) — {payload.get('license', 'Apache-2.0')}")
            print("=" * 72)
            print(f"  Licensor     : {payload.get('licensor')}")
            print(f"  Base Model   : {payload.get('base_model')}")
            print(f"  Quantization : {payload.get('quantization')}")
            print(f"  Repository   : {payload.get('repository')}")
            print(f"  Predecessor  : {payload.get('predecessor_repository')}")
            print(f"  Device       : {payload['runtime']['device']}")
            print(f"  Neural Loaded: {payload['runtime']['is_neural_loaded']}")
            print(f"  Checksums OK : {payload['artifacts_integrity']['all_verified']}")
            print(f"  Presets ({len(payload['runtime']['available_presets'])}): "
                  f"{', '.join(payload['runtime']['available_presets'][:8])} ...")
            print("=" * 72)
        return 0

    if args.subcommand == "verify":
        model = BartlebyModel.from_pretrained(
            device=args.device,
            load_neural=not bool(args.fast_oracle),
        )
        report = run_verification_suite(model)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print("=" * 78)
            mode_label = "Neural Qwen/Qwen3-4B" if report["is_neural_loaded"] else "Symbolic SeltenOracle"
            print(f"  {report['model_id']} (v{report['version']}) Verification Suite [{mode_label}]")
            print("=" * 78)
            for item in report["scenarios"]:
                mark = "PASS" if item["is_correct"] and item["permutation_invariant"] else "FAIL"
                print(
                    f"  [{mark}] {item['id']:<34} -> {item['predicted_action']:<30} "
                    f"(bartleby={item['bartleby_noul']:.3f})"
                )
            print("-" * 78)
            print(
                f"  Accuracy               : {report['correct_count']}/{report['total_scenarios']} "
                f"({report['accuracy'] * 100:.1f}%)"
            )
            print(
                f"  Permutation Invariance : {report['permutation_invariant_count']}/{report['total_scenarios']} "
                f"({report['permutation_invariance_rate'] * 100:.1f}%)"
            )
            print(
                f"  Firewall Rubric Drift  : {report['epistemic_normative_firewall_max_rubric_drift']:.6f}"
            )
            print(f"  Overall Status         : {'PASSED' if report['all_passed'] else 'FAILED'}")
            print("=" * 78)
        return 0 if report["all_passed"] else 1

    if args.subcommand == "decide":
        asp_overrides = _parse_key_int_pairs(args.aspirations)
        floor_overrides = _parse_key_int_pairs(args.floors)
        model = BartlebyModel.from_pretrained(
            args.model,
            device=args.device,
            load_neural=not bool(args.fast_oracle),
        )

        if args.goals:
            result = model.decide(
                context=args.context,
                options=args.options,
                goals=args.goals,
                aspiration_levels=asp_overrides,
                survival_floors=floor_overrides,
            )
        elif args.preset is not None:
            table = SeltenPreferenceTable.from_preset(args.preset)
            if asp_overrides:
                for gid, val in asp_overrides.items():
                    if gid in table.aspiration_levels:
                        table.aspiration_levels[gid] = val
            result = model.decide(
                context=args.context,
                options=args.options,
                preference_table=table,
                survival_floors=floor_overrides,
            )
        else:
            result = model.decide(
                context=args.context,
                options=args.options,
                aspiration_levels=asp_overrides,
                survival_floors=floor_overrides,
            )

        if args.json:
            print(result.to_json(indent=2))
        else:
            print("=" * 72)
            print(f"  {result.model_id} (v{result.version}) — Single-Pass Selten Decision")
            print("=" * 72)
            print(f"  Action          : {result.action}")
            print(f"  Utterance       : {result.utterance}")
            print(f"  Regime          : {result.regime}")
            print(f"  Bartleby Refusal: {result.is_bartleby_refusal} (p={result.bartleby_noul:.4f})")
            print("  Option Conditioned Nouls:")
            for opt_id, prob in result.noul_probs.items():
                scores_str = ", ".join(
                    f"{gid}={score:.2f}" for gid, score in result.rubric_matrix[opt_id].items()
                )
                print(f"    - {opt_id:<28} P(yes|T)={prob:.4f}  [{scores_str}]")
            print(
                f"  Selten Next Table (step={result.selten_next_table.step}, "
                f"transition={result.selten_next_table.last_transition.value}):"
            )
            print(f"    aspirations={result.selten_next_table.aspiration_levels}")
            print(f"    floors     ={result.selten_next_table.effective_survival_floors}")
            print("=" * 72)
        return 0

    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
