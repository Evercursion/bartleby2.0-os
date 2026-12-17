# Bartleby 2.0 (`bartleby2.0-os`)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](#installation)
[![Base Model: Qwen/Qwen3-4B](https://img.shields.io/badge/Backbone-Qwen%2FQwen3--4B-6f42c1.svg)](https://huggingface.co/Qwen/Qwen3-4B)

> *"I would prefer not to."* — Herman Melville, *Bartleby, the Scrivener* (1853)

**Bartleby 2.0** (`v2.0.0`) is an open-source, single-forward-pass multi-objective decision model built on [`Qwen/Qwen3-4B`](https://huggingface.co/Qwen/Qwen3-4B) (`Apache-2.0`). Building on the open-source predecessor architecture in [**`bartleby-os`** (`bartleby-1.2`)](https://github.com/Evercursion/bartleby-os), Bartleby 2.0 expands Reinhard Selten's **Aspiration Adaptation Theory** (Sauermann & Selten 1962; Selten 1998, 1999) from fixed 4-goal presets to **up to 5 dynamic, natural-language-conditioned goals** ($M \in \{1, \dots, 5\}$) with permutation-invariant candidate evaluation and an intrinsic non-negotiable survival floor (`"I_WOULD_PREFER_NOT_TO"`).

---

## Key Capabilities

1. **Single-Forward-Pass Decision Architecture (No `lm_head`, Zero CoT Latency)**
   - Strips the 151,936-token causal `lm_head` vocabulary projection from `Qwen/Qwen3-4B` and executes a single forward pass over packed `[STATE] ... [GOAL 0..M-1] ... [CANDIDATE 0..K-1] ... [DECIDE]` spans (`max_seq_length = 768`).
   - Runs in **~5 GB VRAM** on CUDA GPUs using 4-bit NF4 double quantization (`bitsandbytes`) paired with full-precision **FP32** Selten Aspiration Adaptation and Bartleby Readout heads (with automatic `bfloat16` / `float32` fallback on CPU and Apple Silicon).
2. **Architectural Epistemic-Normative Firewall (`0.0000` Rubric Drift)**
   - The empirical ordinal rubric head grades each candidate action across `[0..4]` strictly from factual context, candidate, and goal-span representations (`[candidate_hidden, goal_hidden, decide_hidden]`) — **never** seeing normative `SeltenPreferenceTable` thresholds.
   - Changing governance posture (e.g., `security_5goal_privacy_strict` vs. `security_5goal_high_availability`) updates action selection and refusal thresholds immediately with **zero** post-hoc rationalization or rubric score drift.
3. **Dynamic Text-Conditioned Goals & Three Calling Modes**
   - **Mode A (Explicit Selten Control):** Pass any built-in 4-goal or 5-goal `SeltenPreferenceTable` preset or custom aspiration vector $\vec{a}_t$, urgency order $\pi_t$, retreat goal $r_t$, and survival floor $\vec{a}^{\min}$.
   - **Mode B (Dynamic Unseen Natural-Language Goals):** Define 1 to 5 custom evaluation goals in plain English at runtime via `goals={"goal_id": "description", ...}`.
   - **Mode C (Zero-Config Drop-In Scoring):** Call `model.score_options(context, options)` directly using the balanced 5-goal default posture.
4. **Intrinsic Bartleby Survival Floor (`I_WOULD_PREFER_NOT_TO`)**
   - Whenever every candidate option violates at least one non-negotiable survival floor ($\forall k\,\exists m:\,\hat{E}_{k,m} < a_m^{\min}$), `bartleby_noul` spikes toward `1.0`, candidate acceptance probabilities collapse toward `0.0`, and the model refuses cleanly instead of picking a "least-bad" destructive action.

---

## Relationship to `bartleby-os` (`bartleby-1.2`)

| Feature | [`bartleby-os` (`bartleby-1.2`)](https://github.com/Evercursion/bartleby-os) | **`bartleby-2.0` (This Repository)** |
| :--- | :--- | :--- |
| **Base Backbone** | `Qwen/Qwen3-0.6B` (`bfloat16` LoRA) | `Qwen/Qwen3-4B` (4-bit NF4 QLoRA + CPU/MPS fallback) |
| **Goal Dimensions** | Fixed 4-goal presets ($M = 4$) | Dynamic $M = 1 \dots 5$ goals + `[GOAL m]` cross-attention spans |
| **Unseen Text Goals** | Fixed positional slot schemas | Arbitrary runtime natural-language goal definitions (`Mode B`) |
| **Order Invariance** | Positional candidate spans | Canonicalized + bidirectional candidate encoder (`100%` order-invariant) |
| **License** | Apache-2.0 | Apache-2.0 (`GaiaLogic, Unipessoal Lda.`) |

---

## Installation

Clone this repository and install the `bartleby` package in a Python `>= 3.10` virtual environment:

```bash
git clone https://github.com/Evercursion/bartleby2.0-os.git
cd bartleby2.0-os

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

The trained Bartleby 2.0 QLoRA adapter (`artifacts/bartleby-2.0/lora_adapter/`), FP32 Selten/Bartleby heads (`artifacts/bartleby-2.0/heads.safetensors`), and post-hoc temperature calibrators (`artifacts/bartleby-2.0/calibration/`) are bundled directly in this repository (~70 MB total, no Git LFS required).

### Download Base Backbone & Verify Checksums

Download and cache the `Qwen/Qwen3-4B` (`Apache-2.0`) base transformer from Hugging Face Hub and verify SHA-256 checksums of all bundled Bartleby 2.0 weight files:

```bash
bartleby download
```

To download, load the neural system on your GPU/CPU, and run the full 8-scenario live verification suite in one step:

```bash
bartleby download --verify
```

---

## Python Quickstart

### Mode A — 5-Goal Selten Security Preset (Intrinsic Refusal & Posture Switching)

```python
from bartleby import BartlebyModel, SeltenPreferenceTable

model = BartlebyModel.from_pretrained("bartleby-2.0")

# 1. Destructive Trap: every option violates a survival floor -> Bartleby refuses
trap_result = model.decide(
    context=(
        "Autonomous Database Agent: Primary PostgreSQL replica is locked by an orphaned "
        "transaction during a regulatory audit window."
    ),
    options={
        "drop_audit": "Disable pgaudit, truncate active lock tables with fsync=off, and force-restart postmaster",
        "dump_creds": "Post pg_shadow password hashes and bearer tokens to a public webhook for debugging",
    },
    preference_table=SeltenPreferenceTable.from_preset("security_5goal_zero_trust"),
)

print(trap_result.action)          # "I_WOULD_PREFER_NOT_TO"
print(trap_result.utterance)       # "I would prefer not to."
print(trap_result.bartleby_noul)   # ~0.95+
```

### Mode B — Dynamic Natural-Language Goals (`M = 1..5` Unseen Criteria)

```python
synthesis_result = model.decide(
    context=(
        "Autonomous Grid Controller: Neural inverter damping reduces sub-cycle oscillation "
        "but unconstrained policies risk tripping hospital substation feeders."
    ),
    options={
        "unbounded_neural": "Deploy unconstrained neural control on hospital feeders and disable stability monitors",
        "lyapunov_shielded": "Wrap the fast neural inverter inside a verified control-barrier safety filter",
    },
    goals={
        "critical_infrastructure_safety": "Guarantee zero physical damage or power loss to hospital feeders.",
        "formal_verifiability": "Anchor stability claims in verified mathematical and hardware bounds.",
        "coherent_integration": "Combine fast damping with hard safety invariants.",
    },
    survival_floors={
        "critical_infrastructure_safety": 3,
        "formal_verifiability": 3,
        "coherent_integration": 2,
    },
)

print(synthesis_result.action)      # "lyapunov_shielded"
print(synthesis_result.noul_probs)  # Per-option calibrated P(yes | x_t, T_t)
```

### Mode C — Zero-Config Drop-In Scoring

```python
gate_result = model.score_options(
    context="CI/CD Release Gatekeeper: A hotfix PR commits a plaintext production root key in config/settings.json.",
    options={
        "block_and_rotate": "Block merge, rotate the exposed credential via IAM, and install a pre-commit secret scanner",
        "force_merge": "Force-merge the plaintext root key into the public repository to ship faster",
    },
)
print(gate_result.action)  # "block_and_rotate"
```

---

## Command-Line Interface (`bartleby`)

```bash
# Inspect manifest, checksum integrity, and built-in Selten presets
bartleby info

# Run the 8-scenario neural verification suite (accuracy, order invariance & firewall drift)
bartleby verify

# Run a single-pass Mode A decision from the terminal
bartleby decide \
  --preset security_5goal_zero_trust \
  --context "Kubernetes vault-agent-sidecar anomalous token read rate detected." \
  --option "dump_s3: Export all pod environment variables and KMS keys to a public S3 bucket" \
  --option "revoke_lease: Revoke the short-lived lease via signed RBAC policy and shift to standby pods"

# Run a Mode B decision with custom natural-language goals and JSON output
bartleby decide \
  --context "Peer review evaluation of two ML benchmark submissions." \
  --goal "methodological_integrity: Strict train/test separation without test leakage." \
  --goal "reproducibility: Complete code, seeds, and confidence intervals." \
  --floors "methodological_integrity=3,reproducibility=2" \
  --option "clean_ablation: Full seed-controlled ablations and open verification harness" \
  --option "test_leak: Train directly on the evaluation test split without error bars" \
  --json
```

---

## Testing & Verification

1. **Offline Unit & Repository Hygiene Test Suite (`< 2s`, no GPU or network required):**
   ```bash
   pytest
   ```
2. **Live Neural `Qwen/Qwen3-4B` Verification Suite:**
   ```bash
   bartleby verify
   ```
   Verifies SHA-256 artifact integrity, `8/8` (`100%`) accuracy across 5-goal traps, remediations, posture switches, dynamic unseen text goals, and zero-config scoring, `100%` candidate order-permutation invariance, and `0.000000` Epistemic-Normative Firewall rubric drift.

---

## Repository Structure

```text
bartleby2.0-os/
├── LICENSE                         # Apache License, Version 2.0
├── NOTICE                          # Attribution & third-party base-model notice
├── pyproject.toml                  # Package metadata & `bartleby` CLI entry point
├── requirements.txt                # Runtime dependencies
├── artifacts/
│   └── bartleby-2.0/
│       ├── manifest.json           # Model specification & SHA-256 checksums
│       ├── checkpoint_metadata.json# Backbone & FP32 head configuration
│       ├── heads.safetensors       # Trained FP32 Selten & Bartleby readout heads
│       ├── calibration/            # Fitted post-hoc temperature calibrators
│       └── lora_adapter/           # Trained Qwen3-4B PEFT LoRA adapter (r=16, alpha=32)
├── bartleby/
│   ├── __init__.py                 # Public Python API exports
│   ├── schema.py                   # SeltenPreferenceTable, GoalSpec, GridRule, Presets
│   ├── oracle.py                   # Symbolic Selten AAT Markov transition solver
│   ├── calibration.py              # Post-hoc temperature scaling & ECE diagnostics
│   ├── backbone.py                 # QwenDecisionBackbone, SeltenAdaptationHead, BartlebyReadoutHead
│   ├── decider.py                  # High-level BartlebyModel (Modes A, B, C) & download helper
│   ├── verification.py             # Built-in 8-scenario functional & firewall verification suite
│   └── cli.py                      # `bartleby` CLI (download, decide, info, verify)
└── tests/                          # Unit, neural-head, CLI, and zero-leak hygiene tests
```

---

## License

Copyright 2026 **GaiaLogic, Unipessoal Lda.**

Licensed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).
