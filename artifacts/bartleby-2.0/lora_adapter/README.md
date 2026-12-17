---
base_model: Qwen/Qwen3-4B
library_name: peft
license: apache-2.0
pipeline_tag: feature-extraction
tags:
  - decision-model
  - bounded-rationality
  - aspiration-adaptation
  - qlora
  - qwen3
---

# Bartleby 2.0 — QLoRA Feature-Extraction Adapter (`Qwen/Qwen3-4B`)

- **Model ID:** `bartleby-2.0` (`v2.0.0`)
- **Licensor:** GaiaLogic, Unipessoal Lda.
- **License:** Apache License, Version 2.0
- **Base Backbone:** [`Qwen/Qwen3-4B`](https://huggingface.co/Qwen/Qwen3-4B) (Apache-2.0, stripped `lm_head`)
- **Repository:** [https://github.com/Evercursion/bartleby2.0-os](https://github.com/Evercursion/bartleby2.0-os)
- **Predecessor Architecture:** [`bartleby-os` (`bartleby-1.2`)](https://github.com/Evercursion/bartleby-os)

## Overview

This directory holds the PEFT LoRA adapter (`r=16`, `lora_alpha=32`, target modules `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) paired with the FP32 Selten Aspiration Adaptation and Intrinsic Bartleby Refusal heads in `../heads.safetensors`.

Unlike autoregressive chat adapters, `bartleby-2.0` strips the causal `lm_head` and executes a single forward pass over packed `[Context || Goals || Candidate_0 .. Candidate_{K-1}]` spans (`max_seq_length=768`), enforcing an architectural Epistemic-Normative Firewall between empirical goal rubric evaluation and normative aspiration thresholds / survival floors.
