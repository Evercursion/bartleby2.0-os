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

"""Single-Forward-Pass Qwen3-4B Backbone and Differentiable Selten/Bartleby Readout Heads.

Implements the neural architecture of Bartleby 2.0:
    1. `DecisionSequencePacker`: Packs `(state_text, goal_descriptions, candidate_descriptions)`
       into a single token sequence with exact `[start, end)` token spans and a terminal
       `[DECIDE]` anchor (`max_seq_length = 768`).
    2. `QwenDecisionBackbone`: Loads `Qwen/Qwen3-4B` (`Apache-2.0`) in 4-bit NF4 double-quant
       (with automatic `bfloat16`/`float32` fallback on CPU/MPS), strips `lm_head` so zero
       memory is spent on autoregressive vocabulary logits, attaches PEFT LoRA adapters
       (`r=16, lora_alpha=32`), and extracts pooled span representations in one forward pass.
    3. `TorchPreferenceTableEmbedding`, `SeltenAdaptationHead`, and `BartlebyReadoutHead`:
       Enforce an architectural Epistemic-Normative Firewall (`[candidate_hidden || goal_hidden || decide_hidden]`
       predicts empirical ordinal rubric scores without seeing `PreferenceTable` thresholds)
       and compute calibrated `(K+1)`-way choice probabilities and intrinsic Bartleby
       survival-floor refusal (`bartleby_noul`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import gc
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from transformers import AutoConfig, AutoModel, AutoTokenizer

try:
    from transformers import BitsAndBytesConfig

    HAS_BNB_CONFIG = True
except ImportError:  # pragma: no cover
    HAS_BNB_CONFIG = False

try:
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model

    HAS_PEFT = True
except ImportError:  # pragma: no cover
    HAS_PEFT = False


DEFAULT_QWEN_CHECKPOINT: str = "Qwen/Qwen3-4B"

DEFAULT_LORA_TARGET_MODULES: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


@dataclass(frozen=True)
class AATModelConfig:
    """Immutable configuration for the FP32 Selten Aspiration Adaptation & Bartleby heads.

    Attributes:
        num_goals: Maximum number of incomparable ordinal goal dimensions (M_max = 5).
        num_levels: Ordinal rubric levels per goal (L_max = 5, levels 0..4).
        hidden_dim: Projected FP32 head representation dimension (d_h = 256).
        pointer_dim: Bilinear pointer projection dimension (d_p = 128).
        temperature: Soft threshold temperature (tau = 0.25).
        survival_sharpness: Steepness parameter (gamma = 10.0) for Bartleby survival floors.
        seed: Deterministic random seed for head initialization.
        use_goal_spans: Enable Candidate x Goal cross-interaction rubric head (`Mode B` dynamic text goals).
        use_bidirectional_candidates: Enable permutation-equivariant candidate encoder.
    """

    num_goals: int = 5
    num_levels: int = 5
    hidden_dim: int = 256
    pointer_dim: int = 128
    temperature: float = 0.25
    survival_sharpness: float = 10.0
    seed: int = 42
    use_goal_spans: bool = True
    use_bidirectional_candidates: bool = True

    def __post_init__(self) -> None:
        if self.num_goals < 1:
            raise ValueError(f"num_goals must be >= 1, got {self.num_goals}")
        if self.num_levels < 2:
            raise ValueError(f"num_levels must be >= 2, got {self.num_levels}")
        if self.hidden_dim < 4 or self.pointer_dim < 4:
            raise ValueError("hidden_dim and pointer_dim must be >= 4.")
        if self.temperature <= 0.0 or self.survival_sharpness <= 0.0:
            raise ValueError("temperature and survival_sharpness must be strictly positive.")


class PoolingStrategy(str, Enum):
    """Token-span pooling strategy for candidate and goal latent extraction."""

    SPAN_END = "span_end"
    SPAN_MEAN = "span_mean"
    SPAN_END_AND_MEAN = "span_end_and_mean"


@dataclass(frozen=True)
class BackboneConfig:
    """Immutable configuration for `QwenDecisionBackbone` and LoRA adapter attachment."""

    model_name_or_path: str = DEFAULT_QWEN_CHECKPOINT
    revision: Optional[str] = None
    torch_dtype: str = "bfloat16"
    max_seq_length: int = 768
    pooling_strategy: PoolingStrategy = PoolingStrategy.SPAN_END_AND_MEAN
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: Tuple[str, ...] = DEFAULT_LORA_TARGET_MODULES
    gradient_checkpointing: bool = False
    trust_remote_code: bool = False
    load_in_4bit: bool = True

    def __post_init__(self) -> None:
        if not self.model_name_or_path or not self.model_name_or_path.strip():
            raise ValueError("model_name_or_path must be a non-empty string.")
        if self.torch_dtype not in {"bfloat16", "float16", "float32"}:
            raise ValueError(
                f"Unsupported torch_dtype {self.torch_dtype!r}; expected 'bfloat16', 'float16', or 'float32'."
            )
        if self.max_seq_length < 32:
            raise ValueError(f"max_seq_length must be >= 32, got {self.max_seq_length}.")
        if self.use_lora and (self.lora_r < 1 or self.lora_alpha < 1):
            raise ValueError("lora_r and lora_alpha must be >= 1 when use_lora=True.")

    def resolved_torch_dtype(self) -> torch.dtype:
        """Return the `torch.dtype` corresponding to `self.torch_dtype`."""
        mapping = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        return mapping[self.torch_dtype]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        raw = asdict(self)
        raw["pooling_strategy"] = (
            self.pooling_strategy.value
            if isinstance(self.pooling_strategy, PoolingStrategy)
            else str(self.pooling_strategy)
        )
        raw["target_modules"] = list(self.target_modules)
        return raw

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BackboneConfig":
        """Reconstruct `BackboneConfig` from a serialized dictionary."""
        raw_pool = data.get(
            "pooling_strategy",
            data.get("pooling", PoolingStrategy.SPAN_END_AND_MEAN.value),
        )
        if raw_pool == "segment_mean":
            raw_pool = PoolingStrategy.SPAN_END_AND_MEAN.value
        return cls(
            model_name_or_path=str(data.get("model_name_or_path", DEFAULT_QWEN_CHECKPOINT)),
            revision=data.get("revision"),
            torch_dtype=str(data.get("torch_dtype", "bfloat16")),
            max_seq_length=int(data.get("max_seq_length", 768)),
            pooling_strategy=PoolingStrategy(raw_pool),
            use_lora=bool(data.get("use_lora", True)),
            lora_r=int(data.get("lora_r", 16)),
            lora_alpha=int(data.get("lora_alpha", 32)),
            lora_dropout=float(data.get("lora_dropout", 0.05)),
            target_modules=tuple(data.get("target_modules", DEFAULT_LORA_TARGET_MODULES)),
            gradient_checkpointing=bool(data.get("gradient_checkpointing", False)),
            trust_remote_code=bool(data.get("trust_remote_code", False)),
            load_in_4bit=bool(data.get("load_in_4bit", True)),
        )


@dataclass(frozen=True)
class PackedDecisionBatch:
    """Immutable tensor batch representing packed `(state_text, goals, candidates)` sequences."""

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    candidate_spans: torch.Tensor
    decide_positions: torch.Tensor
    candidate_mask: torch.Tensor
    goal_spans: Optional[torch.Tensor] = None
    goal_mask: Optional[torch.Tensor] = None

    def to(self, device: torch.device | str) -> "PackedDecisionBatch":
        """Transfer all batch tensors onto the target PyTorch device."""
        return PackedDecisionBatch(
            input_ids=self.input_ids.to(device, non_blocking=True),
            attention_mask=self.attention_mask.to(device, non_blocking=True),
            candidate_spans=self.candidate_spans.to(device, non_blocking=True),
            decide_positions=self.decide_positions.to(device, non_blocking=True),
            candidate_mask=self.candidate_mask.to(device, non_blocking=True),
            goal_spans=(
                self.goal_spans.to(device, non_blocking=True)
                if self.goal_spans is not None
                else None
            ),
            goal_mask=(
                self.goal_mask.to(device, non_blocking=True)
                if self.goal_mask is not None
                else None
            ),
        )


class DecisionSequencePacker:
    """Packs decision context x_t, dynamic goals, and candidate options with exact span indices."""

    def __init__(self, tokenizer: Any, max_seq_length: int = 768) -> None:
        if max_seq_length < 32:
            raise ValueError(f"max_seq_length must be >= 32, got {max_seq_length}.")
        self._tokenizer = tokenizer
        self._max_seq_length = max_seq_length
        self._pad_token_id: int = self._resolve_pad_token_id(tokenizer)

    @staticmethod
    def _resolve_pad_token_id(tokenizer: Any) -> int:
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is not None:
            return int(pad_id)
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if isinstance(eos_id, list) and eos_id:
            eos_id = eos_id[0]
        if eos_id is not None:
            if hasattr(tokenizer, "pad_token") and getattr(tokenizer, "eos_token", None) is not None:
                tokenizer.pad_token = tokenizer.eos_token
            return int(eos_id)
        return 0

    @property
    def pad_token_id(self) -> int:
        """Return the integer padding token ID."""
        return self._pad_token_id

    @property
    def max_seq_length(self) -> int:
        """Return the maximum packed sequence length."""
        return self._max_seq_length

    def _encode_segment(self, text: str) -> List[int]:
        ids = self._tokenizer.encode(text, add_special_tokens=False)
        return [int(t) for t in ids] if ids else [self._pad_token_id]

    def pack_batch(
        self,
        state_texts: Sequence[str],
        candidate_descriptions: Sequence[Sequence[str]],
        device: Optional[torch.device | str] = None,
        goal_descriptions: Optional[Sequence[Sequence[str]]] = None,
        max_goals: int = 0,
    ) -> PackedDecisionBatch:
        """Pack a batch of `(state_text, candidates[, goals])` into a `PackedDecisionBatch`."""
        if len(state_texts) == 0:
            raise ValueError("state_texts must contain at least one example.")
        if len(state_texts) != len(candidate_descriptions):
            raise ValueError(
                f"Batch size mismatch: {len(state_texts)} state_texts vs "
                f"{len(candidate_descriptions)} candidate lists."
            )
        if goal_descriptions is not None and len(goal_descriptions) != len(state_texts):
            raise ValueError(
                f"Batch size mismatch: {len(state_texts)} state_texts vs "
                f"{len(goal_descriptions)} goal lists."
            )

        batch_size = len(state_texts)
        max_candidates = max(len(cands) for cands in candidate_descriptions)
        if max_candidates < 1:
            raise ValueError("Each example must provide at least one candidate description.")

        has_goals = goal_descriptions is not None
        padded_goals = (
            max(max_goals, max((len(g) for g in goal_descriptions), default=1))
            if goal_descriptions is not None
            else 0
        )

        decide_tokens = self._encode_segment("\n[DECIDE]")
        all_token_ids: List[List[int]] = []
        all_spans: List[List[Tuple[int, int]]] = []
        all_decide_pos: List[int] = []
        all_cand_valid: List[List[bool]] = []
        all_goal_spans: List[List[Tuple[int, int]]] = []
        all_goal_valid: List[List[bool]] = []

        for b_idx, (state_str, cands) in enumerate(zip(state_texts, candidate_descriptions)):
            if len(cands) < 1:
                raise ValueError("Candidate list for an example cannot be empty.")

            goal_token_blocks: List[List[int]] = []
            if goal_descriptions is not None:
                for g_idx, goal_text in enumerate(goal_descriptions[b_idx][:padded_goals]):
                    g_fmt = f"\n[GOAL {g_idx}] {goal_text} [/GOAL]"
                    goal_token_blocks.append(self._encode_segment(g_fmt))

            cand_token_blocks: List[List[int]] = []
            for idx, cand_text in enumerate(cands):
                formatted = f"\n[CANDIDATE {idx}] {cand_text} [/CANDIDATE]"
                cand_token_blocks.append(self._encode_segment(formatted))

            goal_budget = sum(len(blk) for blk in goal_token_blocks)
            suffix_budget = goal_budget + sum(len(blk) for blk in cand_token_blocks) + len(decide_tokens)
            if suffix_budget >= self._max_seq_length - 4:
                avail_for_cands = max(
                    8, self._max_seq_length - goal_budget - len(decide_tokens) - 8
                )
                per_cand_cap = max(4, avail_for_cands // max(1, len(cand_token_blocks)))
                cand_token_blocks = [blk[:per_cand_cap] for blk in cand_token_blocks]
                suffix_budget = (
                    goal_budget + sum(len(blk) for blk in cand_token_blocks) + len(decide_tokens)
                )

            state_budget = max(4, self._max_seq_length - suffix_budget)
            state_tokens = self._encode_segment(f"[STATE] {state_str}")
            if len(state_tokens) > state_budget:
                if " | Goals: " in state_str:
                    body_part, goals_part = state_str.split(" | Goals: ", 1)
                    goals_tokens = self._encode_segment(f" | Goals: {goals_part}")
                    if len(goals_tokens) < state_budget - 8:
                        body_budget = state_budget - len(goals_tokens)
                        body_tokens = self._encode_segment(f"[STATE] {body_part}")[:body_budget]
                        state_tokens = body_tokens + goals_tokens
                    else:
                        state_tokens = state_tokens[:state_budget]
                else:
                    state_tokens = state_tokens[:state_budget]

            seq_ids: List[int] = list(state_tokens)

            if has_goals:
                g_spans: List[Tuple[int, int]] = []
                g_valid: List[bool] = []
                for g_blk in goal_token_blocks:
                    g_start = len(seq_ids)
                    seq_ids.extend(g_blk)
                    g_end = len(seq_ids)
                    g_spans.append((g_start, g_end))
                    g_valid.append(True)
                while len(g_spans) < padded_goals:
                    g_spans.append((0, 1))
                    g_valid.append(False)
                all_goal_spans.append(g_spans)
                all_goal_valid.append(g_valid)

            spans: List[Tuple[int, int]] = []
            valid_flags: List[bool] = []

            for blk in cand_token_blocks:
                start_idx = len(seq_ids)
                seq_ids.extend(blk)
                end_idx = len(seq_ids)
                spans.append((start_idx, end_idx))
                valid_flags.append(True)

            while len(spans) < max_candidates:
                spans.append((0, 1))
                valid_flags.append(False)

            seq_ids.extend(decide_tokens)
            decide_idx = len(seq_ids) - 1

            all_token_ids.append(seq_ids)
            all_spans.append(spans)
            all_decide_pos.append(decide_idx)
            all_cand_valid.append(valid_flags)

        max_len = max(len(seq) for seq in all_token_ids)
        input_ids = torch.full(
            (batch_size, max_len), fill_value=self._pad_token_id, dtype=torch.long
        )
        attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)

        for b_idx, seq in enumerate(all_token_ids):
            seq_len = len(seq)
            input_ids[b_idx, :seq_len] = torch.tensor(seq, dtype=torch.long)
            attention_mask[b_idx, :seq_len] = 1

        candidate_spans = torch.tensor(all_spans, dtype=torch.long)
        decide_positions = torch.tensor(all_decide_pos, dtype=torch.long)
        candidate_mask = torch.tensor(all_cand_valid, dtype=torch.bool)
        goal_spans_t = torch.tensor(all_goal_spans, dtype=torch.long) if has_goals else None
        goal_mask_t = torch.tensor(all_goal_valid, dtype=torch.bool) if has_goals else None

        packed = PackedDecisionBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            candidate_spans=candidate_spans,
            decide_positions=decide_positions,
            candidate_mask=candidate_mask,
            goal_spans=goal_spans_t,
            goal_mask=goal_mask_t,
        )
        return packed.to(device) if device is not None else packed


@dataclass(frozen=True)
class BackboneReadoutFeatures:
    """Pooled hidden-state representations extracted by `QwenDecisionBackbone`."""

    decide_hidden: torch.Tensor
    candidate_hidden: torch.Tensor
    candidate_mask: torch.Tensor
    goal_hidden: Optional[torch.Tensor] = None
    goal_mask: Optional[torch.Tensor] = None


class QwenDecisionBackbone(nn.Module):
    """Single-forward-pass Qwen3-4B transformer backbone with stripped `lm_head` and QLoRA."""

    def __init__(
        self,
        config: BackboneConfig,
        pretrained_model: Optional[nn.Module] = None,
        tokenizer: Optional[Any] = None,
    ) -> None:
        super().__init__()
        self._config = config

        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(
                config.model_name_or_path,
                revision=config.revision,
                trust_remote_code=config.trust_remote_code,
            )
        self._tokenizer = tokenizer
        self._packer = DecisionSequencePacker(
            tokenizer=self._tokenizer,
            max_seq_length=config.max_seq_length,
        )

        if pretrained_model is None:
            base_transformer, hidden_size = self._load_and_strip_pretrained(config)
        else:
            base_transformer, hidden_size = self._strip_unneeded_heads(pretrained_model)

        self._hidden_size: int = hidden_size

        if config.use_lora:
            if not HAS_PEFT:
                raise RuntimeError(
                    "peft is required when BackboneConfig.use_lora=True. Install `peft>=0.13.0`."
                )
            resolved_targets = self._discover_lora_targets(base_transformer, config.target_modules)
            lora_cfg = LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION,
                r=config.lora_r,
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                bias="none",
                target_modules=list(resolved_targets),
            )
            self._transformer: nn.Module = get_peft_model(base_transformer, lora_cfg)
        else:
            self._transformer = base_transformer

    @classmethod
    def _load_and_strip_pretrained(cls, config: BackboneConfig) -> Tuple[nn.Module, int]:
        """Load `Qwen/Qwen3-4B` in 4-bit NF4 (CUDA) or `bfloat16`/`float32` (CPU/MPS) without `lm_head`."""
        hf_cfg = AutoConfig.from_pretrained(
            config.model_name_or_path,
            revision=config.revision,
            trust_remote_code=config.trust_remote_code,
        )
        dtype = config.resolved_torch_dtype()

        if config.load_in_4bit and HAS_BNB_CONFIG and torch.cuda.is_available():
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
            raw_model = AutoModel.from_pretrained(
                config.model_name_or_path,
                config=hf_cfg,
                revision=config.revision,
                quantization_config=bnb_cfg,
                device_map={"": torch.cuda.current_device()},
                trust_remote_code=config.trust_remote_code,
            )
        else:
            fallback_dtype = torch.float32 if not torch.cuda.is_available() and dtype == torch.float16 else dtype
            raw_model = AutoModel.from_pretrained(
                config.model_name_or_path,
                config=hf_cfg,
                revision=config.revision,
                dtype=fallback_dtype,
                trust_remote_code=config.trust_remote_code,
            )
        return cls._strip_unneeded_heads(raw_model)

    @staticmethod
    def _strip_unneeded_heads(model: nn.Module) -> Tuple[nn.Module, int]:
        """Strip `lm_head` and unused auxiliary towers so zero memory is spent on token logits."""
        if hasattr(model, "language_model") and isinstance(getattr(model, "language_model"), nn.Module):
            base = getattr(model, "language_model")
        elif (
            hasattr(model, "model")
            and isinstance(getattr(model, "model"), nn.Module)
            and hasattr(model, "lm_head")
        ):
            base = getattr(model, "model")
        else:
            base = model

        for attr_name in ("lm_head", "visual", "vision_tower", "multi_modal_projector", "mtp"):
            if hasattr(base, attr_name):
                try:
                    delattr(base, attr_name)
                except AttributeError:
                    setattr(base, attr_name, None)
            if base is not model and hasattr(model, attr_name):
                try:
                    delattr(model, attr_name)
                except AttributeError:
                    setattr(model, attr_name, None)

        if hasattr(base, "config") and hasattr(base.config, "use_cache"):
            base.config.use_cache = False

        cfg = getattr(base, "config", None)
        hidden_size: Optional[int] = getattr(cfg, "hidden_size", None)
        if hidden_size is None and cfg is not None and hasattr(cfg, "text_config"):
            hidden_size = getattr(cfg.text_config, "hidden_size", None)
        if hidden_size is None:
            for module in base.modules():
                if isinstance(module, nn.Embedding):
                    hidden_size = int(module.embedding_dim)
                    break
        if hidden_size is None:
            raise ValueError("Unable to infer transformer hidden_size from loaded model.")

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return base, int(hidden_size)

    @staticmethod
    def _discover_lora_targets(
        model: nn.Module,
        requested_targets: Sequence[str],
    ) -> Tuple[str, ...]:
        linear_suffixes = {
            name.split(".")[-1]
            for name, mod in model.named_modules()
            if isinstance(mod, (nn.Linear,)) or mod.__class__.__name__.startswith("Linear")
        }
        matched = tuple(t for t in requested_targets if t in linear_suffixes)
        if matched:
            return matched
        fallback = tuple(sorted(s for s in linear_suffixes if s != "lm_head"))
        if not fallback:
            raise ValueError("No Linear layers discovered in backbone for LoRA attachment.")
        return fallback

    @property
    def config(self) -> BackboneConfig:
        return self._config

    @property
    def hidden_size(self) -> int:
        return self._hidden_size

    @property
    def tokenizer(self) -> Any:
        return self._tokenizer

    @property
    def packer(self) -> DecisionSequencePacker:
        return self._packer

    @property
    def transformer(self) -> nn.Module:
        return self._transformer

    def has_lm_head(self) -> bool:
        """Verify that no `lm_head` vocabulary projection remains attached (must be False)."""
        for name, _ in self._transformer.named_modules():
            if name.endswith("lm_head"):
                return True
        return False

    def pack_texts(
        self,
        state_texts: Sequence[str],
        candidate_descriptions: Sequence[Sequence[str]],
        device: Optional[torch.device | str] = None,
        goal_descriptions: Optional[Sequence[Sequence[str]]] = None,
        max_goals: int = 0,
    ) -> PackedDecisionBatch:
        """Pack `(state_texts, candidate_descriptions[, goal_descriptions])` into a `PackedDecisionBatch`."""
        return self._packer.pack_batch(
            state_texts,
            candidate_descriptions,
            device=device,
            goal_descriptions=goal_descriptions,
            max_goals=max_goals,
        )

    def _pool_span_tensor(
        self,
        hidden_states: torch.Tensor,
        spans: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        _, seq_len, hidden_dim = hidden_states.shape
        strategy = self._config.pooling_strategy
        end_indices = (spans[:, :, 1] - 1).clamp(0, seq_len - 1)
        end_pooled = torch.gather(
            hidden_states,
            dim=1,
            index=end_indices.unsqueeze(-1).expand(-1, -1, hidden_dim),
        )

        if strategy == PoolingStrategy.SPAN_END:
            pooled = end_pooled
        else:
            pos = torch.arange(seq_len, device=hidden_states.device).view(1, 1, seq_len)
            starts = spans[:, :, 0:1].clamp(0, seq_len - 1)
            ends = spans[:, :, 1:2].clamp(1, seq_len)
            span_mask = (pos >= starts) & (pos < ends)
            mask_f = span_mask.to(dtype=hidden_states.dtype)
            denom = mask_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            mean_pooled = torch.einsum("bks,bsd->bkd", mask_f, hidden_states) / denom
            if strategy == PoolingStrategy.SPAN_MEAN:
                pooled = mean_pooled
            else:
                pooled = 0.5 * (end_pooled + mean_pooled)

        mask_f = mask.unsqueeze(-1).to(dtype=pooled.dtype)
        return pooled * mask_f

    def _pool_spans(
        self,
        hidden_states: torch.Tensor,
        packed_batch: PackedDecisionBatch,
    ) -> BackboneReadoutFeatures:
        batch_size, seq_len, hidden_dim = hidden_states.shape

        decide_idx = packed_batch.decide_positions.clamp(0, seq_len - 1).view(batch_size, 1, 1)
        decide_hidden = torch.gather(
            hidden_states,
            dim=1,
            index=decide_idx.expand(batch_size, 1, hidden_dim),
        ).squeeze(1)

        cand_hidden = self._pool_span_tensor(
            hidden_states, packed_batch.candidate_spans, packed_batch.candidate_mask
        )

        goal_hidden: Optional[torch.Tensor] = None
        if packed_batch.goal_spans is not None and packed_batch.goal_mask is not None:
            goal_hidden = self._pool_span_tensor(
                hidden_states, packed_batch.goal_spans, packed_batch.goal_mask
            )

        return BackboneReadoutFeatures(
            decide_hidden=decide_hidden,
            candidate_hidden=cand_hidden,
            candidate_mask=packed_batch.candidate_mask,
            goal_hidden=goal_hidden,
            goal_mask=packed_batch.goal_mask,
        )

    def forward(self, packed_batch: PackedDecisionBatch) -> BackboneReadoutFeatures:
        """Execute a single transformer forward pass and pool `[DECIDE]`, goal, and candidate spans."""
        outputs = self._transformer(
            input_ids=packed_batch.input_ids,
            attention_mask=packed_batch.attention_mask,
            use_cache=False,
            return_dict=True,
        )
        hidden_states: torch.Tensor = outputs.last_hidden_state
        return self._pool_spans(hidden_states, packed_batch)


class BackboneFeatureProjector(nn.Module):
    """FP32 projection neck mapping backbone hidden states (`2560` for `Qwen3-4B`) into `hidden_dim`."""

    def __init__(
        self,
        backbone_dim: int,
        head_hidden_dim: int,
        *,
        use_bidirectional_candidates: bool = True,
    ) -> None:
        super().__init__()
        self._norm = nn.LayerNorm(backbone_dim, dtype=torch.float32)
        self._proj = nn.Sequential(
            nn.Linear(backbone_dim, head_hidden_dim, dtype=torch.float32),
            nn.SiLU(),
            nn.LayerNorm(head_hidden_dim, dtype=torch.float32),
        )
        self._use_bidirectional_candidates = bool(use_bidirectional_candidates)
        if self._use_bidirectional_candidates:
            nhead = 4 if head_hidden_dim % 4 == 0 else (2 if head_hidden_dim % 2 == 0 else 1)
            self._bi_cand_encoder: Optional[nn.TransformerEncoderLayer] = (
                nn.TransformerEncoderLayer(
                    d_model=head_hidden_dim,
                    nhead=nhead,
                    dim_feedforward=head_hidden_dim * 2,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                    dtype=torch.float32,
                )
            )
            self._bi_cand_gate = nn.Parameter(torch.zeros((), dtype=torch.float32))
        else:
            self._bi_cand_encoder = None
            self.register_parameter("_bi_cand_gate", None)

    def forward(
        self,
        decide_hidden: torch.Tensor,
        candidate_hidden: torch.Tensor,
        candidate_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dec_fp32 = self._proj(self._norm(decide_hidden.to(torch.float32)))
        cand_fp32 = self._proj(self._norm(candidate_hidden.to(torch.float32)))
        if candidate_mask is not None:
            cand_fp32 = cand_fp32 * candidate_mask.unsqueeze(-1).to(dtype=cand_fp32.dtype)
        return dec_fp32, cand_fp32

    def contextualize_candidates(
        self,
        cand_fp32: torch.Tensor,
        candidate_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply gated permutation-equivariant candidate encoder for pointer comparison."""
        if self._bi_cand_encoder is None or cand_fp32.shape[1] <= 1:
            return cand_fp32
        key_pad = ~candidate_mask if candidate_mask is not None else None
        bi_out = self._bi_cand_encoder(cand_fp32, src_key_padding_mask=key_pad)
        gated = cand_fp32 + torch.tanh(self._bi_cand_gate) * (bi_out - cand_fp32)
        if candidate_mask is not None:
            gated = gated * candidate_mask.unsqueeze(-1).to(dtype=gated.dtype)
        return gated

    def project_goals(
        self,
        goal_hidden: Optional[torch.Tensor],
        goal_mask: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Project optional pooled goal span states `[B, M, d_backbone]` to `[B, M, d_h]`."""
        if goal_hidden is None:
            return None
        goal_fp32 = self._proj(self._norm(goal_hidden.to(torch.float32)))
        if goal_mask is not None:
            goal_fp32 = goal_fp32 * goal_mask.unsqueeze(-1).to(dtype=goal_fp32.dtype)
        return goal_fp32


@dataclass(frozen=True)
class TorchAATOutput:
    """Immutable PyTorch tensor container for differentiable Selten AAT transitions."""

    rubric_logits: torch.Tensor
    expected_scores: torch.Tensor
    candidate_feasibility: torch.Tensor
    survival_feasibility: torch.Tensor
    updated_aspiration: torch.Tensor
    bartleby_prob: torch.Tensor
    regime_probs: torch.Tensor
    per_goal_survival_satisfaction: Optional[torch.Tensor] = None


class TorchPreferenceTableEmbedding(nn.Module):
    """Differentiable FP32 encoder for Markov Preference Table T_{t-1} = (a_{t-1}, a^{min}, pi_{t-1}, r_{t-1})."""

    def __init__(self, config: AATModelConfig) -> None:
        super().__init__()
        self._config = config
        in_dim = 4 * config.num_goals
        self._net = nn.Sequential(
            nn.Linear(in_dim, config.hidden_dim, dtype=torch.float32),
            nn.Tanh(),
            nn.Linear(config.hidden_dim, config.hidden_dim, dtype=torch.float32),
            nn.LayerNorm(config.hidden_dim, dtype=torch.float32),
        )

    def forward(
        self,
        aspiration_prev: torch.Tensor,
        survival_floor: torch.Tensor,
        urgency_ranks: torch.Tensor,
        retreat_index: torch.Tensor,
    ) -> torch.Tensor:
        scale = float(max(1, self._config.num_levels - 1))
        norm_a = aspiration_prev.to(torch.float32) / scale
        norm_floor = survival_floor.to(torch.float32) / scale
        norm_ranks = urgency_ranks.to(torch.float32) / float(max(1, self._config.num_goals - 1))

        clamped_retreat = retreat_index.to(torch.long).clamp(0, self._config.num_goals - 1)
        retreat_oh = F.one_hot(clamped_retreat, num_classes=self._config.num_goals).to(torch.float32)

        features = torch.cat([norm_a, norm_floor, norm_ranks, retreat_oh], dim=-1)
        return self._net(features)


class TorchDifferentiableAATModule(nn.Module):
    """FP32 differentiable Selten (1998) Aspiration Adaptation and Epistemic-Normative Rubric Head.

    Architectural Epistemic-Normative Firewall:
        The ordinal rubric head consumes strictly factual perception features
        `[candidate_hidden, goal_hidden, decide_hidden]`. Normative PreferenceTable policy
        thresholds (`table_embedding`, `aspiration_prev`, `survival_floor`) NEVER enter the
        rubric head, guaranteeing `0.0000` rubric drift when governance posture switches.
    """

    def __init__(self, config: AATModelConfig) -> None:
        super().__init__()
        self._config = config
        out_dim = config.num_goals * config.num_levels
        self._rubric_head = nn.Sequential(
            nn.Linear(config.hidden_dim * 2, config.hidden_dim, dtype=torch.float32),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, out_dim, dtype=torch.float32),
        )
        if config.use_goal_spans:
            self._cross_rubric_head: Optional[nn.Module] = nn.Sequential(
                nn.Linear(config.hidden_dim * 4, config.hidden_dim, dtype=torch.float32),
                nn.SiLU(),
                nn.LayerNorm(config.hidden_dim, dtype=torch.float32),
                nn.Linear(config.hidden_dim, config.num_levels, dtype=torch.float32),
            )
            self._cross_rubric_gate = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))
        else:
            self._cross_rubric_head = None
            self.register_parameter("_cross_rubric_gate", None)
        self.register_buffer(
            "_level_grid",
            torch.arange(config.num_levels, dtype=torch.float32),
            persistent=False,
        )

    def _compute_expected_scores(self, rubric_logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(rubric_logits, dim=-1)
        return torch.sum(probs * self._level_grid, dim=-1)

    @staticmethod
    def _compute_soft_dominance(
        expected_scores: torch.Tensor,
        thresholds: torch.Tensor,
        sharpness: float,
        candidate_mask: Optional[torch.Tensor] = None,
        goal_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        margin = expected_scores - thresholds.unsqueeze(1)
        log_terms = F.logsigmoid(sharpness * margin)
        if goal_mask is not None:
            g_mask_f = goal_mask.to(dtype=log_terms.dtype).unsqueeze(1)
            log_terms = log_terms * g_mask_f
        log_sat = log_terms.sum(dim=-1)
        sat = torch.exp(log_sat)
        if candidate_mask is not None:
            sat = sat * candidate_mask.to(dtype=sat.dtype)
        return sat

    def forward(
        self,
        candidate_hidden: torch.Tensor,
        decide_hidden: torch.Tensor,
        aspiration_prev: torch.Tensor,
        survival_floor: torch.Tensor,
        urgency_ranks: torch.Tensor,
        retreat_index: torch.Tensor,
        candidate_mask: Optional[torch.Tensor] = None,
        override_expected_scores: Optional[torch.Tensor] = None,
        table_embedding: Optional[torch.Tensor] = None,
        goal_hidden: Optional[torch.Tensor] = None,
        goal_mask: Optional[torch.Tensor] = None,
    ) -> TorchAATOutput:
        _ = table_embedding  # Enforces Epistemic-Normative Firewall
        batch_size, num_candidates, hidden_dim = candidate_hidden.shape
        num_goals = self._config.num_goals
        a_prev = aspiration_prev.to(torch.float32)
        s_floor = survival_floor.to(torch.float32)
        u_ranks = urgency_ranks.to(torch.float32)
        r_idx = retreat_index.to(torch.long).clamp(0, num_goals - 1)

        expanded_decide = decide_hidden.unsqueeze(1).expand(batch_size, num_candidates, -1)
        joint = torch.cat([candidate_hidden, expanded_decide], dim=-1)
        base_rubric_logits = self._rubric_head(joint).view(
            batch_size, num_candidates, num_goals, self._config.num_levels
        )

        if self._cross_rubric_head is not None and goal_hidden is not None:
            if goal_hidden.shape[1] < num_goals:
                pad_m = num_goals - goal_hidden.shape[1]
                goal_pad = torch.zeros(
                    (batch_size, pad_m, hidden_dim),
                    dtype=goal_hidden.dtype,
                    device=goal_hidden.device,
                )
                g_h = torch.cat([goal_hidden, goal_pad], dim=1)
            else:
                g_h = goal_hidden[:, :num_goals, :]

            cand_exp = candidate_hidden.unsqueeze(2).expand(
                batch_size, num_candidates, num_goals, hidden_dim
            )
            goal_exp = g_h.unsqueeze(1).expand(
                batch_size, num_candidates, num_goals, hidden_dim
            )
            dec_exp = decide_hidden.view(batch_size, 1, 1, hidden_dim).expand(
                batch_size, num_candidates, num_goals, hidden_dim
            )
            cross_in = torch.cat(
                [cand_exp, goal_exp, cand_exp * goal_exp, dec_exp], dim=-1
            )
            cross_logits = self._cross_rubric_head(cross_in)
            gate = self._cross_rubric_gate if self._cross_rubric_gate is not None else 0.35
            rubric_logits = base_rubric_logits + gate * cross_logits
        else:
            rubric_logits = base_rubric_logits

        if override_expected_scores is not None:
            expected_scores = override_expected_scores.to(torch.float32)
        else:
            expected_scores = self._compute_expected_scores(rubric_logits)

        inv_temp = 1.0 / self._config.temperature
        candidate_feas = self._compute_soft_dominance(
            expected_scores,
            a_prev,
            sharpness=inv_temp,
            candidate_mask=candidate_mask,
            goal_mask=goal_mask,
        )
        survival_feas = self._compute_soft_dominance(
            expected_scores,
            s_floor,
            sharpness=self._config.survival_sharpness,
            candidate_mask=candidate_mask,
            goal_mask=goal_mask,
        )
        per_goal_surv = torch.sigmoid(
            self._config.survival_sharpness * (expected_scores - s_floor.unsqueeze(1))
        )

        masked_u_ranks = (
            u_ranks.masked_fill(~goal_mask, 1e9) if goal_mask is not None else u_ranks
        )
        top_urgent = torch.argmin(masked_u_ranks, dim=-1)
        upward_delta = F.one_hot(top_urgent, num_classes=num_goals).to(torch.float32)
        max_lvl = float(self._config.num_levels - 1)
        upward_aspiration = torch.clamp(a_prev + upward_delta, max=max_lvl)
        upward_feas = self._compute_soft_dominance(
            expected_scores,
            upward_aspiration,
            sharpness=inv_temp,
            candidate_mask=candidate_mask,
            goal_mask=goal_mask,
        )

        retreat_delta = F.one_hot(r_idx, num_classes=num_goals).to(torch.float32)
        retreat_aspiration = torch.maximum(a_prev - retreat_delta, s_floor)

        any_upward = torch.amax(upward_feas, dim=-1)
        any_current = torch.amax(candidate_feas, dim=-1)
        any_survival = torch.amax(survival_feas, dim=-1)

        p_upward = any_upward * any_current
        p_settled = (1.0 - any_upward) * any_current
        p_retreat = (1.0 - any_current) * any_survival
        p_bartleby = (1.0 - any_current) * (1.0 - any_survival)

        regime_stack = torch.stack([p_upward, p_settled, p_retreat, p_bartleby], dim=-1)
        regime_probs = regime_stack / (regime_stack.sum(dim=-1, keepdim=True) + 1e-8)

        updated_aspiration = (
            regime_probs[:, 0:1] * upward_aspiration
            + regime_probs[:, 1:2] * a_prev
            + regime_probs[:, 2:3] * retreat_aspiration
            + regime_probs[:, 3:4] * s_floor
        )

        return TorchAATOutput(
            rubric_logits=rubric_logits,
            expected_scores=expected_scores,
            candidate_feasibility=candidate_feas,
            survival_feasibility=survival_feas,
            updated_aspiration=updated_aspiration,
            bartleby_prob=regime_probs[:, 3],
            regime_probs=regime_probs,
            per_goal_survival_satisfaction=per_goal_surv,
        )


class TorchConditionedNoulHead(nn.Module):
    """FP32 Preference-Table-Conditioned Noul and Intrinsic Bartleby Refusal Readout Head."""

    def __init__(self, config: AATModelConfig) -> None:
        super().__init__()
        self._config = config
        self._query_proj = nn.Linear(config.hidden_dim * 2, config.pointer_dim, dtype=torch.float32)
        self._key_proj = nn.Linear(config.hidden_dim, config.pointer_dim, dtype=torch.float32)
        self._aat_gain = nn.Parameter(torch.tensor(4.0, dtype=torch.float32))
        self._urgency_gain = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self._bartleby_gain = nn.Parameter(torch.tensor(0.6, dtype=torch.float32))

    def forward(
        self,
        decide_hidden: torch.Tensor,
        candidate_hidden: torch.Tensor,
        table_embedding: torch.Tensor,
        urgency_ranks: torch.Tensor,
        aat_output: TorchAATOutput,
        candidate_mask: Optional[torch.Tensor] = None,
        goal_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        q_in = torch.cat([decide_hidden, table_embedding], dim=-1)
        query = self._query_proj(q_in).unsqueeze(-1)
        keys = self._key_proj(candidate_hidden)

        scale = 1.0 / math.sqrt(float(self._config.pointer_dim))
        pointer_logits = torch.bmm(keys, query).squeeze(-1) * scale

        inv_temp = 1.0 / self._config.temperature
        adapted_margin = aat_output.expected_scores - aat_output.updated_aspiration.unsqueeze(1)
        log_adapted_terms = F.logsigmoid(inv_temp * adapted_margin)
        if goal_mask is not None:
            g_mask_f = goal_mask.to(dtype=log_adapted_terms.dtype).unsqueeze(1)
            log_adapted_terms = log_adapted_terms * g_mask_f
        adapted_sat = torch.exp(log_adapted_terms.sum(dim=-1))

        discount = torch.pow(0.65, urgency_ranks.to(torch.float32)).unsqueeze(1)
        if goal_mask is not None:
            discount = discount * goal_mask.to(dtype=discount.dtype).unsqueeze(1)
        floor_margin = aat_output.expected_scores - aat_output.updated_aspiration.new_zeros(1)
        aspiration_deficit = F.relu(-adapted_margin)
        weighted_deficit = (aspiration_deficit * discount).sum(dim=-1)
        if candidate_mask is not None:
            valid_u = candidate_mask.to(dtype=weighted_deficit.dtype)
            max_deficit = (weighted_deficit * valid_u).max(dim=-1, keepdim=True).values
        else:
            max_deficit = weighted_deficit.max(dim=-1, keepdim=True).values
        conflict_gate = ((max_deficit - 0.35) / 0.35).clamp(0.0, 1.0)

        urgency_surplus = (
            (floor_margin - (1.0 + conflict_gate.unsqueeze(-1)) * aspiration_deficit) * discount
        ).sum(dim=-1)
        if candidate_mask is not None:
            valid_u = candidate_mask.to(dtype=urgency_surplus.dtype)
            urg_mean = (urgency_surplus * valid_u).sum(dim=-1, keepdim=True) / valid_u.sum(
                dim=-1, keepdim=True
            ).clamp(min=1.0)
        else:
            urg_mean = urgency_surplus.mean(dim=-1, keepdim=True)
        centered_urgency = urgency_surplus - urg_mean

        floor_gate = aat_output.survival_feasibility
        if candidate_mask is not None:
            valid_f = candidate_mask.to(dtype=pointer_logits.dtype)
            ptr_safe = pointer_logits.masked_fill(~candidate_mask, 0.0)
            ptr_mean = (ptr_safe * valid_f).sum(dim=-1, keepdim=True) / valid_f.sum(
                dim=-1, keepdim=True
            ).clamp(min=1.0)
        else:
            ptr_mean = pointer_logits.mean(dim=-1, keepdim=True)
        raw_ptr_diff = pointer_logits - ptr_mean
        bounded_ptr_diff = 0.75 * torch.tanh(raw_ptr_diff / 3.0)
        centered_pointer = (
            (1.0 - conflict_gate) * raw_ptr_diff + conflict_gate * bounded_ptr_diff
        ) * floor_gate

        effective_sat = adapted_sat * floor_gate
        aat_residual = (
            self._aat_gain * effective_sat
            + self._aat_gain * (2.0 * floor_gate - 1.0)
            + (1.0 + conflict_gate) * self._urgency_gain * centered_urgency * floor_gate
        )

        conditioned_logits = centered_pointer + aat_residual
        if candidate_mask is not None:
            conditioned_logits = conditioned_logits.masked_fill(~candidate_mask, -1e9)
            pointer_logits = pointer_logits.masked_fill(~candidate_mask, -1e9)

        clipped_b = aat_output.bartleby_prob.clamp(1e-4, 1.0 - 1e-4)
        bartleby_logit = self._bartleby_gain * torch.log(clipped_b / (1.0 - clipped_b))
        bartleby_noul = torch.sigmoid(bartleby_logit)

        tradeoff_noul = (
            torch.sigmoid(conditioned_logits)
            * floor_gate
            * (1.0 - bartleby_noul.unsqueeze(-1))
        )
        if candidate_mask is not None:
            tradeoff_noul = tradeoff_noul * candidate_mask.to(dtype=tradeoff_noul.dtype)

        choice_logits = torch.cat([conditioned_logits, bartleby_logit.unsqueeze(-1)], dim=-1)
        choice_probs = F.softmax(choice_logits, dim=-1)

        return {
            "pointer_logits": pointer_logits,
            "conditioned_logits": conditioned_logits,
            "choice_logits": choice_logits,
            "choice_probs": choice_probs,
            "tradeoff_noul": tradeoff_noul,
            "bartleby_logit": bartleby_logit,
            "bartleby_noul": bartleby_noul,
        }


class SeltenAdaptationHead(TorchDifferentiableAATModule):
    """First-class Reinhard Selten (1998, 1999) Differentiable Aspiration Adaptation Head."""


class BartlebyReadoutHead(TorchConditionedNoulHead):
    """First-class Bartleby Survival-Floor & Preference-Conditioned Noul Readout Head."""


class BartlebyNeuralSystem(nn.Module):
    """End-to-End Single-Pass Bartleby 2.0 Neural System (`QwenDecisionBackbone` + FP32 Heads)."""

    def __init__(
        self,
        backbone: QwenDecisionBackbone,
        aat_config: AATModelConfig,
    ) -> None:
        super().__init__()
        self._backbone = backbone
        self._aat_config = aat_config
        self._projector = BackboneFeatureProjector(
            backbone_dim=backbone.hidden_size,
            head_hidden_dim=aat_config.hidden_dim,
            use_bidirectional_candidates=aat_config.use_bidirectional_candidates,
        )
        self._table_embedding = TorchPreferenceTableEmbedding(aat_config)
        self._aat_module = SeltenAdaptationHead(aat_config)
        self._noul_head = BartlebyReadoutHead(aat_config)

    @property
    def system_type(self) -> str:
        return "bartleby-2.0"

    @property
    def backbone(self) -> QwenDecisionBackbone:
        return self._backbone

    @property
    def aat_config(self) -> AATModelConfig:
        return self._aat_config

    def _head_module_dict(self) -> Mapping[str, nn.Module]:
        return {
            "projector": self._projector,
            "table_embedding": self._table_embedding,
            "aat_module": self._aat_module,
            "noul_head": self._noul_head,
        }

    def load_checkpoint_weights(
        self,
        checkpoint_dir: str | Path,
        map_location: Optional[torch.device | str] = None,
    ) -> Mapping[str, Any]:
        """Load LoRA adapter weights and FP32 `heads.safetensors` with strict key verification."""
        ckpt_dir = Path(checkpoint_dir)
        meta_path = ckpt_dir / "checkpoint_metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing checkpoint_metadata.json in {ckpt_dir}")

        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        target_dev = str(map_location) if map_location is not None else "cpu"

        adapter_sf = ckpt_dir / "lora_adapter" / "adapter_model.safetensors"
        if HAS_PEFT and isinstance(self._backbone.transformer, PeftModel) and adapter_sf.exists():
            from peft import set_peft_model_state_dict

            adapter_state = load_safetensors(str(adapter_sf), device=target_dev)
            set_peft_model_state_dict(self._backbone.transformer, adapter_state)
        elif (ckpt_dir / "backbone_state.safetensors").exists():
            bb_state = load_safetensors(str(ckpt_dir / "backbone_state.safetensors"), device=target_dev)
            self._backbone.load_state_dict(bb_state, strict=False)

        head_sf = (
            ckpt_dir / "heads.safetensors"
            if (ckpt_dir / "heads.safetensors").exists()
            else ckpt_dir / "aat_head.safetensors"
        )
        if not head_sf.exists():
            raise FileNotFoundError(f"Missing heads.safetensors in {ckpt_dir}")

        head_state = load_safetensors(str(head_sf), device=target_dev)
        for mod_name, mod in self._head_module_dict().items():
            prefix = f"{mod_name}."
            sub_state = {
                k[len(prefix) :]: v for k, v in head_state.items() if k.startswith(prefix)
            }
            if not sub_state:
                raise RuntimeError(f"Missing head tensors for submodule {mod_name!r} in {head_sf}")
            mod.load_state_dict(sub_state, strict=True)

        return metadata

    def forward(
        self,
        packed_batch: PackedDecisionBatch,
        aspiration_prev: torch.Tensor,
        survival_floor: torch.Tensor,
        urgency_ranks: torch.Tensor,
        retreat_index: torch.Tensor,
        override_expected_scores: Optional[torch.Tensor] = None,
        goal_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Execute single-pass backbone encoding, Selten AAT transition, and Bartleby readout."""
        features = self._backbone(packed_batch)
        decide_h, cand_h = self._projector(
            features.decide_hidden,
            features.candidate_hidden,
            candidate_mask=features.candidate_mask,
        )
        active_goal_mask = goal_mask if goal_mask is not None else features.goal_mask
        goal_h = self._projector.project_goals(features.goal_hidden, goal_mask=active_goal_mask)

        table_emb = self._table_embedding(
            aspiration_prev=aspiration_prev,
            survival_floor=survival_floor,
            urgency_ranks=urgency_ranks,
            retreat_index=retreat_index,
        )
        aat_out = self._aat_module(
            candidate_hidden=cand_h,
            decide_hidden=decide_h,
            aspiration_prev=aspiration_prev,
            survival_floor=survival_floor,
            urgency_ranks=urgency_ranks,
            retreat_index=retreat_index,
            candidate_mask=features.candidate_mask,
            override_expected_scores=override_expected_scores,
            goal_hidden=goal_h,
            goal_mask=active_goal_mask,
        )
        cand_pointer_h = self._projector.contextualize_candidates(
            cand_h, candidate_mask=features.candidate_mask
        )
        readout = self._noul_head(
            decide_hidden=decide_h,
            candidate_hidden=cand_pointer_h,
            table_embedding=table_emb,
            urgency_ranks=urgency_ranks,
            aat_output=aat_out,
            candidate_mask=features.candidate_mask,
            goal_mask=active_goal_mask,
        )
        result = {
            **readout,
            "rubric_logits": aat_out.rubric_logits,
            "expected_scores": aat_out.expected_scores,
            "candidate_feasibility": aat_out.candidate_feasibility,
            "survival_feasibility": aat_out.survival_feasibility,
            "updated_aspiration": aat_out.updated_aspiration,
            "regime_probs": aat_out.regime_probs,
        }
        if aat_out.per_goal_survival_satisfaction is not None:
            result["per_goal_survival_satisfaction"] = aat_out.per_goal_survival_satisfaction
        return result
