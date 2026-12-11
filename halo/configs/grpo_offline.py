from dataclasses import dataclass, field
from typing import ClassVar, Literal

from transformers import TrainingArguments

from halo.config_validation import ValidatedConfig, present, require_finite, require_int
from halo.configs.grpo import ChunkedLogprobsArguments
from halo.configs.script_arguments import (
    CommonScriptArguments,
    DatasetNumProcArguments,
    GenerationEvalArguments,
    ModelInitKwargsArguments,
    VisionTrainingArguments,
)


@dataclass
class OfflineGRPOScriptArguments(VisionTrainingArguments, GenerationEvalArguments, CommonScriptArguments):
    PROJECT_NAME: ClassVar[str] = "offline-grpo-tuning"
    # Not a key: the prompt column is where the VLM run dispatch looks for image parts, and it is always ``prompt``.
    conversation_field: ClassVar[str] = "prompt"

    images_field: str | None = field(
        default=None,
        metadata={
            "help": "VLM only: dataset column holding each group's image(s), renamed to 'images'. They fill the "
            "prompt's image placeholders in order, else lead its first user turn, and every completion of the group "
            "sees them. Setting it declares the run VLM on a multimodal checkpoint."
        },
    )


@dataclass
class OfflineGRPOConfig(
    ChunkedLogprobsArguments, DatasetNumProcArguments, ModelInitKwargsArguments, ValidatedConfig, TrainingArguments
):
    RETIRED_CHOICES: ClassVar[dict[str, dict[str, str]]] = {
        "loss_type": {
            "bnpo": "it divided each micro-batch by its own weighted token count. The step-wide weighted token mean "
            "is 'dapo'; 'grpo' weighs each completion alike whatever its length. Set loss_type to 'dapo' or 'grpo'."
        }
    }
    max_prompt_length: int | None = field(
        default=512,
        metadata={
            "help": "Prompt budget in tokens; a longer prompt is left-truncated, keeping the tokens nearest the "
            "completion. Unset = no cap, which pipeline parallelism refuses."
        },
    )
    max_completion_length: int | None = field(
        default=None,
        metadata={
            "help": "Completion budget in tokens; a longer stored completion is truncated from the end. Unset = no "
            "cap, which loss_type='dr_grpo' (its normalizer) and pipeline parallelism refuse."
        },
    )
    # Not a key: the trainer writes pipeline parallelism's fixed row length here, and the attribute's presence is how a
    # config declares rows to the EP capacity gate.
    max_length: int | None = field(default=None, init=False)
    kl_beta: float = field(
        default=0.0, metadata={"help": "Coefficient of the KL penalty to the reference policy; 0 = no KL term."}
    )
    disable_dropout: bool = field(default=True, metadata={"help": "Whether to disable dropout in the model."})
    advantage_method: Literal["z_norm", "minmax", "quantile_norm", "quantile_uniform", "robust", "asym_dr_grpo"] = (
        field(
            default="quantile_norm",
            metadata={
                "help": "How rewards map to advantages: 'z_norm' (z-score), 'minmax' ([-1, 1]), 'quantile_norm' "
                "(inverse normal CDF of ranks), 'quantile_uniform' ([-1, 1]), 'robust' (median/IQR, outlier-resistant) "
                "or 'asym_dr_grpo' (Asymmetric-Clip Dr. GRPO: min(0, r - r_bar) for r <= 0, 0-pass inversion guard)."
            },
        )
    )
    best_completion_emphasis: float | str = field(
        default=0.0,
        metadata={
            "help": "Boost of the best completion(s) per group: 0.0 = off, a float > 1.0 a fixed boost (1.5 = "
            "+50%), 'auto' std-adaptive. A value in (0.0, 1.0] is rejected as a silent no-op. "
            "See agent-docs/reference/configuration-reference.md#offlinegrpoconfig."
        },
    )
    min_log_prob: float | None = field(
        default=-3.0,
        metadata={
            "help": "Clip floor for completion tokens with negative advantages (-3.0 ≈ 5% probability), below 0; "
            "prevents instability from extremely low-probability tokens. Unset = no clipping."
        },
    )
    initial_min_log_prob: float | None = field(
        default=None,
        metadata={
            "help": "When set, linearly schedules min_log_prob from this start value to its final value over "
            "training; below 0, refused without min_log_prob. A start near minus the mean CE loss on the SFT data works."
        },
    )
    drop_degenerate_groups: bool = field(
        default=False,
        metadata={
            "help": "Drop groups whose completions all scored exactly the same reward, or that hold fewer than two, "
            "at tokenization: their all-zero advantages carry no gradient yet dilute the loss normalizer. Near-ties "
            "are kept, since the rank-based advantage methods train them at full scale."
        },
    )
    loss_type: Literal["grpo", "dapo", "dr_grpo"] = field(
        default="dapo",
        metadata={
            "help": "Loss normalization over the optimizer step's rows, each weighted 1/group_size: 'dapo' (the "
            "weighted token mean, a row weighing w·tokens), 'grpo' (each row's token mean, then the weighted row "
            "mean, a row weighing w) or 'dr_grpo' (the weighted token sum over the summed weights times "
            "max_completion_length, a row weighing w·tokens, length-bias-free)."
        },
    )
    policy_gradient_formulation: Literal["prob_weighted", "reinforce"] = field(
        default="prob_weighted",
        metadata={
            "help": "Per-token policy gradient: 'prob_weighted' (L = -π·A, conservative, with no importance ratio) "
            "or 'reinforce' (L = -log π·A, unscaled, more aggressive and less stable offline)."
        },
    )
    use_detreduce_tsd: bool = field(
        default=False,
        metadata={
            "help": "Use Q_safe int64 DetReduce-TSD order-invariant sums for Dr. GRPO advantage/loss reductions."
        },
    )
    difficulty_anchor_filter: bool = field(
        default=False,
        metadata={
            "help": "Retain 100% frontier groups and deterministic SHA-256 keyed hard/easy anchor rates on train split."
        },
    )
    hard_anchor_keep_rate: float = field(
        default=0.10,
        metadata={"help": "Fraction of all-fail (0/G) groups kept as anchors when difficulty_anchor_filter=True."},
    )
    easy_anchor_keep_rate: float = field(
        default=0.05,
        metadata={"help": "Fraction of all-pass (G/G) groups kept as anchors when difficulty_anchor_filter=True."},
    )
    difficulty_anchor_pass_threshold: float = field(
        default=0.5,
        metadata={
            "help": "Strict reward threshold r > pass_threshold defining a passing completion in "
            "difficulty_anchor_filter (default 0.5 so partial-credit [1.0, 0.15] groups stay frontier)."
        },
    )
    wishart_mobius_lora_weight: float = field(
        default=0.0,
        metadata={
            "help": "Weight of the subcritical Wishart-Mobius LoRA spectral regularizer (0.0 = off)."
        },
    )
    wishart_mobius_lora_a: float = field(
        default=0.15,
        metadata={
            "help": "Subcritical Wishart-Mobius spectral parameter a in (0, 1) with isotropic fixed point 1 - a."
        },
    )
    wishart_mobius_lora_interval: int = field(
        default=8,
        metadata={"help": "Optimizer step interval for Wishart-Mobius LoRA spectral regularization and telemetry."},
    )

    def _validate_fields(self) -> None:
        super()._validate_fields()
        owner = type(self).__name__
        # The ``float | str`` union bypasses the Literal gate: a misspelled sentinel fails only in ``datasets.map``.
        emphasis = self.best_completion_emphasis
        if isinstance(emphasis, str):
            if emphasis != "auto":
                raise ValueError(
                    f"best_completion_emphasis must be 'auto' or a number, got {emphasis!r}; "
                    f"'auto' is the only string sentinel (std-adaptive boost)."
                )
        else:
            require_finite(owner, best_completion_emphasis=emphasis)
            if emphasis != 0.0 and not emphasis > 1.0:
                raise ValueError(
                    f"best_completion_emphasis must be 0.0 (off), a value > 1.0 (a boost), or 'auto', got "
                    f"{emphasis}. The consumer applies the factor only when it exceeds 1.0, so (0.0, 1.0] "
                    f"and negative values are silent no-ops."
                )
        require_finite(owner, ge=0, why=" (0 = no KL term)", kl_beta=self.kl_beta)
        # A floor at or above 0 clamps every negative-advantage token to that constant, zeroing their gradient.
        require_finite(
            owner,
            lt=0,
            why=" (log probabilities are <= 0)",
            **present(min_log_prob=self.min_log_prob, initial_min_log_prob=self.initial_min_log_prob),
        )
        if self.initial_min_log_prob is not None and self.min_log_prob is None:
            raise ValueError(
                f"initial_min_log_prob={self.initial_min_log_prob} schedules min_log_prob, which is unset: there is "
                f"no floor to schedule toward. Set min_log_prob, or drop initial_min_log_prob."
            )
        require_int(
            owner,
            ge=1,
            **present(
                max_prompt_length=self.max_prompt_length,
                max_completion_length=self.max_completion_length,
                wishart_mobius_lora_interval=self.wishart_mobius_lora_interval,
            ),
        )
        require_finite(
            owner,
            ge=0,
            le=1,
            hard_anchor_keep_rate=self.hard_anchor_keep_rate,
            easy_anchor_keep_rate=self.easy_anchor_keep_rate,
        )
        require_finite(
            owner,
            difficulty_anchor_pass_threshold=self.difficulty_anchor_pass_threshold,
        )
        require_finite(owner, ge=0, wishart_mobius_lora_weight=self.wishart_mobius_lora_weight)
        require_finite(
            owner, gt=0, lt=1, why=" (subcritical a < a_c = 1)", wishart_mobius_lora_a=self.wishart_mobius_lora_a
        )
