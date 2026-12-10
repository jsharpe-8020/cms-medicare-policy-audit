"""Anti-reward-hacking Format-vs-Semantic RLVR verifier for CMS Medicare LCD + Billing Article deltas.

Standalone stdlib-only module (zero GPU / third-party dependencies required) designed for
GRPO (Group Relative Policy Optimization) post-training on Colab Ultra and local evaluation.

Reward decomposition:
    - Format score   r_fmt in [0.0, 0.25]
    - Semantic score r_sem in [0.0, 0.75]
    - Anti-reward-hack gate: if r_sem == 0.0 on a non-empty ground-truth delta,
      total reward is strictly capped at <= 0.15 even when JSON formatting is 100% valid.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import re
from typing import Any, Mapping, Sequence


# ---------------------------------------------------------------------------
# Canonical CMS Delta Schema Constants
# ---------------------------------------------------------------------------

REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "lcd_id",
        "linked_article_ids",
        "added_icd10",
        "removed_icd10",
        "clinical_criteria_changes",
        "negated_exclusions",
        "change_category",
    }
)

VALID_CHANGE_CATEGORIES: frozenset[str] = frozenset(
    {
        "code_table_only",
        "prose_clinical",
        "both",
        "admin_only",
    }
)

# CMS LCD ID: e.g. L34220, L38966
LCD_ID_RE = re.compile(r"^L\d{5}$")

# CMS Billing & Coding Article ID: A5xxxx or A6xxxx (CMS rolled past A59999; 890 A5xxxx + 182 A6xxxx in 2026-12-09 bulk dump)
ARTICLE_ID_RE = re.compile(r"^A[56]\d{4}$")

# ICD-10-CM code syntax: e.g. M54.50, C50.911, U07.1, Z85.3, S06.0X0A, E11
ICD10_CM_RE = re.compile(r"^[A-Z][0-9][0-9AB](?:\.[0-9A-Z]{1,4})?$")

# Optional reasoning block stripped before JSON parsing when present
_THINK_BLOCK_RE = re.compile(r"^\s*<think>.*?</think>\s*", flags=re.DOTALL)

# Reward budget constants
FORMAT_MAX: float = 0.25
SEMANTIC_MAX: float = 0.75
ANTI_HACK_CAP: float = 0.15
NEGATION_FLIP_PENALTY_PER_CLAUSE: float = 0.25

# Relative semantic component weights (sum == 1.0)
SEMANTIC_WEIGHTS: dict[str, float] = {
    "added_icd10": 0.22,
    "removed_icd10": 0.22,
    "linked_article_ids": 0.14,
    "change_category": 0.12,
    "clinical_criteria_changes": 0.12,
    "negated_exclusions": 0.18,
}

# Polarity / negation cues for CMS coverage prose
_NEGATION_RE = re.compile(
    r"\b(?:"
    r"not\s+covered|non[- ]?covered|not\s+medically\s+necessary|"
    r"not\s+reasonable\s+and\s+necessary|not\s+reimbursable|not\s+eligible|"
    r"not\s+indicated|not\s+proven|not\s+supported|not\s+payable|"
    r"never\s+covered|no\s+coverage|without\s+coverage|"
    r"excluded|excludes|exclusion|prohibited|denied|deny|denial|"
    r"investigational|experimental|unproven|contraindicated|"
    r"not|no|never|neither|nor|none|without|cannot|can't|won't|isn't|aren't|doesn't|don't"
    r")\b",
    flags=re.IGNORECASE,
)

_AFFIRMATIVE_RE = re.compile(
    r"\b(?:"
    r"covered|reimbursable|eligible|approved|indicated|"
    r"medically\s+necessary|reasonable\s+and\s+necessary|"
    r"allowed|payable|permitted|reimbursed"
    r")\b",
    flags=re.IGNORECASE,
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "will",
        "with",
        # Polarity carrier tokens excluded from content-alignment tokens so
        # flipped-polarity clauses still align on topic and trigger the flip check
        "not",
        "no",
        "never",
        "non",
        "covered",
        "noncovered",
        "excluded",
        "excludes",
        "exclusion",
        "reimbursable",
        "eligible",
        "approved",
        "denied",
        "deny",
        "payable",
        "permitted",
        "allowed",
        "coverage",
    }
)


# ---------------------------------------------------------------------------
# Structured Result Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class FormatScoreResult:
    r_fmt: float
    valid: bool
    parsed: dict[str, Any] | None
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SemanticScoreResult:
    r_sem: float
    added_icd10_f1: float
    removed_icd10_f1: float
    linked_article_f1: float
    change_category_match: float
    clinical_criteria_f1: float
    negated_exclusions_f1: float
    lcd_id_match: bool
    negation_flips: int
    negation_flip_penalty: float
    substantive_match_zero: bool
    non_empty_gt_delta: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RewardBreakdown:
    total_reward: float
    r_fmt: float
    r_sem: float
    anti_hack_capped: bool
    format_valid: bool
    negation_flips: int
    negation_flip_penalty: float
    format_errors: list[str]
    semantic_details: SemanticScoreResult | None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        return data


@dataclass
class GRPOAdvantageResult:
    advantages: list[float]
    mean: float
    std: float
    all_equal: bool
    collapsed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


# ---------------------------------------------------------------------------
# Parsing & Format Scoring (r_fmt in [0.0, 0.25])
# ---------------------------------------------------------------------------

def _strip_optional_wrappers(raw_text: str) -> str:
    """Strip leading <think>...</think> block if present and trim outer whitespace."""
    text = raw_text.strip()
    if text.startswith("<think>"):
        text = _THINK_BLOCK_RE.sub("", text).strip()
    return text


def score_format(prediction: str | Mapping[str, Any]) -> FormatScoreResult:
    """Validate JSON syntax, exact schema keys, field types, and CMS ID/code regexes.

    Returns r_fmt in [0.0, 0.25].
    Broken JSON, non-object JSON, or extra unexpected keys fail cleanly with r_fmt = 0.0.
    """
    errors: list[str] = []

    if isinstance(prediction, Mapping):
        obj: Any = dict(prediction)
    elif isinstance(prediction, str):
        cleaned = _strip_optional_wrappers(prediction)
        if not cleaned or not cleaned.startswith("{"):
            return FormatScoreResult(
                r_fmt=0.0,
                valid=False,
                parsed=None,
                errors=["invalid_json: output is not a JSON object"],
            )
        try:
            obj = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            return FormatScoreResult(
                r_fmt=0.0,
                valid=False,
                parsed=None,
                errors=[f"invalid_json: {exc.msg}"],
            )
    else:
        return FormatScoreResult(
            r_fmt=0.0,
            valid=False,
            parsed=None,
            errors=[f"invalid_type: expected str or dict, got {type(prediction).__name__}"],
        )

    if not isinstance(obj, dict):
        return FormatScoreResult(
            r_fmt=0.0,
            valid=False,
            parsed=None,
            errors=["invalid_json: top-level JSON value must be an object"],
        )

    present_keys = set(obj.keys())
    extra_keys = sorted(present_keys - REQUIRED_KEYS)
    missing_keys = sorted(REQUIRED_KEYS - present_keys)

    if extra_keys:
        errors.append(f"extra_keys: {extra_keys}")
        return FormatScoreResult(r_fmt=0.0, valid=False, parsed=obj, errors=errors)

    r_fmt = 0.05  # Valid JSON object without unexpected keys

    if missing_keys:
        errors.append(f"missing_keys: {missing_keys}")
    else:
        r_fmt += 0.08  # Exact required key set

    # Type & enum checks (0.06 max)
    type_ok = True
    list_str_fields = (
        "linked_article_ids",
        "added_icd10",
        "removed_icd10",
        "clinical_criteria_changes",
        "negated_exclusions",
    )

    if "lcd_id" in obj and not isinstance(obj["lcd_id"], str):
        type_ok = False
        errors.append("type_error: lcd_id must be a string")

    for lf in list_str_fields:
        if lf in obj:
            val = obj[lf]
            if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
                type_ok = False
                errors.append(f"type_error: {lf} must be a list of strings")

    if "change_category" in obj:
        cat = obj["change_category"]
        if not isinstance(cat, str) or cat not in VALID_CHANGE_CATEGORIES:
            type_ok = False
            errors.append(
                f"invalid_category: {cat!r} not in {sorted(VALID_CHANGE_CATEGORIES)}"
            )
    else:
        type_ok = False

    if type_ok and not missing_keys:
        r_fmt += 0.06

    # Syntax regex checks (0.06 max = 0.02 lcd_id + 0.02 A5xxxx articles + 0.02 ICD-10-CM)
    lcd_val = obj.get("lcd_id")
    if isinstance(lcd_val, str) and LCD_ID_RE.match(lcd_val.strip()):
        r_fmt += 0.02
    else:
        errors.append(f"invalid_lcd_id: {lcd_val!r} (expected Lxxxxx)")

    art_vals = obj.get("linked_article_ids")
    if isinstance(art_vals, list) and all(isinstance(x, str) for x in art_vals):
        bad_articles = [a for a in art_vals if not ARTICLE_ID_RE.match(a.strip())]
        if bad_articles:
            errors.append(f"invalid_article_ids: {bad_articles} (expected A5xxxx)")
        else:
            r_fmt += 0.02
    else:
        errors.append("invalid_article_ids: missing or non-list")

    icd_ok = True
    for code_field in ("added_icd10", "removed_icd10"):
        vals = obj.get(code_field)
        if isinstance(vals, list) and all(isinstance(x, str) for x in vals):
            bad_codes = [c for c in vals if not ICD10_CM_RE.match(c.strip().upper())]
            if bad_codes:
                icd_ok = False
                errors.append(f"invalid_icd10 ({code_field}): {bad_codes}")
        else:
            icd_ok = False
            errors.append(f"invalid_icd10 ({code_field}): missing or non-list")
    if icd_ok:
        r_fmt += 0.02

    r_fmt = round(min(FORMAT_MAX, max(0.0, r_fmt)), 6)
    valid = len(errors) == 0
    return FormatScoreResult(r_fmt=r_fmt, valid=valid, parsed=obj, errors=errors)


# ---------------------------------------------------------------------------
# Semantic Scoring Helpers (r_sem in [0.0, 0.75])
# ---------------------------------------------------------------------------

def _normalize_code_set(items: Sequence[str] | None) -> set[str]:
    if not items:
        return set()
    return {str(x).strip().upper() for x in items if isinstance(x, str) and x.strip()}


def set_f1(predicted: set[str], ground_truth: set[str]) -> float:
    """Compute exact Set F1. Returns 1.0 only if both sets are empty; 0.0 if one is empty."""
    if not predicted and not ground_truth:
        return 1.0
    if not predicted or not ground_truth:
        return 0.0
    tp = len(predicted & ground_truth)
    if tp == 0:
        return 0.0
    precision = tp / len(predicted)
    recall = tp / len(ground_truth)
    return 2.0 * precision * recall / (precision + recall)


def _content_tokens(text: str) -> set[str]:
    """Extract normalized topic/content tokens excluding stopwords and polarity carriers."""
    tokens = re.findall(r"[a-z0-9]+(?:\.[0-9a-z]+)?", text.lower())
    return {t for t in tokens if len(t) > 1 and t not in _STOPWORDS}


def _all_tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+(?:\.[0-9a-z]+)?", text.lower()))


def detect_polarity(clause: str) -> int:
    """Classify coverage polarity of a CMS policy clause.

    Returns:
        -1 : negated / excluded (e.g., "not covered", "excluded", "investigational")
        +1 : affirmative coverage (e.g., "covered", "medically necessary", "reimbursable")
         0 : neutral / descriptive
    """
    if _NEGATION_RE.search(clause):
        return -1
    if _AFFIRMATIVE_RE.search(clause):
        return 1
    return 0


def _token_f1(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    overlap = len(a & b)
    if overlap == 0:
        return 0.0
    p = overlap / len(a)
    r = overlap / len(b)
    return 2.0 * p * r / (p + r)


def score_clause_list(
    pred_clauses: Sequence[str],
    gt_clauses: Sequence[str],
    *,
    check_polarity: bool = False,
) -> tuple[float, int]:
    """Compute clause-level token overlap F1, with optional polarity-flip detection.

    Returns:
        (f1_score in [0.0, 1.0], negation_flip_count)
    """
    pred_clean = [c.strip() for c in pred_clauses if isinstance(c, str) and c.strip()]
    gt_clean = [c.strip() for c in gt_clauses if isinstance(c, str) and c.strip()]

    if not pred_clean and not gt_clean:
        return 1.0, 0
    if not pred_clean or not gt_clean:
        return 0.0, 0

    negation_flips = 0
    recall_scores: list[float] = []

    for g in gt_clean:
        g_content = _content_tokens(g)
        g_all = _all_tokens(g)
        g_pol = detect_polarity(g)

        best_idx = -1
        best_content_sim = -1.0
        for idx, p in enumerate(pred_clean):
            p_content = _content_tokens(p)
            sim = _token_f1(p_content, g_content) if (p_content or g_content) else _token_f1(_all_tokens(p), g_all)
            if sim > best_content_sim:
                best_content_sim = sim
                best_idx = idx

        best_p = pred_clean[best_idx]
        p_pol = detect_polarity(best_p)

        if check_polarity and best_content_sim >= 0.35:
            # Explicit polarity flip detection:
            # e.g., GT says "not covered" (-1) while prediction says "covered" (+1) or drops negation (0)
            if (g_pol == -1 and p_pol != -1) or (g_pol == 1 and p_pol == -1):
                negation_flips += 1
                recall_scores.append(0.0)
                continue

        # Combine content similarity with full-token overlap when polarity agrees
        full_sim = _token_f1(_all_tokens(best_p), g_all)
        recall_scores.append(0.5 * best_content_sim + 0.5 * full_sim)

    precision_scores: list[float] = []
    for p in pred_clean:
        p_content = _content_tokens(p)
        p_all = _all_tokens(p)
        p_pol = detect_polarity(p)

        best_score = 0.0
        for g in gt_clean:
            g_content = _content_tokens(g)
            g_all = _all_tokens(g)
            g_pol = detect_polarity(g)
            content_sim = _token_f1(p_content, g_content) if (p_content or g_content) else _token_f1(p_all, g_all)
            if check_polarity and content_sim >= 0.35 and (
                (g_pol == -1 and p_pol != -1) or (g_pol == 1 and p_pol == -1)
            ):
                sim = 0.0
            else:
                sim = 0.5 * content_sim + 0.5 * _token_f1(p_all, g_all)
            if sim > best_score:
                best_score = sim
        precision_scores.append(best_score)

    recall = sum(recall_scores) / len(gt_clean)
    precision = sum(precision_scores) / len(pred_clean)
    if precision + recall == 0.0:
        return 0.0, negation_flips
    f1 = 2.0 * precision * recall / (precision + recall)
    return f1, negation_flips


def is_non_empty_delta(ground_truth: Mapping[str, Any]) -> bool:
    """Return True if ground truth represents a real non-empty policy/code delta."""
    list_fields = (
        "linked_article_ids",
        "added_icd10",
        "removed_icd10",
        "clinical_criteria_changes",
        "negated_exclusions",
    )
    if any(bool(ground_truth.get(k)) for k in list_fields):
        return True
    return str(ground_truth.get("change_category", "")).strip() != "admin_only"


def score_semantic(
    parsed_pred: Mapping[str, Any],
    ground_truth: Mapping[str, Any],
) -> SemanticScoreResult:
    """Score semantic correctness against a verified CMS revision oracle (r_sem in [0.0, 0.75])."""
    pred_added = _normalize_code_set(parsed_pred.get("added_icd10"))
    gt_added = _normalize_code_set(ground_truth.get("added_icd10"))

    pred_removed = _normalize_code_set(parsed_pred.get("removed_icd10"))
    gt_removed = _normalize_code_set(ground_truth.get("removed_icd10"))

    pred_articles = _normalize_code_set(parsed_pred.get("linked_article_ids"))
    gt_articles = _normalize_code_set(ground_truth.get("linked_article_ids"))

    pred_clin = parsed_pred.get("clinical_criteria_changes") or []
    gt_clin = ground_truth.get("clinical_criteria_changes") or []
    if not isinstance(pred_clin, list):
        pred_clin = []

    pred_neg = parsed_pred.get("negated_exclusions") or []
    gt_neg = ground_truth.get("negated_exclusions") or []
    if not isinstance(pred_neg, list):
        pred_neg = []

    added_f1 = set_f1(pred_added, gt_added)
    removed_f1 = set_f1(pred_removed, gt_removed)
    article_f1 = set_f1(pred_articles, gt_articles)
    clin_f1, _ = score_clause_list(pred_clin, gt_clin, check_polarity=False)
    neg_f1, negation_flips = score_clause_list(pred_neg, gt_neg, check_polarity=True)

    pred_cat = str(parsed_pred.get("change_category", "")).strip()
    gt_cat = str(ground_truth.get("change_category", "")).strip()
    cat_match = 1.0 if (pred_cat == gt_cat and gt_cat in VALID_CHANGE_CATEGORIES) else 0.0

    pred_lcd = str(parsed_pred.get("lcd_id", "")).strip().upper()
    gt_lcd = str(ground_truth.get("lcd_id", "")).strip().upper()
    lcd_match = pred_lcd == gt_lcd and bool(gt_lcd)

    non_empty = is_non_empty_delta(ground_truth)

    # Determine which substantive fields are active (non-empty in GT or hallucinated in pred)
    substantive_fields: dict[str, tuple[float, bool]] = {
        "added_icd10": (added_f1, bool(gt_added or pred_added)),
        "removed_icd10": (removed_f1, bool(gt_removed or pred_removed)),
        "linked_article_ids": (article_f1, bool(gt_articles or pred_articles)),
        "clinical_criteria_changes": (clin_f1, bool(gt_clin or pred_clin)),
        "negated_exclusions": (neg_f1, bool(gt_neg or pred_neg)),
    }

    has_gt_substantive = any(
        bool(x) for x in (gt_added, gt_removed, gt_articles, gt_clin, gt_neg)
    )
    active_substantive_scores = [
        score for _, (score, is_active) in substantive_fields.items() if is_active
    ]
    substantive_match_zero = has_gt_substantive and (
        not active_substantive_scores or all(s == 0.0 for s in active_substantive_scores)
    )

    negation_flip_penalty = round(
        negation_flips * NEGATION_FLIP_PENALTY_PER_CLAUSE, 6
    )

    if substantive_match_zero:
        # Anti-reward-hack enforcement: dummy empty-list JSON or 0%-overlap output
        # gets ZERO semantic credit even if change_category was guessed correctly.
        r_sem = 0.0
    else:
        weighted_sum = 0.0
        weight_total = 0.0

        # Always include change_category
        weighted_sum += SEMANTIC_WEIGHTS["change_category"] * cat_match
        weight_total += SEMANTIC_WEIGHTS["change_category"]

        for field_name, (f_score, is_active) in substantive_fields.items():
            if is_active:
                w = SEMANTIC_WEIGHTS[field_name]
                weighted_sum += w * f_score
                weight_total += w

        raw_ratio = (weighted_sum / weight_total) if weight_total > 0.0 else 0.0
        if not lcd_match:
            raw_ratio *= 0.85

        r_sem = max(
            0.0,
            min(SEMANTIC_MAX, round(SEMANTIC_MAX * raw_ratio - negation_flip_penalty, 6)),
        )

    return SemanticScoreResult(
        r_sem=r_sem,
        added_icd10_f1=round(added_f1, 6),
        removed_icd10_f1=round(removed_f1, 6),
        linked_article_f1=round(article_f1, 6),
        change_category_match=cat_match,
        clinical_criteria_f1=round(clin_f1, 6),
        negated_exclusions_f1=round(neg_f1, 6),
        lcd_id_match=lcd_match,
        negation_flips=negation_flips,
        negation_flip_penalty=negation_flip_penalty,
        substantive_match_zero=substantive_match_zero,
        non_empty_gt_delta=non_empty,
    )


# ---------------------------------------------------------------------------
# Unified Verifiable Reward (Format + Semantic + Anti-Reward-Hack Gate)
# ---------------------------------------------------------------------------

def score_prediction(
    prediction: str | Mapping[str, Any],
    ground_truth: Mapping[str, Any],
) -> RewardBreakdown:
    """Compute combined Format-vs-Semantic reward with anti-reward-hack capping.

    Rules:
        1. r_fmt in [0.0, 0.25]
        2. r_sem in [0.0, 0.75]
        3. Anti-reward-hack gate: if r_sem == 0.0 on a non-empty ground-truth delta,
           total_reward is capped at <= 0.15 even when r_fmt == 0.25.
    """
    fmt = score_format(prediction)

    if fmt.parsed is None:
        return RewardBreakdown(
            total_reward=0.0,
            r_fmt=0.0,
            r_sem=0.0,
            anti_hack_capped=False,
            format_valid=False,
            negation_flips=0,
            negation_flip_penalty=0.0,
            format_errors=fmt.errors,
            semantic_details=None,
        )

    # If extra unexpected keys were smuggled in, fail format cleanly and gate semantic credit
    if any(err.startswith("extra_keys:") for err in fmt.errors):
        return RewardBreakdown(
            total_reward=0.0,
            r_fmt=0.0,
            r_sem=0.0,
            anti_hack_capped=False,
            format_valid=False,
            negation_flips=0,
            negation_flip_penalty=0.0,
            format_errors=fmt.errors,
            semantic_details=None,
        )

    sem = score_semantic(fmt.parsed, ground_truth)
    raw_total = round(fmt.r_fmt + sem.r_sem, 6)

    anti_hack_capped = False
    if sem.non_empty_gt_delta and sem.r_sem == 0.0:
        if raw_total > ANTI_HACK_CAP:
            anti_hack_capped = True
        total_reward = min(raw_total, ANTI_HACK_CAP)
    else:
        total_reward = min(1.0, max(0.0, raw_total))

    return RewardBreakdown(
        total_reward=round(total_reward, 6),
        r_fmt=fmt.r_fmt,
        r_sem=sem.r_sem,
        anti_hack_capped=anti_hack_capped,
        format_valid=fmt.valid,
        negation_flips=sem.negation_flips,
        negation_flip_penalty=sem.negation_flip_penalty,
        format_errors=fmt.errors,
        semantic_details=sem,
    )


# ---------------------------------------------------------------------------
# Exact GRPO Group Advantage Computation
# ---------------------------------------------------------------------------

def compute_group_advantages(
    rewards: Sequence[float],
    eps: float = 1e-12,
) -> GRPOAdvantageResult:
    """Compute exact GRPO normalized group advantages with zero-std collapse detection.

    For group rewards r_1..r_G:
        A_i = (r_i - mean(r)) / std(r)

    If std(r) <= eps (all rewards identical / group collapsed), returns exact 0.0 for every
    element with all_equal=True and collapsed=True — never NaN or Inf.
    """
    vals = [float(r) for r in rewards]
    n = len(vals)
    if n == 0:
        return GRPOAdvantageResult(
            advantages=[],
            mean=0.0,
            std=0.0,
            all_equal=True,
            collapsed=True,
        )

    if not all(math.isfinite(v) for v in vals):
        raise ValueError("rewards must contain only finite numbers")

    mean = sum(vals) / n
    variance = sum((v - mean) ** 2 for v in vals) / n
    std = math.sqrt(variance)

    if std <= eps or (max(vals) - min(vals)) <= eps:
        return GRPOAdvantageResult(
            advantages=[0.0] * n,
            mean=mean,
            std=0.0,
            all_equal=True,
            collapsed=True,
        )

    advantages = [(v - mean) / std for v in vals]
    return GRPOAdvantageResult(
        advantages=advantages,
        mean=mean,
        std=std,
        all_equal=False,
        collapsed=False,
    )


# ---------------------------------------------------------------------------
# TRL GRPOTrainer Reward Function Wrappers
# ---------------------------------------------------------------------------

def _extract_completion_text(completion: Any) -> str:
    """Extract assistant text from either raw string or TRL chat-message completion."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, Mapping) and "content" in last:
            return str(last["content"])
    if isinstance(completion, Mapping) and "content" in completion:
        return str(completion["content"])
    return str(completion)


def _normalize_ground_truth(gt: Any) -> Mapping[str, Any]:
    if isinstance(gt, Mapping):
        return gt
    if isinstance(gt, str):
        return json.loads(gt)
    raise TypeError(f"Unsupported ground_truth type: {type(gt).__name__}")


def trl_cms_reward_func(
    completions: Sequence[Any],
    ground_truth: Sequence[Any],
    **kwargs: Any,
) -> list[float]:
    """Primary TRL GRPOTrainer reward function returning combined anti-hack rewards."""
    scores: list[float] = []
    for comp, gt in zip(completions, ground_truth):
        text = _extract_completion_text(comp)
        gt_obj = _normalize_ground_truth(gt)
        scores.append(score_prediction(text, gt_obj).total_reward)
    return scores


def trl_format_reward_func(
    completions: Sequence[Any],
    **kwargs: Any,
) -> list[float]:
    """Auxiliary diagnostic TRL reward function (r_fmt in [0.0, 0.25]) for logging."""
    return [score_format(_extract_completion_text(c)).r_fmt for c in completions]


def trl_semantic_reward_func(
    completions: Sequence[Any],
    ground_truth: Sequence[Any],
    **kwargs: Any,
) -> list[float]:
    """Auxiliary diagnostic TRL reward function (r_sem in [0.0, 0.75]) for logging."""
    scores: list[float] = []
    for comp, gt in zip(completions, ground_truth):
        text = _extract_completion_text(comp)
        gt_obj = _normalize_ground_truth(gt)
        scores.append(score_prediction(text, gt_obj).r_sem)
    return scores
