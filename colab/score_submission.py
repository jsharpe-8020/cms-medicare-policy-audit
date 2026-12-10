#!/usr/bin/env python3
"""Zero-dependency stdlib verifier & leaderboard CLI for the CMS Medicare Policy Audit Benchmark.

Scores any submission JSONL (one JSON object per line with `lcd_id` and `prediction` or
direct prediction fields) against `pipeline/gold_eval_36.jsonl` using `colab/rewards.py`.

Reports BOTH:
  1. `frozen_36`: Exact parity with `colab_run_receipt.json` (36 rows, strict & fence-stripped).
  2. `cleaned_32_clause_only` (Headline Honest Metric):
     - Drops 4 audited rows from `gold_eval_36.jsonl`:
       * L35041 (0.929 5-gram boilerplate overlap with train L36690)
       * L33456 (0.812 5-gram boilerplate overlap with train L33618)
       * L38584 (1.000 intra-gold duplicate of L38566)
       * L38387 (clipped in History/Background with empty gold clauses)
     - Strips prompt-echoed `linked_article_ids` and empty-vs-empty ICD-10 freebies
     - Computes Non-Empty Clinical Criteria F1, Non-Empty Negated Exclusions F1,
       Exclusion Abstention False-Positive Rate, Clause-Only Composite F1,
       Negation Flip Rate, and 1,000-resample 95% Bootstrap Confidence Intervals.
     - Emits anti-gaming flags: mega-clause (>45 words), verbatim prose copy ratio,
       and header-echo detection.

Usage:
    python3 colab/score_submission.py --predictions preds.jsonl --model-name "My Model"
    python3 colab/score_submission.py --baseline header_echo --markdown-card
    python3 colab/score_submission.py --baseline deterministic --markdown-card
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Mapping, Sequence

COLAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = COLAB_DIR.parent
if str(COLAB_DIR) not in sys.path:
    sys.path.insert(0, str(COLAB_DIR))

import rewards  # noqa: E402

DEFAULT_GOLD_PATH = REPO_ROOT / "pipeline" / "gold_eval_36.jsonl"
DEFAULT_DET_PREDS_PATH = REPO_ROOT / "pipeline" / "eval_predictions_deterministic.jsonl"
DEFAULT_EVAL200_PATH = REPO_ROOT / "data" / "cms_mcd" / "eval_200.jsonl"

# Audited 4 rows dropped in Cleaned-32 (disclosed transparently in Benchmark Self-Audit)
CLEANED_32_DROP_REASONS: dict[str, str] = {
    "L35041": "Cross-split syndicated prose overlap (5-gram Jaccard 0.929 with train L36690)",
    "L33456": "Cross-split syndicated prose overlap (5-gram Jaccard 0.812 with train L33618)",
    "L38584": "Intra-gold verbatim duplicate (5-gram Jaccard 1.000 with gold L38566)",
    "L38387": "Preamble-clipped inside History/Background (0 gold clinical criteria, 0 exclusions)",
}

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", flags=re.DOTALL | re.IGNORECASE)
_WORD_RE = re.compile(r"[a-z0-9]+")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def strip_markdown_fences(raw: str) -> str:
    s = (raw or "").strip()
    m = _FENCE_RE.match(s)
    return m.group(1).strip() if m else s


def load_gold_records(gold_path: Path = DEFAULT_GOLD_PATH) -> list[dict[str, Any]]:
    records = [json.loads(line) for line in gold_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return records


def _extract_prediction_text(row: Mapping[str, Any]) -> str:
    if "prediction_raw" in row and isinstance(row["prediction_raw"], str):
        return row["prediction_raw"]
    if "prediction" in row:
        p = row["prediction"]
        return p if isinstance(p, str) else json.dumps(p, ensure_ascii=False)
    if "output" in row:
        o = row["output"]
        return o if isinstance(o, str) else json.dumps(o, ensure_ascii=False)
    # Direct schema object
    if rewards.REQUIRED_KEYS.issubset(row.keys()):
        return json.dumps({k: row[k] for k in sorted(rewards.REQUIRED_KEYS)}, ensure_ascii=False)
    raise ValueError(f"Cannot locate prediction payload in row for lcd_id={row.get('lcd_id')}")


def load_predictions_map(pred_path: Path) -> dict[str, str]:
    preds: dict[str, str] = {}
    for idx, line in enumerate(pred_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        lcd_id = str(row.get("lcd_id") or "").strip()
        if not lcd_id:
            # Fallback if prediction JSON itself holds lcd_id
            raw = _extract_prediction_text(row)
            try:
                parsed = json.loads(strip_markdown_fences(raw))
                lcd_id = str(parsed.get("lcd_id") or "").strip()
            except Exception:
                pass
        if not lcd_id:
            raise ValueError(f"Line {idx} in {pred_path} missing lcd_id")
        preds[lcd_id] = _extract_prediction_text(row)
    return preds


def build_header_echo_predictions(gold_records: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """0-LLM baseline that only echoes prompt-header lcd_id and linked_article_ids."""
    out: dict[str, str] = {}
    for g in gold_records:
        out[g["lcd_id"]] = json.dumps(
            {
                "lcd_id": g["lcd_id"],
                "linked_article_ids": list(g.get("linked_article_ids", [])),
                "added_icd10": [],
                "removed_icd10": [],
                "clinical_criteria_changes": [],
                "negated_exclusions": [],
                "change_category": "admin_only",
            },
            ensure_ascii=False,
        )
    return out


def build_deterministic_predictions(
    gold_records: Sequence[Mapping[str, Any]],
    eval200_path: Path = DEFAULT_EVAL200_PATH,
    det_preds_path: Path = DEFAULT_DET_PREDS_PATH,
) -> dict[str, str]:
    """Load deterministic SQLite/regex baseline predictions (clean-clone safe: uses committed
    pipeline/eval_predictions_deterministic.jsonl when gitignored data/cms_mcd/eval_200.jsonl is absent)."""
    if det_preds_path.exists():
        return load_predictions_map(det_preds_path)
    dp_by_id: dict[str, dict[str, Any]] = {}
    if eval200_path.exists():
        for line in eval200_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            dp_by_id[row["lcd_id"]] = row.get("deterministic_parse", {})
    out: dict[str, str] = {}
    for g in gold_records:
        lid = g["lcd_id"]
        dp = dp_by_id.get(lid, {})
        criteria = list(dp.get("frequency_or_threshold_clauses") or []) + list(
            dp.get("prior_auth_or_doc_triggers") or []
        )
        exclusions = list(dp.get("negated_exclusion_clauses") or [])
        cat = str(dp.get("revision_summary_classified") or "admin_only")
        if cat not in rewards.VALID_CHANGE_CATEGORIES:
            cat = "admin_only"
        out[lid] = json.dumps(
            {
                "lcd_id": lid,
                "linked_article_ids": list(g.get("linked_article_ids", [])),
                "added_icd10": [],
                "removed_icd10": [],
                "clinical_criteria_changes": criteria[:8],
                "negated_exclusions": exclusions[:8],
                "change_category": cat,
            },
            ensure_ascii=False,
        )
    return out


def apply_hybrid_sqlite_overlay(
    preds_map: Mapping[str, str],
    gold_records: Sequence[Mapping[str, Any]],
    strip_fences: bool = True,
) -> dict[str, str]:
    """Hybrid architecture overlay: lock lcd_id + linked_article_ids deterministically from SQLite,
    keeping the LLM's clinical prose & category predictions untouched."""
    out: dict[str, str] = {}
    for g in gold_records:
        lid = g["lcd_id"]
        raw = preds_map.get(lid, "")
        candidate = strip_markdown_fences(raw) if strip_fences else raw
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                obj["lcd_id"] = lid
                obj["linked_article_ids"] = list(g.get("linked_article_ids", []))
                out[lid] = json.dumps(obj, ensure_ascii=False)
                continue
        except Exception:
            pass
        out[lid] = raw
    return out


def _clause_copy_ratio(clause: str, source_prose: str) -> float:
    c_words = _WORD_RE.findall(clause.lower())
    if len(c_words) < 4:
        return 0.0
    src_norm = " ".join(_WORD_RE.findall(source_prose.lower()))
    # Check longest 6-gram exact substring match ratio
    n = min(6, len(c_words))
    hits = 0
    total = max(1, len(c_words) - n + 1)
    for i in range(total):
        gram = " ".join(c_words[i : i + n])
        if gram in src_norm:
            hits += 1
    return hits / total


def bootstrap_ci(values: Sequence[float], n_boot: int = 1000, seed: int = 42) -> dict[str, float] | None:
    if not values:
        return None
    n = len(values)
    mean_val = sum(values) / n
    if n == 1:
        return {"mean": round(mean_val, 4), "ci95_low": round(mean_val, 4), "ci95_high": round(mean_val, 4)}
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    return {"mean": round(mean_val, 4), "ci95_low": round(lo, 4), "ci95_high": round(hi, 4)}


def _classify_failure_modes(
    gold_rec: Mapping[str, Any],
    parsed_pred: Mapping[str, Any] | None,
    breakdown: Mapping[str, Any],
    mega_clause_hit: bool,
) -> list[str]:
    tags: list[str] = []
    sd = breakdown.get("semantic_details") or {}
    gt = gold_rec["ground_truth"]
    if not breakdown["format_valid"]:
        tags.append("JSON Format Error")
    if breakdown["negation_flips"] > 0:
        tags.append("Polarity Flip")
    if gt.get("clinical_criteria_changes") and sd.get("clinical_criteria_f1", 0.0) < 0.50:
        tags.append("Missed Criteria")
    if gt.get("negated_exclusions") and sd.get("negated_exclusions_f1", 0.0) < 0.50:
        tags.append("Missed Exclusion")
    if not gt.get("negated_exclusions") and parsed_pred and parsed_pred.get("negated_exclusions"):
        tags.append("Hallucinated Exclusion")
    if not sd.get("change_category_match", False):
        tags.append("Wrong Revision Category")
    if mega_clause_hit:
        tags.append("Mega-Clause (>45w)")
    return tags


def score_slice(
    gold_records: Sequence[Mapping[str, Any]],
    preds_map: Mapping[str, str],
    strip_fences: bool = False,
    n_boot: int = 1000,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    total_rewards: list[float] = []
    r_fmts: list[float] = []
    r_sems: list[float] = []
    pass_at_1: list[float] = []
    valid_json: list[float] = []
    article_f1s: list[float] = []
    cat_matches: list[float] = []
    neg_flips: list[float] = []
    anti_hack_caps: list[float] = []

    all_crit_f1: list[float] = []
    all_excl_f1: list[float] = []
    nonempty_crit_f1: list[float] = []
    nonempty_excl_f1: list[float] = []
    empty_excl_fp: list[float] = []
    per_row_clause_composite: list[float] = []

    nonempty_added_icd: list[float] = []
    nonempty_removed_icd: list[float] = []

    total_clauses = 0
    mega_clauses = 0
    copy_ratios: list[float] = []
    per_record: list[dict[str, Any]] = []

    for g in gold_records:
        lid = g["lcd_id"]
        gt = g["ground_truth"]
        raw = preds_map.get(lid, "")
        candidate = strip_markdown_fences(raw) if strip_fences else raw
        b = rewards.score_prediction(candidate, gt).to_dict()
        sd = b.get("semantic_details") or {}

        parsed_pred: dict[str, Any] | None = None
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                parsed_pred = obj
        except Exception:
            parsed_pred = None

        row_mega = False
        row_copy_max = 0.0
        if parsed_pred:
            clauses = list(parsed_pred.get("clinical_criteria_changes") or []) + list(
                parsed_pred.get("negated_exclusions") or []
            )
            prose = str(g.get("indication_prose") or "")[:3200]
            for cl in clauses:
                if not isinstance(cl, str):
                    continue
                total_clauses += 1
                wc = len(_WORD_RE.findall(cl))
                if wc > 45:
                    mega_clauses += 1
                    row_mega = True
                cr = _clause_copy_ratio(cl, prose)
                copy_ratios.append(cr)
                if cr > row_copy_max:
                    row_copy_max = cr

        total_rewards.append(b["total_reward"])
        r_fmts.append(b["r_fmt"])
        r_sems.append(b["r_sem"])
        valid_json.append(1.0 if b["format_valid"] else 0.0)
        pass_at_1.append(1.0 if (b["format_valid"] and b["total_reward"] >= 0.85 and b["negation_flips"] == 0) else 0.0)
        art_f1 = float(sd.get("linked_article_f1", 0.0))
        cat_match = bool(sd.get("change_category_match", False))
        crit_f1 = float(sd.get("clinical_criteria_f1", 0.0))
        excl_f1 = float(sd.get("negated_exclusions_f1", 0.0))
        added_f1 = float(sd.get("added_icd10_f1", 0.0))
        removed_f1 = float(sd.get("removed_icd10_f1", 0.0))

        article_f1s.append(art_f1)
        cat_matches.append(1.0 if cat_match else 0.0)
        neg_flips.append(1.0 if b["negation_flips"] > 0 else 0.0)
        anti_hack_caps.append(1.0 if b["anti_hack_capped"] else 0.0)
        all_crit_f1.append(crit_f1)
        all_excl_f1.append(excl_f1)

        row_clause_parts: list[float] = []
        if gt.get("clinical_criteria_changes"):
            nonempty_crit_f1.append(crit_f1)
            row_clause_parts.append(crit_f1)
        if gt.get("negated_exclusions"):
            nonempty_excl_f1.append(excl_f1)
            row_clause_parts.append(excl_f1)
        else:
            fp = 1.0 if (parsed_pred and bool(parsed_pred.get("negated_exclusions"))) else 0.0
            empty_excl_fp.append(fp)

        if row_clause_parts:
            per_row_clause_composite.append(sum(row_clause_parts) / len(row_clause_parts))

        if gt.get("added_icd10"):
            nonempty_added_icd.append(added_f1)
        if gt.get("removed_icd10"):
            nonempty_removed_icd.append(removed_f1)

        failure_tags = _classify_failure_modes(g, parsed_pred, b, row_mega)
        per_record.append(
            {
                "lcd_id": lid,
                "title": g.get("title", ""),
                "stratum": g.get("stratum", ""),
                "status": g.get("status", ""),
                "in_cleaned_32": lid not in CLEANED_32_DROP_REASONS,
                "drop_reason": CLEANED_32_DROP_REASONS.get(lid),
                "total_reward": round(b["total_reward"], 4),
                "format_valid": b["format_valid"],
                "clinical_criteria_f1": round(crit_f1, 4),
                "negated_exclusions_f1": round(excl_f1, 4),
                "linked_article_f1": round(art_f1, 4),
                "change_category_match": cat_match,
                "negation_flips": b["negation_flips"],
                "max_verbatim_copy_ratio": round(row_copy_max, 4),
                "mega_clause_flag": row_mega,
                "failure_tags": failure_tags,
                "prediction_parsed": parsed_pred,
            }
        )

    def _mean(xs: Sequence[float]) -> float | None:
        return round(sum(xs) / len(xs), 4) if xs else None

    crit_mean = _mean(nonempty_crit_f1) or 0.0
    excl_mean = _mean(nonempty_excl_f1) or 0.0
    clause_only_composite = round(0.5 * crit_mean + 0.5 * excl_mean, 4)
    art_mean = _mean(article_f1s) or 0.0

    metrics = {
        "count": len(gold_records),
        "strip_fences": strip_fences,
        "json_validity_rate": _mean(valid_json),
        "pass_at_1_rate": _mean(pass_at_1),
        "mean_total_reward": _mean(total_rewards),
        "total_reward_ci95": bootstrap_ci(total_rewards, n_boot=n_boot),
        "mean_r_fmt": _mean(r_fmts),
        "mean_r_sem": _mean(r_sems),
        "mean_linked_article_f1": art_mean,
        "change_category_accuracy": _mean(cat_matches),
        "mean_clinical_criteria_f1_all": _mean(all_crit_f1),
        "mean_negated_exclusions_f1_all": _mean(all_excl_f1),
        "nonempty_criteria_count": len(nonempty_crit_f1),
        "nonempty_criteria_f1": _mean(nonempty_crit_f1),
        "nonempty_criteria_ci95": bootstrap_ci(nonempty_crit_f1, n_boot=n_boot),
        "nonempty_exclusions_count": len(nonempty_excl_f1),
        "nonempty_exclusions_f1": _mean(nonempty_excl_f1),
        "nonempty_exclusions_ci95": bootstrap_ci(nonempty_excl_f1, n_boot=n_boot),
        "empty_exclusions_count": len(empty_excl_fp),
        "exclusion_abstention_fp_rate": _mean(empty_excl_fp),
        "clause_only_composite_f1": clause_only_composite,
        "clause_only_row_ci95": bootstrap_ci(per_row_clause_composite, n_boot=n_boot),
        "nonempty_added_icd10_count": len(nonempty_added_icd),
        "nonempty_added_icd10_f1": _mean(nonempty_added_icd),
        "nonempty_removed_icd10_count": len(nonempty_removed_icd),
        "nonempty_removed_icd10_f1": _mean(nonempty_removed_icd),
        "negation_flip_rate": _mean(neg_flips),
        "anti_hack_cap_rate": _mean(anti_hack_caps),
        "gaming_telemetry": {
            "total_predicted_clauses": total_clauses,
            "mega_clauses_over_45_words": mega_clauses,
            "mega_clause_rate": round(mega_clauses / total_clauses, 4) if total_clauses else 0.0,
            "mean_verbatim_6gram_copy_ratio": _mean(copy_ratios) or 0.0,
            "header_echo_suspected": bool(art_mean >= 0.95 and clause_only_composite < 0.05),
        },
    }
    return metrics, per_record


def evaluate_submission(
    preds_map: Mapping[str, str],
    model_name: str,
    model_family: str = "unspecified",
    gold_path: Path = DEFAULT_GOLD_PATH,
    split: str = "all",
    hybrid_articles: bool = False,
    n_boot: int = 1000,
) -> dict[str, Any]:
    t0 = time.monotonic()
    gold_all = load_gold_records(gold_path)
    effective_preds = apply_hybrid_sqlite_overlay(preds_map, gold_all) if hybrid_articles else dict(preds_map)

    cleaned_all = [g for g in gold_all if g["lcd_id"] not in CLEANED_32_DROP_REASONS]
    if split == "dev":
        cleaned_slice = cleaned_all[::2]  # deterministic 16-row public dev
    elif split == "test":
        cleaned_slice = cleaned_all[1::2]  # deterministic 16-row test
    else:
        cleaned_slice = cleaned_all

    f36_strict, _ = score_slice(gold_all, effective_preds, strip_fences=False, n_boot=n_boot)
    f36_lenient, _ = score_slice(gold_all, effective_preds, strip_fences=True, n_boot=n_boot)
    c32_strict, c32_rows = score_slice(cleaned_slice, effective_preds, strip_fences=False, n_boot=n_boot)
    c32_lenient, _ = score_slice(cleaned_slice, effective_preds, strip_fences=True, n_boot=n_boot)

    # Stratum breakdown on Cleaned-32
    c32_moldx, _ = score_slice(
        [g for g in cleaned_slice if g.get("stratum") == "moldx_oncology"],
        effective_preds,
        strip_fences=True,
        n_boot=n_boot,
    )
    c32_gen, _ = score_slice(
        [g for g in cleaned_slice if g.get("stratum") != "moldx_oncology"],
        effective_preds,
        strip_fences=True,
        n_boot=n_boot,
    )

    rewards_path = COLAB_DIR / "rewards.py"
    missing_ids = [g["lcd_id"] for g in gold_all if g["lcd_id"] not in effective_preds]
    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)

    receipt = {
        "benchmark": "cms-medicare-policy-audit-v1",
        "model_name": model_name,
        "model_family": model_family,
        "hybrid_sqlite_overlay": hybrid_articles,
        "cleaned_split": split,
        "elapsed_ms": elapsed_ms,
        "missing_lcd_ids": missing_ids,
        "integrity_locks": {
            "gold_eval_36_sha256": sha256_file(gold_path),
            "rewards_py_sha256": sha256_file(rewards_path),
            "cleaned_32_dropped_ids": sorted(CLEANED_32_DROP_REASONS.keys()),
            "cleaned_32_drop_reasons": CLEANED_32_DROP_REASONS,
        },
        "headline_cleaned_32_strict": c32_strict,
        "headline_cleaned_32_fence_stripped": c32_lenient,
        "cleaned_32_by_stratum_fence_stripped": {
            "moldx_oncology": c32_moldx,
            "general": c32_gen,
        },
        "frozen_36_strict": f36_strict,
        "frozen_36_fence_stripped": f36_lenient,
        "per_record_cleaned_32": c32_rows,
    }
    return receipt


def format_markdown_card(receipt: Mapping[str, Any]) -> str:
    c = receipt["headline_cleaned_32_fence_stripped"]
    cs = receipt["headline_cleaned_32_strict"]
    f36 = receipt["frozen_36_strict"]
    ci = c["clause_only_row_ci95"] or {"ci95_low": 0.0, "ci95_high": 0.0}
    gt = c["gaming_telemetry"]
    flags = []
    if gt["header_echo_suspected"]:
        flags.append("HEADER-ECHO")
    if gt["mega_clauses_over_45_words"] > 0:
        flags.append(f"MEGA-CLAUSE({gt['mega_clauses_over_45_words']})")
    if gt["mean_verbatim_6gram_copy_ratio"] > 0.60:
        flags.append(f"HIGH-COPY({gt['mean_verbatim_6gram_copy_ratio']:.0%})")
    flag_str = ", ".join(flags) if flags else "CLEAN"
    return "\n".join(
        [
            f"### CMS Medicare Policy Audit — Verification Card",
            f"- **Model:** `{receipt['model_name']}` (family: `{receipt['model_family']}`, hybrid SQLite: `{receipt['hybrid_sqlite_overlay']}`)",
            f"- **Headline Cleaned-32 Clause-Only F1 (fence-stripped):** **{c['clause_only_composite_f1']:.1%}** (row 95% CI: `{ci['ci95_low']:.1%}`–`{ci['ci95_high']:.1%}`)",
            f"  - Non-empty Clinical Criteria F1 (`n={c['nonempty_criteria_count']}`): **{c['nonempty_criteria_f1']:.1%}**",
            f"  - Non-empty Negated Exclusions F1 (`n={c['nonempty_exclusions_count']}`): **{c['nonempty_exclusions_f1']:.1%}**",
            f"  - Empty-Exclusion Abstention FP Rate (`n={c['empty_exclusions_count']}`): **{c['exclusion_abstention_fp_rate']:.1%}**",
            f"  - Revision Category Acc: **{c['change_category_accuracy']:.1%}** | Negation Flip Rate: **{c['negation_flip_rate']:.1%}**",
            f"- **JSON Validity:** strict `{cs['json_validity_rate']:.1%}` / fence-stripped `{c['json_validity_rate']:.1%}`",
            f"- **Frozen-36 Parity (strict total reward):** `{f36['mean_total_reward']:.4f}` | Pass@1: `{f36['pass_at_1_rate']:.1%}`",
            f"- **Anti-Gaming Check:** `{flag_str}` (copy ratio `{gt['mean_verbatim_6gram_copy_ratio']:.1%}`, scored in `{receipt['elapsed_ms']} ms`)",
            f"- **SHA-256 Locks:** gold=`{receipt['integrity_locks']['gold_eval_36_sha256'][:12]}` rewards=`{receipt['integrity_locks']['rewards_py_sha256'][:12]}`",
        ]
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score CMS Medicare LCD predictions with SHA-256 locks and 95% CIs.")
    parser.add_argument("-p", "--predictions", type=Path, help="Path to submission JSONL file.")
    parser.add_argument(
        "--baseline",
        choices=["header_echo", "deterministic"],
        help="Run a built-in reference baseline instead of a submission file.",
    )
    parser.add_argument("--model-name", default="Unnamed Submission", help="Display name for receipt.")
    parser.add_argument("--model-family", default="unspecified", help="Model family (e.g., qwen, claude, gemini, rules).")
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD_PATH, help="Path to gold_eval_36.jsonl.")
    parser.add_argument("--split", choices=["all", "dev", "test"], default="all", help="Cleaned-32 split slice.")
    parser.add_argument("--hybrid-articles", action="store_true", help="Overlay deterministic SQLite lcd_id/article IDs.")
    parser.add_argument("--out", type=Path, help="Optional output path for full JSON receipt.")
    parser.add_argument("-m", "--markdown-card", action="store_true", help="Print a paste-ready X/GitHub verification card.")
    parser.add_argument("--n-boot", type=int, default=1000, help="Bootstrap resamples for 95% CIs.")
    args = parser.parse_args(argv)

    gold_records = load_gold_records(args.gold)
    if args.baseline == "header_echo":
        preds = build_header_echo_predictions(gold_records)
        mname = args.model_name if args.model_name != "Unnamed Submission" else "0-LLM Header-Echo Loophole Test"
        mfam = "rules-zero-llm"
    elif args.baseline == "deterministic":
        preds = build_deterministic_predictions(gold_records)
        mname = args.model_name if args.model_name != "Unnamed Submission" else "Deterministic SQLite + Regex"
        mfam = "rules-sqlite-regex"
    elif args.predictions:
        preds = load_predictions_map(args.predictions)
        mname = args.model_name
        mfam = args.model_family
    else:
        parser.error("Pass either --predictions PATH or --baseline {header_echo,deterministic}")
        return 2

    receipt = evaluate_submission(
        preds_map=preds,
        model_name=mname,
        model_family=mfam,
        gold_path=args.gold,
        split=args.split,
        hybrid_articles=args.hybrid_articles,
        n_boot=args.n_boot,
    )

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.markdown_card:
        print(format_markdown_card(receipt))
    else:
        compact = {k: v for k, v in receipt.items() if k != "per_record_cleaned_32"}
        print(json.dumps(compact, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
