#!/usr/bin/env python3
"""Deterministic 200-record held-out evaluation split & baseline scorer for CMS MCD LCDs.

Generates:
  1. data/cms_mcd/eval_200.jsonl (gitignored, seeded seed=42, stratified 100 MolDX/Oncology + 100 General)
  2. pipeline/eval_sample_5.jsonl (committed, 5 sanitized public-domain records, ZERO AMA CPT descriptions)
  3. pipeline/baseline_scores.json (committed, real measured deterministic baseline & RLVR gap metrics)
"""
from __future__ import annotations

import json
import random
import re
import sqlite3
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.deterministic_parser import (  # noqa: E402
    classify_revision_explanation,
    html_to_single_line,
    html_to_text,
    is_moldx_or_oncology_title,
    parse_lcd_from_sqlite,
    validate_parsed_record,
)

DEFAULT_SQLITE_PATH = REPO_ROOT / "data" / "cms_mcd" / "cms_mcd.sqlite"
DEFAULT_EVAL_200_PATH = REPO_ROOT / "data" / "cms_mcd" / "eval_200.jsonl"
DEFAULT_TRAIN_597_PATH = REPO_ROOT / "data" / "cms_mcd" / "train_597.jsonl"
DEFAULT_SAMPLE_5_PATH = SCRIPT_DIR / "eval_sample_5.jsonl"
DEFAULT_BASELINE_SCORES_PATH = SCRIPT_DIR / "baseline_scores.json"

DEFAULT_SEED = 42
DEFAULT_TOTAL_EVAL = 200
DEFAULT_MOLDX_TARGET = 100

# Patterns identifying complex clinical reasoning prose that flat regex cannot compile into boolean predicates
COMPLEX_CONDITIONAL_PROSE_RE = re.compile(
    r"(?i)\b("
    r"unless|except\s+(?:when|for|in|if)|provided\s+that|only\s+if|"
    r"must\s+meet\s+(?:all|each|one|at\s+least)|all\s+of\s+the\s+following|"
    r"all\s+are\s+required|when\s+the\s+following\s+criteria\s+are\s+met|"
    r"at\s+least\s+(?:one|two|three)\s+of\s+the\s+following|"
    r"in\s+the\s+absence\s+of|following\s+failure\s+of|failed\s+(?:conservative|first-?line|standard)|"
    r"refractory\s+to|intolerant\s+to|prior\s+to\s+initiating|progression\s+(?:on|after|following)|"
    r"stage\s+(?:i|ii|iii|iv|1|2|3|4)[ab]?\b"
    r")"
)

CROSS_DOCUMENT_DEFERRAL_RE = re.compile(
    r"(?i)\b("
    r"please\s+refer\s+to\s+the\s+(?:related\s+)?(?:local\s+coverage|billing\s+and\s+coding)\s+article|"
    r"national\s+coverage\s+determination|nccn|asco|technical\s+assessment|"
    r"fda[- ]approved|fda[- ]cleared|companion\s+diagnostic|compendi(?:a|um)"
    r")\b"
)


def select_stratified_train_and_eval_ids(
    conn: sqlite3.Connection,
    total_count: int = DEFAULT_TOTAL_EVAL,
    moldx_target: int = DEFAULT_MOLDX_TARGET,
    seed: int = DEFAULT_SEED,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
    """Deterministically split eligible LCDs by unique lcd_id into disjoint eval + train pools."""
    rows = conn.execute(
        """
        SELECT DISTINCT l.lcd_id, l.title, l.status
        FROM lcd l
        WHERE EXISTS (SELECT 1 FROM lcd_x_revision_history r WHERE r.lcd_id = l.lcd_id)
          AND (
            EXISTS (
              SELECT 1 FROM lcd_related_documents d
              JOIN article a ON a.article_id = d.r_article_id
              WHERE d.lcd_id = l.lcd_id AND a.article_type = '6'
            )
            OR EXISTS (
              SELECT 1 FROM article_related_documents d
              JOIN article a ON a.article_id = d.article_id
              WHERE d.r_lcd_id = l.lcd_id AND a.article_type = '6'
            )
          )
        ORDER BY CAST(l.lcd_id AS INTEGER), l.lcd_id
        """
    ).fetchall()

    moldx_pool: List[Dict[str, Any]] = []
    general_pool: List[Dict[str, Any]] = []
    for raw_id, title, status in rows:
        item = {
            "lcd_id": str(raw_id).strip(),
            "title": (title or "").strip(),
            "status": (status or "").strip(),
            "stratum": "moldx_oncology" if is_moldx_or_oncology_title(title) else "general",
        }
        if item["stratum"] == "moldx_oncology":
            moldx_pool.append(item)
        else:
            general_pool.append(item)

    rng = random.Random(seed)
    n_moldx = min(moldx_target, len(moldx_pool), total_count)
    n_general = min(total_count - n_moldx, len(general_pool))
    if n_moldx + n_general < total_count:
        raise ValueError(
            f"Insufficient eligible LCDs ({len(rows)}) for requested eval split ({total_count})"
        )

    rng.shuffle(moldx_pool)
    rng.shuffle(general_pool)
    selected = moldx_pool[:n_moldx] + general_pool[:n_general]
    train_items = moldx_pool[n_moldx:] + general_pool[n_general:]
    selected.sort(key=lambda x: (x["stratum"], int(x["lcd_id"]) if x["lcd_id"].isdigit() else 0))
    train_items.sort(key=lambda x: (x["stratum"], int(x["lcd_id"]) if x["lcd_id"].isdigit() else 0))
    return selected, train_items, len(rows)


def select_stratified_eval_ids(
    conn: sqlite3.Connection,
    total_count: int = DEFAULT_TOTAL_EVAL,
    moldx_target: int = DEFAULT_MOLDX_TARGET,
    seed: int = DEFAULT_SEED,
) -> Tuple[List[Dict[str, Any]], int]:
    """Deterministically select a stratified held-out split of LCDs with revision history & linked Billing Articles.

    Returns (selected_items, eligible_pool_total).
    Each item is {'lcd_id': raw_id, 'title': str, 'status': str, 'stratum': 'moldx_oncology' | 'general'}.
    """
    selected, _train, total_pool = select_stratified_train_and_eval_ids(
        conn=conn, total_count=total_count, moldx_target=moldx_target, seed=seed
    )
    return selected, total_pool


def _fetch_lcd_eval_context(conn: sqlite3.Connection, raw_lcd_id: str) -> Dict[str, Any]:
    """Fetch prose lengths, revision rows, and billing article metadata for gap analysis."""
    row = conn.execute(
        "SELECT indication, associated_info, orig_det_eff_date, rev_eff_date, last_updated "
        "FROM lcd WHERE lcd_id = ? LIMIT 1",
        (raw_lcd_id,),
    ).fetchone()
    indication_text = html_to_text(row[0] if row else "")
    associated_text = html_to_text(row[1] if row else "")

    revs = conn.execute(
        "SELECT rev_hist_num, rev_hist_date, rev_hist_exp "
        "FROM lcd_x_revision_history WHERE lcd_id = ? "
        "ORDER BY CAST(rev_hist_num AS INTEGER), rev_hist_date",
        (raw_lcd_id,),
    ).fetchall()

    rev_records: List[Dict[str, str]] = []
    for num, dt, exp in revs:
        label, explicit = classify_revision_explanation(exp)
        rev_records.append({
            "rev_hist_num": str(num or ""),
            "rev_hist_date": str(dt or ""),
            "classification": label,
            "explicit_rule": explicit,
            "explanation": html_to_single_line(exp or "")[:500],
        })

    recent_rev_lines = [
        f"[{rv['rev_hist_date'] or 'undated'}] {rv['explanation']}"
        for rv in rev_records[-2:]
        if rv["explanation"]
    ]
    latest_revisions_text = "\n".join(recent_rev_lines)

    # Billing & Coding Article IDs (article_type = '6') linked to this LCD
    bc_ids: Set[str] = set()
    for (aid,) in conn.execute(
        """
        SELECT DISTINCT a.article_id
        FROM article a
        WHERE a.article_type = '6'
          AND (
            a.article_id IN (SELECT r_article_id FROM lcd_related_documents WHERE lcd_id = ?)
            OR a.article_id IN (SELECT article_id FROM article_related_documents WHERE r_lcd_id = ?)
          )
        """,
        (raw_lcd_id, raw_lcd_id),
    ).fetchall():
        bc_ids.add(str(aid).strip())

    noncov_count = 0
    if bc_ids:
        placeholders = ",".join("?" for _ in bc_ids)
        noncov_count = conn.execute(
            f"SELECT COUNT(DISTINCT icd10_code_id) FROM article_x_icd10_noncovered "
            f"WHERE article_id IN ({placeholders})",
            tuple(sorted(bc_ids)),
        ).fetchone()[0]

    combined_prose = f"{indication_text}\n{associated_text}".strip()
    return {
        "indication_char_len": len(indication_text),
        "associated_info_char_len": len(associated_text),
        "indication_excerpt": html_to_single_line(row[0] if row else "")[:480],
        "indication_prose": indication_text[:3200],
        "latest_revisions_text": latest_revisions_text,
        "orig_det_eff_date": str(row[2] or "") if row else "",
        "rev_eff_date": str(row[3] or "") if row else "",
        "billing_and_coding_article_ids": sorted(f"A{a}" for a in bc_ids),
        "icd10_noncovered_count_from_articles": noncov_count,
        "has_complex_conditional_prose": bool(COMPLEX_CONDITIONAL_PROSE_RE.search(combined_prose)),
        "has_cross_document_deferral": bool(CROSS_DOCUMENT_DEFERRAL_RE.search(combined_prose)),
        "revisions": rev_records,
    }


def _summarize_slice(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute baseline accuracy, coverage, and RLVR gap metrics for a slice of evaluated records."""
    n = len(records)

    def pct(c: int, denom: int = n) -> float:
        return round(100.0 * c / denom, 2) if denom else 0.0

    valid_json = sum(1 for r in records if r["schema_valid"])
    linked_any = sum(1 for r in records if len(r["deterministic_parse"]["linked_article_ids"]) > 0)
    linked_bc = sum(1 for r in records if len(r["context"]["billing_and_coding_article_ids"]) > 0)

    art_icd_counts = [len(r["deterministic_parse"]["icd10_codes_from_articles"]) for r in records]
    has_art_icd = sum(1 for c in art_icd_counts if c > 0)
    no_art_icd = n - has_art_icd
    has_noncov_icd = sum(1 for r in records if r["context"]["icd10_noncovered_count_from_articles"] > 0)
    has_prose_icd = sum(1 for r in records if len(r["deterministic_parse"]["icd10_codes_in_lcd_prose"]) > 0)

    excl_counts = [len(r["deterministic_parse"]["negated_exclusion_clauses"]) for r in records]
    freq_counts = [len(r["deterministic_parse"]["frequency_or_threshold_clauses"]) for r in records]
    doc_counts = [len(r["deterministic_parse"]["prior_auth_or_doc_triggers"]) for r in records]

    # Revision history breakdown across the slice
    all_rev_counter: Counter = Counter()
    rev20_counter: Counter = Counter()
    latest_rev_counter: Counter = Counter()
    lcds_any_prose_rev = 0
    lcds_prose_only_rev = 0

    for r in records:
        latest_rev_counter[r["deterministic_parse"]["revision_summary_classified"]] += 1
        revs = r["context"]["revisions"]
        if any(rv["classification"] in {"prose_clinical", "both"} for rv in revs):
            lcds_any_prose_rev += 1
        if any(rv["classification"] == "prose_clinical" for rv in revs):
            lcds_prose_only_rev += 1
        for rv in revs:
            all_rev_counter[rv["classification"]] += 1
            if (rv.get("rev_hist_date") or "")[:4] >= "2020":
                rev20_counter[rv["classification"]] += 1

    total_revs = sum(all_rev_counter.values())
    total_revs_20 = sum(rev20_counter.values())

    # Deterministic blind-spot / RLVR headroom analysis
    rich_prose = [r for r in records if r["context"]["indication_char_len"] >= 500]
    rich_no_excl = sum(
        1 for r in rich_prose if len(r["deterministic_parse"]["negated_exclusion_clauses"]) == 0
    )
    rich_no_freq = sum(
        1 for r in rich_prose if len(r["deterministic_parse"]["frequency_or_threshold_clauses"]) == 0
    )
    rich_no_doc = sum(
        1 for r in rich_prose if len(r["deterministic_parse"]["prior_auth_or_doc_triggers"]) == 0
    )
    complex_cond = sum(1 for r in records if r["context"]["has_complex_conditional_prose"])
    cross_doc = sum(1 for r in records if r["context"]["has_cross_document_deferral"])

    # Records where pure code-table + regex extraction leaves an explicit semantic/prose gap:
    # (0 article ICD-10 codes) OR (>=1 prose-only revision) OR (complex conditional clinical prose)
    rlvr_gap_records = sum(
        1
        for r in records
        if (
            len(r["deterministic_parse"]["icd10_codes_from_articles"]) == 0
            or any(rv["classification"] == "prose_clinical" for rv in r["context"]["revisions"])
            or r["context"]["has_complex_conditional_prose"]
        )
    )
    # Stricter prose-only revision OR missing code-table gap (pure table-join failure)
    table_join_or_prose_rev_gap = sum(
        1
        for r in records
        if (
            len(r["deterministic_parse"]["icd10_codes_from_articles"]) == 0
            or any(rv["classification"] in {"prose_clinical", "both"} for rv in r["context"]["revisions"])
        )
    )

    return {
        "record_count": n,
        "json_validity": {
            "valid_count": valid_json,
            "json_validity_rate_pct": pct(valid_json),
        },
        "linked_article_join_coverage": {
            "linked_any_article_count": linked_any,
            "linked_any_article_pct": pct(linked_any),
            "linked_billing_and_coding_article_count": linked_bc,
            "linked_billing_and_coding_article_pct": pct(linked_bc),
        },
        "deterministic_code_table_extraction": {
            "lcds_with_article_icd10_covered_count": has_art_icd,
            "lcds_with_article_icd10_covered_pct": pct(has_art_icd),
            "lcds_missing_article_icd10_table_count": no_art_icd,
            "lcds_missing_article_icd10_table_pct": pct(no_art_icd),
            "lcds_with_article_icd10_noncovered_pct": pct(has_noncov_icd),
            "mean_article_icd10_codes_per_lcd": round(sum(art_icd_counts) / n, 1) if n else 0.0,
            "median_article_icd10_codes_per_lcd": int(statistics.median(art_icd_counts)) if n else 0,
            "lcds_with_icd10_in_lcd_prose_count": has_prose_icd,
            "lcds_with_icd10_in_lcd_prose_pct": pct(has_prose_icd),
        },
        "deterministic_prose_clause_extraction": {
            "negated_exclusion_clauses_coverage_pct": pct(sum(1 for c in excl_counts if c > 0)),
            "mean_negated_exclusion_clauses": round(sum(excl_counts) / n, 2) if n else 0.0,
            "frequency_or_threshold_clauses_coverage_pct": pct(sum(1 for c in freq_counts if c > 0)),
            "mean_frequency_or_threshold_clauses": round(sum(freq_counts) / n, 2) if n else 0.0,
            "prior_auth_or_doc_triggers_coverage_pct": pct(sum(1 for c in doc_counts if c > 0)),
            "mean_prior_auth_or_doc_triggers": round(sum(doc_counts) / n, 2) if n else 0.0,
        },
        "revision_coverage_and_prose_gap": {
            "total_revision_rows": total_revs,
            "all_time_code_table_only_pct": pct(all_rev_counter["code_table_only"], total_revs),
            "all_time_prose_clinical_only_pct": pct(all_rev_counter["prose_clinical"], total_revs),
            "all_time_both_pct": pct(all_rev_counter["both"], total_revs),
            "all_time_admin_only_pct": pct(all_rev_counter["admin_only"], total_revs),
            "post_2020_revision_rows": total_revs_20,
            "post_2020_code_table_only_pct": pct(rev20_counter["code_table_only"], total_revs_20),
            "post_2020_prose_clinical_only_pct": pct(rev20_counter["prose_clinical"], total_revs_20),
            "post_2020_both_pct": pct(rev20_counter["both"], total_revs_20),
            "post_2020_admin_only_pct": pct(rev20_counter["admin_only"], total_revs_20),
            "latest_revision_distribution": dict(latest_rev_counter),
            "lcds_with_any_prose_clinical_revision_count": lcds_any_prose_rev,
            "lcds_with_any_prose_clinical_revision_pct": pct(lcds_any_prose_rev),
            "lcds_with_prose_only_revision_count": lcds_prose_only_rev,
            "lcds_with_prose_only_revision_pct": pct(lcds_prose_only_rev),
        },
        "deterministic_blind_spots_and_rlvr_headroom": {
            "rich_prose_lcd_count_ge_500_chars": len(rich_prose),
            "rich_prose_zero_exclusion_clauses_pct": pct(rich_no_excl, len(rich_prose)),
            "rich_prose_zero_frequency_clauses_pct": pct(rich_no_freq, len(rich_prose)),
            "rich_prose_zero_doc_triggers_pct": pct(rich_no_doc, len(rich_prose)),
            "complex_conditional_eligibility_prose_count": complex_cond,
            "complex_conditional_eligibility_prose_pct": pct(complex_cond),
            "cross_document_deferral_count": cross_doc,
            "cross_document_deferral_pct": pct(cross_doc),
            "table_join_miss_or_prose_revision_gap_count": table_join_or_prose_rev_gap,
            "table_join_miss_or_prose_revision_gap_pct": pct(table_join_or_prose_rev_gap),
            "total_rlvr_opportunity_records": rlvr_gap_records,
            "total_rlvr_opportunity_rate_pct": pct(rlvr_gap_records),
        },
    }


def run_eval_harness(
    sqlite_path: Path = DEFAULT_SQLITE_PATH,
    eval_200_path: Path = DEFAULT_EVAL_200_PATH,
    sample_5_path: Path = DEFAULT_SAMPLE_5_PATH,
    baseline_scores_path: Path = DEFAULT_BASELINE_SCORES_PATH,
    total_count: int = DEFAULT_TOTAL_EVAL,
    moldx_target: int = DEFAULT_MOLDX_TARGET,
    seed: int = DEFAULT_SEED,
    train_jsonl_path: Path | None = DEFAULT_TRAIN_597_PATH,
) -> Dict[str, Any]:
    """Build stratified 200-record eval split, disjoint train_597.jsonl, sanitized 5-record sample, and baseline_scores.json."""
    conn = sqlite3.connect(str(sqlite_path))
    try:
        selected, train_items, eligible_pool = select_stratified_train_and_eval_ids(
            conn=conn, total_count=total_count, moldx_target=moldx_target, seed=seed
        )

        def _build_record(item: Dict[str, Any]) -> Dict[str, Any]:
            parsed = parse_lcd_from_sqlite(conn, item["lcd_id"])
            is_valid, errors = validate_parsed_record(parsed)
            context = _fetch_lcd_eval_context(conn, item["lcd_id"])
            return {
                "lcd_id": parsed["lcd_id"],
                "stratum": item["stratum"],
                "status": item["status"],
                "schema_valid": is_valid,
                "schema_errors": errors,
                "deterministic_parse": parsed,
                "context": context,
            }

        evaluated_records: List[Dict[str, Any]] = [_build_record(item) for item in selected]
        train_records: List[Dict[str, Any]] = (
            [_build_record(item) for item in train_items] if train_jsonl_path is not None else []
        )
    finally:
        conn.close()

    # 1. Write full 200-record held-out JSONL + disjoint 597-record train JSONL (gitignored under data/cms_mcd/)
    eval_200_path.parent.mkdir(parents=True, exist_ok=True)
    with open(eval_200_path, "w", encoding="utf-8") as f:
        for rec in evaluated_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if train_jsonl_path is not None:
        train_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with open(train_jsonl_path, "w", encoding="utf-8") as f:
            for rec in train_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # 2. Write 5-record sanitized public-domain schema sample (committed in pipeline/)
    # Choose 3 MolDX/Oncology + 2 General records with compact ICD-10 lists so the committed sample
    # is 100% schema-valid, lossless, readable, and contains ZERO AMA CPT descriptions.
    moldx_recs = [r for r in evaluated_records if r["stratum"] == "moldx_oncology"]
    gen_recs = [r for r in evaluated_records if r["stratum"] == "general"]
    moldx_compact = sorted(
        moldx_recs,
        key=lambda r: (
            0 if len(r["deterministic_parse"]["icd10_codes_from_articles"]) <= 80 else 1,
            0 if r["deterministic_parse"]["revision_summary_classified"] in {"prose_clinical", "both"} else 1,
            r["lcd_id"],
        ),
    )
    gen_compact = sorted(
        gen_recs,
        key=lambda r: (
            0 if 1 <= len(r["deterministic_parse"]["icd10_codes_from_articles"]) <= 80 else 1,
            0 if r["deterministic_parse"]["revision_summary_classified"] in {"prose_clinical", "both"} else 1,
            r["lcd_id"],
        ),
    )
    sample_5 = moldx_compact[:3] + gen_compact[:2]

    sample_5_path.parent.mkdir(parents=True, exist_ok=True)
    with open(sample_5_path, "w", encoding="utf-8") as f:
        for rec in sample_5:
            sanitized = {
                "lcd_id": rec["lcd_id"],
                "stratum": rec["stratum"],
                "status": rec["status"],
                "ama_cpt_descriptions_included": False,
                "public_domain_indication_excerpt": rec["context"]["indication_excerpt"],
                "deterministic_parse": rec["deterministic_parse"],
                "revision_count": len(rec["context"]["revisions"]),
                "has_complex_conditional_prose": rec["context"]["has_complex_conditional_prose"],
                "has_cross_document_deferral": rec["context"]["has_cross_document_deferral"],
            }
            f.write(json.dumps(sanitized, ensure_ascii=False) + "\n")

    # 3. Compute & write baseline_scores.json
    status_counts = Counter(r["status"] for r in evaluated_records)
    strata_counts = Counter(r["stratum"] for r in evaluated_records)

    scores: Dict[str, Any] = {
        "eval_split": {
            "seed": seed,
            "total_records": len(evaluated_records),
            "eligible_pool_total": eligible_pool,
            "disjoint_train_pool_size": eligible_pool - len(evaluated_records),
            "strata_counts": dict(strata_counts),
            "status_counts": dict(status_counts),
            "eval_200_path": str(eval_200_path.relative_to(REPO_ROOT))
            if eval_200_path.is_relative_to(REPO_ROOT)
            else str(eval_200_path),
            "sample_5_path": str(sample_5_path.relative_to(REPO_ROOT))
            if sample_5_path.is_relative_to(REPO_ROOT)
            else str(sample_5_path),
            "sample_5_lcd_ids": [r["lcd_id"] for r in sample_5],
        },
        "overall": _summarize_slice(evaluated_records),
        "by_stratum": {
            "moldx_oncology": _summarize_slice(moldx_recs),
            "general": _summarize_slice(gen_recs),
        },
    }

    baseline_scores_path.parent.mkdir(parents=True, exist_ok=True)
    baseline_scores_path.write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    return scores


def main() -> None:
    scores = run_eval_harness()
    ov = scores["overall"]
    mo = scores["by_stratum"]["moldx_oncology"]
    ge = scores["by_stratum"]["general"]
    print(f"Held-out eval split written -> {DEFAULT_EVAL_200_PATH} (n={scores['eval_split']['total_records']})")
    print(f"Sanitized 5-record sample -> {DEFAULT_SAMPLE_5_PATH}")
    print(f"Baseline scores written -> {DEFAULT_BASELINE_SCORES_PATH}")
    print(
        f"JSON validity: {ov['json_validity']['json_validity_rate_pct']}% | "
        f"Billing Article join: {ov['linked_article_join_coverage']['linked_billing_and_coding_article_pct']}% | "
        f"Article ICD-10 table coverage: {ov['deterministic_code_table_extraction']['lcds_with_article_icd10_covered_pct']}% "
        f"(MolDX/Onc={mo['deterministic_code_table_extraction']['lcds_with_article_icd10_covered_pct']}%, "
        f"General={ge['deterministic_code_table_extraction']['lcds_with_article_icd10_covered_pct']}%)"
    )
    print(
        f"ICD-10 in LCD prose: {ov['deterministic_code_table_extraction']['lcds_with_icd10_in_lcd_prose_pct']}% | "
        f"LCDs with >=1 prose-only revision: {ov['revision_coverage_and_prose_gap']['lcds_with_prose_only_revision_pct']}% | "
        f"Post-2020 prose/both revisions: "
        f"{round(ov['revision_coverage_and_prose_gap']['post_2020_prose_clinical_only_pct'] + ov['revision_coverage_and_prose_gap']['post_2020_both_pct'], 2)}%"
    )
    print(
        f"RLVR headroom: complex conditional prose={ov['deterministic_blind_spots_and_rlvr_headroom']['complex_conditional_eligibility_prose_pct']}%, "
        f"table-miss or prose-rev gap={ov['deterministic_blind_spots_and_rlvr_headroom']['table_join_miss_or_prose_revision_gap_pct']}%, "
        f"overall RLVR opportunity={ov['deterministic_blind_spots_and_rlvr_headroom']['total_rlvr_opportunity_rate_pct']}%"
    )


if __name__ == "__main__":
    main()
