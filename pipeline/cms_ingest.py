#!/usr/bin/env python3
"""Reproducible CMS Medicare Coverage Database (MCD) downloader, SQLite loader, and empirical reporter.

Downloads real public federal bulk exports (all_lcd.zip, all_article.zip),
unpacks nested CSV archives cleanly, loads real tables & exact columns into SQLite
(explicitly excluding AMA CPT long_description / short_description columns so ZERO
AMA CPT code descriptions are copied or redistributed), and emits
pipeline/cms_empirical_report.json with real measured counts and revision-history
classification answering Gemini 4 Carbon High's core empirical question.
"""
from __future__ import annotations

import csv
import io
import json
import os
import sqlite3
import sys
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

csv.field_size_limit(sys.maxsize)

# Allow running both as `python3 pipeline/cms_ingest.py` and as `pipeline.cms_ingest`
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.deterministic_parser import (  # noqa: E402
    classify_revision_explanation,
    html_to_single_line,
    is_moldx_or_oncology_title,
    is_strict_moldx,
)

FETCH_DATE = "2026-12-09"

SOURCE_URLS: Dict[str, str] = {
    "all_lcd.zip": "https://downloads.cms.gov/medicare-coverage-database/downloads/exports/all_lcd.zip",
    "all_article.zip": "https://downloads.cms.gov/medicare-coverage-database/downloads/exports/all_article.zip",
}

DEFAULT_DATA_DIR = REPO_ROOT / "data" / "cms_mcd"
DEFAULT_SQLITE_PATH = DEFAULT_DATA_DIR / "cms_mcd.sqlite"
DEFAULT_REPORT_PATH = SCRIPT_DIR / "cms_empirical_report.json"

# Exact real CSVs to load into SQLite from each unpacked archive.
# AMA CPT description columns are stripped from HCPC code tables at ingest time.
CPT_REDACTED_COLUMNS: Dict[str, Set[str]] = {
    "lcd_x_hcpc_code": {"long_description", "short_description"},
    "article_x_hcpc_code": {"long_description", "short_description"},
}

LCD_TABLES_TO_LOAD: Tuple[str, ...] = (
    "lcd",
    "lcd_related_documents",
    "lcd_x_revision_history",
    "lcd_x_contractor",
    "contractor",
    "lcd_x_hcpc_code",
    "lcd_x_hcpc_code_group",
)

ARTICLE_TABLES_TO_LOAD: Tuple[str, ...] = (
    "article",
    "article_type_lookup",
    "article_related_documents",
    "article_x_revision_history",
    "article_x_contractor",
    "article_x_icd10_covered",
    "article_x_icd10_covered_group",
    "article_x_icd10_noncovered",
    "article_x_hcpc_code",
    "article_x_hcpc_code_group",
)

SQLITE_INDEXES: Tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS idx_lcd_id ON lcd(lcd_id)",
    "CREATE INDEX IF NOT EXISTS idx_lcd_status ON lcd(status)",
    "CREATE INDEX IF NOT EXISTS idx_lrd_lcd_id ON lcd_related_documents(lcd_id)",
    "CREATE INDEX IF NOT EXISTS idx_lrd_r_article_id ON lcd_related_documents(r_article_id)",
    "CREATE INDEX IF NOT EXISTS idx_lcd_rev_lcd_id ON lcd_x_revision_history(lcd_id)",
    "CREATE INDEX IF NOT EXISTS idx_lcd_con_lcd_id ON lcd_x_contractor(lcd_id)",
    "CREATE INDEX IF NOT EXISTS idx_article_id ON article(article_id)",
    "CREATE INDEX IF NOT EXISTS idx_article_type ON article(article_type)",
    "CREATE INDEX IF NOT EXISTS idx_article_status ON article(status)",
    "CREATE INDEX IF NOT EXISTS idx_ard_article_id ON article_related_documents(article_id)",
    "CREATE INDEX IF NOT EXISTS idx_ard_r_lcd_id ON article_related_documents(r_lcd_id)",
    "CREATE INDEX IF NOT EXISTS idx_art_rev_art_id ON article_x_revision_history(article_id)",
    "CREATE INDEX IF NOT EXISTS idx_art_icd_cov_art_id ON article_x_icd10_covered(article_id)",
    "CREATE INDEX IF NOT EXISTS idx_art_icd_cov_code ON article_x_icd10_covered(icd10_code_id)",
    "CREATE INDEX IF NOT EXISTS idx_art_icd_non_art_id ON article_x_icd10_noncovered(article_id)",
    "CREATE INDEX IF NOT EXISTS idx_art_hcpc_art_id ON article_x_hcpc_code(article_id)",
)


def download_zip_if_missing(url: str, dest: Path, timeout: int = 120) -> Path:
    """Download a CMS bulk ZIP if absent or empty, verifying it is a valid non-empty ZIP."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or dest.stat().st_size == 0:
        tmp = dest.with_suffix(".zip.part")
        req = urllib.request.Request(
            url, headers={"User-Agent": "cms-mcd-empirical-ingest/1.0"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as out:
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                out.write(chunk)
        tmp.replace(dest)

    if dest.stat().st_size == 0 or not zipfile.is_zipfile(dest):
        raise ValueError(f"Downloaded file is not a valid non-empty ZIP: {dest}")
    return dest


def unpack_csvs_from_zip(zip_path: Path, out_dir: Path) -> Tuple[List[str], Dict[str, Path]]:
    """Unpack CSVs from an outer CMS ZIP, cleanly recursing into any nested *_csv.zip archives.

    Returns (inner_zip_names, {csv_filename: extracted_path}).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    inner_zips: List[str] = []
    extracted: Dict[str, Path] = {}

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = Path(info.filename).name
            lower = name.lower()
            if lower.endswith(".zip"):
                inner_zips.append(name)
                with zipfile.ZipFile(io.BytesIO(zf.read(info.filename)), "r") as inner:
                    for i2 in inner.infolist():
                        if i2.is_dir():
                            continue
                        n2 = Path(i2.filename).name
                        if n2.lower().endswith(".csv"):
                            target = out_dir / n2
                            with inner.open(i2, "r") as src, open(target, "wb") as dst:
                                dst.write(src.read())
                            extracted[n2] = target
            elif lower.endswith(".csv"):
                target = out_dir / name
                with zf.open(info, "r") as src, open(target, "wb") as dst:
                    dst.write(src.read())
                extracted[name] = target

    return inner_zips, extracted


def count_csv_rows(csv_path: Path) -> int:
    """Accurately count data rows in a CMS CSV (handling embedded newlines in HTML cells)."""
    with open(csv_path, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            return 0
        return sum(1 for _ in reader)


def _sanitize_identifier(name: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in name.strip())
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"col_{cleaned}"
    return cleaned


def load_csv_into_sqlite(
    conn: sqlite3.Connection,
    table_name: str,
    csv_path: Path,
    exclude_columns: Optional[Set[str]] = None,
) -> Tuple[List[str], int]:
    """Load an exact CMS CSV into SQLite, optionally dropping specified columns (e.g., CPT descriptions)."""
    exclude = exclude_columns or set()
    with open(csv_path, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.reader(f)
        raw_header = next(reader, None)
        if not raw_header:
            raise ValueError(f"CSV has no header: {csv_path}")

        keep_indices: List[int] = []
        columns: List[str] = []
        for idx, col in enumerate(raw_header):
            col_clean = _sanitize_identifier(col)
            if col_clean in exclude:
                continue
            keep_indices.append(idx)
            columns.append(col_clean)

        safe_table = _sanitize_identifier(table_name)
        conn.execute(f'DROP TABLE IF EXISTS "{safe_table}"')
        col_defs = ", ".join(f'"{c}" TEXT' for c in columns)
        conn.execute(f'CREATE TABLE "{safe_table}" ({col_defs})')

        placeholders = ", ".join("?" for _ in columns)
        col_list = ", ".join(f'"{c}"' for c in columns)
        insert_sql = f'INSERT INTO "{safe_table}" ({col_list}) VALUES ({placeholders})'

        batch: List[Tuple[str, ...]] = []
        row_count = 0
        for row in reader:
            # Pad short rows defensively, slice to kept columns
            if len(row) < len(raw_header):
                row = row + [""] * (len(raw_header) - len(row))
            batch.append(tuple(row[i] for i in keep_indices))
            row_count += 1
            if len(batch) >= 5000:
                conn.executemany(insert_sql, batch)
                batch.clear()
        if batch:
            conn.executemany(insert_sql, batch)

    return columns, row_count


def _classify_revision_set(rows: Iterable[Tuple[str, str]]) -> Dict[str, Any]:
    """Compute exact 4-way classification + Carbon High headline percentages for (date, explanation) rows."""
    counts: Counter = Counter()
    fallback_unmatched = 0
    total = 0
    for _dt, exp in rows:
        total += 1
        label, explicit = classify_revision_explanation(exp)
        counts[label] += 1
        if not explicit:
            fallback_unmatched += 1

    def pct(n: int) -> float:
        return round((100.0 * n / total), 2) if total else 0.0

    code_only = counts["code_table_only"]
    prose_only = counts["prose_clinical"]
    both = counts["both"]
    admin_only = counts["admin_only"]
    mentions_code = code_only + both
    mentions_prose = prose_only + both

    return {
        "total_rows": total,
        "exclusive_counts": {
            "code_table_only": code_only,
            "prose_clinical": prose_only,
            "both": both,
            "admin_only": admin_only,
            "admin_only_explicit_rule": admin_only - fallback_unmatched,
            "admin_only_fallback_generic": fallback_unmatched,
        },
        "exclusive_pcts": {
            "code_table_only_pct": pct(code_only),
            "prose_clinical_pct": pct(prose_only),
            "both_pct": pct(both),
            "admin_only_pct": pct(admin_only),
        },
        "headline_pcts": {
            "mentions_structured_code_or_table_edit_pct": pct(mentions_code),
            "mentions_prose_clinical_criteria_edit_pct": pct(mentions_prose),
            "administrative_or_annual_review_only_pct": pct(admin_only),
        },
    }


def build_empirical_report(
    conn: sqlite3.Connection,
    zip_stats: Dict[str, Any],
    csv_inventory: Dict[str, Dict[str, int]],
    loaded_table_schemas: Dict[str, List[str]],
    fetch_date: str = FETCH_DATE,
) -> Dict[str, Any]:
    """Query SQLite to measure all empirical CMS MCD counts, linkages, and revision splits."""
    cur = conn.cursor()

    # 1. LCD counts
    lcd_rows = cur.execute(
        "SELECT lcd_id, title, keywords, status, indication, diagnoses_support, "
        "diagnoses_dont_support, coding_guidelines, doc_reqs, util_guide, "
        "associated_info, summary_of_evidence, analysis_of_evidence FROM lcd"
    ).fetchall()
    lcd_status = Counter(r[3] for r in lcd_rows)
    moldx_strict_rows = [r for r in lcd_rows if is_strict_moldx(r[1], r[2])]
    moldx_onc_rows = [r for r in lcd_rows if is_moldx_or_oncology_title(r[1])]
    moldx_onc_status = Counter(r[3] for r in moldx_onc_rows)

    # CR 10901 legacy column emptiness check
    col_names = [
        "indication",
        "diagnoses_support",
        "diagnoses_dont_support",
        "coding_guidelines",
        "doc_reqs",
        "util_guide",
        "associated_info",
        "summary_of_evidence",
        "analysis_of_evidence",
    ]
    nonempty_lcd_cols: Dict[str, int] = {}
    for idx, cname in enumerate(col_names, start=4):
        nonempty_lcd_cols[cname] = sum(
            1 for r in lcd_rows if len(html_to_single_line(r[idx])) > 10
        )

    # 2. Article counts + article_type_lookup
    art_type_names = dict(
        cur.execute("SELECT article_type_id, description FROM article_type_lookup").fetchall()
    )
    art_rows = cur.execute(
        "SELECT article_id, article_type, status FROM article"
    ).fetchall()
    art_status = Counter(r[2] for r in art_rows)
    art_types = Counter(r[1] for r in art_rows)
    bc_rows = [r for r in art_rows if r[1] == "6"]
    bc_status = Counter(r[2] for r in bc_rows)

    by_article_type = {
        art_type_names.get(tid, f"type_{tid}"): {
            "article_type_id": tid,
            "count": cnt,
        }
        for tid, cnt in sorted(art_types.items(), key=lambda kv: -kv[1])
    }

    # 3. LCD <-> Article linkages (both directions)
    art_type_by_id = {r[0]: r[1] for r in art_rows}
    all_lcd_ids = {r[0] for r in lcd_rows}

    lcd_to_articles: Dict[str, Set[str]] = {}
    for lid, aid in cur.execute(
        "SELECT lcd_id, r_article_id FROM lcd_related_documents "
        "WHERE r_article_id IS NOT NULL AND TRIM(r_article_id) != ''"
    ).fetchall():
        if lid in all_lcd_ids:
            lcd_to_articles.setdefault(lid, set()).add(aid.strip())
    for aid, lid in cur.execute(
        "SELECT article_id, r_lcd_id FROM article_related_documents "
        "WHERE r_lcd_id IS NOT NULL AND TRIM(r_lcd_id) != ''"
    ).fetchall():
        if lid in all_lcd_ids:
            lcd_to_articles.setdefault(lid, set()).add(aid.strip())

    lcds_any_article = len(lcd_to_articles)
    lcds_billing_article = sum(
        1
        for arts in lcd_to_articles.values()
        if any(art_type_by_id.get(a) == "6" for a in arts)
    )
    lcds_a5xxxx = sum(
        1 for arts in lcd_to_articles.values() if any(a.startswith("5") for a in arts)
    )
    lcds_a6xxxx = sum(
        1 for arts in lcd_to_articles.values() if any(a.startswith("6") for a in arts)
    )

    # ICD-10 and HCPC table stats (counts & IDs only, ZERO CPT descriptions)
    arts_with_icd10_cov = {
        r[0]
        for r in cur.execute(
            "SELECT DISTINCT article_id FROM article_x_icd10_covered"
        ).fetchall()
    }
    lcds_joined_icd10 = sum(
        1 for arts in lcd_to_articles.values() if arts & arts_with_icd10_cov
    )
    icd10_cov_rows = cur.execute(
        "SELECT COUNT(*) FROM article_x_icd10_covered"
    ).fetchone()[0]
    icd10_cov_unique = cur.execute(
        "SELECT COUNT(DISTINCT icd10_code_id) FROM article_x_icd10_covered"
    ).fetchone()[0]
    icd10_noncov_rows = cur.execute(
        "SELECT COUNT(*) FROM article_x_icd10_noncovered"
    ).fetchone()[0]
    art_hcpc_rows = cur.execute(
        "SELECT COUNT(*) FROM article_x_hcpc_code"
    ).fetchone()[0]
    lcd_hcpc_rows = cur.execute(
        "SELECT COUNT(*) FROM lcd_x_hcpc_code"
    ).fetchone()[0]

    # 4. Revision history classification (Core Carbon High empirical question)
    lcd_revs = cur.execute(
        "SELECT rev_hist_date, rev_hist_exp FROM lcd_x_revision_history"
    ).fetchall()
    art_revs = cur.execute(
        "SELECT rev_hist_date, rev_hist_exp FROM article_x_revision_history"
    ).fetchall()

    lcd_revs_2020 = [r for r in lcd_revs if (r[0] or "")[:4] >= "2020"]
    art_revs_2020 = [r for r in art_revs if (r[0] or "")[:4] >= "2020"]

    return {
        "fetch_date": fetch_date,
        "source_urls": SOURCE_URLS,
        "ama_cpt_redaction_policy": (
            "ZERO AMA CPT code descriptions are copied, stored in SQLite, or redistributed. "
            "long_description and short_description columns are stripped at ingest from "
            "lcd_x_hcpc_code and article_x_hcpc_code; only structural counts, IDs, and "
            "public-domain ICD-10-CM/CMS metrics are reported."
        ),
        "zip_archives": zip_stats,
        "csv_files": csv_inventory,
        "sqlite_tables_loaded": {
            tbl: {"column_count": len(cols), "columns": cols}
            for tbl, cols in sorted(loaded_table_schemas.items())
        },
        "lcd_counts": {
            "total": len(lcd_rows),
            "active": lcd_status["A"],
            "retired": lcd_status["R"],
            "proposed_or_draft": lcd_status["P"],
            "moldx_strict_count": len(moldx_strict_rows),
            "moldx_molecular_oncology_total": len(moldx_onc_rows),
            "moldx_molecular_oncology_by_status": {
                "active": moldx_onc_status["A"],
                "retired": moldx_onc_status["R"],
                "proposed_or_draft": moldx_onc_status["P"],
            },
        },
        "article_counts": {
            "total": len(art_rows),
            "active": art_status["A"],
            "retired": art_status["R"],
            "proposed_or_draft": art_status["P"],
            "billing_and_coding_articles_total": len(bc_rows),
            "billing_and_coding_articles_by_status": {
                "active": bc_status["A"],
                "retired": bc_status["R"],
                "proposed_or_draft": bc_status["P"],
            },
            "by_article_type": by_article_type,
        },
        "linkage_and_coding_tables": {
            "lcd_revision_history_rows": len(lcd_revs),
            "article_revision_history_rows": len(art_revs),
            "total_revision_history_rows": len(lcd_revs) + len(art_revs),
            "lcds_linking_to_any_article": lcds_any_article,
            "lcds_linking_to_billing_and_coding_article": lcds_billing_article,
            "lcds_linking_to_billing_and_coding_article_pct": round(
                100.0 * lcds_billing_article / len(lcd_rows), 2
            ) if lcd_rows else 0.0,
            "lcds_linking_to_a5xxxx_article": lcds_a5xxxx,
            "lcds_linking_to_a6xxxx_article": lcds_a6xxxx,
            "lcds_joined_to_article_icd10_covered_codes": lcds_joined_icd10,
            "lcds_joined_to_article_icd10_covered_pct": round(
                100.0 * lcds_joined_icd10 / len(lcd_rows), 2
            ) if lcd_rows else 0.0,
            "articles_with_icd10_covered_rows": len(arts_with_icd10_cov),
            "article_x_icd10_covered_rows": icd10_cov_rows,
            "unique_icd10_covered_codes": icd10_cov_unique,
            "article_x_icd10_noncovered_rows": icd10_noncov_rows,
            "article_x_hcpc_code_rows_count_only": art_hcpc_rows,
            "lcd_x_hcpc_code_rows_count_only": lcd_hcpc_rows,
            "lcd_prose_column_nonempty_counts": nonempty_lcd_cols,
        },
        "revision_history_classification": {
            "lcd_all_historical": _classify_revision_set(lcd_revs),
            "lcd_post_cr10901_2020_plus": _classify_revision_set(lcd_revs_2020),
            "article_all_historical": _classify_revision_set(art_revs),
            "article_post_cr10901_2020_plus": _classify_revision_set(art_revs_2020),
            "combined_all_historical": _classify_revision_set(lcd_revs + art_revs),
            "combined_post_cr10901_2020_plus": _classify_revision_set(
                lcd_revs_2020 + art_revs_2020
            ),
        },
    }


def run_ingest(
    data_dir: Path = DEFAULT_DATA_DIR,
    sqlite_path: Path = DEFAULT_SQLITE_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    download_if_missing: bool = True,
) -> Dict[str, Any]:
    """Execute full CMS download -> unpack -> SQLite load -> empirical report generation."""
    data_dir = Path(data_dir)
    sqlite_path = Path(sqlite_path)
    report_path = Path(report_path)

    zip_paths: Dict[str, Path] = {}
    for fname, url in SOURCE_URLS.items():
        dest = data_dir / fname
        if download_if_missing:
            download_zip_if_missing(url, dest)
        elif not dest.exists() or not zipfile.is_zipfile(dest):
            raise FileNotFoundError(f"Expected CMS archive missing or invalid: {dest}")
        zip_paths[fname] = dest

    lcd_csv_dir = data_dir / "csv" / "lcd"
    art_csv_dir = data_dir / "csv" / "article"
    lcd_inner_zips, lcd_csvs = unpack_csvs_from_zip(zip_paths["all_lcd.zip"], lcd_csv_dir)
    art_inner_zips, art_csvs = unpack_csvs_from_zip(zip_paths["all_article.zip"], art_csv_dir)

    zip_stats = {
        "all_lcd.zip": {
            "size_bytes": zip_paths["all_lcd.zip"].stat().st_size,
            "nested_inner_zips": lcd_inner_zips,
            "csv_count": len(lcd_csvs),
        },
        "all_article.zip": {
            "size_bytes": zip_paths["all_article.zip"].stat().st_size,
            "nested_inner_zips": art_inner_zips,
            "csv_count": len(art_csvs),
        },
    }

    csv_inventory = {
        "all_lcd_csv": {
            name: count_csv_rows(path) for name, path in sorted(lcd_csvs.items())
        },
        "all_article_csv": {
            name: count_csv_rows(path) for name, path in sorted(art_csvs.items())
        },
    }

    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    if sqlite_path.exists():
        sqlite_path.unlink()

    loaded_schemas: Dict[str, List[str]] = {}
    conn = sqlite3.connect(str(sqlite_path))
    try:
        conn.execute("PRAGMA journal_mode = OFF")
        conn.execute("PRAGMA synchronous = OFF")
        with conn:
            for tbl in LCD_TABLES_TO_LOAD:
                csv_name = f"{tbl}.csv"
                if csv_name not in lcd_csvs:
                    raise FileNotFoundError(f"Missing expected LCD CSV: {csv_name}")
                cols, _ = load_csv_into_sqlite(
                    conn, tbl, lcd_csvs[csv_name], exclude_columns=CPT_REDACTED_COLUMNS.get(tbl)
                )
                loaded_schemas[tbl] = cols

            for tbl in ARTICLE_TABLES_TO_LOAD:
                csv_name = f"{tbl}.csv"
                if csv_name not in art_csvs:
                    raise FileNotFoundError(f"Missing expected Article CSV: {csv_name}")
                cols, _ = load_csv_into_sqlite(
                    conn, tbl, art_csvs[csv_name], exclude_columns=CPT_REDACTED_COLUMNS.get(tbl)
                )
                loaded_schemas[tbl] = cols

            for idx_sql in SQLITE_INDEXES:
                conn.execute(idx_sql)

        report = build_empirical_report(
            conn=conn,
            zip_stats=zip_stats,
            csv_inventory=csv_inventory,
            loaded_table_schemas=loaded_schemas,
        )
    finally:
        conn.close()

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    report = run_ingest()
    lcd_c = report["lcd_counts"]
    art_c = report["article_counts"]
    link_c = report["linkage_and_coding_tables"]
    rev_lcd = report["revision_history_classification"]["lcd_all_historical"]["headline_pcts"]
    rev_lcd20 = report["revision_history_classification"]["lcd_post_cr10901_2020_plus"]["headline_pcts"]
    rev_art20 = report["revision_history_classification"]["article_post_cr10901_2020_plus"]["headline_pcts"]

    print(f"CMS MCD ingest complete -> {DEFAULT_SQLITE_PATH}")
    print(f"Empirical report written -> {DEFAULT_REPORT_PATH}")
    print(
        f"LCDs: total={lcd_c['total']} (A={lcd_c['active']}, R={lcd_c['retired']}, P={lcd_c['proposed_or_draft']}) | "
        f"MolDX strict={lcd_c['moldx_strict_count']}, MolDX/Mol/Oncology={lcd_c['moldx_molecular_oncology_total']}"
    )
    print(
        f"Articles: total={art_c['total']} (A={art_c['active']}, R={art_c['retired']}, P={art_c['proposed_or_draft']}) | "
        f"Billing & Coding (type 6)={art_c['billing_and_coding_articles_total']}"
    )
    print(
        f"Linkage: {link_c['lcds_linking_to_billing_and_coding_article']}/{lcd_c['total']} LCDs link to Billing & Coding Articles "
        f"({link_c['lcds_linking_to_a5xxxx_article']} A5xxxx, {link_c['lcds_linking_to_a6xxxx_article']} A6xxxx); "
        f"{link_c['lcds_joined_to_article_icd10_covered_codes']} join to {link_c['article_x_icd10_covered_rows']} ICD-10 rows"
    )
    print(
        f"Revisions LCD all-time (n={link_c['lcd_revision_history_rows']}): "
        f"code={rev_lcd['mentions_structured_code_or_table_edit_pct']}%, "
        f"prose={rev_lcd['mentions_prose_clinical_criteria_edit_pct']}%, "
        f"admin={rev_lcd['administrative_or_annual_review_only_pct']}%"
    )
    print(
        f"Revisions LCD 2020+ vs Article 2020+: "
        f"LCD(code={rev_lcd20['mentions_structured_code_or_table_edit_pct']}%, prose={rev_lcd20['mentions_prose_clinical_criteria_edit_pct']}%, admin={rev_lcd20['administrative_or_annual_review_only_pct']}%) | "
        f"Article(code={rev_art20['mentions_structured_code_or_table_edit_pct']}%, prose={rev_art20['mentions_prose_clinical_criteria_edit_pct']}%, admin={rev_art20['administrative_or_annual_review_only_pct']}%)"
    )


if __name__ == "__main__":
    main()
