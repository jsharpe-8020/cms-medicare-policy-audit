#!/usr/bin/env python3
"""Unit and integration tests for the CMS MCD ingest, deterministic parser, and eval harness."""
from __future__ import annotations

import io
import json
import sqlite3
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.cms_ingest import (  # noqa: E402
    CPT_REDACTED_COLUMNS,
    DEFAULT_REPORT_PATH,
    DEFAULT_SQLITE_PATH,
    FETCH_DATE,
    SOURCE_URLS,
    load_csv_into_sqlite,
    unpack_csvs_from_zip,
)
from pipeline.deterministic_parser import (  # noqa: E402
    VALID_REVISION_CLASSES,
    classify_revision_explanation,
    extract_icd10_codes_from_prose,
    html_to_text,
    is_moldx_or_oncology_title,
    parse_lcd_from_sqlite,
    parse_lcd_record,
    validate_parsed_record,
)
from pipeline.eval_harness import (  # noqa: E402
    DEFAULT_BASELINE_SCORES_PATH,
    DEFAULT_EVAL_200_PATH,
    DEFAULT_SAMPLE_5_PATH,
    select_stratified_eval_ids,
)


class TestDeterministicParserPrimitives(unittest.TestCase):
    def test_html_to_text_preserves_tables_and_blocks(self) -> None:
        raw = (
            "<h3>Indications</h3>"
            "<p>Line&nbsp;one.</p>"
            "<table><tr><th>Gene</th><th>Cancer</th></tr>"
            "<tr><td>NRAS</td><td>Metastatic CRC</td></tr></table>"
            "<script>alert(1)</script>"
        )
        txt = html_to_text(raw)
        self.assertIn("Indications", txt)
        self.assertIn("Line one.", txt)
        self.assertIn("Gene | Cancer", txt)
        self.assertIn("NRAS | Metastatic CRC", txt)
        self.assertNotIn("alert", txt)

    def test_extract_icd10_from_prose_filters_non_codes(self) -> None:
        prose = (
            "Per NCCN guidelines (Version 2.2016) and Section S13.5, LCD L35073 links to A56962. "
            "Covered diagnoses include C18.9, M79.10, T66.XXXA, and U07.1; see E11.65."
        )
        codes = extract_icd10_codes_from_prose(prose)
        self.assertEqual(codes, ["C18.9", "E11.65", "M79.10", "T66.XXXA", "U07.1"])

    def test_revision_classifier_all_four_classes(self) -> None:
        lbl_code, exp_code = classify_revision_explanation(
            "During the annual ICD-10 update M79.1 was deleted and replaced with M79.10 and M79.11."
        )
        self.assertEqual(lbl_code, "code_table_only")
        self.assertTrue(exp_code)

        lbl_prose, exp_prose = classify_revision_explanation(
            "<p>COVERAGE INDICATIONS, LIMITATIONS AND/OR MEDICAL NECESSITY: "
            "Removed non-covered exclusion statement and updated frequency threshold.</p>"
        )
        self.assertEqual(lbl_prose, "prose_clinical")
        self.assertTrue(exp_prose)

        lbl_both, exp_both = classify_revision_explanation(
            "Added ICD-10-CM code C18.9 to Group 1 and expanded coverage indications and medical necessity criteria."
        )
        self.assertEqual(lbl_both, "both")
        self.assertTrue(exp_both)

        lbl_admin, exp_admin = classify_revision_explanation(
            "Biennial review completed 07/15/2025. Minor formatting and punctuation changes were made with no changes to coverage."
        )
        self.assertEqual(lbl_admin, "admin_only")
        self.assertTrue(exp_admin)

        # State contract numbers (5 digits) must NOT trigger CPT code classification
        lbl_contract, _ = classify_revision_explanation(
            'The Jurisdiction "J" Part B Contracts for Alabama (10112), Georgia (10212) and Tennessee (10312) are now serviced by Palmetto GBA.'
        )
        self.assertEqual(lbl_contract, "admin_only")

    def test_parse_lcd_record_end_to_end_synthetic(self) -> None:
        lcd_row = {
            "lcd_id": "99999",
            "title": "MolDX: Synthetic Somatic Assay",
            "status": "A",
            "indication": (
                "<p>Covered for acute (&lt; 6 weeks) stage IV C18.9 disease. "
                "Testing is limited to once per lifetime.</p>"
                "<p>All other somatic testing is non-covered and excluded from coverage.</p>"
                "<p>The medical record must document a signed order and DEX Z-Code identifier.</p>"
            ),
            "associated_info": "<p>Please refer to the related Billing and Coding Article A59999.</p>",
        }
        parsed = parse_lcd_record(
            lcd_row=lcd_row,
            contractor_ids=["374", "143"],
            linked_article_ids=["59999"],
            icd10_codes_from_articles=["C18.9", "C20"],
            revision_rows=[
                {"rev_hist_num": "1", "rev_hist_date": "2019-01-01", "rev_hist_exp": "Annual ICD-10 update"},
                {"rev_hist_num": "2", "rev_hist_date": "2024-06-01", "rev_hist_exp": "Updated coverage indications and exclusion criteria."},
            ],
        )
        valid, errors = validate_parsed_record(parsed)
        self.assertTrue(valid, f"Unexpected validation errors: {errors}")
        self.assertEqual(parsed["lcd_id"], "L99999")
        self.assertEqual(parsed["contractor_id"], "143")
        self.assertEqual(parsed["linked_article_ids"], ["A59999"])
        self.assertEqual(parsed["icd10_codes_from_articles"], ["C18.9", "C20"])
        self.assertEqual(parsed["icd10_codes_in_lcd_prose"], ["C18.9"])
        self.assertGreaterEqual(len(parsed["negated_exclusion_clauses"]), 1)
        self.assertGreaterEqual(len(parsed["frequency_or_threshold_clauses"]), 1)
        self.assertGreaterEqual(len(parsed["prior_auth_or_doc_triggers"]), 1)
        self.assertEqual(parsed["revision_summary_classified"], "prose_clinical")

    def test_moldx_oncology_title_detector(self) -> None:
        self.assertTrue(is_moldx_or_oncology_title("MolDX: NRAS Genetic Testing"))
        self.assertTrue(is_moldx_or_oncology_title("Biomarkers for Oncology"))
        self.assertFalse(is_moldx_or_oncology_title("Allergy Testing"))


class TestIngestHelpersAndCPTRedaction(unittest.TestCase):
    def test_nested_zip_unpack_and_cpt_column_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Build nested inner CSV zip inside outer zip
            inner_buf = io.BytesIO()
            with zipfile.ZipFile(inner_buf, "w") as iz:
                iz.writestr(
                    "article_x_hcpc_code.csv",
                    "article_id,article_version,hcpc_code_id,long_description,short_description,range\n"
                    "52369,17,29877,ARTHROSCOPY KNEE SURGICAL REDACTED_TEST,Arthrs knee,N\n",
                )
            outer_zip = tmp_path / "outer.zip"
            with zipfile.ZipFile(outer_zip, "w") as oz:
                oz.writestr("all_article_csv.zip", inner_buf.getvalue())

            inner_zips, csvs = unpack_csvs_from_zip(outer_zip, tmp_path / "out")
            self.assertEqual(inner_zips, ["all_article_csv.zip"])
            self.assertIn("article_x_hcpc_code.csv", csvs)

            conn = sqlite3.connect(":memory:")
            try:
                cols, n = load_csv_into_sqlite(
                    conn,
                    "article_x_hcpc_code",
                    csvs["article_x_hcpc_code.csv"],
                    exclude_columns=CPT_REDACTED_COLUMNS["article_x_hcpc_code"],
                )
                self.assertEqual(n, 1)
                self.assertNotIn("long_description", cols)
                self.assertNotIn("short_description", cols)
                self.assertIn("hcpc_code_id", cols)
                # Confirm redacted string does not exist anywhere in SQLite row
                row = conn.execute("SELECT * FROM article_x_hcpc_code").fetchone()
                self.assertNotIn("REDACTED_TEST", " ".join(str(x) for x in row))
            finally:
                conn.close()


@unittest.skipUnless(
    (Path(__file__).resolve().parent.parent / "data" / "cms_mcd" / "cms_mcd.sqlite").exists(),
    "Local CMS SQLite DB not present (run pipeline/cms_ingest.py first to test live DB artifacts)",
)
class TestRealCMSArtifactsAndPipelineOutputs(unittest.TestCase):
    def test_real_sqlite_schema_and_zero_cpt_descriptions(self) -> None:
        self.assertTrue(DEFAULT_SQLITE_PATH.exists(), f"Missing SQLite DB: {DEFAULT_SQLITE_PATH}")
        conn = sqlite3.connect(str(DEFAULT_SQLITE_PATH))
        try:
            tables = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            for expected in (
                "lcd",
                "lcd_related_documents",
                "lcd_x_revision_history",
                "lcd_x_contractor",
                "article",
                "article_type_lookup",
                "article_related_documents",
                "article_x_revision_history",
                "article_x_icd10_covered",
                "article_x_icd10_noncovered",
                "article_x_hcpc_code",
                "lcd_x_hcpc_code",
            ):
                self.assertIn(expected, tables)

            # Verify AMA CPT description columns were stripped from BOTH HCPC tables
            for tbl in ("lcd_x_hcpc_code", "article_x_hcpc_code"):
                cols = {r[1] for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()}
                self.assertNotIn("long_description", cols)
                self.assertNotIn("short_description", cols)

            # Parse a real MolDX LCD from SQLite and validate schema
            parsed = parse_lcd_from_sqlite(conn, "L35073")
            valid, errors = validate_parsed_record(parsed)
            self.assertTrue(valid, f"Validation failed for L35073: {errors}")
            self.assertIn("NRAS", parsed["title"])
            self.assertGreater(len(parsed["linked_article_ids"]), 0)
            self.assertGreater(len(parsed["icd10_codes_from_articles"]), 0)
        finally:
            conn.close()

    def test_empirical_report_matches_sqlite_and_requirements(self) -> None:
        self.assertTrue(DEFAULT_REPORT_PATH.exists(), f"Missing report: {DEFAULT_REPORT_PATH}")
        report = json.loads(DEFAULT_REPORT_PATH.read_text(encoding="utf-8"))

        self.assertEqual(report["fetch_date"], FETCH_DATE)
        self.assertEqual(report["source_urls"], SOURCE_URLS)
        self.assertIn("all_lcd_csv", report["csv_files"])
        self.assertIn("all_article_csv", report["csv_files"])
        self.assertGreater(report["lcd_counts"]["total"], 900)
        self.assertGreater(report["lcd_counts"]["active"], 700)
        self.assertGreater(report["lcd_counts"]["retired"], 10)
        self.assertGreater(report["lcd_counts"]["moldx_strict_count"], 200)
        self.assertGreater(report["article_counts"]["total"], 1500)
        self.assertGreater(report["article_counts"]["billing_and_coding_articles_total"], 1000)

        # Cross-check exact row counts against SQLite
        conn = sqlite3.connect(str(DEFAULT_SQLITE_PATH))
        try:
            db_lcds = conn.execute("SELECT COUNT(*) FROM lcd").fetchone()[0]
            db_arts = conn.execute("SELECT COUNT(*) FROM article").fetchone()[0]
            db_revs = conn.execute("SELECT COUNT(*) FROM lcd_x_revision_history").fetchone()[0]
            self.assertEqual(report["lcd_counts"]["total"], db_lcds)
            self.assertEqual(report["article_counts"]["total"], db_arts)
            self.assertEqual(
                report["linkage_and_coding_tables"]["lcd_revision_history_rows"], db_revs
            )
        finally:
            conn.close()

        # Verify exclusive revision percentages sum to ~100%
        for slice_key in (
            "lcd_all_historical",
            "lcd_post_cr10901_2020_plus",
            "article_all_historical",
            "article_post_cr10901_2020_plus",
            "combined_all_historical",
        ):
            pcts = report["revision_history_classification"][slice_key]["exclusive_pcts"]
            total_pct = sum(pcts.values())
            self.assertAlmostEqual(total_pct, 100.0, delta=0.1, msg=f"Bad sum for {slice_key}")

    def test_eval_split_reproducibility_and_baseline_scores(self) -> None:
        self.assertTrue(DEFAULT_EVAL_200_PATH.exists())
        self.assertTrue(DEFAULT_SAMPLE_5_PATH.exists())
        self.assertTrue(DEFAULT_BASELINE_SCORES_PATH.exists())

        # Reproducibility of seed=42 selection
        conn = sqlite3.connect(str(DEFAULT_SQLITE_PATH))
        try:
            s1, pool1 = select_stratified_eval_ids(conn, total_count=200, moldx_target=100, seed=42)
            s2, pool2 = select_stratified_eval_ids(conn, total_count=200, moldx_target=100, seed=42)
            self.assertEqual(pool1, pool2)
            self.assertEqual([x["lcd_id"] for x in s1], [x["lcd_id"] for x in s2])
            self.assertEqual(len(s1), 200)
            self.assertEqual(sum(1 for x in s1 if x["stratum"] == "moldx_oncology"), 100)
            self.assertEqual(sum(1 for x in s1 if x["stratum"] == "general"), 100)
        finally:
            conn.close()

        # Verify eval_200.jsonl has 200 valid parsed records
        eval_lines = [
            json.loads(ln)
            for ln in DEFAULT_EVAL_200_PATH.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        self.assertEqual(len(eval_lines), 200)
        self.assertEqual(len({r["lcd_id"] for r in eval_lines}), 200)
        for rec in eval_lines:
            valid, errors = validate_parsed_record(rec["deterministic_parse"])
            self.assertTrue(valid, f"{rec['lcd_id']} invalid: {errors}")

        # Verify sanitized 5-record sample (schema valid + zero CPT descriptions)
        sample_text = DEFAULT_SAMPLE_5_PATH.read_text(encoding="utf-8")
        sample_lines = [json.loads(ln) for ln in sample_text.splitlines() if ln.strip()]
        self.assertEqual(len(sample_lines), 5)
        for rec in sample_lines:
            self.assertFalse(rec["ama_cpt_descriptions_included"])
            valid, errors = validate_parsed_record(rec["deterministic_parse"])
            self.assertTrue(valid, f"Sample {rec['lcd_id']} invalid: {errors}")
            self.assertIn(
                rec["deterministic_parse"]["revision_summary_classified"],
                VALID_REVISION_CLASSES,
            )
        # Ensure no AMA CPT column headers or description keys exist in committed sample/reports
        for committed_file in (
            DEFAULT_REPORT_PATH,
            DEFAULT_SAMPLE_5_PATH,
            DEFAULT_BASELINE_SCORES_PATH,
        ):
            txt = committed_file.read_text(encoding="utf-8")
            self.assertNotIn("ARTHROSCOPY, KNEE, SURGICAL", txt)
            self.assertNotIn("UNLISTED PROCEDURE, ARTHROSCOPY", txt)

        # Verify baseline_scores.json structure & key metrics
        scores = json.loads(DEFAULT_BASELINE_SCORES_PATH.read_text(encoding="utf-8"))
        self.assertEqual(scores["eval_split"]["seed"], 42)
        self.assertEqual(scores["eval_split"]["total_records"], 200)
        self.assertEqual(scores["overall"]["json_validity"]["json_validity_rate_pct"], 100.0)
        self.assertEqual(
            scores["overall"]["linked_article_join_coverage"]["linked_billing_and_coding_article_pct"],
            100.0,
        )
        self.assertGreater(
            scores["overall"]["deterministic_code_table_extraction"]["lcds_with_article_icd10_covered_pct"],
            80.0,
        )
        self.assertGreater(
            scores["overall"]["deterministic_blind_spots_and_rlvr_headroom"]["total_rlvr_opportunity_rate_pct"],
            50.0,
        )


if __name__ == "__main__":
    unittest.main()
