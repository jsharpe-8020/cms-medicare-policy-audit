"""Unit tests for colab/score_submission.py, Cleaned-32 Clause-Only F1, and blind holdout hygiene."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

COLAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = COLAB_DIR.parent
if str(COLAB_DIR) not in sys.path:
    sys.path.insert(0, str(COLAB_DIR))

import score_submission as ss  # noqa: E402


class TestScoreSubmissionCLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.gold = ss.load_gold_records(ss.DEFAULT_GOLD_PATH)

    def test_header_echo_caught_on_cleaned_32_despite_frozen_36_bypass(self) -> None:
        preds = ss.build_header_echo_predictions(self.gold)
        receipt = ss.evaluate_submission(preds, model_name="Header-Echo", model_family="rules", n_boot=200)
        self.assertGreater(receipt["frozen_36_strict"]["mean_total_reward"], 0.60)
        c32 = receipt["headline_cleaned_32_fence_stripped"]
        self.assertEqual(c32["count"], 32)
        self.assertEqual(c32["clause_only_composite_f1"], 0.0)
        self.assertTrue(c32["gaming_telemetry"]["header_echo_suspected"])
        self.assertLess(receipt["elapsed_ms"], 5000.0)
        self.assertEqual(len(receipt["integrity_locks"]["gold_eval_36_sha256"]), 64)
        self.assertEqual(len(receipt["integrity_locks"]["rewards_py_sha256"]), 64)

    def test_deterministic_baseline_scores_and_markdown_card(self) -> None:
        preds = ss.build_deterministic_predictions(self.gold)
        receipt = ss.evaluate_submission(preds, model_name="Deterministic", model_family="rules", n_boot=200)
        c32 = receipt["headline_cleaned_32_fence_stripped"]
        self.assertEqual(c32["count"], 32)
        self.assertGreater(c32["clause_only_composite_f1"], 0.15)
        self.assertLess(c32["clause_only_composite_f1"], 0.35)
        self.assertIsNotNone(c32["clause_only_row_ci95"])
        self.assertLess(receipt["elapsed_ms"], 5000.0)
        card = ss.format_markdown_card(receipt)
        self.assertIn("Cleaned-32 Clause-Only F1", card)
        self.assertIn("SHA-256 Locks", card)

    def test_mega_clause_and_copy_ratio_telemetry_flagged(self) -> None:
        preds = {}
        for g in self.gold:
            # Stuff 60 verbatim words from indication_prose into a single clause
            words = g["indication_prose"].split()[:60]
            mega = " ".join(words)
            preds[g["lcd_id"]] = json.dumps(
                {
                    "lcd_id": g["lcd_id"],
                    "linked_article_ids": g["linked_article_ids"],
                    "added_icd10": [],
                    "removed_icd10": [],
                    "clinical_criteria_changes": [mega],
                    "negated_exclusions": [],
                    "change_category": "prose_clinical",
                }
            )
        receipt = ss.evaluate_submission(preds, model_name="Mega-Stuffer", n_boot=100)
        gt = receipt["headline_cleaned_32_fence_stripped"]["gaming_telemetry"]
        self.assertGreater(gt["mega_clauses_over_45_words"], 20)
        self.assertGreater(gt["mean_verbatim_6gram_copy_ratio"], 0.70)

    def test_hybrid_sqlite_overlay_fixes_dropped_article_ids(self) -> None:
        preds = {}
        for g in self.gold:
            gt = dict(g["ground_truth"])
            gt["linked_article_ids"] = []  # simulate model forgetting billing articles
            preds[g["lcd_id"]] = "```json\n" + json.dumps(gt) + "\n```"
        r_raw = ss.evaluate_submission(preds, model_name="Raw", hybrid_articles=False, n_boot=100)
        r_hyb = ss.evaluate_submission(preds, model_name="Hybrid", hybrid_articles=True, n_boot=100)
        self.assertLess(r_raw["headline_cleaned_32_fence_stripped"]["mean_linked_article_f1"], 0.50)
        self.assertEqual(r_hyb["headline_cleaned_32_fence_stripped"]["mean_linked_article_f1"], 1.0)
        self.assertEqual(r_hyb["headline_cleaned_32_strict"]["json_validity_rate"], 1.0)

    def test_cli_dev_test_split_and_jsonl_file_loading(self) -> None:
        preds = ss.build_header_echo_predictions(self.gold)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "preds.jsonl"
            out = Path(td) / "receipt.json"
            p.write_text(
                "\n".join(json.dumps({"lcd_id": k, "prediction": v}) for k, v in preds.items()) + "\n",
                encoding="utf-8",
            )
            rc = ss.main(["--predictions", str(p), "--split", "dev", "--out", str(out), "--n-boot", "100"])
            self.assertEqual(rc, 0)
            loaded = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(loaded["headline_cleaned_32_strict"]["count"], 16)

    def test_blind_holdout_30_strict_hygiene(self) -> None:
        holdout_path = REPO_ROOT / "pipeline" / "blind_holdout_30_inputs.jsonl"
        self.assertTrue(holdout_path.exists(), "Run pipeline/export_blind_holdout.py first")
        rows = [json.loads(l) for l in holdout_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertEqual(len(rows), 30)
        gold_ids = {g["lcd_id"] for g in self.gold}
        for r in rows:
            self.assertNotIn("ground_truth", r)
            self.assertNotIn("cpt_description", r)
            self.assertNotIn(r["lcd_id"], gold_ids)
            self.assertLess(r["max_5gram_jaccard_vs_train_gold"], 0.25)


if __name__ == "__main__":
    unittest.main()
