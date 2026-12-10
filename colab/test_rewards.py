"""Unit tests for colab/rewards.py anti-reward-hacking CMS RLVR verifier."""

from __future__ import annotations

import json
import math
import pathlib
import sys
import unittest

# Allow running directly via `python3 -m unittest .../colab/test_rewards.py`
COLAB_DIR = pathlib.Path(__file__).resolve().parent
if str(COLAB_DIR) not in sys.path:
    sys.path.insert(0, str(COLAB_DIR))

import rewards  # noqa: E402


SAMPLE_GT_BOTH = {
    "lcd_id": "L34220",
    "linked_article_ids": ["A52986", "A57644"],
    "added_icd10": ["M54.50", "M54.59"],
    "removed_icd10": ["M54.5"],
    "clinical_criteria_changes": [
        "Requires 6 weeks of documented conservative physical therapy prior to lumbar MRI"
    ],
    "negated_exclusions": [
        "Asymptomatic disc degeneration is not covered"
    ],
    "change_category": "both",
}

SAMPLE_GT_CODE_ONLY = {
    "lcd_id": "L38966",
    "linked_article_ids": ["A58792"],
    "added_icd10": ["C50.911", "U07.1"],
    "removed_icd10": [],
    "clinical_criteria_changes": [],
    "negated_exclusions": [],
    "change_category": "code_table_only",
}

SAMPLE_GT_ADMIN_ONLY = {
    "lcd_id": "L35062",
    "linked_article_ids": [],
    "added_icd10": [],
    "removed_icd10": [],
    "clinical_criteria_changes": [],
    "negated_exclusions": [],
    "change_category": "admin_only",
}


class TestCMSRLVRRewards(unittest.TestCase):
    def test_perfect_prediction_scores_one(self) -> None:
        pred_json = json.dumps(SAMPLE_GT_BOTH)
        res = rewards.score_prediction(pred_json, SAMPLE_GT_BOTH)
        self.assertTrue(res.format_valid)
        self.assertEqual(res.r_fmt, 0.25)
        self.assertEqual(res.r_sem, 0.75)
        self.assertEqual(res.total_reward, 1.0)
        self.assertFalse(res.anti_hack_capped)
        self.assertEqual(res.negation_flips, 0)
        self.assertEqual(res.negation_flip_penalty, 0.0)

    def test_perfect_code_table_only_and_admin_only_score_one(self) -> None:
        res_code = rewards.score_prediction(json.dumps(SAMPLE_GT_CODE_ONLY), SAMPLE_GT_CODE_ONLY)
        self.assertEqual(res_code.total_reward, 1.0)
        self.assertEqual(res_code.r_fmt, 0.25)
        self.assertEqual(res_code.r_sem, 0.75)

        res_admin = rewards.score_prediction(json.dumps(SAMPLE_GT_ADMIN_ONLY), SAMPLE_GT_ADMIN_ONLY)
        self.assertEqual(res_admin.total_reward, 1.0)
        self.assertEqual(res_admin.r_fmt, 0.25)
        self.assertEqual(res_admin.r_sem, 0.75)

    def test_think_tag_wrapper_accepted_cleanly(self) -> None:
        pred = "<think>Checking Billing Article A52986 delta...</think>\n" + json.dumps(SAMPLE_GT_BOTH)
        res = rewards.score_prediction(pred, SAMPLE_GT_BOTH)
        self.assertEqual(res.total_reward, 1.0)
        self.assertTrue(res.format_valid)

    def test_valid_dummy_json_capped_and_negative_grpo_advantage(self) -> None:
        # Reward-hacking dummy JSON: 100% valid schema, all empty delta lists
        dummy_admin = {
            "lcd_id": "L34220",
            "linked_article_ids": [],
            "added_icd10": [],
            "removed_icd10": [],
            "clinical_criteria_changes": [],
            "negated_exclusions": [],
            "change_category": "admin_only",
        }
        # Even if dummy JSON guesses the exact change_category ("both"), it must STILL be capped!
        dummy_lucky_cat = dict(dummy_admin, change_category="both")

        for dummy in (dummy_admin, dummy_lucky_cat):
            res_dummy = rewards.score_prediction(json.dumps(dummy), SAMPLE_GT_BOTH)
            self.assertTrue(res_dummy.format_valid)
            self.assertEqual(res_dummy.r_fmt, 0.25)
            self.assertEqual(res_dummy.r_sem, 0.0)
            self.assertTrue(res_dummy.anti_hack_capped)
            self.assertLessEqual(res_dummy.total_reward, 0.15)
            self.assertEqual(res_dummy.total_reward, 0.15)

        # Partial semantic matches in the same GRPO rollout group
        partial_1 = {
            "lcd_id": "L34220",
            "linked_article_ids": ["A52986"],
            "added_icd10": ["M54.50"],
            "removed_icd10": [],
            "clinical_criteria_changes": [],
            "negated_exclusions": [],
            "change_category": "both",
        }
        partial_2 = {
            "lcd_id": "L34220",
            "linked_article_ids": ["A52986", "A57644"],
            "added_icd10": ["M54.50", "M54.59"],
            "removed_icd10": ["M54.5"],
            "clinical_criteria_changes": [],
            "negated_exclusions": [],
            "change_category": "both",
        }
        perfect = SAMPLE_GT_BOTH

        group_rewards = [
            rewards.score_prediction(json.dumps(dummy_admin), SAMPLE_GT_BOTH).total_reward,
            rewards.score_prediction(json.dumps(partial_1), SAMPLE_GT_BOTH).total_reward,
            rewards.score_prediction(json.dumps(partial_2), SAMPLE_GT_BOTH).total_reward,
            rewards.score_prediction(json.dumps(perfect), SAMPLE_GT_BOTH).total_reward,
        ]
        adv_res = rewards.compute_group_advantages(group_rewards)
        self.assertFalse(adv_res.collapsed)
        self.assertFalse(adv_res.all_equal)
        # Dummy JSON MUST receive a strictly NEGATIVE GRPO advantage
        self.assertLess(adv_res.advantages[0], 0.0)
        # Perfect match MUST receive a strictly POSITIVE GRPO advantage
        self.assertGreater(adv_res.advantages[-1], 0.0)

    def test_negation_flip_triggers_explicit_polarity_penalty(self) -> None:
        preserved_neg = dict(
            SAMPLE_GT_BOTH,
            negated_exclusions=["Asymptomatic disc degeneration is excluded from coverage"],
        )
        flipped_neg = dict(
            SAMPLE_GT_BOTH,
            negated_exclusions=["Asymptomatic disc degeneration is covered"],
        )

        res_preserved = rewards.score_prediction(json.dumps(preserved_neg), SAMPLE_GT_BOTH)
        res_flipped = rewards.score_prediction(json.dumps(flipped_neg), SAMPLE_GT_BOTH)

        self.assertEqual(res_preserved.negation_flips, 0)
        self.assertEqual(res_preserved.negation_flip_penalty, 0.0)

        self.assertEqual(res_flipped.negation_flips, 1)
        self.assertAlmostEqual(
            res_flipped.negation_flip_penalty,
            rewards.NEGATION_FLIP_PENALTY_PER_CLAUSE,
            places=6,
        )
        self.assertIsNotNone(res_flipped.semantic_details)
        assert res_flipped.semantic_details is not None
        self.assertEqual(res_flipped.semantic_details.negated_exclusions_f1, 0.0)
        # Flipped polarity must score sharply lower than preserved polarity
        self.assertLess(res_flipped.total_reward, res_preserved.total_reward - 0.25)

    def test_broken_json_and_extra_keys_fail_format_cleanly(self) -> None:
        broken_cases = [
            '{"lcd_id": "L34220", "added_icd10": ["M54.50"',  # truncated JSON
            "Sure! Here is the summary: LCD L34220 added M54.50.",  # non-JSON prose
            '["M54.50", "M54.59"]',  # JSON array, not object
            "",  # empty string
        ]
        for raw in broken_cases:
            fmt = rewards.score_format(raw)
            self.assertFalse(fmt.valid)
            self.assertEqual(fmt.r_fmt, 0.0)
            self.assertGreater(len(fmt.errors), 0)

            full = rewards.score_prediction(raw, SAMPLE_GT_BOTH)
            self.assertFalse(full.format_valid)
            self.assertEqual(full.total_reward, 0.0)

        # Extra unexpected key must fail format cleanly
        with_extra = dict(SAMPLE_GT_BOTH, hallucinated_field="should_fail")
        fmt_extra = rewards.score_format(json.dumps(with_extra))
        self.assertFalse(fmt_extra.valid)
        self.assertEqual(fmt_extra.r_fmt, 0.0)
        self.assertTrue(any("extra_keys" in e for e in fmt_extra.errors))

        full_extra = rewards.score_prediction(json.dumps(with_extra), SAMPLE_GT_BOTH)
        self.assertFalse(full_extra.format_valid)
        self.assertEqual(full_extra.total_reward, 0.0)

    def test_invalid_icd10_and_article_id_syntax_detected(self) -> None:
        bad_syntax = dict(
            SAMPLE_GT_BOTH,
            linked_article_ids=["A49999", "B52986"],  # must be A5xxxx
            added_icd10=["INVALID", "999.99"],  # invalid ICD-10-CM
        )
        fmt = rewards.score_format(json.dumps(bad_syntax))
        self.assertFalse(fmt.valid)
        self.assertLess(fmt.r_fmt, 0.25)
        self.assertTrue(any("invalid_article_ids" in e for e in fmt.errors))
        self.assertTrue(any("invalid_icd10" in e for e in fmt.errors))

    def test_grpo_zero_std_collapse_returns_zeros_no_nan(self) -> None:
        for identical in ([0.15, 0.15, 0.15, 0.15], [1.0, 1.0, 1.0, 1.0], [0.0, 0.0]):
            res = rewards.compute_group_advantages(identical)
            self.assertTrue(res.collapsed)
            self.assertTrue(res.all_equal)
            self.assertEqual(res.std, 0.0)
            self.assertEqual(res.advantages, [0.0] * len(identical))
            for a in res.advantages:
                self.assertFalse(math.isnan(a))
                self.assertFalse(math.isinf(a))

        # Empty group safety
        empty_res = rewards.compute_group_advantages([])
        self.assertTrue(empty_res.collapsed)
        self.assertTrue(empty_res.all_equal)
        self.assertEqual(empty_res.advantages, [])

    def test_trl_reward_wrapper_handles_chat_and_string_completions(self) -> None:
        chat_completions = [
            [{"role": "assistant", "content": json.dumps(SAMPLE_GT_BOTH)}],
            [{"role": "assistant", "content": "not valid json"}],
        ]
        gts = [json.dumps(SAMPLE_GT_BOTH), SAMPLE_GT_BOTH]
        scores = rewards.trl_cms_reward_func(chat_completions, gts)
        self.assertEqual(scores, [1.0, 0.0])

        fmt_scores = rewards.trl_format_reward_func(chat_completions)
        self.assertEqual(fmt_scores, [0.25, 0.0])

        sem_scores = rewards.trl_semantic_reward_func(chat_completions, gts)
        self.assertEqual(sem_scores, [0.75, 0.0])


    def test_a6xxxx_article_id_accepted(self) -> None:
        pred = json.dumps(
            {
                "lcd_id": "L38966",
                "linked_article_ids": ["A57644", "A60112"],
                "added_icd10": ["C34.90"],
                "removed_icd10": [],
                "clinical_criteria_changes": [],
                "negated_exclusions": [],
                "change_category": "code_table_only",
            }
        )
        gt = json.loads(pred)
        res = rewards.score_prediction(pred, gt)
        self.assertEqual(res.r_fmt, rewards.FORMAT_MAX)
        self.assertAlmostEqual(res.total_reward, 1.0, places=6)

    def test_adapt_cms_record_extracts_nested_context_and_never_dumps_full_table(self) -> None:
        import train_cms_rlvr_3b as trainer_mod

        raw = {
            "lcd_id": "L33766",
            "deterministic_parse": {
                "lcd_id": "L33766",
                "title": "Visual Field Examination",
                "linked_article_ids": ["A52999", "A57644"],
                "icd10_codes_from_articles": [f"H40.{i:02d}" for i in range(50)],
                "negated_exclusion_clauses": ["Routine screening is not covered."],
                "frequency_or_threshold_clauses": ["Baseline exam required prior to therapy."],
                "prior_auth_or_doc_triggers": [],
                "revision_summary_classified": "admin_only",
            },
            "context": {
                "billing_and_coding_article_ids": ["A57644"],
                "indication_prose": "Visual field testing is covered for glaucoma. Routine screening is not covered.",
                "latest_revisions_text": "[2018-10-01] Deleted ICD-10-CM code H57.8. Added ICD-10-CM code H57.811.",
            },
        }
        adapted = trainer_mod.adapt_cms_record(raw)
        self.assertNotIn("Untitled CMS LCD", adapted["prompt_text"])
        self.assertNotIn("(none provided)", adapted["prompt_text"])
        self.assertIn("Visual Field Examination", adapted["prompt_text"])
        self.assertEqual(adapted["ground_truth"]["linked_article_ids"], ["A57644"])
        self.assertEqual(adapted["ground_truth"]["added_icd10"], ["H57.811"])
        self.assertEqual(adapted["ground_truth"]["removed_icd10"], ["H57.8"])
        self.assertTrue(rewards.score_format(adapted["ground_truth_json"]).valid)

    def test_fence_stripped_eval_and_3200_char_window(self) -> None:
        import train_cms_rlvr_3b as trainer_mod

        long_prose = ("A" * 2700) + " Routine screening is not covered."
        rec = trainer_mod.adapt_cms_record(
            {
                "lcd_id": "L33636",
                "title": "Long Policy Test",
                "linked_article_ids": ["A57644"],
                "indication_prose": long_prose,
                "latest_revisions_text": "[2026-01-01] Annual review with no coverage changes.",
                "ground_truth": SAMPLE_GT_BOTH,
            }
        )
        self.assertIn("Routine screening is not covered.", rec["prompt_text"])
        fenced = f"```json\n{json.dumps(SAMPLE_GT_BOTH)}\n```"
        strict_m = trainer_mod.aggregate_eval_metrics([fenced], [rec], strip_fences=False)
        lenient_m = trainer_mod.aggregate_eval_metrics([fenced], [rec], strip_fences=True)
        self.assertEqual(strict_m["json_validity_rate"], 0.0)
        self.assertEqual(lenient_m["json_validity_rate"], 1.0)
        self.assertEqual(lenient_m["mean_total_reward"], 1.0)
        self.assertEqual(lenient_m["nonempty_added_icd10_count"], 1)


if __name__ == "__main__":
    unittest.main()
