# CMS Medicare Coverage Policy Audit & 3B RLVR Benchmark

Reproducible Python + SQLite audit of the official federal CMS Medicare Coverage Database (`all_lcd.zip` + `all_article.zip`, snapshot `2026-12-09`) plus an audit-hardened, zero-dependency benchmark comparing **Deterministic SQLite/Regex**, **Base Qwen2.5-3B**, **SFT+GRPO Qwen2.5-3B (34 min A100-40GB; receipt est. `3.05` CUs at `5.4 CU/hr`, observed Ultra balance drop `5.9` CUs)**, and **Dual-Family 3-Shot Frontier Prompting (Gemini Flash & Claude Sonnet 5.5)**.

> **AMA CPT IP Policy & Disclaimer:** Zero AMA CPT code descriptions are copied, stored in SQLite, or redistributed anywhere in this repository. All `short_description` and `long_description` columns on HCPCS/CPT tables are stripped at ingest in [`pipeline/cms_ingest.py`](pipeline/cms_ingest.py). Raw CMS downloads live in gitignored `data/` and are fetched directly from `downloads.cms.gov` by the user. This repository is a research and engineering benchmark, **not medical or coverage advice**.

---

## Live Part 2 Scoreboard (`Cleaned-32 Clause-Only F1` + `Frozen-36` Parity)

Every submission is graded by the stdlib-only verifier [`colab/score_submission.py`](colab/score_submission.py), SHA-256 locked to [`pipeline/gold_eval_36.jsonl`](pipeline/gold_eval_36.jsonl) (`9088fcf0ce46...`) and [`colab/rewards.py`](colab/rewards.py) (`d93c3be77b51...`).

**Why `Cleaned-32 Clause-Only F1` is the headline metric:** Before publishing, our dual-model audit caught that a 0-LLM script merely echoing `linked_article_ids` from the prompt header scored **`0.6630`** on raw `Frozen-36` total reward while extracting **`0.0%`** of actual Medicare clinical rules. The audit also found 4 rows in `gold_eval_36.jsonl` with hidden boilerplate overlap or preamble clipping (`L35041`, `L33456`, `L38584`, `L38387`). `score_submission.py` reports **both** exact `Frozen-36` parity and de-leaked **`Cleaned-32 Clause-Only F1`** (non-empty clinical criteria + non-empty negated exclusions, zero header-echo credit, zero empty-list freebies, 1,000-resample 95% bootstrap CIs).

| System | Family / Role | Cleaned-32 Clause F1 (95% CI) | Criteria F1 (`n=31`) | Exclusions F1 (`n=20`) | Empty-Excl FP (`n=12`) | Negation Flips | Valid JSON | Frozen-36 Total (Pass@1) | Anti-Gaming Check |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **0-LLM Header-Echo** | Loophole test | **0.0%** (`0.0–0.0%`) | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `100.0%` | `0.6630` (`2.8%`) | `HEADER-ECHO` |
| **Base Qwen2.5-3B-Instruct** | Zero-shot 3B | **19.8%** (`17.2–29.0%`) | `27.9%` | `11.7%` | `25.0%` | `15.6%` | `93.8%` | `0.4690` (`0.0%`) | `MEGA-CLAUSE(3)` |
| **Deterministic SQLite + Regex** | Rules baseline | **22.3%** (`16.3–26.3%`) | `18.8%` | `25.8%` | `58.3%` | `0.0%` | `100.0%` | `0.6336` (`8.3%`) | `MEGA-CLAUSE(6)` |
| **SFT + GRPO Qwen2.5-3B** | 34m A100 (`3.05` est / `5.9` obs CUs) | **41.1%** (`38.4–48.4%`) | **45.9%** | **36.3%** | `25.0%` | **0.0%** | **100.0%** | `0.7693` (**25.0%**) | `MEGA-CLAUSE(2)` |
| **Gemini Flash (3-Shot)** | Same-family prompt (`Gemini Flash` annotator) | **59.9%** (`55.1–66.1%`) | `64.2%` | `55.6%` | `0.0%` | `0.0%` | `96.9%` | `0.8589` (`72.2%`) | `CLEAN` |
| **Claude Sonnet 5.5 (3-Shot)** | **Cross-family prompt** | **63.1%** (`58.1–67.2%`) | `61.5%` | **64.7%** | `0.0%` | `0.0%` | **100.0%** | **0.8798** (**77.8%**) | `CLEAN` |

*(Footnote: Overlaying deterministic SQLite `linked_article_ids` via `--hybrid-articles` yields the exact same `41.1%` / `0.7693` score for `SFT + GRPO Qwen2.5-3B` because the trained 3B model already achieved `100.0%` article-ID accuracy on this eval set.)*

### Mandatory Benchmark Self-Audit & Caveats
1. **Two Goodhart traps caught & neutralized (`Header-Echo` + `admin_only` collapse):** First, a 0-LLM Header-Echo script scored `0.6630` on raw Frozen-36 reward while extracting `0.0%` of clinical rules. Second, inspecting `pipeline/eval_predictions_sft_grpo.jsonl` shows SFT+GRPO 3B predicted `"admin_only"` on `36/36` policies (missing the 2 `"prose_clinical"` policies `L33405`/`L33423` and tying `0-LLM Header-Echo` at `93.8%` category accuracy). Both are why headline scoring uses **`Cleaned-32 Clause-Only F1`** (locked prior to the live Colab GPU run), stripping article-ID echoing and majority-class category credit so the `19.8% → 41.1%` lift and `15.6% → 0.0%` negation-flip drop stand purely on clinical clause extraction.
2. **ICD-10 delta F1 is hollow on `gold_eval_36.jsonl`:** `nonempty_added_icd10_count = 0` and `nonempty_removed_icd10_count = 0` across all 36 held-out policies. An empty-vs-empty ICD-10 F1 of `1.0` is never claimed as a gain.
3. **Joint SFT + GRPO attribution & CU accounting:** The Colab run (`pipeline/colab_run_receipt.json`, `NVIDIA A100-SXM4-40GB`, `2,036.6s`, `50` SFT steps + `200` GRPO steps with `G=4`) did not score an intermediate SFT-only checkpoint separately, so all reported clause lifts are credited strictly to **joint SFT + GRPO post-training**. The machine receipt records `estimated_cus_billed: 3.0548` assuming `5.4 CU/hr`, whereas the observed Colab Ultra balance dropped `5.9` CUs (`2,523.53 → 2,517.60`, ~10.4 CU/hr actual A100-40GB rate).
4. **Sample size & training truncation:** `n=32` (`Cleaned-32`) / `n=36` (`Frozen-36`) yields ~±5–8 pt bootstrap CIs (reported on every row). All `36/36` final-eval completions from the trained 3B model parsed as valid JSON without truncation (max `1,659` chars), though Unsloth logged 25% of exploratory rollouts hitting the `512`-token completion cap during GRPO step 94.
5. **Annotator provenance:** `gold_eval_36.jsonl` (`blind_gold_v1`) and `train_teacher_120.jsonl` (`blind_teacher_v1`) were created via blind model-assisted extraction (`Gemini Flash`) from raw public CMS HTML prose with zero regex hints. Cross-family **Claude Sonnet 5.5 (`63.1%`, CI `58.1–67.2%`)** vs. same-family **Gemini Flash (`59.9%`, CI `55.1–66.1%`)** have overlapping 95% CIs, showing no clear same-family advantage on this sample.
6. **Hypothetical claim-scrubbing regime:** The interactive Explorer's Regime 2 break-even calculator (`943` zero-shot / `1,993` 3-shot prompt tokens, `207` output tokens → `~$13,400/yr` at 2M evals, `~$66,900/yr` at 10M evals) models high-volume HIPAA VPC claim scrubbing as an architectural extrapolation; live patient claims were not benchmarked here, and BAA-covered frontier endpoints remain an option where accuracy outweighs marginal API cost.

---

## Beat Our Score in `< 60` Seconds (Python Stdlib Only)

No `pip install` or GPU required to score a submission and print a SHA-256 verification card:

```bash
# Score the built-in 0-LLM Header-Echo loophole test and Deterministic baseline (<0.3s)
python3 colab/score_submission.py --baseline header_echo --markdown-card
python3 colab/score_submission.py --baseline deterministic --markdown-card

# Score our verified live A100 SFT+GRPO 3B predictions or your own preds.jsonl
python3 colab/score_submission.py -p pipeline/eval_predictions_sft_grpo.jsonl --model-name "SFT+GRPO 3B" -m

# Run all 27 stdlib unit tests (rewards, anti-gaming flags, SHA-256 locks, blind holdout hygiene)
python3 -m unittest pipeline/test_pipeline.py colab/test_rewards.py colab/test_score_submission.py -v
```

For PR leaderboard verification without overfitting `gold_eval_36.jsonl`, submit predictions on our strictly disjoint, input-only 30-LCD blind holdout ([`pipeline/blind_holdout_30_inputs.jsonl`](pipeline/blind_holdout_30_inputs.jsonl), `max_5gram_jaccard = 0.2372` against all train + gold policies).

---

## Part 1 Empirical Findings (Live CMS Dump: 2026-12-09)

- **7 parent MACs across 12 Part A/B jurisdictions:** Active primary Part A/B LCD counts swing **2.5x** by contractor, from **71 LCDs / 0 MolDX** (Novitas JH/JL) to **174 LCDs / 43 MolDX** (Palmetto GBA JJ/JM). Across 50 states + D.C., 28 states fall under 4 MolDX MACs while 22 states + D.C. fall under 3 non-MolDX MACs.
- **The 2019 Great Split (CMS CR 10901):** All 5 legacy LCD coding columns are `0 / 1,030` populated today. `92.2%` (`950 / 1,030`) of LCDs link outward to `1,221` separate Billing & Coding Articles (`1,094` `A5xxxx` + `127` `A6xxxx`). Annual Billing & Coding Article revisions jumped **4.0x** in 2019 (`263` → `1,053`, reaching `1,040` YTD through Dec 9, 2026).
- **The 83.0% Prose Blind Spot (`n = 200` stratified LCDs):** SQLite joins covered ICD-10 tables on `92.5%` of sampled LCDs (`458,907` rows, `56,749` unique codes), yet `83.0%` (`166 / 200`) still trigger conditional prose or prose-only revision complexity flags.
- **Interactive 1,030-LCD Explorer (Live):** Browse live at **[jsharpe-8020.github.io/cms-medicare-policy-audit/explorer/](https://jsharpe-8020.github.io/cms-medicare-policy-audit/explorer/)** (or open [`explorer/index.html`](explorer/index.html) locally) to filter all `1,030` live LCDs by State/MAC/MolDX, inspect every prediction in the 100% Failure Ledger, and run the 2-mode ELT Break-Even Calculator (Annual Policy Drift `<$25/yr` on Frontier vs. HIPAA VPC Claim Scrubbing on 3B).
- **Paint-by-Numbers Fine-Tuning Explainer & Real `.jsonl` Walkthrough (Live):** Read at **[jsharpe-8020.github.io/cms-medicare-policy-audit/explainer/](https://jsharpe-8020.github.io/cms-medicare-policy-audit/explainer/)** for the step-by-step 5-stage QLoRA SFT + GRPO recipe, real `train_teacher_120.jsonl` / `gold_eval_36.jsonl` samples, and the 4 benchmark traps we fixed before burning compute.

![America's 7 Parent MACs across 12 Part A/B Jurisdictions](assets/map-us-7-macs.png)
![The 2019 Great Split in Medicare Coverage Rules](assets/chart-2019-great-split.png)
![Deterministic Coverage vs. 83% Heuristic Prose Complexity Flags](assets/chart-83pct-blindspot.png)

## License

Code is licensed under [Apache-2.0](LICENSE). Public-domain federal CMS policy excerpts are sourced directly from `downloads.cms.gov`; zero AMA CPT descriptions are included.
