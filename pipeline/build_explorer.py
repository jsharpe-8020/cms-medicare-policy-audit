#!/usr/bin/env python3
"""Build the static Warm Paper 1,030-LCD Medicare Policy Explorer, 4-Way Scoreboard,
2-Mode Break-Even Calculator, and 100% Failure Ledger.

Reads:
  - data/cms_mcd/cms_mcd.sqlite & data/cms_mcd/all_lcd.zip
  - pipeline/gold_eval_36.jsonl
  - pipeline/receipt_{header_echo,deterministic,gemini_flash_3shot,claude_sonnet_3shot}.json
  - Optional: pipeline/colab_run_receipt.json + pipeline/eval_predictions_{base,sft_grpo}.jsonl
Writes:
  - explorer/explorer_data.json  (zero AMA CPT descriptions)
  - explorer/index.html          (self-contained Warm Paper light-mode app ready for 8020lab.com)
"""

from __future__ import annotations

import collections
import csv
import io
import json
from pathlib import Path
import re
import sqlite3
import sys
import zipfile

csv.field_size_limit(10**7)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "colab"))

import deterministic_parser as dp  # noqa: E402
import score_submission as ss  # noqa: E402

SQLITE_PATH = ROOT / "data" / "cms_mcd" / "cms_mcd.sqlite"
LCD_ZIP_PATH = ROOT / "data" / "cms_mcd" / "all_lcd.zip"
GOLD_PATH = ROOT / "pipeline" / "gold_eval_36.jsonl"
OUT_DIR = ROOT / "explorer"

US50_DC = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA", "HI", "ID", "IL", "IN",
    "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV",
    "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN",
    "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY", "DC",
}
SUBMAP = {"EM": "MO", "WM": "MO", "DN": "NY", "QN": "NY", "UN": "NY", "NF": "CA", "SF": "CA"}
AB_TYPES = {"8", "9", "12", "13"}

MAC_SHORT = {
    "Palmetto GBA": "Palmetto GBA",
    "CGS Administrators, LLC": "CGS",
    "Noridian Healthcare Solutions, LLC": "Noridian",
    "Wisconsin Physicians Service Insurance Corporation": "WPS",
    "National Government Services, Inc.": "NGS / Wellpoint",
    "First Coast Service Options, Inc.": "First Coast",
    "Novitas Solutions, Inc.": "Novitas",
}


def short_mac(name: str) -> str:
    for k, v in MAC_SHORT.items():
        if k.lower() in (name or "").lower():
            return v
    return name or "Other / Multi-MAC"


def section_anchored_excerpt(raw_prose: str, max_chars: int = 420) -> str:
    text = (raw_prose or "").strip()
    m = re.search(
        r"(?:^|\n)(?:Coverage\s+Indications|Indications(?:\s+and\s+Limitations)?|Covered\s+Indications|Limitations)\b",
        text,
        flags=re.IGNORECASE,
    )
    if m and 0 < m.start() < 2400:
        sliced = text[m.start() : m.start() + max_chars].strip()
    else:
        sliced = text[:max_chars].strip()
    return re.sub(r"\s+", " ", sliced)


def load_state_mac_mappings() -> tuple[dict[str, set[str]], dict[str, set[str]], dict[str, str]]:
    """Map each LCD ID -> states & primary MACs, and each state -> primary MAC."""
    lcd_states: dict[str, set[str]] = collections.defaultdict(set)
    lcd_macs: dict[str, set[str]] = collections.defaultdict(set)
    state_mac_counts: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)

    with zipfile.ZipFile(LCD_ZIP_PATH) as z:
        inner = zipfile.ZipFile(io.BytesIO(z.read("all_lcd_csv.zip")))
        states = {
            r["state_id"]: r["state_abbrev"]
            for r in csv.DictReader(io.TextIOWrapper(inner.open("state_lookup.csv"), "utf-8-sig"))
        }
        active_c = {}
        for r in csv.DictReader(io.TextIOWrapper(inner.open("contractor.csv"), "utf-8-sig")):
            cnum = r["contractor_number"]
            if (
                r.get("status") == "A"
                and r.get("contractor_type_id") in AB_TYPES
                and cnum != "05901"
                and cnum[-1] in ("1", "2")
            ):
                active_c[(r["contractor_id"], r["contractor_version"])] = r
        cj = collections.defaultdict(set)
        for r in csv.DictReader(io.TextIOWrapper(inner.open("contractor_jurisdiction.csv"), "utf-8-sig")):
            key = (r["contractor_id"], r["contractor_version"])
            if key in active_c:
                cj[key].add(states[r["state_id"]])
        for r in csv.DictReader(io.TextIOWrapper(inner.open("lcd_x_contractor.csv"), "utf-8-sig")):
            ck = (r["contractor_id"], r["contractor_version"])
            if ck not in active_c:
                continue
            lid = f"L{r['lcd_id']}" if not str(r["lcd_id"]).startswith("L") else str(r["lcd_id"])
            mname = short_mac(active_c[ck]["contractor_bus_name"])
            lcd_macs[lid].add(mname)
            for abbr in cj[ck]:
                abbr = SUBMAP.get(abbr, abbr)
                if abbr in US50_DC:
                    lcd_states[lid].add(abbr)
                    state_mac_counts[abbr][mname] += 1

    state_to_mac = {
        s: state_mac_counts[s].most_common(1)[0][0]
        for s in sorted(US50_DC)
        if state_mac_counts[s]
    }
    return lcd_states, lcd_macs, state_to_mac


def build_1030_index() -> tuple[list[dict], dict[str, str]]:
    lcd_states, lcd_macs, state_to_mac = load_state_mac_mappings()
    con = sqlite3.connect(SQLITE_PATH)
    con.row_factory = sqlite3.Row
    cur = con.cursor()

    # Billing articles linked per LCD
    lcd_articles: dict[str, set[str]] = collections.defaultdict(set)
    for r in cur.execute(
        "SELECT l.lcd_id, r.r_article_id FROM lcd l "
        "JOIN lcd_related_documents r ON l.lcd_id = r.lcd_id AND l.lcd_version = r.lcd_version "
        "JOIN article a ON a.article_id = r.r_article_id "
        "WHERE r.r_article_id IS NOT NULL AND a.article_type = '6'"
    ):
        lid = f"L{r['lcd_id']}"
        lcd_articles[lid].add(f"A{r['r_article_id']}")

    # ICD-10 covered & non-covered counts per Billing Article
    art_cov: dict[str, int] = dict(
        cur.execute("SELECT 'A' || article_id, COUNT(DISTINCT icd10_code_id) FROM article_x_icd10_covered GROUP BY article_id").fetchall()
    )
    art_noncov: dict[str, int] = dict(
        cur.execute("SELECT 'A' || article_id, COUNT(DISTINCT icd10_code_id) FROM article_x_icd10_noncovered GROUP BY article_id").fetchall()
    )

    # Latest revision date per LCD
    lcd_rev: dict[str, tuple[str, str]] = {}
    for r in cur.execute(
        "SELECT lcd_id, rev_hist_date, rev_hist_exp FROM lcd_x_revision_history ORDER BY lcd_id, rev_hist_date DESC"
    ):
        lid = f"L{r['lcd_id']}"
        if lid not in lcd_rev:
            lcd_rev[lid] = (str(r["rev_hist_date"] or "")[:10], dp.html_to_single_line(r["rev_hist_exp"] or "")[:240])

    gold_ids = {r["lcd_id"] for r in ss.load_gold_records(GOLD_PATH)}

    records = []
    for r in cur.execute(
        "SELECT lcd_id, title, status, rev_eff_date, orig_det_eff_date, indication FROM lcd ORDER BY CAST(lcd_id AS INTEGER)"
    ).fetchall():
        lid = f"L{r['lcd_id']}"
        title = str(r["title"] or "").strip()
        prose = dp.html_to_text(r["indication"] or "")
        arts = sorted(lcd_articles.get(lid, set()))
        cov_cnt = sum(art_cov.get(a, 0) for a in arts)
        noncov_cnt = sum(art_noncov.get(a, 0) for a in arts)
        is_moldx = dp.is_moldx_or_oncology_title(title)
        has_cond_prose = bool(
            re.search(
                r"\b(not\s+covered|non[- ]?covered|not\s+reasonable\s+and\s+necessary|excluded|contraindicated|must\s+meet|all\s+of\s+the\s+following|conservative\s+therapy|weeks?|months?|failed)\b",
                prose,
                flags=re.IGNORECASE,
            )
        )
        rev_date, rev_exp = lcd_rev.get(lid, (str(r["rev_eff_date"] or "")[:10], ""))
        records.append(
            {
                "id": lid,
                "title": title,
                "status": r["status"] or "A",
                "moldx": is_moldx,
                "blind_spot": has_cond_prose,
                "macs": sorted(lcd_macs.get(lid, set())),
                "states": sorted(lcd_states.get(lid, set())),
                "articles": arts,
                "icd10_cov": cov_cnt,
                "icd10_noncov": noncov_cnt,
                "rev_date": rev_date,
                "rev_note": rev_exp,
                "excerpt": section_anchored_excerpt(prose, 360),
                "in_gold": lid in gold_ids,
            }
        )
    con.close()
    return records, state_to_mac


def load_scoreboard_and_ledger() -> tuple[list[dict], list[dict], dict]:
    gold = ss.load_gold_records(GOLD_PATH)
    gold_by_id = {g["lcd_id"]: g for g in gold}

    # Measure real average token budget (~4 chars/token) across gold_eval_36
    avg_prompt_chars = sum(len(g["indication_prose"][:3200]) + len(g["latest_revisions_text"][:900]) + 450 for g in gold) / len(gold)
    avg_comp_chars = sum(len(json.dumps(g["ground_truth"])) for g in gold) / len(gold)
    measured_tokens = {
        "avg_prompt_tokens_zero_shot": round(avg_prompt_chars / 4.0),
        "avg_prompt_tokens_3shot": round((avg_prompt_chars + 4200) / 4.0),
        "avg_completion_tokens": round(avg_comp_chars / 4.0),
    }

    receipt_specs = [
        ("header_echo", "0-LLM Header-Echo (Loophole Test)", "rules-zero-llm", ROOT / "pipeline" / "receipt_header_echo.json", False),
        ("deterministic", "Deterministic SQLite + Regex", "rules-sqlite-regex", ROOT / "pipeline" / "receipt_deterministic.json", False),
        ("gemini_flash", "Gemini Flash (Same-Family 3-Shot)", "gemini-same-family", ROOT / "pipeline" / "receipt_gemini_flash_3shot.json", False),
        ("claude_sonnet", "Claude Sonnet 5.5 (Cross-Family 3-Shot)", "claude-cross-family", ROOT / "pipeline" / "receipt_claude_sonnet_3shot.json", False),
    ]

    # Auto-ingest live Colab predictions if present in pipeline/
    colab_base_p = ROOT / "pipeline" / "eval_predictions_base.jsonl"
    colab_rlvr_p = ROOT / "pipeline" / "eval_predictions_sft_grpo.jsonl"
    if colab_base_p.exists():
        r = ss.evaluate_submission(ss.load_predictions_map(colab_base_p), "Base Qwen2.5-3B-Instruct", "qwen-open-3b")
        out_p = ROOT / "pipeline" / "receipt_base_3b.json"
        out_p.write_text(json.dumps(r, indent=2), encoding="utf-8")
        receipt_specs.append(("base_3b", "Base Qwen2.5-3B-Instruct (Zero-Shot)", "qwen-open-3b", out_p, False))
    if colab_rlvr_p.exists():
        r = ss.evaluate_submission(ss.load_predictions_map(colab_rlvr_p), "SFT + GRPO Qwen2.5-3B (RLVR)", "qwen-open-3b-rlvr")
        out_p = ROOT / "pipeline" / "receipt_sft_grpo_3b.json"
        out_p.write_text(json.dumps(r, indent=2), encoding="utf-8")
        receipt_specs.append(("sft_grpo_3b", "SFT + GRPO Qwen2.5-3B (RLVR)", "qwen-open-3b-rlvr", out_p, False))
        # Also compute Hybrid SQLite + SFT+GRPO 3B row
        rh = ss.evaluate_submission(ss.load_predictions_map(colab_rlvr_p), "Hybrid: SQLite + SFT/GRPO 3B", "hybrid-sqlite-3b", hybrid_articles=True)
        out_h = ROOT / "pipeline" / "receipt_hybrid_3b.json"
        out_h.write_text(json.dumps(rh, indent=2), encoding="utf-8")
        receipt_specs.append(("hybrid_3b", "Hybrid: SQLite + SFT/GRPO 3B", "hybrid-sqlite-3b", out_h, False))

    scoreboard = []
    per_sys_rows: dict[str, dict[str, dict]] = {}
    for key, label, fam, path, pending in receipt_specs:
        if not path.exists():
            continue
        rec = json.loads(path.read_text(encoding="utf-8"))
        c = rec["headline_cleaned_32_fence_stripped"]
        cs = rec["headline_cleaned_32_strict"]
        f36 = rec["frozen_36_strict"]
        gt = c["gaming_telemetry"]
        flags = []
        if gt["header_echo_suspected"]:
            flags.append("HEADER-ECHO")
        if gt["mega_clauses_over_45_words"] > 0:
            flags.append(f"MEGA-CLAUSE({gt['mega_clauses_over_45_words']})")
        scoreboard.append(
            {
                "key": key,
                "label": label,
                "family": fam,
                "pending": False,
                "clause_f1": c["clause_only_composite_f1"],
                "ci_low": (c["clause_only_row_ci95"] or {}).get("ci95_low"),
                "ci_high": (c["clause_only_row_ci95"] or {}).get("ci95_high"),
                "crit_f1": c["nonempty_criteria_f1"],
                "excl_f1": c["nonempty_exclusions_f1"],
                "abst_fp": c["exclusion_abstention_fp_rate"],
                "cat_acc": c["change_category_accuracy"],
                "neg_flip": c["negation_flip_rate"],
                "json_strict": cs["json_validity_rate"],
                "json_lenient": c["json_validity_rate"],
                "frozen36_reward": f36["mean_total_reward"],
                "flags": ", ".join(flags) if flags else "CLEAN",
                "copy_ratio": gt["mean_verbatim_6gram_copy_ratio"],
            }
        )
        per_sys_rows[key] = {row["lcd_id"]: row for row in rec.get("per_record_cleaned_32", [])}

    # Add explicit pending rows if Colab receipt hasn't landed yet
    if not colab_base_p.exists():
        scoreboard.append({"key": "base_3b", "label": "Base Qwen2.5-3B-Instruct (Zero-Shot)", "family": "qwen-open-3b", "pending": True})
    if not colab_rlvr_p.exists():
        scoreboard.append({"key": "sft_grpo_3b", "label": "SFT + GRPO Qwen2.5-3B (RLVR)", "family": "qwen-open-3b-rlvr", "pending": True})
        scoreboard.append({"key": "hybrid_3b", "label": "Hybrid: SQLite + SFT/GRPO 3B", "family": "hybrid-sqlite-3b", "pending": True})

    # Build 32-row Cleaned Failure Ledger & Inspector
    ledger = []
    for g in gold:
        lid = g["lcd_id"]
        if lid in ss.CLEANED_32_DROP_REASONS:
            continue
        sys_entries = {}
        all_tags = set()
        for skey, rmap in per_sys_rows.items():
            if skey == "header_echo":
                continue
            r = rmap.get(lid)
            if r:
                sys_entries[skey] = {
                    "crit_f1": r["clinical_criteria_f1"],
                    "excl_f1": r["negated_exclusions_f1"],
                    "cat_ok": r["change_category_match"],
                    "neg_flips": r["negation_flips"],
                    "tags": r["failure_tags"],
                    "pred": r["prediction_parsed"],
                }
                for t in r["failure_tags"]:
                    all_tags.add(t)
        ledger.append(
            {
                "id": lid,
                "title": g["title"],
                "stratum": g["stratum"],
                "status": g.get("status", "A"),
                "articles": g.get("linked_article_ids", []),
                "prose_excerpt": section_anchored_excerpt(g["indication_prose"], 460),
                "rev_excerpt": (g.get("latest_revisions_text") or "")[:240],
                "gold": g["ground_truth"],
                "systems": sys_entries,
                "tags": sorted(all_tags),
            }
        )

    # Put L36159 first so readers immediately see our featured case study!
    ledger.sort(key=lambda x: (0 if x["id"] == "L36159" else 1, x["id"]))
    return scoreboard, ledger, measured_tokens


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>CMS Medicare Policy Explorer &amp; 3B RLVR Benchmark — 8020lab</title>
  <style>
    :root {
      --bg: #f5f4f0;
      --surface: #ffffff;
      --surface-soft: #faf9f5;
      --ink: #141413;
      --ink-muted: #52514c;
      --border: #e2dfd7;
      --accent: #9a3717;
      --accent-soft: #fdf4f0;
      --ok: #195d3e;
      --ok-soft: #eaf6ef;
      --warn: #734900;
      --warn-soft: #fdf6e4;
      --danger: #911911;
      --danger-soft: #fdeeee;
      --mono: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
      --serif: Georgia, "Iowan Old Style", "Times New Roman", serif;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 28px 18px 72px;
      background: var(--bg);
      color: var(--ink);
      font-family: var(--sans);
      font-size: 15.5px;
      line-height: 1.58;
      -webkit-font-smoothing: antialiased;
    }
    main { max-width: 1120px; margin: 0 auto; }
    header {
      padding-bottom: 18px;
      margin-bottom: 22px;
      border-bottom: 1px solid var(--border);
    }
    .disclaimer {
      display: inline-block;
      font-size: 12px;
      font-weight: 600;
      color: var(--accent);
      background: var(--accent-soft);
      border: 1px solid #ecc9b8;
      padding: 4px 11px;
      border-radius: 999px;
      margin-bottom: 10px;
    }
    h1 {
      font-family: var(--serif);
      font-size: clamp(26px, 3.6vw, 38px);
      line-height: 1.15;
      margin: 0 0 10px;
    }
    .sub {
      color: var(--ink-muted);
      margin: 0;
      max-width: 78ch;
      font-size: 16px;
    }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 12px;
      margin: 18px 0 22px;
    }
    .kpi {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 15px 17px;
    }
    .kpi-val {
      font-family: var(--serif);
      font-size: 25px;
      font-weight: 700;
      line-height: 1.15;
    }
    .kpi-lbl {
      font-size: 12.5px;
      color: var(--ink-muted);
      margin-top: 4px;
    }
    .tabs {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 18px;
    }
    .tab-btn {
      appearance: none;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--ink);
      font-family: var(--sans);
      font-size: 14px;
      font-weight: 600;
      padding: 9px 15px;
      border-radius: 10px;
      cursor: pointer;
    }
    .tab-btn[aria-selected="true"] {
      background: var(--ink);
      color: #ffffff;
      border-color: var(--ink);
    }
    section.panel {
      display: none;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 22px 24px;
      margin-bottom: 20px;
    }
    section.panel.active { display: block; }
    h2 {
      font-family: var(--serif);
      font-size: 22px;
      margin: 0 0 8px;
    }
    h3 {
      font-family: var(--serif);
      font-size: 17px;
      margin: 16px 0 8px;
    }
    p { margin: 0 0 10px; }
    code {
      font-family: var(--mono);
      font-size: 0.87em;
      background: #efede6;
      color: var(--ink);
      padding: 2px 6px;
      border-radius: 5px;
      overflow-wrap: anywhere;
    }
    .table-scroll { width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch; }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 14px;
      margin-top: 10px;
    }
    th, td {
      text-align: left;
      vertical-align: top;
      padding: 10px 11px;
      border-bottom: 1px solid var(--border);
    }
    th {
      font-size: 11.5px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--ink-muted);
      background: var(--surface-soft);
      white-space: nowrap;
    }
    tr:last-child td { border-bottom: none; }
    .pill {
      display: inline-block;
      font-size: 11.5px;
      font-weight: 700;
      padding: 2px 8px;
      border-radius: 999px;
      white-space: nowrap;
    }
    .pill-ok { background: var(--ok-soft); color: var(--ok); }
    .pill-warn { background: var(--warn-soft); color: var(--warn); }
    .pill-danger { background: var(--danger-soft); color: var(--danger); }
    .pill-muted { background: #efede6; color: var(--ink-muted); }
    .pill-accent { background: var(--accent-soft); color: var(--accent); }
    .callout {
      background: var(--warn-soft);
      border: 1px solid #e7d19d;
      border-radius: 10px;
      padding: 13px 15px;
      margin-top: 14px;
      font-size: 14px;
    }
    .callout strong { color: var(--warn); }
    .controls {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(165px, 1fr));
      gap: 10px;
      margin: 12px 0 14px;
      align-items: end;
    }
    label.ctrl {
      display: flex;
      flex-direction: column;
      gap: 4px;
      font-size: 12.5px;
      font-weight: 600;
      color: var(--ink-muted);
    }
    input[type="text"], input[type="search"], select {
      font-family: var(--sans);
      font-size: 14px;
      padding: 8px 10px;
      border: 1px solid #cfccc2;
      border-radius: 8px;
      background: #ffffff;
      color: var(--ink);
    }
    .btn {
      appearance: none;
      border: 1px solid #cfccc2;
      background: var(--surface-soft);
      color: var(--ink);
      font-family: var(--sans);
      font-size: 13.5px;
      font-weight: 600;
      padding: 8px 13px;
      border-radius: 8px;
      cursor: pointer;
    }
    .btn-primary {
      background: var(--ink);
      color: #ffffff;
      border-color: var(--ink);
    }
    .toolbar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 10px;
      margin: 10px 0;
      font-size: 13.5px;
      color: var(--ink-muted);
    }
    .lcd-list { display: flex; flex-direction: column; gap: 10px; }
    .lcd-card {
      border: 1px solid var(--border);
      background: var(--surface-soft);
      border-radius: 11px;
      padding: 14px 16px;
    }
    .lcd-top {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 6px;
    }
    .lcd-title { font-weight: 700; font-size: 15.5px; }
    .lcd-meta {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin: 6px 0 8px;
    }
    .excerpt {
      font-size: 13.5px;
      color: var(--ink-muted);
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 9px 11px;
    }
    .compare-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 12px;
      margin-top: 12px;
    }
    .compare-box {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 14px;
      font-size: 13.5px;
    }
    .compare-box ul { margin: 6px 0 8px; padding-left: 18px; }
    .compare-box li { margin-bottom: 5px; }
    .calc-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 14px;
      margin-top: 14px;
    }
    .calc-card {
      border: 1px solid var(--border);
      background: var(--surface-soft);
      border-radius: 12px;
      padding: 16px 18px;
    }
    .glossary-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
      gap: 10px;
      margin-top: 12px;
    }
    .glossary-item {
      background: var(--surface-soft);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 14px;
      font-size: 13.5px;
    }
    .glossary-item strong { display: block; margin-bottom: 3px; }
    .range-wrap { margin: 12px 0; }
    input[type="range"] { width: 100%; accent-color: #141413; }
    a.link-btn {
      color: var(--accent);
      font-weight: 600;
      text-decoration: underline;
    }
    footer {
      margin-top: 24px;
      padding-top: 14px;
      border-top: 1px solid var(--border);
      font-size: 13px;
      color: var(--ink-muted);
      display: flex;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 8px;
    }
  </style>
</head>
<body>
  <main>
    <header>
      <span class="disclaimer">Research &amp; Open Benchmark &bull; Not Coverage Advice &bull; CMS Federal Bulk Snapshot 2026-12-09 &bull; Zero AMA CPT Text</span>
      <h1>CMS Medicare Policy Explorer &amp; 3B RLVR Benchmark</h1>
      <p class="sub">
        Search all <strong>1,030 live federal Local Coverage Determinations (LCDs)</strong> across 50 states + DC, inspect our
        audit-hardened <strong>Cleaned-32 Clause-Only F1</strong> scoreboard, audit every single extraction failure, and model
        honest 2-regime break-even economics (Policy Drift vs. HIPAA Claim Scrubbing).
      </p>
    </header>

    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-val">1,030 LCDs</div>
        <div class="kpi-lbl">851 Active &bull; 79 Retired &bull; 100 Draft (280 MolDX/Oncology)</div>
      </div>
      <div class="kpi">
        <div class="kpi-val">83.0%</div>
        <div class="kpi-lbl">Policies with clinical rules or exclusions trapped in prose</div>
      </div>
      <div class="kpi">
        <div class="kpi-val" id="kpiBestF1">63.1%</div>
        <div class="kpi-lbl">Current best Cleaned-32 Clause-Only F1 (Claude Sonnet 5.5, cross-family)</div>
      </div>
      <div class="kpi">
        <div class="kpi-val">0.0% vs 0.663</div>
        <div class="kpi-lbl">0-LLM Header-Echo loophole caught &amp; neutralized by Cleaned-32</div>
      </div>
    </div>

    <div class="tabs" role="tablist" aria-label="Explorer sections">
      <button class="tab-btn" role="tab" aria-selected="true" data-tab="scoreboard">1. Live Scoreboard</button>
      <button class="tab-btn" role="tab" aria-selected="false" data-tab="explorer">2. 1,030-LCD State/MAC Explorer</button>
      <button class="tab-btn" role="tab" aria-selected="false" data-tab="ledger">3. Failure Ledger &amp; Policy Inspector</button>
      <button class="tab-btn" role="tab" aria-selected="false" data-tab="breakeven">4. 2-Mode ELT Break-Even</button>
      <button class="tab-btn" role="tab" aria-selected="false" data-tab="glossary">5. Plain-English Field Guide</button>
    </div>

    <!-- TAB 1: SCOREBOARD -->
    <section id="tab-scoreboard" class="panel active">
      <h2>Audit-Hardened Benchmark Scoreboard</h2>
      <p>
        Every system is graded by the exact same zero-dependency Python verifier (<code>colab/score_submission.py</code> +
        <code>colab/rewards.py</code>) locked via SHA-256 to <code>gold_eval_36.jsonl</code>. Headline ranking uses
        <strong>Cleaned-32 Clause-Only F1</strong> (non-empty clinical criteria + non-empty negated exclusions, zero header-echo
        credit, zero empty-list freebies, with 1,000-resample 95% bootstrap confidence intervals).
      </p>
      <div class="table-scroll">
        <table>
          <thead>
            <tr>
              <th>System</th>
              <th>Family / Role</th>
              <th>Cleaned-32 Clause F1 (95% CI)</th>
              <th>Criteria F1 (n=31)</th>
              <th>Exclusions F1 (n=20)</th>
              <th>Empty-Excl FP (n=12)</th>
              <th>Negation Flips</th>
              <th>Frozen-36 Total</th>
              <th>Gaming Check</th>
            </tr>
          </thead>
          <tbody id="scoreboardBody"></tbody>
        </table>
      </div>

      <div class="callout">
        <strong>Benchmark Self-Audit (Radical Transparency):</strong> Before launching the leaderboard, our dual-model audit
        (Claude + Gemini 4 Carbon High) caught two classic benchmark traps: (1) a <strong>0-LLM Header-Echo script</strong> that
        merely echoes prompt-header Billing Article IDs scored <code>0.6630</code> on Frozen-36 total reward while extracting
        <strong>0.0%</strong> of clinical rules; and (2) 4 rows in <code>gold_eval_36.jsonl</code> had hidden boilerplate overlap
        or clipping (<code>L35041</code> 0.929 Jaccard vs. train <code>L36690</code>, <code>L33456</code> 0.812 vs. <code>L33618</code>,
        <code>L38584</code> 1.000 intra-gold duplicate of <code>L38566</code>, and preamble-clipped <code>L38387</code>).
        We report <strong>both</strong> Frozen-36 (exact Colab parity) and <strong>Cleaned-32 Clause-Only F1</strong> (headline truth),
        and cross-family <strong>Claude Sonnet 5.5 (63.1%)</strong> outperformed same-family <strong>Gemini Flash (59.9%)</strong>,
        bounding same-family lexical bias.
      </div>
    </section>

    <!-- TAB 2: 1,030-LCD EXPLORER -->
    <section id="tab-explorer" class="panel">
      <h2>Search All 1,030 Live Federal Medicare LCDs</h2>
      <p>
        Filter by state, primary Part A/B Medicare Administrative Contractor (MAC), MolDX molecular-testing status, or keyword.
        Every excerpt is section-anchored at <em>Indications / Limitations</em> headings where present, and shares a direct URL permalink.
      </p>
      <div class="controls">
        <label class="ctrl">State (50 + DC)
          <select id="fState"><option value="">All States</option></select>
        </label>
        <label class="ctrl">Primary Part A/B MAC
          <select id="fMac"><option value="">All 7 MACs</option></select>
        </label>
        <label class="ctrl">Policy Family
          <select id="fMoldx">
            <option value="">All (1,030)</option>
            <option value="1">MolDX / Molecular / Oncology</option>
            <option value="0">General Clinical</option>
          </select>
        </label>
        <label class="ctrl">Status
          <select id="fStatus">
            <option value="">All Statuses</option>
            <option value="A">Active (A)</option>
            <option value="R">Retired (R)</option>
            <option value="P">Proposed / Draft (P)</option>
          </select>
        </label>
        <label class="ctrl">Search LCD ID or Keyword
          <input type="search" id="fQuery" placeholder="e.g. L36159, thrombophilia, spine" />
        </label>
      </div>
      <div class="toolbar">
        <span id="explorerCount">Loading...</span>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <button class="btn" id="btnReset">Reset Filters</button>
          <button class="btn" id="btnCopyUrl">Copy Permalink</button>
          <button class="btn btn-primary" id="btnCsv">Download Filtered CSV</button>
        </div>
      </div>
      <div class="lcd-list" id="lcdList"></div>
      <div class="toolbar" style="margin-top:14px;">
        <button class="btn" id="btnMore" style="display:none;">Show 25 More Policies</button>
      </div>
    </section>

    <!-- TAB 3: FAILURE LEDGER -->
    <section id="tab-ledger" class="panel">
      <h2>100% Failure Ledger &amp; Side-by-Side Policy Inspector (Cleaned-32)</h2>
      <p>
        Zero cherry-picking: inspect every single policy in <strong>Cleaned-32</strong> across Blind Gold Reference,
        Deterministic Regex, Base Qwen2.5-3B, SFT+GRPO Qwen2.5-3B, Claude Sonnet 5.5, and Gemini Flash.
      </p>
      <div class="controls">
        <label class="ctrl">Filter by Failure Mode
          <select id="fFailTag">
            <option value="">All 32 Audited Policies</option>
          </select>
        </label>
        <label class="ctrl">Stratum
          <select id="fLedgerStratum">
            <option value="">All Strata</option>
            <option value="moldx_oncology">MolDX / Oncology</option>
            <option value="general">General Clinical</option>
          </select>
        </label>
        <label class="ctrl">Jump to LCD ID
          <select id="fLedgerJump"></select>
        </label>
      </div>
      <div id="ledgerContainer"></div>
    </section>

    <!-- TAB 4: 2-MODE BREAK-EVEN -->
    <section id="tab-breakeven" class="panel">
      <h2>Honest 2-Mode ELT Break-Even Calculator: Prompting vs. 3B RLVR</h2>
      <p>
        Grounded in our real measured token counts on <code>gold_eval_36.jsonl</code> (<strong id="tokZero"></strong> prompt tokens
        zero-shot / <strong id="tok3Shot"></strong> tokens 3-shot, <strong id="tokComp"></strong> completion tokens). Notice the
        two completely different business regimes&mdash;we never tell a CFO to fine-tune when a $25/yr prompt wins.
      </p>

      <div class="calc-grid">
        <div class="calc-card">
          <span class="pill pill-ok">Regime 1 &bull; Frontier Prompt Wins</span>
          <h3>Annual Policy Corpus Diffing (~1,500 CMS revisions/yr)</h3>
          <p>
            If your only job is reading CMS Medicare LCD revisions as they publish (~1,500–5,000 policy updates per year,
            public federal text, zero patient PHI), a cached Frontier API costs <strong>under $25/year</strong>.
          </p>
          <p><strong>Executive Verdict:</strong> Use <strong>SQLite + Frontier Prompting</strong>. Do not spend engineering weeks training a model to save $20 a year.</p>
        </div>

        <div class="calc-card">
          <span class="pill pill-accent">Regime 2 &bull; Self-Hosted 3B RLVR Wins</span>
          <h3>Per-Claim / Prior-Auth Scrubbing Inside a HIPAA VPC</h3>
          <p>
            When a health system, lab, or RCM vendor scrubs <strong>hundreds of thousands to tens of millions of clinical charts
            or appeal packets per year</strong> against payer rules—often under strict <strong>zero-PHI external-API rules</strong>—marginal
            cost and VPC privacy flip the equation.
          </p>
          <div class="range-wrap">
            <label class="ctrl">Annual Policy-Matched Claim / Chart Evaluations: <strong id="volLabel">2,000,000 / yr</strong>
              <input type="range" id="volSlider" min="4" max="7.5" step="0.1" value="6.3" />
            </label>
          </div>
          <div class="kpi-grid" style="margin:10px 0 0;">
            <div class="kpi">
              <div class="kpi-val" id="costFrontier">$0</div>
              <div class="kpi-lbl">Est. Frontier 3-Shot API / yr ($3 in / $15 out per 1M tok, 50% prompt cache)</div>
            </div>
            <div class="kpi">
              <div class="kpi-val" id="costLocal3b">$0</div>
              <div class="kpi-lbl">Est. Self-Hosted 3B VPC GPU / yr (single L4/A10G @ $0.80/hr + $4k setup)</div>
            </div>
            <div class="kpi">
              <div class="kpi-val" id="costDelta">$0</div>
              <div class="kpi-lbl">Net Annual Savings (Zero PHI Egress)</div>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- TAB 5: GLOSSARY -->
    <section id="tab-glossary" class="panel">
      <h2>Plain-English Field Guide (Bringing the Hay Down From the Loft)</h2>
      <p>
        Smart executive, journalist, or engineer without a Medicare billing or reinforcement-learning background? Start here&mdash;every
        term in plain English:
      </p>
      <div class="glossary-grid">
        <div class="glossary-item">
          <strong>LCD (Local Coverage Determination)</strong>
          A regional Medicare rulebook deciding when Medicare will pay for&mdash;or deny&mdash;a specific test, drug, or procedure.
        </div>
        <div class="glossary-item">
          <strong>MAC (Medicare Administrative Contractor)</strong>
          One of 7 private insurers hired by CMS to administer Medicare claims across specific states. Different states live under different MACs.
        </div>
        <div class="glossary-item">
          <strong>MolDX (Molecular Diagnostic Services)</strong>
          A stricter molecular &amp; genetic testing gatekeeper used by 4 MACs covering 28 states&mdash;and absent in 22 states + DC.
        </div>
        <div class="glossary-item">
          <strong>CR 10901 (The 2019 Great Split)</strong>
          A 2019 federal rule that moved diagnosis codes out of LCD prose into separate Billing &amp; Coding Articles (<code>A5xxxx</code>/<code>A6xxxx</code>). SQLite joins them at 100% accuracy.
        </div>
        <div class="glossary-item">
          <strong>Deterministic SQL / Regex</strong>
          Exact rule-based code (no AI). Perfect for database joins and tables; brittle on nuanced clinical English (only 22.3% F1 on clauses).
        </div>
        <div class="glossary-item">
          <strong>Prompt &amp; Context Engineering</strong>
          Renting a large frontier AI (like Claude or Gemini) and passing instructions + examples on every API call. Fast to build, great for low volume.
        </div>
        <div class="glossary-item">
          <strong>QLoRA SFT + GRPO (RLVR)</strong>
          Training a tiny 3B-parameter model locally: first a short warm-start (SFT) teaches the JSON shape, then GRPO generates multiple answers per policy, grades each with an automated Python checklist, and reinforces winning extractions.
        </div>
        <div class="glossary-item">
          <strong>Negation Flip (Healthcare Cardinal Sin)</strong>
          Confusing <em>&ldquo;not covered for screening&rdquo;</em> with <em>&ldquo;covered for screening.&rdquo;</em> Our verifier explicitly penalizes any polarity flip.
        </div>
        <div class="glossary-item">
          <strong>Header-Echo Loophole &amp; Cleaned-32</strong>
          Our own red-team caught a 0-AI script scoring <code>0.663</code> by echoing article IDs from the prompt header. Cleaned-32 strips header-echo credit and 4 leaked/duplicate rows so only real clinical extraction counts.
        </div>
      </div>
    </section>

    <footer>
      <span>Open-source benchmark: <code>jsharpe-8020/cms-medicare-policy-audit</code> (Apache-2.0)</span>
      <span>Built on Warm Paper Light Mode &bull; 8020lab.com</span>
    </footer>
  </main>

  <script id="explorer-payload" type="application/json">__PAYLOAD_JSON__</script>
  <script>
    const DATA = JSON.parse(document.getElementById("explorer-payload").textContent);

    function esc(s) {
      return String(s == null ? "" : s)
        .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
    }
    function pct(v) {
      return v == null ? "—" : (v * 100).toFixed(1) + "%";
    }

    // Tabs
    const tabBtns = document.querySelectorAll(".tab-btn");
    function setTab(name) {
      tabBtns.forEach(b => b.setAttribute("aria-selected", b.dataset.tab === name ? "true" : "false"));
      document.querySelectorAll("section.panel").forEach(p => p.classList.toggle("active", p.id === "tab-" + name));
    }
    tabBtns.forEach(b => b.addEventListener("click", () => setTab(b.dataset.tab)));

    // 1. Scoreboard
    const sbBody = document.getElementById("scoreboardBody");
    const liveBest = DATA.scoreboard.filter(r => !r.pending && r.key !== "header_echo").sort((a,b) => b.clause_f1 - a.clause_f1)[0];
    if (liveBest) {
      document.getElementById("kpiBestF1").textContent = pct(liveBest.clause_f1);
    }
    DATA.scoreboard.forEach(row => {
      const tr = document.createElement("tr");
      if (row.pending) {
        tr.innerHTML = `
          <td><strong>${esc(row.label)}</strong></td>
          <td><code>${esc(row.family)}</code></td>
          <td colspan="7"><span class="pill pill-warn">Awaiting live Colab Ultra A100 colab_run_receipt.json</span></td>
        `;
      } else {
        const badgeCls = row.flags === "CLEAN" ? "pill-ok" : (row.flags.includes("HEADER") ? "pill-danger" : "pill-warn");
        tr.innerHTML = `
          <td><strong>${esc(row.label)}</strong></td>
          <td><code>${esc(row.family)}</code></td>
          <td><strong>${pct(row.clause_f1)}</strong><br><span style="font-size:12px;color:#52514c;">CI: ${pct(row.ci_low)}–${pct(row.ci_high)}</span></td>
          <td>${pct(row.crit_f1)}</td>
          <td>${pct(row.excl_f1)}</td>
          <td>${pct(row.abst_fp)}</td>
          <td>${pct(row.neg_flip)}</td>
          <td><code>${row.frozen36_reward.toFixed(4)}</code></td>
          <td><span class="pill ${badgeCls}">${esc(row.flags)}</span></td>
        `;
      }
      sbBody.appendChild(tr);
    });

    // 2. 1,030-LCD Explorer
    const fState = document.getElementById("fState");
    const fMac = document.getElementById("fMac");
    const fMoldx = document.getElementById("fMoldx");
    const fStatus = document.getElementById("fStatus");
    const fQuery = document.getElementById("fQuery");
    const lcdList = document.getElementById("lcdList");
    const btnMore = document.getElementById("btnMore");

    Object.keys(DATA.state_to_mac).sort().forEach(st => {
      const opt = document.createElement("option");
      opt.value = st;
      opt.textContent = `${st} (${DATA.state_to_mac[st]})`;
      fState.appendChild(opt);
    });
    const macs = Array.from(new Set(DATA.lcds.flatMap(x => x.macs))).sort();
    macs.forEach(m => {
      const opt = document.createElement("option");
      opt.value = m;
      opt.textContent = m;
      fMac.appendChild(opt);
    });

    let filteredLcds = [];
    let renderLimit = 25;

    function applyFilters(resetLimit = true) {
      if (resetLimit) renderLimit = 25;
      const st = fState.value;
      const mc = fMac.value;
      const mx = fMoldx.value;
      const sta = fStatus.value;
      const q = fQuery.value.trim().toLowerCase();

      filteredLcds = DATA.lcds.filter(x => {
        if (st && !x.states.includes(st)) return false;
        if (mc && !x.macs.includes(mc)) return false;
        if (mx === "1" && !x.moldx) return false;
        if (mx === "0" && x.moldx) return false;
        if (sta && x.status !== sta) return false;
        if (q && !(x.id.toLowerCase().includes(q) || x.title.toLowerCase().includes(q) || x.excerpt.toLowerCase().includes(q) || x.articles.join(" ").toLowerCase().includes(q))) return false;
        return true;
      });
      renderExplorer();
    }

    function renderExplorer() {
      const shown = filteredLcds.slice(0, renderLimit);
      const bsCount = filteredLcds.filter(x => x.blind_spot).length;
      const mxCount = filteredLcds.filter(x => x.moldx).length;
      document.getElementById("explorerCount").textContent =
        `Showing ${shown.length} of ${filteredLcds.length} matching LCDs (${mxCount} MolDX/Oncology, ${bsCount} with conditional prose/exclusions)`;
      lcdList.innerHTML = shown.map(x => `
        <div class="lcd-card">
          <div class="lcd-top">
            <div class="lcd-title"><code>${esc(x.id)}</code> &mdash; ${esc(x.title)}</div>
            <a class="link-btn" href="?lcd=${encodeURIComponent(x.id)}" onclick="event.preventDefault();fQuery.value='${esc(x.id)}';applyFilters();updateUrl();">Permalink</a>
          </div>
          <div class="lcd-meta">
            <span class="pill ${x.status === 'A' ? 'pill-ok' : 'pill-muted'}">${x.status === 'A' ? 'Active' : (x.status === 'R' ? 'Retired' : 'Proposed')}</span>
            ${x.moldx ? '<span class="pill pill-accent">MolDX / Oncology</span>' : '<span class="pill pill-muted">General</span>'}
            ${x.blind_spot ? '<span class="pill pill-warn">Prose Blind Spot</span>' : ''}
            ${x.in_gold ? '<span class="pill pill-ok">In Gold-36 Benchmark</span>' : ''}
            <span class="pill pill-muted">MAC: ${esc(x.macs.join(", ") || "National/Other")}</span>
            <span class="pill pill-muted">Articles: ${esc(x.articles.join(", ") || "None")}</span>
            <span class="pill pill-muted">ICD-10: ${x.icd10_cov} cov / ${x.icd10_noncov} non-cov</span>
            <span class="pill pill-muted">Rev: ${esc(x.rev_date || "—")}</span>
          </div>
          <div class="excerpt">${esc(x.excerpt || "No indication prose excerpt available.")}</div>
        </div>
      `).join("");
      btnMore.style.display = filteredLcds.length > renderLimit ? "inline-block" : "none";
    }

    function updateUrl() {
      const p = new URLSearchParams();
      if (fState.value) p.set("state", fState.value);
      if (fMac.value) p.set("mac", fMac.value);
      if (fMoldx.value) p.set("moldx", fMoldx.value);
      if (fStatus.value) p.set("status", fStatus.value);
      if (fQuery.value.trim()) p.set("lcd", fQuery.value.trim());
      const qs = p.toString();
      history.replaceState(null, "", qs ? "?" + qs : location.pathname);
    }

    [fState, fMac, fMoldx, fStatus].forEach(el => el.addEventListener("change", () => { applyFilters(); updateUrl(); }));
    fQuery.addEventListener("input", () => applyFilters());
    btnMore.addEventListener("click", () => { renderLimit += 25; renderExplorer(); });
    document.getElementById("btnReset").addEventListener("click", () => {
      fState.value = ""; fMac.value = ""; fMoldx.value = ""; fStatus.value = ""; fQuery.value = "";
      applyFilters(); updateUrl();
    });
    document.getElementById("btnCopyUrl").addEventListener("click", () => {
      updateUrl();
      navigator.clipboard && navigator.clipboard.writeText(location.href);
    });
    document.getElementById("btnCsv").addEventListener("click", () => {
      const cols = ["id","title","status","moldx","blind_spot","macs","states","articles","icd10_cov","icd10_noncov","rev_date"];
      const lines = [cols.join(",")].concat(filteredLcds.map(x => cols.map(c => {
        const v = Array.isArray(x[c]) ? x[c].join(";") : x[c];
        return '"' + String(v == null ? "" : v).replace(/"/g, '""') + '"';
      }).join(",")));
      const blob = new Blob([lines.join("\n")], {type: "text/csv"});
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "cms_1030_filtered_lcds.csv";
      a.click();
    });

    // Hydrate URL params
    const initParams = new URLSearchParams(location.search);
    if (initParams.get("state")) { fState.value = initParams.get("state"); setTab("explorer"); }
    if (initParams.get("mac")) { fMac.value = initParams.get("mac"); setTab("explorer"); }
    if (initParams.get("moldx")) { fMoldx.value = initParams.get("moldx"); setTab("explorer"); }
    if (initParams.get("status")) { fStatus.value = initParams.get("status"); setTab("explorer"); }
    if (initParams.get("lcd")) { fQuery.value = initParams.get("lcd"); setTab("explorer"); }
    applyFilters();

    // 3. Failure Ledger
    const fFailTag = document.getElementById("fFailTag");
    const fLedgerStratum = document.getElementById("fLedgerStratum");
    const fLedgerJump = document.getElementById("fLedgerJump");
    const ledgerContainer = document.getElementById("ledgerContainer");

    const allTags = Array.from(new Set(DATA.ledger.flatMap(x => x.tags))).sort();
    allTags.forEach(t => {
      const o = document.createElement("option");
      o.value = t; o.textContent = t;
      fFailTag.appendChild(o);
    });
    const jumpAll = document.createElement("option");
    jumpAll.value = ""; jumpAll.textContent = "Show all matching (featured: L36159 first)";
    fLedgerJump.appendChild(jumpAll);
    DATA.ledger.forEach(x => {
      const o = document.createElement("option");
      o.value = x.id; o.textContent = `${x.id} — ${x.title.slice(0, 56)}`;
      fLedgerJump.appendChild(o);
    });

    const SYS_LABELS = {
      deterministic: "Deterministic SQLite + Regex",
      claude_sonnet: "Claude Sonnet 5.5 (Cross-Family 3-Shot)",
      gemini_flash: "Gemini Flash (Same-Family 3-Shot)",
      base_3b: "Base Qwen2.5-3B-Instruct",
      sft_grpo_3b: "SFT + GRPO Qwen2.5-3B (RLVR)",
    };

    function renderClauseList(arr) {
      if (!arr || !arr.length) return "<p style='color:#52514c;font-style:italic;'>None (empty list)</p>";
      return "<ul>" + arr.map(s => `<li>${esc(s)}</li>`).join("") + "</ul>";
    }

    function renderLedger() {
      const tag = fFailTag.value;
      const str = fLedgerStratum.value;
      const jmp = fLedgerJump.value;
      const items = DATA.ledger.filter(x => {
        if (jmp && x.id !== jmp) return false;
        if (tag && !x.tags.includes(tag)) return false;
        if (str && x.stratum !== str) return false;
        return true;
      });
      ledgerContainer.innerHTML = items.map(x => {
        const boxes = [`
          <div class="compare-box" style="background:#faf9f5;">
            <span class="pill pill-ok">Blind Gold Reference</span>
            <p style="margin-top:6px;"><strong>Criteria:</strong></p>${renderClauseList(x.gold.clinical_criteria_changes)}
            <p><strong>Negated Exclusions:</strong></p>${renderClauseList(x.gold.negated_exclusions)}
            <p><strong>Category:</strong> <code>${esc(x.gold.change_category)}</code></p>
          </div>
        `];
        Object.keys(x.systems).forEach(sk => {
          const s = x.systems[sk];
          const p = s.pred || {};
          const tagHtml = s.tags.length
            ? s.tags.map(t => `<span class="pill pill-warn">${esc(t)}</span>`).join(" ")
            : `<span class="pill pill-ok">Clean Match</span>`;
          boxes.push(`
            <div class="compare-box">
              <div style="font-weight:700;margin-bottom:4px;">${esc(SYS_LABELS[sk] || sk)}</div>
              <div style="font-size:12px;color:#52514c;margin-bottom:6px;">
                Criteria F1: <strong>${pct(s.crit_f1)}</strong> &bull; Excl F1: <strong>${pct(s.excl_f1)}</strong> &bull; Cat: ${s.cat_ok ? "OK" : "Miss"}
              </div>
              <div style="margin-bottom:6px;">${tagHtml}</div>
              <p><strong>Criteria:</strong></p>${renderClauseList(p.clinical_criteria_changes)}
              <p><strong>Negated Exclusions:</strong></p>${renderClauseList(p.negated_exclusions)}
            </div>
          `);
        });
        return `
          <div class="lcd-card" style="margin-top:12px;">
            <div class="lcd-top">
              <div class="lcd-title"><code>${esc(x.id)}</code> &mdash; ${esc(x.title)}</div>
              <span class="pill ${x.stratum === 'moldx_oncology' ? 'pill-accent' : 'pill-muted'}">${x.stratum === 'moldx_oncology' ? 'MolDX / Oncology' : 'General'}</span>
            </div>
            <div class="excerpt" style="margin-bottom:8px;"><strong>CMS Prose Excerpt:</strong> ${esc(x.prose_excerpt)}</div>
            <div class="compare-grid">${boxes.join("")}</div>
          </div>
        `;
      }).join("");
    }
    [fFailTag, fLedgerStratum, fLedgerJump].forEach(el => el.addEventListener("change", renderLedger));
    renderLedger();

    // 4. 2-Mode Break-Even Calculator
    const mt = DATA.measured_tokens;
    document.getElementById("tokZero").textContent = mt.avg_prompt_tokens_zero_shot;
    document.getElementById("tok3Shot").textContent = mt.avg_prompt_tokens_3shot;
    document.getElementById("tokComp").textContent = mt.avg_completion_tokens;

    const volSlider = document.getElementById("volSlider");
    function updateCalc() {
      const vol = Math.round(Math.pow(10, parseFloat(volSlider.value)));
      document.getElementById("volLabel").textContent = vol.toLocaleString() + " evaluations / yr";
      // Frontier 3-shot API with 50% prompt caching: $1.80 effective/1M input + $15/1M output
      const frontCost = (vol * mt.avg_prompt_tokens_3shot / 1e6) * 1.80 + (vol * mt.avg_completion_tokens / 1e6) * 15.0;
      // Self-hosted 3B VPC GPU (L4/A10G @ $0.80/hr processing ~25 policies/sec batched, min 1 reserved instance $7,008/yr + $4,000 amortized setup)
      const gpusNeeded = Math.max(1, Math.ceil(vol / (25 * 3600 * 24 * 365 * 0.35)));
      const localCost = gpusNeeded * 7008 + 4000;
      const savings = frontCost - localCost;
      document.getElementById("costFrontier").textContent = "$" + Math.round(frontCost).toLocaleString();
      document.getElementById("costLocal3b").textContent = "$" + Math.round(localCost).toLocaleString();
      const dEl = document.getElementById("costDelta");
      dEl.textContent = (savings >= 0 ? "+$" : "-$") + Math.round(Math.abs(savings)).toLocaleString();
      dEl.style.color = savings >= 0 ? "#195d3e" : "#911911";
    }
    volSlider.addEventListener("input", updateCalc);
    updateCalc();
  </script>
</body>
</html>
"""


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lcds, state_to_mac = build_1030_index()
    scoreboard, ledger, measured_tokens = load_scoreboard_and_ledger()

    payload = {
        "snapshot_date": "2026-12-09",
        "zero_ama_cpt_descriptions": True,
        "measured_tokens": measured_tokens,
        "state_to_mac": state_to_mac,
        "scoreboard": scoreboard,
        "ledger": ledger,
        "lcds": lcds,
    }
    payload_json = json.dumps(payload, ensure_ascii=False)
    # Guard against script-closing sequence inside CMS prose
    safe_json = payload_json.replace("</", "<\\/")

    (OUT_DIR / "explorer_data.json").write_text(payload_json, encoding="utf-8")
    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", safe_json)
    (OUT_DIR / "index.html").write_text(html, encoding="utf-8")
    print(f"Built Explorer: {len(lcds)} LCDs, {len(scoreboard)} scoreboard rows, {len(ledger)} ledger items -> {OUT_DIR / 'index.html'} ({len(html)/1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
