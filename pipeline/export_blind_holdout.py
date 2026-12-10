#!/usr/bin/env python3
"""Export 30 strictly disjoint, low-overlap input-only CMS LCDs for blind X/PR challenger verification.

Guarantees:
  - 0 lcd_id overlap with train_teacher_120.jsonl or gold_eval_36.jsonl
  - 0 normalized-title overlap with train_teacher_120.jsonl or gold_eval_36.jsonl
  - < 0.25 character 5-gram Jaccard prose overlap against ALL 156 train+gold LCDs AND intra-holdout
  - Zero ground_truth emitted (input-only blind holdout)
  - Zero AMA CPT descriptions included
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sqlite3
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
import deterministic_parser as dp  # noqa: E402

SQLITE_PATH = ROOT / "data" / "cms_mcd" / "cms_mcd.sqlite"
TRAIN_PATH = ROOT / "data" / "cms_mcd" / "train_teacher_120.jsonl"
GOLD_PATH = ROOT / "pipeline" / "gold_eval_36.jsonl"
OUT_PATH = ROOT / "pipeline" / "blind_holdout_30_inputs.jsonl"


def norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


def ngrams5(text: str) -> set[str]:
    t = " ".join((text or "").lower().split())
    return {t[i : i + 5] for i in range(max(0, len(t) - 4))}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def slice_clinical_prose(raw_prose: str, limit: int = 3200) -> str:
    """Prefer slicing at Coverage Indications / Limitations heading if present after preamble."""
    text = (raw_prose or "").strip()
    if len(text) <= limit:
        return text
    m = re.search(
        r"(?:^|\n)(?:Coverage\s+Indications|Indications(?:\s+and\s+Limitations)?|Covered\s+Indications)\b",
        text,
        flags=re.IGNORECASE,
    )
    if m and 0 < m.start() < 2000:
        return text[m.start() : m.start() + limit].strip()
    return text[:limit]


def main() -> int:
    train = [json.loads(l) for l in TRAIN_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    gold = [json.loads(l) for l in GOLD_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    used_ids = {r["lcd_id"] for r in train + gold}
    used_titles = {norm_title(r["title"]) for r in train + gold}
    used_ngrams = [ngrams5(r["indication_prose"][:3200]) for r in train + gold]

    con = sqlite3.connect(SQLITE_PATH)
    con.row_factory = sqlite3.Row
    cur = con.cursor()

    # Linked billing articles map
    art_map: dict[str, set[str]] = {}
    for r in cur.execute(
        "SELECT l.lcd_id, r.r_article_id FROM lcd l "
        "JOIN lcd_related_documents r ON l.lcd_id = r.lcd_id AND l.lcd_version = r.lcd_version "
        "JOIN article a ON a.article_id = r.r_article_id "
        "WHERE r.r_article_id IS NOT NULL AND a.article_type = '6'"
    ):
        lid = f"L{r['lcd_id']}" if not str(r["lcd_id"]).startswith("L") else str(r["lcd_id"])
        aid = f"A{r['r_article_id']}" if not str(r["r_article_id"]).startswith("A") else str(r["r_article_id"])
        art_map.setdefault(lid, set()).add(aid)

    # Latest revisions map
    rev_map: dict[str, list[str]] = {}
    for r in cur.execute(
        "SELECT lcd_id, rev_hist_date, rev_hist_exp FROM lcd_x_revision_history "
        "ORDER BY lcd_id, rev_hist_date DESC"
    ):
        lid = f"L{r['lcd_id']}" if not str(r["lcd_id"]).startswith("L") else str(r["lcd_id"])
        bucket = rev_map.setdefault(lid, [])
        if len(bucket) < 3 and r["rev_hist_exp"]:
            exp = dp.html_to_text(r["rev_hist_exp"])
            bucket.append(f"[{r['rev_hist_date']}] {exp}")

    rows = cur.execute(
        "SELECT lcd_id, title, status, indication FROM lcd "
        "WHERE status = 'A' AND indication IS NOT NULL "
        "ORDER BY CAST(lcd_id AS INTEGER) ASC"
    ).fetchall()
    con.close()

    selected_moldx: list[dict] = []
    selected_general: list[dict] = []
    selected_ngrams: list[set[str]] = []

    for r in rows:
        lid = f"L{r['lcd_id']}" if not str(r["lcd_id"]).startswith("L") else str(r["lcd_id"])
        title = str(r["title"] or "").strip()
        nt = norm_title(title)
        if lid in used_ids or nt in used_titles:
            continue
        prose_full = dp.html_to_text(r["indication"])
        prose = slice_clinical_prose(prose_full, 3200)
        if len(prose) < 600:
            continue
        ng = ngrams5(prose)
        max_j_train_gold = max((jaccard(ng, u) for u in used_ngrams), default=0.0)
        if max_j_train_gold >= 0.25:
            continue
        max_j_self = max((jaccard(ng, u) for u in selected_ngrams), default=0.0)
        if max_j_self >= 0.25:
            continue

        is_moldx = dp.is_moldx_or_oncology_title(title)
        if is_moldx and len(selected_moldx) >= 15:
            continue
        if (not is_moldx) and len(selected_general) >= 15:
            continue

        revs = "\n".join(rev_map.get(lid, []))[:900]
        rec = {
            "lcd_id": lid,
            "stratum": "moldx_oncology" if is_moldx else "general",
            "status": r["status"],
            "title": title,
            "linked_article_ids": sorted(art_map.get(lid, set())),
            "latest_revisions_text": revs,
            "indication_prose": prose,
            "max_5gram_jaccard_vs_train_gold": round(max_j_train_gold, 4),
        }
        if is_moldx:
            selected_moldx.append(rec)
        else:
            selected_general.append(rec)
        selected_ngrams.append(ng)
        used_titles.add(nt)
        if len(selected_moldx) >= 15 and len(selected_general) >= 15:
            break

    # If fewer than 15 MolDX remain under <0.25 Jaccard, fill remainder with general so total == 30
    combined = selected_moldx + selected_general
    if len(combined) < 30:
        for r in rows:
            if len(combined) >= 30:
                break
            lid = f"L{r['lcd_id']}" if not str(r["lcd_id"]).startswith("L") else str(r["lcd_id"])
            title = str(r["title"] or "").strip()
            nt = norm_title(title)
            if lid in used_ids or nt in used_titles or any(x["lcd_id"] == lid for x in combined):
                continue
            prose = slice_clinical_prose(dp.html_to_text(r["indication"]), 3200)
            if len(prose) < 600:
                continue
            ng = ngrams5(prose)
            max_j_train_gold = max((jaccard(ng, u) for u in used_ngrams), default=0.0)
            max_j_self = max((jaccard(ng, u) for u in selected_ngrams), default=0.0)
            if max_j_train_gold >= 0.25 or max_j_self >= 0.25:
                continue
            revs = "\n".join(rev_map.get(lid, []))[:900]
            combined.append(
                {
                    "lcd_id": lid,
                    "stratum": "moldx_oncology" if dp.is_moldx_or_oncology_title(title) else "general",
                    "status": r["status"],
                    "title": title,
                    "linked_article_ids": sorted(art_map.get(lid, set())),
                    "latest_revisions_text": revs,
                    "indication_prose": prose,
                    "max_5gram_jaccard_vs_train_gold": round(max_j_train_gold, 4),
                }
            )
            selected_ngrams.append(ng)
            used_titles.add(nt)

    OUT_PATH.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in combined) + "\n",
        encoding="utf-8",
    )
    m_cnt = sum(1 for x in combined if x["stratum"] == "moldx_oncology")
    g_cnt = len(combined) - m_cnt
    max_j = max(x["max_5gram_jaccard_vs_train_gold"] for x in combined)
    print(f"Wrote {len(combined)} blind holdout LCDs ({m_cnt} MolDX, {g_cnt} General), max_5gram_jaccard={max_j:.4f} -> {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
