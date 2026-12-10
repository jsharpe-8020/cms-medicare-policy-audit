#!/usr/bin/env python3
"""Reproducibly export all CMS chart and US MAC map metrics for Part 1 article visuals.

Reads:
  - data/cms_mcd/cms_mcd.sqlite
  - data/cms_mcd/all_lcd.zip
Writes:
  - pipeline/article_charts_data.json
"""
from __future__ import annotations

import collections
import csv
import io
import json
from pathlib import Path
import sqlite3
import zipfile

csv.field_size_limit(10**7)

ROOT = Path(__file__).resolve().parent.parent
SQLITE_PATH = ROOT / "data" / "cms_mcd" / "cms_mcd.sqlite"
LCD_ZIP_PATH = ROOT / "data" / "cms_mcd" / "all_lcd.zip"
OUT_PATH = ROOT / "pipeline" / "article_charts_data.json"

US50_DC = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA", "HI", "ID", "IL", "IN",
    "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV",
    "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN",
    "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY", "DC",
}
SUBMAP = {"EM": "MO", "WM": "MO", "DN": "NY", "QN": "NY", "UN": "NY", "NF": "CA", "SF": "CA"}
AB_TYPES = {"8", "9", "12", "13"}


def export_all() -> dict:
    con = sqlite3.connect(SQLITE_PATH)
    cur = con.cursor()

    lcd_y = dict(
        cur.execute(
            "SELECT substr(rev_hist_date,1,4) y, COUNT(*) FROM lcd_x_revision_history "
            "WHERE substr(rev_hist_date,1,4) BETWEEN '2015' AND '2026' GROUP BY y"
        ).fetchall()
    )
    bc_art_y = dict(
        cur.execute(
            "SELECT substr(r.rev_hist_date,1,4) y, COUNT(*) "
            "FROM article_x_revision_history r "
            "JOIN (SELECT DISTINCT article_id, article_type FROM article) a ON a.article_id = r.article_id "
            "WHERE a.article_type = '6' AND substr(r.rev_hist_date,1,4) BETWEEN '2015' AND '2026' GROUP BY y"
        ).fetchall()
    )
    a5_bc = cur.execute(
        "SELECT COUNT(DISTINCT article_id) FROM article "
        "WHERE article_type='6' AND CAST(article_id AS INTEGER) BETWEEN 50000 AND 59999"
    ).fetchone()[0]
    a6_bc = cur.execute(
        "SELECT COUNT(DISTINCT article_id) FROM article "
        "WHERE article_type='6' AND CAST(article_id AS INTEGER) >= 60000"
    ).fetchone()[0]
    con.close()

    revisions_by_year = [
        {"year": str(y), "lcd": lcd_y.get(str(y), 0), "billing_article": bc_art_y.get(str(y), 0)}
        for y in range(2015, 2027)
    ]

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
        active_lcds = {
            (r["lcd_id"], r["lcd_version"]): r["title"]
            for r in csv.DictReader(io.TextIOWrapper(inner.open("lcd.csv"), "utf-8-sig"))
            if r["status"] == "A"
        }
        state_lcds = collections.defaultdict(set)
        state_moldx = collections.defaultdict(set)
        state_mac = collections.defaultdict(collections.Counter)
        for r in csv.DictReader(io.TextIOWrapper(inner.open("lcd_x_contractor.csv"), "utf-8-sig")):
            lk = (r["lcd_id"], r["lcd_version"])
            ck = (r["contractor_id"], r["contractor_version"])
            if lk not in active_lcds or ck not in active_c:
                continue
            is_m = "moldx" in active_lcds[lk].lower()
            for abbr in cj[ck]:
                abbr = SUBMAP.get(abbr, abbr)
                if abbr in US50_DC:
                    state_lcds[abbr].add(r["lcd_id"])
                    if is_m:
                        state_moldx[abbr].add(r["lcd_id"])
                    state_mac[abbr][active_c[ck]["contractor_bus_name"]] += 1

    us_map = {
        s: {
            "lcds": len(state_lcds[s]),
            "moldx": len(state_moldx[s]),
            "mac": state_mac[s].most_common(1)[0][0],
        }
        for s in sorted(US50_DC)
    }

    payload = {
        "fetch_date": "2026-12-09",
        "billing_coding_articles_distinct": {
            "a5xxxx": a5_bc,
            "a6xxxx": a6_bc,
            "total": a5_bc + a6_bc,
        },
        "revisions_by_year_lcd_vs_billing_article": revisions_by_year,
        "us_primary_ab_mac_map": us_map,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    data = export_all()
    print(f"Wrote {OUT_PATH} ({len(data['us_primary_ab_mac_map'])} states, {data['billing_coding_articles_distinct']})")
