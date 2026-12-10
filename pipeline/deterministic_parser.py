#!/usr/bin/env python3
"""Pure deterministic HTML/table + regex extractor for CMS MCD LCD and Article records.

Operates exclusively on real CMS Medicare Coverage Database records in SQLite.
Zero LLM calls. Zero AMA CPT code description copying.
"""
from __future__ import annotations

import html
import re
import sqlite3
from html.parser import HTMLParser
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple


# ---------------------------------------------------------------------------
# HTML -> structured text (preserves block/list/table row boundaries)
# ---------------------------------------------------------------------------

class _CMSHTMLTextExtractor(HTMLParser):
    """Lightweight stdlib HTML parser that preserves paragraphs, list items, and table rows."""

    BLOCK_TAGS = frozenset({
        "p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6",
        "section", "article", "blockquote", "dt", "dd", "hr",
    })
    CELL_TAGS = frozenset({"td", "th"})
    SKIP_TAGS = frozenset({"script", "style"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._chunks: List[str] = []
        self._skip_depth: int = 0
        self._in_cell: bool = False
        self._cell_idx: int = 0

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t in self.SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if t == "tr":
            self._cell_idx = 0
            self._chunks.append("\n")
        elif t in self.CELL_TAGS:
            if self._cell_idx > 0:
                self._chunks.append(" | ")
            self._cell_idx += 1
            self._in_cell = True
        elif t in self.BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self.SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._skip_depth:
            return
        if t in self.CELL_TAGS:
            self._in_cell = False
        elif t in self.BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth and data:
            self._chunks.append(data)

    def get_text(self) -> str:
        raw = "".join(self._chunks)
        raw = html.unescape(raw).replace("\xa0", " ")
        lines: List[str] = []
        for line in raw.splitlines():
            cleaned = re.sub(r"[ \t]+", " ", line).strip()
            if cleaned:
                lines.append(cleaned)
        return "\n".join(lines)


def html_to_text(raw_html: Optional[str]) -> str:
    """Convert CMS HTML field into newline-delimited clean plain text."""
    if not raw_html:
        return ""
    parser = _CMSHTMLTextExtractor()
    parser.feed(raw_html)
    parser.close()
    return parser.get_text()


def html_to_single_line(raw_html: Optional[str]) -> str:
    """Collapse CMS HTML into normalized single-line text."""
    return re.sub(r"\s+", " ", html_to_text(raw_html)).strip()


# ---------------------------------------------------------------------------
# Revision history deterministic classifier (shared with cms_ingest.py)
# ---------------------------------------------------------------------------

CODE_TABLE_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:icd-?10(?:-cm|-pcs)?|icd-?9(?:-cm)?|hcpcs|cpt(?:®|\s+codes?)?|"
    r"diagnosis\s+codes?|diagnoses\s+(?:were\s+)?(?:added|deleted|removed|updated|revised)|"
    r"procedure\s+codes?|revenue\s+codes?|bill\s+type\s+codes?|type\s+of\s+bill|"
    r"modifier(?:s)?\s+(?:added|deleted|removed|updated|code|kx|ga|gy|gz|jw|jz|ja|jb|26|tc|59)|"
    r"group\s+\d+\s*(?:codes?|paragraph|list|icd|cpt|hcpcs)?|"
    r"code\s+group|coding\s+(?:section|information|table|guidelines|article)|"
    r"billing\s+and\s+coding(?:\s+type)?\s+article|billing\s+(?:instructions?|guidelines?|coding)|"
    r"cr\s*10901|remove\s+all\s+coding|dex\s+z-?code|z-?code\s+identifier|"
    r"annual\s+(?:\d{4}\s+)?(?:hcpcs|cpt|icd-?10)|quarterly\s+(?:hcpcs|cpt|icd-?10|asp\s+drug\s+file)|"
    r"asp\s+drug\s+file|self[- ]administered\s+(?:drug|list)|sad\s+list|"
    r"codes?\s+(?:were\s+)?(?:added|deleted|removed|revised|replaced|updated|inadvertently|left\s+off)|"
    r"(?:added|deleted|removed|revised|replaced)\s+(?:the\s+following\s+)?(?:icd|cpt|hcpcs|diagnosis|procedure|revenue|modifier|bill\s+type|drug)?\s*codes?|"
    r"(?:cpt|hcpcs|procedure)\s+codes?\s+\d{5}\b|\b\d{4}[TFU]\b|"
    r"\b[A-HJ-NP-V]\d{4}\b"  # HCPCS Level II codes (e.g. J3490, G0289, Q5160, E0953)
    r")"
    r"|\b[A-TV-Z]\d{2}\.[A-Z0-9]{1,4}\b"  # Dotted ICD-10-CM code (e.g. I49.9, M79.10)
    r")"
)

PROSE_CLINICAL_RE = re.compile(
    r"(?i)\b("
    r"coverage\s+indications?|covered\s+indications?|indications?\s+and\s+limitations?|"
    r"limitations?\s+of\s+coverage|non-?covered|not\s+(?:reasonable\s+and\s+necessary|covered)|"
    r"exclusion(?:s)?|contraindication(?:s)?|medical\s+necessity|"
    r"clinical\s+(?:criteria|indications?|guidelines?|evidence|utility|validity|requirements?)|"
    r"criteria\s+for\s+coverage|coverage\s+criteria|coverage\s+(?:guidance|requirements?|expanded|limited|revised|updated|added|removed)|"
    r"frequency|utilization\s+(?:guidelines?|parameters?|limitations?)|"
    r"threshold(?:s)?|dosage|dosing|duration\s+of\s+therapy|prior\s+authorization|"
    r"documentation\s+requirements?|summary\s+of\s+evidence|analysis\s+of\s+evidence|"
    r"rationale\s+for\s+determination|policy\s+specific\s+documentation|"
    r"benefit\s+category|patient\s+selection|diagnostic\s+criteria|"
    r"prognostic|biomarker|assay|testing\s+criteria|treatment\s+(?:criteria|guidelines?|regimen|of\s+)|"
    r"clarif(?:y|ied|ying|ication)\s+(?:language|regarding|of\s+coverage|coverage|clinical|medical)|"
    r"claims?\s+(?:will|may)\s+be\s+denied|reasonable\s+and\s+necessary|skilled\s+care"
    r")\b"
)

NO_COVERAGE_CHANGE_RE = re.compile(
    r"(?i)\b("
    r"no\s+change(?:s)?\s+(?:was|were|have\s+been)?\s*(?:made\s+)?(?:in|to)\s+(?:lcd\s+|article\s+)?coverage|"
    r"no\s+coverage\s+change(?:s)?|annual\s+review\s*[,:\-–]?\s*no\s+change|"
    r"bi(?:annual|ennial)\s+review\s*[,:\-–]?\s*no\s+change|without\s+changing\s+coverage|"
    r"does\s+not\s+(?:alter|change)\s+coverage|no\s+revisions?\s+(?:was|were)\s+made"
    r")\b"
)

SUBSTANTIVE_EDIT_RE = re.compile(
    r"(?i)\b(added|removed|revised|updated|expanded|modified|clarified|deleted)\b"
    r"[^.]{0,60}\b(indication|limitation|exclusion|criteria|frequency|utilization|"
    r"documentation|necessity|threshold|dosage|non-?covered)\b"
)

EDITORIAL_ONLY_RE = re.compile(
    r"(?i)\b(hyperlink|typo|typographical|punctuation|formatting|spelling|citation|"
    r"grammar|duplicate\s+verbiage|broken\s+link|acronym|trademark\s+symbol)\b"
)

HARD_CLINICAL_TERMS_RE = re.compile(
    r"(?i)\b(criteria|exclusion|non-?covered|frequency|threshold|limitation|"
    r"medical\s+necessity|indication(?:s)?\s+(?:added|removed|expanded|revised)|"
    r"coverage\s+(?:expanded|limited|added|removed))\b"
)

ADMIN_RE = re.compile(
    r"(?i)\b("
    r"annual\s+review|annual\s+validation|bi(?:annual|ennial)\s+review|administrative\s+change(?:s)?|"
    r"typographical|typo(?:s)?|punctuation|formatting|spelling|grammar|grammatical|"
    r"hyperlink(?:s)?|(?:corrected|updated|fixed)\s+link(?:s)?|broken\s+link|"
    r"bibliography|citation(?:s)?|sources?\s+of\s+information|"
    r"contractor\s+(?:information|name|number|jurisdiction)|contract\s+number(?:s)?|"
    r"oversight\s+for\s+dme\s+mac|jurisdiction|consolidat(?:e|ed|ion)|"
    r"retir(?:e|ed|ing|ement)|notice\s+period|posted\s+for\s+(?:notice|comment)|"
    r"draft\s+lcd|released\s+to\s+a\s+final|effective\s+date|21st\s+century\s+cures|"
    r"minor\s+(?:template|editorial|grammatical|formatting|wording|language)\s+change|"
    r"editorial|template|new\s+template|cms\s+national\s+coverage\s+policy|"
    r"internet-?only\s+manual|iom|title\s+(?:updated|revised|changed)|acronym(?:s)?|"
    r"duplicate\s+verbiage|header|footer|font|spacing|numbering|re-?numbered|"
    r"contact\s+(?:information|name)|address|website|web\s+site|url|provider\s+education|"
    r"corrected\s+(?:date|revision|effective|typo|formatting|grammar|spelling)|"
    r"no\s+changes?\s+(?:was|were)\s+made|updated\s+article\s+text|converted\s+to|"
    r"lcd\s+reference\s+article|ncci\s+manual|review\s+completed"
    r")\b"
)

VALID_REVISION_CLASSES = ("code_table_only", "prose_clinical", "both", "admin_only")


def classify_revision_explanation(raw_html_or_text: Optional[str]) -> Tuple[str, bool]:
    """Classify a CMS revision history explanation deterministically.

    Returns (label, matched_explicit_rule) where label is one of:
      'code_table_only' | 'prose_clinical' | 'both' | 'admin_only'.
    matched_explicit_rule is False only when falling back to 'admin_only' for
    unrecognized/generic boilerplate text (tracked for auditability in reports).
    """
    t = html_to_single_line(raw_html_or_text)
    if not t:
        return ("admin_only", True)

    has_code = bool(CODE_TABLE_RE.search(t))
    has_prose_raw = bool(PROSE_CLINICAL_RE.search(t))
    no_cov_chg = bool(NO_COVERAGE_CHANGE_RE.search(t))

    substantive_prose = has_prose_raw
    if has_prose_raw and no_cov_chg and not SUBSTANTIVE_EDIT_RE.search(t):
        substantive_prose = False
    if has_prose_raw and not has_code:
        if EDITORIAL_ONLY_RE.search(t) and not HARD_CLINICAL_TERMS_RE.search(t):
            substantive_prose = False

    if has_code and substantive_prose:
        return ("both", True)
    if has_code:
        return ("code_table_only", True)
    if substantive_prose:
        return ("prose_clinical", True)
    if ADMIN_RE.search(t) or no_cov_chg or len(t) < 40:
        return ("admin_only", True)
    return ("admin_only", False)


# ---------------------------------------------------------------------------
# Prose extractors (ICD-10, exclusions, frequency/thresholds, prior-auth/doc)
# ---------------------------------------------------------------------------

# Dotted ICD-10-CM codes (e.g., C18.9, E11.65, M79.10, T66.XXXA, Z13.89).
# Excludes U (reserved/special except U07.1 which we allow explicitly via A-TV-Z + U07)
# and excludes version strings like V2.2016 via 1-4 alnum suffix and no preceding word char.
ICD10_DOTTED_RE = re.compile(
    r"(?<![A-Za-z0-9.\-])([A-TV-Z]\d{2}\.[A-Z0-9]{1,4}|U07\.[01])(?![A-Za-z0-9]|\.[A-Za-z0-9])"
)
# Exclude things like "v2.2016", "C10.0000" (4-digit year after dot) or CFR sections.
_YEAR_SUFFIX_RE = re.compile(r"^[A-Z]\d{2}\.(?:19|20)\d{2}$")

NEGATED_EXCLUSION_RE = re.compile(
    r"(?i)\b("
    r"not\s+(?:considered\s+)?(?:reasonable\s+and\s+necessary|medically\s+necessary|covered|eligible|indicated|reimbursable)|"
    r"non[- ]?covered|will\s+not\s+be\s+(?:covered|paid|reimbursed)|"
    r"is\s+not\s+(?:covered|indicated|recommended|considered\s+medically\s+necessary)|"
    r"are\s+not\s+(?:covered|indicated|eligible|considered\s+medically\s+necessary)|"
    r"does\s+not\s+cover|do\s+not\s+cover|cannot\s+be\s+covered|"
    r"excluded\s+from\s+coverage|exclusions?\s*:|contraindicated|contraindications?\s*:|"
    r"investigational|experimental\s+and\s+investigational|"
    r"denied\s+as\s+not\s+reasonable|statutorily\s+excluded|no\s+coverage\s+is\s+provided"
    r")\b"
)

FREQUENCY_THRESHOLD_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:once|twice|\d+\s+times?)\s+(?:per|every|in\s+a)\s+(?:day|week|month|year|lifetime|\d+\s+(?:days?|weeks?|months?|years?))\b|"
    r"\b(?:no\s+more\s+than|not\s+to\s+exceed|exceeding|maximum\s+of|minimum\s+of|at\s+least|up\s+to)\s+\d+\b|"
    r"\bwithin\s+\d+\s+(?:days?|weeks?|months?|years?)\b|"
    r"\b(?:every|per)\s+\d+\s+(?:days?|weeks?|months?|years?)\b|"
    r"\b(?:per\s+lifetime|once\s+in\s+a\s+lifetime|one\s+time\s+per\s+lifetime|limited\s+to\s+\d+)\b|"
    r"(?<![A-Za-z0-9])(?:>=|<=|≥|≤|>|<)\s*\d+(?:\.\d+)?\s*(?:%|mm|cm|mg|ml|ng|pg|months?|years?|weeks?|days?|units?|score)?\b|"
    r"\b\d+(?:\.\d+)?\s*(?:%|mm|cm|mg/dl|ng/ml|iu/l)\s+(?:or\s+(?:greater|higher|less|lower|more))\b|"
    r"\bfrequency\s+(?:limitations?|guidelines?|of\s+testing|not\s+to\s+exceed)\b"
    r")"
)

PRIOR_AUTH_DOC_RE = re.compile(
    r"(?i)\b("
    r"prior\s+authorization|pre-?authorization|pre-?determination|"
    r"documentation\s+requirements?\s+(?:that|for|are|include|must|apply)|"
    r"medical\s+record(?:s)?\s+(?:must|should|shall|documentation)|"
    r"must\s+(?:be\s+)?documented|must\s+document|documentation\s+must|"
    r"written\s+order|signed\s+order|physician(?:'s)?\s+order|"
    r"technical\s+assessment|dex\s+z-?code|z-?code\s+identifier|unique\s+identifier|"
    r"modifier\s+(?:kx|ga|gy|gz|jw|jz)|(?:kx|ga|gy|gz)\s+modifier|"
    r"certificate\s+of\s+medical\s+necessity|attestation|"
    r"post[- ]payment\s+(?:data\s+analysis|review|audit)|medical\s+review\s+audits?|"
    r"please\s+refer\s+to\s+the\s+(?:related\s+)?(?:local\s+coverage\s+article|billing\s+and\s+coding\s+article)"
    r")\b"
)

# Sentence/clause splitter on newlines and terminal punctuation
_SENTENCE_SPLIT_RE = re.compile(r"(?:\n+|(?<=[.!?])\s+(?=[A-Z0-9•\-\(]))")


def _split_clauses(text: str) -> List[str]:
    if not text:
        return []
    out: List[str] = []
    for chunk in _SENTENCE_SPLIT_RE.split(text):
        c = re.sub(r"\s+", " ", chunk).strip()
        if len(c) >= 12:
            out.append(c)
    return out


def _extract_matching_clauses(
    text: str, pattern: re.Pattern, max_items: int = 25, max_len: int = 320
) -> List[str]:
    seen: Set[str] = set()
    results: List[str] = []
    for clause in _split_clauses(text):
        if pattern.search(clause):
            clipped = clause[:max_len].rstrip()
            if len(clause) > max_len:
                clipped += "..."
            key = clipped.lower()
            if key not in seen:
                seen.add(key)
                results.append(clipped)
                if len(results) >= max_items:
                    break
    return results


def extract_icd10_codes_from_prose(text: str) -> List[str]:
    """Deterministically extract dotted ICD-10-CM codes from plain text prose."""
    if not text:
        return []
    codes: Set[str] = set()
    for m in ICD10_DOTTED_RE.finditer(text):
        code = m.group(1)
        if _YEAR_SUFFIX_RE.match(code):
            continue
        # Reject lowercase-origin version tokens like "v2.2016" (ICD-10 letters are uppercase in CMS prose)
        if not code[0].isupper():
            continue
        # Reject common CFR/section patterns like "S13.5" preceded by "Section" or "§"
        start = max(0, m.start() - 12)
        prefix = text[start:m.start()].lower()
        if "section" in prefix or "§" in prefix or "version" in prefix or "pub" in prefix:
            continue
        codes.add(code)
    return sorted(codes)


# ---------------------------------------------------------------------------
# MolDX / Molecular Diagnostics / Oncology classifier (deterministic title rule)
# ---------------------------------------------------------------------------

MOLDX_ONCOLOGY_TITLE_RE = re.compile(
    r"(?i)\b("
    r"moldx|molecular|genomic|biomarker|oncology|cancer|tumor|tumour|neoplasm|"
    r"carcinoma|melanoma|leukemia|lymphoma|myeloma|sarcoma|glioma|"
    r"sequencing|ngs|ctdna|minimal\s+residual|liquid\s+biopsy|somatic|"
    r"hereditary|brca|genetic\s+testing|lynch\s+syndrome|prosigna|oncotype|decipher|"
    r"mgmt|nras|kras|braf|egfr|alk|her2|microsatellite|msi"
    r")\b"
)


def is_moldx_or_oncology_title(title: Optional[str]) -> bool:
    """Return True if an LCD title belongs to MolDX, Molecular Diagnostics, or Oncology."""
    return bool(MOLDX_ONCOLOGY_TITLE_RE.search(title or ""))


def is_strict_moldx(title: Optional[str], keywords: Optional[str] = "") -> bool:
    """Return True if 'MolDX' appears explicitly in LCD title or keywords."""
    return "moldx" in f"{title or ''} {keywords or ''}".lower()


# ---------------------------------------------------------------------------
# Main deterministic parser operating on SQLite records
# ---------------------------------------------------------------------------

def _normalize_raw_lcd_id(lcd_id: str) -> str:
    s = str(lcd_id).strip()
    if s.upper().startswith("L") and s[1:].isdigit():
        return s[1:]
    return s


def parse_lcd_record(
    lcd_row: Dict[str, Any],
    contractor_ids: Sequence[str],
    linked_article_ids: Sequence[str],
    icd10_codes_from_articles: Sequence[str],
    revision_rows: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Deterministically parse a single LCD record + joined Article data into clean JSON."""
    raw_id = _normalize_raw_lcd_id(lcd_row["lcd_id"])
    indication_text = html_to_text(lcd_row.get("indication"))
    associated_text = html_to_text(lcd_row.get("associated_info"))
    combined_prose = "\n".join(
        p for p in [
            indication_text,
            associated_text,
            html_to_text(lcd_row.get("diagnoses_support")),
            html_to_text(lcd_row.get("diagnoses_dont_support")),
            html_to_text(lcd_row.get("coding_guidelines")),
            html_to_text(lcd_row.get("doc_reqs")),
            html_to_text(lcd_row.get("util_guide")),
        ]
        if p
    )

    sorted_contractors = sorted({str(c).strip() for c in contractor_ids if str(c).strip()})
    primary_contractor = sorted_contractors[0] if sorted_contractors else ""

    formatted_articles = sorted({
        f"A{str(a).strip().lstrip('Aa')}" for a in linked_article_ids if str(a).strip()
    })
    sorted_article_icd10 = sorted({
        str(c).strip() for c in icd10_codes_from_articles if str(c).strip()
    })

    # Classify revision history: sort by numeric rev_hist_num ascending, classify latest
    sorted_revs = sorted(
        revision_rows,
        key=lambda r: (
            int(r["rev_hist_num"]) if str(r.get("rev_hist_num", "")).isdigit() else 0,
            str(r.get("rev_hist_date") or ""),
        ),
    )
    if sorted_revs:
        latest_rev = sorted_revs[-1]
        rev_class, _ = classify_revision_explanation(latest_rev.get("rev_hist_exp"))
    else:
        rev_class = "admin_only"

    return {
        "lcd_id": f"L{raw_id}",
        "title": (lcd_row.get("title") or "").strip(),
        "contractor_id": primary_contractor,
        "status": (lcd_row.get("status") or "").strip(),
        "linked_article_ids": formatted_articles,
        "icd10_codes_from_articles": sorted_article_icd10,
        "icd10_codes_in_lcd_prose": extract_icd10_codes_from_prose(combined_prose),
        "negated_exclusion_clauses": _extract_matching_clauses(combined_prose, NEGATED_EXCLUSION_RE),
        "frequency_or_threshold_clauses": _extract_matching_clauses(combined_prose, FREQUENCY_THRESHOLD_RE),
        "prior_auth_or_doc_triggers": _extract_matching_clauses(combined_prose, PRIOR_AUTH_DOC_RE),
        "revision_summary_classified": rev_class,
    }


def parse_lcd_from_sqlite(conn: sqlite3.Connection, lcd_id: str) -> Dict[str, Any]:
    """Load an LCD and its joined Billing & Coding Article tables from SQLite and parse it."""
    raw_id = _normalize_raw_lcd_id(lcd_id)
    prev_factory = conn.row_factory
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            "SELECT * FROM lcd WHERE lcd_id = ? LIMIT 1", (raw_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"LCD {lcd_id!r} not found in SQLite database")
        lcd_row = dict(row)

        contractors = [
            r["contractor_id"]
            for r in conn.execute(
                "SELECT DISTINCT contractor_id FROM lcd_x_contractor WHERE lcd_id = ?",
                (raw_id,),
            ).fetchall()
            if r["contractor_id"]
        ]

        # Union of forward links (lcd_related_documents) and reverse links (article_related_documents)
        linked_art_ids: Set[str] = set()
        for r in conn.execute(
            "SELECT DISTINCT r_article_id FROM lcd_related_documents "
            "WHERE lcd_id = ? AND r_article_id IS NOT NULL AND TRIM(r_article_id) != ''",
            (raw_id,),
        ).fetchall():
            linked_art_ids.add(str(r["r_article_id"]).strip())
        for r in conn.execute(
            "SELECT DISTINCT article_id FROM article_related_documents "
            "WHERE r_lcd_id = ? AND article_id IS NOT NULL AND TRIM(article_id) != ''",
            (raw_id,),
        ).fetchall():
            linked_art_ids.add(str(r["article_id"]).strip())

        icd10_from_articles: List[str] = []
        if linked_art_ids:
            placeholders = ",".join("?" for _ in linked_art_ids)
            icd10_from_articles = [
                r["icd10_code_id"]
                for r in conn.execute(
                    f"SELECT DISTINCT icd10_code_id FROM article_x_icd10_covered "
                    f"WHERE article_id IN ({placeholders}) "
                    f"AND icd10_code_id IS NOT NULL AND TRIM(icd10_code_id) != ''",
                    tuple(sorted(linked_art_ids)),
                ).fetchall()
            ]

        revisions = [
            dict(r)
            for r in conn.execute(
                "SELECT lcd_id, lcd_version, rev_hist_num, rev_hist_date, rev_hist_exp "
                "FROM lcd_x_revision_history WHERE lcd_id = ?",
                (raw_id,),
            ).fetchall()
        ]

        return parse_lcd_record(
            lcd_row=lcd_row,
            contractor_ids=contractors,
            linked_article_ids=sorted(linked_art_ids),
            icd10_codes_from_articles=icd10_from_articles,
            revision_rows=revisions,
        )
    finally:
        conn.row_factory = prev_factory


REQUIRED_PARSED_KEYS = (
    "lcd_id",
    "title",
    "contractor_id",
    "status",
    "linked_article_ids",
    "icd10_codes_from_articles",
    "icd10_codes_in_lcd_prose",
    "negated_exclusion_clauses",
    "frequency_or_threshold_clauses",
    "prior_auth_or_doc_triggers",
    "revision_summary_classified",
)


def validate_parsed_record(record: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Validate that a parsed LCD record conforms strictly to the target JSON schema."""
    errors: List[str] = []
    for k in REQUIRED_PARSED_KEYS:
        if k not in record:
            errors.append(f"missing key: {k}")
    if not isinstance(record.get("lcd_id"), str) or not record["lcd_id"].startswith("L"):
        errors.append("lcd_id must be a string starting with 'L'")
    if not isinstance(record.get("title"), str) or not record["title"]:
        errors.append("title must be a non-empty string")
    if not isinstance(record.get("contractor_id"), str):
        errors.append("contractor_id must be a string")
    if record.get("status") not in {"A", "R", "P"}:
        errors.append(f"unexpected status: {record.get('status')!r}")
    for list_key in (
        "linked_article_ids",
        "icd10_codes_from_articles",
        "icd10_codes_in_lcd_prose",
        "negated_exclusion_clauses",
        "frequency_or_threshold_clauses",
        "prior_auth_or_doc_triggers",
    ):
        val = record.get(list_key)
        if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
            errors.append(f"{list_key} must be a list of strings")
    if record.get("revision_summary_classified") not in VALID_REVISION_CLASSES:
        errors.append(
            f"revision_summary_classified must be one of {VALID_REVISION_CLASSES}"
        )
    return (len(errors) == 0, errors)
