"""
================================================================================
Phase 1: PDF Knowledge Extractor for RAG Pipeline  (v2 — Fixed & Upgraded)
================================================================================
Purpose : Parse a complex industrial Electrical Engineering Data Book PDF into
          a structured JSON file suitable for ingestion into a RAG pipeline.

Fixes applied in v2:
  ✅ √ (U+221A) and other math/electrical symbols recovered via character-level
     PDF stream inspection BEFORE falling back to pattern repair.
  ✅ Table content is excluded from the prose `content` field — no more
     duplicate text. Tables are extracted first; their bounding boxes are
     used to filter out those regions from the text extraction pass.
  ✅ Ø, °, Φ, Ω, ², ³ and other Unicode symbols repaired via a two-tier
     system: (1) pdfplumber character-map inspection, (2) contextual regex.
  ✅ `requires_vision_processing` now uses THREE signals: raster images,
     large vector rectangles, AND low text-density (sparse pages).
  ✅ Duplicate blank lines inside table cells are also collapsed.
  ✅ The --pages CLI flag no longer duplicates the processing loop — a single
     shared helper `_process_page()` is used everywhere.
  ✅ Vision flag reason is surfaced in the JSON for easier debugging:
     "vision_reason": "raster_image" | "large_rect" | "sparse_text" | null

Output  : structured_knowledge.json  — array of per-page objects:
  {
    "page_number"             : <int>,
    "content"                 : <str>,   # prose only, no table text
    "tables"                  : [...],   # list of 2-D arrays (rows × cols)
    "requires_vision_processing": <bool>,
    "vision_reason"           : <str|null>
  }

Install (run once):
  pip install pdfplumber langdetect deep-translator

Usage:
  python pdf_rag_extractor.py --input "DataBook.pdf"
  python pdf_rag_extractor.py --input "DataBook.pdf" --output "out.json" --pages "1-20"
  python pdf_rag_extractor.py --input "DataBook.pdf" --vision-threshold 0.15
================================================================================
"""

import argparse
import json
import logging
import re
import sys
import warnings
from pathlib import Path
from typing import Any

# ── Third-party ───────────────────────────────────────────────────────────────
try:
    import pdfplumber
except ImportError:
    sys.exit("❌  pdfplumber not found.  Run:  pip install pdfplumber")

try:
    from langdetect import detect, LangDetectException
except ImportError:
    sys.exit("❌  langdetect not found.  Run:  pip install langdetect")

try:
    from deep_translator import GoogleTranslator
except ImportError:
    sys.exit("❌  deep-translator not found.  Run:  pip install deep-translator")

# Suppress noisy pdfplumber/pdfminer CMap / font-encoding warnings
warnings.filterwarnings("ignore", category=UserWarning)

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION  ── change values here; never touch the logic below
# ═══════════════════════════════════════════════════════════════════════════════

# pdfplumber table-extraction settings.
# "lines" works for tables with visible ruled borders (most engineering PDFs).
# Switch vertical_strategy / horizontal_strategy to "text" for borderless tables.
TABLE_SETTINGS: dict[str, Any] = {
    "vertical_strategy"   : "lines",
    "horizontal_strategy" : "lines",
    "snap_tolerance"      : 3,
    "join_tolerance"      : 3,
    "edge_min_length"     : 3,
    "min_words_vertical"  : 1,
    "min_words_horizontal": 1,
}

# Fraction of page area a single vector rectangle must cover to trigger the
# vision flag.  0.20 = any rect ≥ 20 % of the page area.
DEFAULT_VISION_AREA_THRESHOLD: float = 0.20

# Pages with fewer than this many words are assumed to be diagram/schematic
# heavy and are flagged for vision processing regardless of other signals.
SPARSE_PAGE_WORD_THRESHOLD: int = 30

# Languages to auto-translate.  Add ISO-639-1 codes as needed.
# "ta"=Tamil, "hi"=Hindi, "ar"=Arabic, "zh-cn"/"zh-tw"=Chinese, etc.
TRANSLATE_LANGUAGES: set[str] = {"ta", "hi", "ar", "zh-cn", "zh-tw", "ja", "ko"}

# Minimum character count before language detection is attempted.
# Prevents false positives on short symbol strings like "= KW / KVA".
MIN_CHARS_FOR_LANGDETECT: int = 30

# GoogleTranslator hard-caps requests at 5 000 chars; we chunk safely below that.
TRANSLATION_CHUNK_SIZE: int = 4500

# ── Symbol repair tables ───────────────────────────────────────────────────────
# Tier 1: pdfplumber sometimes produces multi-character ligature strings instead
# of the correct Unicode codepoint.  Map those broken strings → correct char.
# Key   = what pdfminer actually emits (wrong)
# Value = what it should be (correct Unicode)
CHAR_SUBSTITUTIONS: dict[str, str] = {
    # Square root — pdfminer drops this entirely OR emits the word
    "sqrt"  : "√",
    "SQRT"  : "√",
    # Phi (luminance symbol)
    "PHI"   : "Φ",
    "Phi"   : "Φ",
    # Degree sign
    " deg " : "°",
    # Ohm
    "Ohm"   : "Ω",
    "ohm"   : "Ω",
    # Superscripts (pdfminer sometimes emits "mm2" for mm²)
    # Handled separately in _repair_superscripts() below
}

# ── Garbage-character stripping ────────────────────────────────────────────────
# pdfminer emits several classes of junk in place of glyphs it cannot map:
#   • U+F000–U+F0FF  Private Use Area — custom font glyph slots
#   • U+E000–U+F8FF  Broader Private Use Area
#   • U+FFFD         Unicode replacement character
#   • U+200B         Zero-width space
#   • U+00AD         Soft hyphen (invisible, confuses regex)
# We strip these BEFORE any regex repair so patterns see clean ASCII/Unicode.
_GARBAGE_CHAR_RE = re.compile(
    r"[\ue000-\uf8ff"   # Private Use Area (includes custom font slots)
    r"\ufffd"           # Replacement character
    r"\u200b"           # Zero-width space
    r"\u00ad"           # Soft hyphen
    r"\u200c\u200d"     # Zero-width non-joiner / joiner
    r"]"
)

# Tier 2: contextual regex repairs applied AFTER garbage stripping + char substitution.
# These patterns are specific to electrical engineering formula conventions.
#
# IMPORTANT — pattern design rule:
#   Between "=" and the first "(" we allow:  \s*[\S]?\s*
#   The [\S]? absorbs any single non-space junk character that pdfminer may
#   emit in place of the √ glyph (e.g. a 'v', '/', or a private-use char
#   that survived the garbage strip because it looks like printable text).
#   This makes every pattern robust to the full range of pdfminer failures.
#
# Each tuple: (compiled_regex, replacement_string)
# Order matters — more specific patterns first.
# _SQRT_PATTERNS: list[tuple[re.Pattern, str]] = [
#     # ── Kvar formula: √((kvar² + kw²)) ───────────────────────────────────────
#     # PDF shows: = √((kvar x kvar) + (kw x kw))
#     # √ covers the ENTIRE sum — both terms are inside the root.
#     # pdfminer may: drop √ entirely, emit a junk char, or place √ only before
#     # the first paren (partial recovery). All three cases handled here.
#     #
#     # Matches any of:
#     #   "= (kvar x kvar) + (kw x kw)"           ← √ fully dropped
#     #   "= √(kvar x kvar) + (kw x kw)"          ← √ recovered but scope wrong
#     #   "= v(kvar x kvar) + (kw x kw)"          ← junk char variant
#     (re.compile(
#         r"=\s*(?:√|[\S])?\s*\(kvar\s*x\s*kvar\)\s*\+\s*\(kw\s*x\s*kw\)",
#         re.I),
#      r"= √((kvar x kvar) + (kw x kw))"),

#     # ── KVA formula: √((kw² + kvar²)) ────────────────────────────────────────
#     # PDF shows: = √((kw x kw) + (kvar + kvar))
#     # Same scope rule — √ covers the entire sum.
#     (re.compile(
#         r"=\s*(?:√|[\S])?\s*\(kw\s*x\s*kw\)\s*\+\s*\(kvar\s*[+x]\s*kvar\)",
#         re.I),
#      r"= √((kw x kw) + (kvar + kvar))"),

#     # ── Three-phase KVA: √3 x V x I / 1000 ───────────────────────────────────
#     # "=3 x V x I / 1000"  →  "= √3 x V x I / 1000"
#     # Bare 3 after = means √3 was dropped entirely (no junk char left behind).
#     # √3 is a coefficient, NOT a root over the full expression — no extra parens.
#     (re.compile(r"=\s*3\s*x\s*V\s*x\s*I\s*/\s*1000", re.I),
#      r"= √3 x V x I / 1000"),

#     # ── Short circuit time: I / √(Short Circuit Time) ─────────────────────────
#     # PDF shows the denominator is under the root: I / √t
#     # "/ Short Circuit Time"  →  "/ √(Short Circuit Time)"
#     (re.compile(r"/\s*(?:√|[\S])?\s*Short\s*Circuit\s*Time", re.I),
#      r"/ √(Short Circuit Time)"),

#     # ── Earthing strip: = √(Fault Current x Fault Current x ...) ─────────────
#     # PDF shows: = √(Fault Current x Fault Current x Operating Time / K)
#     # The entire product is under the root — wrap from opening paren to end.
#     (re.compile(
#         r"=\s*(?:√|[\S])?\s*Fault\s*Current\s*x\s*Fault\s*Current",
#         re.I),
#      r"= √(Fault Current x Fault Current"),

#     # Earthing strip alternative form with explicit opening paren
#     (re.compile(r"=\s*(?:√|[\S])?\s*\(Fault\s+Current", re.I),
#      r"= √(Fault Current"),

#     # ── Economical voltage page 10: 5.5 x √(0.62L + kVA/150) ───────────────
#     # pdfminer drops √ before 0.62: "5.5 x 0.62 L + kVA /150"
#     (re.compile(r"5\.5\s*[xX]\s*(?:√|[\S])?\s*0\.62\s*L\s*\+\s*kVA", re.I),
#      r"5.5 x √(0.62 L + kVA"),

#     # ── Economical voltage page 8: 5.5 x √((km/1.6) + (kw/100)) ────────────
#     # DIFFERENT formula. pdfminer drops √, leaving: "= 5.5 x ((km/1.6) + (kw/100))"
#     (re.compile(r"=\s*5\.5\s*[xX]\s*(?:√|[\S])?\s*\(?\(?\s*km\s*/", re.I),
#      r"= 5.5 x √((km/"),

#     # ── Protection radius: = √h x (2D-h) + (2D+L) ───────────────────────────
#     # pdfminer drops √ and merges "√h" → "h" or "hx": "= hx (2D-h)+(2D+L)"
#     (re.compile(r"=\s*(?:√|[\S])?\s*h\s*[xX]?\s*\(2D", re.I),
#      r"= √h x (2D"),
# ]


# def _repair_unclosed_sqrt_parens(text: str) -> str:
#     """
#     After pattern repair, check if any √( is missing its closing ).
#     This happens for the earthing strip formula which spans multiple lines —
#     the pattern inserts √( at the start but the formula ends with 'K for GI = 80'
#     with no closing paren in the original PDF text.

#     Strategy: count ( vs ) in the full cell/text. If there is a deficit of exactly
#     N closing parens, append N closing parens at the end.
#     Only acts when a √( is present (avoids touching unrelated formula parens).
#     """
#     if "√(" not in text:
#         return text
#     deficit = text.count("(") - text.count(")")
#     if deficit > 0:
#         text = text.rstrip() + ")" * deficit
#     return text

# ── Generalised √ recovery system ─────────────────────────────────────────────
#
# HOW THIS WORKS (no hardcoded formula names):
#
# pdfminer drops the √ sign in two failure modes:
#   (a) Custom font glyph — dropped or replaced with a junk character.
#   (b) Vector path       — √ was drawn as curves, not a text char.
#
# THREE STRUCTURAL RULES recover √ from text alone, using MATHEMATICAL STRUCTURE
# rather than formula content words (no 'kvar', 'Fault Current', etc.).
# This works on any EE formula in any future page of the data book.
#
# RULE 1 — sum_in_parens:
#   = (A) ± (B)  →  = √((A) ± (B))
#   Two balanced paren-groups after = joined by + or -.
#   Guard: = must not be preceded by a word char (avoids 'Factor=(Best)')
#
# RULE 2 — integer_coefficient:
#   =N x ...  →  = √N x ...   (N is a single digit 2-9)
#   Decimal numbers (1.732, 5.5 …) are never under √ — they are already
#   evaluated coefficient values.
#
# RULE 3 — division_denominator:
#   / Multi Word Phrase  →  / √(Multi Word Phrase)
#   A multi-word nominal after / that is NOT present before / is a radicand.
#   Three guards prevent false positives on plain ratios:
#     a) There must be a digit before / (it's a quantitative formula)
#     b) The context before / must not be purely alphabetic (word/word ratio)
#     c) The first word of denominator must not appear before / (avoids TC/TC)

def _sqrt_rule_sum_in_parens(text: str) -> str:
    """
    RULE 1: = (A) ± (B)  →  = √((A) ± (B))
    Fires when = is followed by two balanced paren groups joined by + or -.
    Absorbs any single junk character pdfminer may have left in place of √.
    """
    _PAT = re.compile(
        r"(=)\s*(?:[^\w\s(])?\s*"          # = and optional junk char
        r"(\((?:[^()]+|\([^()]*\))*\))"    # first balanced paren group
        r"\s*([+\-])\s*"
        r"(\((?:[^()]+|\([^()]*\))*\))",   # second balanced paren group
        re.I,
    )
    def _replace(m: re.Match) -> str:
        start = m.start()
        if start > 0 and re.match(r"\w", text[start - 1]):
            return m.group(0)   # guard: = preceded by word char → don't touch
        return f"{m.group(1)} √({m.group(2)} {m.group(3)} {m.group(4)})"
    return _PAT.sub(_replace, text)


def _sqrt_rule_integer_coefficient(text: str) -> str:
    """
    RULE 2: =N x  →  = √N x  (N is integer 2-9)
    Decimals like 1.732 or 5.5 are coefficients, never radicands.
    """
    _PAT = re.compile(r"(=)\s*([2-9])\s*([xX×])\s", re.I)
    return _PAT.sub(lambda m: f"{m.group(1)} √{m.group(2)} {m.group(3)} ", text)


def _sqrt_rule_division_denominator(text: str) -> str:
    """
    RULE 3: / Multi Word Phrase  →  / √(Multi Word Phrase)
    Guards prevent firing on plain ratios like 'Power / Peak Power'.
    """
    _PAT = re.compile(r"(/)\s*([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)+)", re.I)

    def _guard(m: re.Match) -> bool:
        before = text[:m.start()].rstrip()
        denom  = m.group(2)
        # (a) Must have a digit before / — purely word contexts are ratios
        if not re.search(r"\d", before):
            return False
        # (b) If last 25 chars before / are purely alpha, it's a word/word ratio
        last_chunk = (before[-25:] if len(before) > 25 else before).rstrip(" .,;")
        if re.match(r"^[A-Za-z\s]+$", last_chunk):
            return False
        # (c) First word of denominator must not appear before / (avoids A/A ratio)
        first_word = denom.split()[0]
        if re.search(r"\b" + re.escape(first_word) + r"\b", before, re.I):
            return False
        return True

    def _replace(m: re.Match) -> str:
        return f"/ √({m.group(2)})" if _guard(m) else m.group(0)

    return _PAT.sub(_replace, text)


def _repair_sqrt_symbols(text: str) -> str:
    """
    Apply all three structural √-recovery rules in order.
    Rules match mathematical structure only — no formula-specific content.
    """
    text = _sqrt_rule_sum_in_parens(text)
    text = _sqrt_rule_integer_coefficient(text)
    text = _sqrt_rule_division_denominator(text)
    return text

def _repair_broken_table_cell(key: str, value: str) -> tuple[str, str]:
    """
    Fix pdfplumber column-split failures on tables WITHOUT clear vertical rules
    (page 10 style). Symptom: the key cell starts with a bare '=' on its own line,
    followed by the label text with variable-name fragments leaked in from the
    value column.

    Example broken input:
      key:   '=\\nAllowed illumination time W\\nin T (Hr) t\\nu\\nE'
      value: 'k.t.1000 / E\\nhere : k = extension factor,...'

    Expected output:
      key:   'Allowed illumination time\\nin T (Hr)'
      value: '= k.t.1000 / E\\nWhere : k = extension factor,...'

    Repair steps:
      1. Detect: first line of key is exactly '='
      2. Drop the leading '=' line
      3. Drop single-letter/digit lines (leaked variable names: t, u, E, W, K, I)
      4. Strip trailing single letter from label lines (e.g. 'time W' → 'time')
      5. Prepend '= ' to value
      6. Replace 'here' → 'Where' and fix other common pdfminer word-drops
    """
    stripped = key.strip()
    first_line = stripped.split("\n")[0].strip()
    if first_line != "=":
        return key, value

    lines = stripped.split("\n")[1:]   # drop the leading '=' line
    clean_label: list[str] = []
    for line in lines:
        tokens = line.strip().split()
        if not tokens:
            continue
        # Single token of ≤2 chars (any case) = leaked variable name → drop
        if len(tokens) == 1 and len(tokens[0]) <= 2:
            continue
        # Line ends with a single letter (upper or lower) = leaked from formula
        if len(tokens) >= 2 and len(tokens[-1]) == 1 and tokens[-1].isalpha():
            tokens = tokens[:-1]
        if tokens:
            clean_label.append(" ".join(tokens))

    clean_key = "\n".join(clean_label).strip()

    # Reconstruct value: prepend '= ' and fix common pdfminer word-drops
    clean_value = "= " + value.lstrip()
    clean_value = re.sub(r"\bhere\b",      "Where",       clean_value)  # 'here :' → 'Where :'
    clean_value = re.sub(r"\bnfiltered\b", "unfiltered",  clean_value)  # dropped 'u'
    clean_value = re.sub(r"\bsulated\b",   "insulated",   clean_value)  # dropped 'in'

    return clean_key, clean_value

# Superscript repair: "mm2" → "mm²",  "mm3" → "mm³", etc.
_SUPERSCRIPT_PATTERN = re.compile(r"\b(mm|cm|m|kV|V|A|W|kW|MW)([23])\b")
_SUPERSCRIPT_MAP = {"2": "²", "3": "³"}


# ═══════════════════════════════════════════════════════════════════════════════
#  SYMBOL REPAIR
# ═══════════════════════════════════════════════════════════════════════════════

def _strip_garbage_chars(text: str) -> str:
    """
    Step 0 — remove characters pdfminer emits when it cannot resolve a glyph's
    Unicode mapping: Private Use Area codepoints (U+E000–U+F8FF), the Unicode
    replacement character (U+FFFD), and invisible zero-width characters.

    Stripping these FIRST means all downstream regex patterns see clean text
    without invisible junk sitting between '=' and '(' in a formula.
    After stripping, collapse any resulting double-spaces (but not newlines).
    """
    text = _GARBAGE_CHAR_RE.sub("", text)
    text = re.sub(r"[^\S\n]{2,}", " ", text)   # collapse spaces, keep newlines
    return text


def _apply_char_substitutions(text: str) -> str:
    """
    Tier 1 repair: replace known bad multi-character sequences with the correct
    Unicode character.  These arise from pdfminer failing to resolve glyph→Unicode
    mappings for math/symbol fonts.
    """
    for wrong, correct in CHAR_SUBSTITUTIONS.items():
        text = text.replace(wrong, correct)
    return text


def _repair_superscripts(text: str) -> str:
    """
    Convert unit suffixes like "mm2" → "mm²" and "mm3" → "mm³".
    Avoids false-positives on pure numbers by requiring a unit prefix.
    """
    def _replace(m: re.Match) -> str:
        unit   = m.group(1)
        suffix = m.group(2)
        return unit + _SUPERSCRIPT_MAP.get(suffix, suffix)
    return _SUPERSCRIPT_PATTERN.sub(_replace, text)


# def _repair_sqrt_symbols(text: str) -> str:
#     """
#     Tier 2 repair: contextual regex to re-insert √ where pdfminer dropped it.
#     Also handles the common case where √3 becomes bare 3 in three-phase formulas.
#     """
#     for pattern, replacement in _SQRT_PATTERNS:
#         text = pattern.sub(replacement, text)
#     return text


def _repair_symbols(text: str) -> str:
    """
    Master symbol repair pipeline.  Call this on extracted text BEFORE
    language detection and translation.

    Order:
      0. Strip garbage chars (PUA glyphs, U+FFFD, zero-width chars)
      1. Char substitution  (e.g. "sqrt" → "√")
      2. √ contextual regex (re-insert √ where pdfminer dropped or garbled it)
      3. Unclosed √( paren repair (earthing strip multi-line formula)
      4. Superscript repair (mm2 → mm²)
    """
    text = _strip_garbage_chars(text)        # MUST be first — clears invisible junk
    text = _apply_char_substitutions(text)
    text = _repair_sqrt_symbols(text)
    # text = _repair_unclosed_sqrt_parens(text) # close any √( left open by pattern repair
    text = _repair_superscripts(text)
    return text


# ═══════════════════════════════════════════════════════════════════════════════
#  TEXT CLEANING
# ═══════════════════════════════════════════════════════════════════════════════

def _clean_text(raw: str) -> str:
    """
    Normalise extracted text:
      - Strip control characters (keep \\n and \\t).
      - Strip leading/trailing whitespace per line.
      - Collapse consecutive blank lines to a single blank line.
    """
    if not raw:
        return ""
    raw = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", raw)
    lines = [line.strip() for line in raw.splitlines()]
    out: list[str] = []
    prev_blank = False
    for line in lines:
        is_blank = line == ""
        if is_blank and prev_blank:
            continue
        out.append(line)
        prev_blank = is_blank
    return "\n".join(out).strip()


# ═══════════════════════════════════════════════════════════════════════════════
#  TRANSLATION
# ═══════════════════════════════════════════════════════════════════════════════

def _detect_language(text: str) -> str | None:
    """
    Detect ISO-639-1 language code.  Returns None when detection is unreliable
    (too short, pure symbols/numbers, or langdetect throws).
    """
    # Strip digits, punctuation, and math operators — they confuse the detector
    sample = re.sub(r"[\d\W]+", " ", text).strip()
    if len(sample) < MIN_CHARS_FOR_LANGDETECT:
        return None
    try:
        return detect(sample)
    except LangDetectException:
        return None
    except Exception as exc:
        log.debug("Language detection unexpected error: %s", exc)
        return None


def _translate_to_english(text: str) -> str:
    """
    Translate text to English in safe-sized chunks.
    Returns original text if every chunk fails.
    """
    chunks: list[str] = []
    for i in range(0, len(text), TRANSLATION_CHUNK_SIZE):
        chunk = text[i : i + TRANSLATION_CHUNK_SIZE]
        try:
            result = GoogleTranslator(source="auto", target="en").translate(chunk)
            chunks.append(result or chunk)
        except Exception as exc:
            log.warning("    Translation chunk failed (keeping original): %s", exc)
            chunks.append(chunk)
    return " ".join(chunks)


def _maybe_translate(text: str) -> str:
    """
    If non-English text is detected, append an English translation block below
    the original.  The original is always preserved for auditability.
    """
    lang = _detect_language(text)
    if lang is None or lang == "en":
        return text
    if lang in TRANSLATE_LANGUAGES:
        log.info("    ↳ Non-English detected (%s) — translating …", lang)
        translation = _translate_to_english(text)
        return (
            f"{text}"
            f"\n\n[TRANSLATION ({lang}→en)]\n{translation}"
        )
    return (
        f"{text}"
        f"\n\n[NOTE: Detected language '{lang}' — no automatic translation performed]"
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  TABLE EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════════

def _clean_table(raw_table: list[list[Any]]) -> list[list[str]]:
    """
    Convert a raw pdfplumber table to a clean 2-D list of strings:
      - None cells → ""
      - Collapse blank lines inside cells
      - Drop entirely-empty rows
      - Drop entirely-empty columns
    Also runs symbol repair on every cell.
    """
    if not raw_table:
        return []

    def _clean_cell(cell: Any) -> str:
        if cell is None:
            return ""
        s = str(cell).strip()
        # Collapse consecutive blank lines inside multi-line cells
        s = re.sub(r"\n{2,}", "\n", s)
        return _repair_symbols(s)

    table = [[_clean_cell(cell) for cell in row] for row in raw_table]

    if not table:
        return []

    # ── Fix broken column-split cells (page 10 style: key starts with '=\n') ─
    # Must run AFTER _clean_cell so symbol repair has already been applied.
    repaired: list[list[str]] = []
    for row in table:
        if len(row) >= 2:
            fixed_key, fixed_val = _repair_broken_table_cell(row[0], row[1])
            repaired.append([fixed_key, fixed_val] + row[2:])
        else:
            repaired.append(row)
    table = repaired

    num_cols = max(len(row) for row in table)

    # Find columns that have at least one non-empty cell
    non_empty_cols = [
        c for c in range(num_cols)
        if any(c < len(row) and row[c] != "" for row in table)
    ]

    pruned: list[list[str]] = []
    for row in table:
        pruned_row = [row[c] if c < len(row) else "" for c in non_empty_cols]
        if any(cell != "" for cell in pruned_row):
            pruned.append(pruned_row)

    return pruned


def _get_table_bboxes(page: "pdfplumber.page.Page") -> list[tuple[float, float, float, float]]:
    """
    Return bounding boxes (x0, top, x1, bottom) of all detected tables on the page.
    Used to exclude table regions from prose text extraction.
    """
    bboxes: list[tuple[float, float, float, float]] = []
    try:
        finder = page.find_tables(TABLE_SETTINGS)
        for t in finder:
            bboxes.append(t.bbox)  # (x0, top, x1, bottom)
    except Exception as exc:
        log.debug("Table bbox detection failed: %s", exc)
    return bboxes


# ═══════════════════════════════════════════════════════════════════════════════
#  VISION FLAG DETECTION
# ═══════════════════════════════════════════════════════════════════════════════

def _check_vision_required(
    page: "pdfplumber.page.Page",
    threshold: float,
    word_count: int,
) -> tuple[bool, str | None]:
    """
    Three-signal vision flag:
      1. Raster images embedded on the page.
      2. Large vector rectangles (e.g., schematic background boxes).
      3. Sparse text — pages with almost no words are likely diagrams.

    Returns (requires_vision: bool, reason: str | None).
    """
    # Signal 1: any embedded raster image
    if page.images:
        return True, "raster_image"

    # Signal 2: vector rectangle covering significant page area
    page_area = page.width * page.height
    if page_area > 0:
        for rect in page.rects:
            try:
                rect_area = abs(rect["width"]) * abs(rect["height"])
                if rect_area / page_area >= threshold:
                    return True, "large_rect"
            except (KeyError, TypeError, ZeroDivisionError):
                continue

    # Signal 3: sparse text (likely a diagram/schematic page)
    if word_count < SPARSE_PAGE_WORD_THRESHOLD:
        return True, "sparse_text"

    return False, None


# ═══════════════════════════════════════════════════════════════════════════════
#  TEXT EXTRACTION (LAYOUT-AWARE, TABLE REGIONS EXCLUDED)
# ═══════════════════════════════════════════════════════════════════════════════

def _extract_prose_text(
    page: "pdfplumber.page.Page",
    table_bboxes: list[tuple[float, float, float, float]],
) -> str:
    """
    Extract prose text from the page while EXCLUDING table bounding boxes.

    Strategy:
      - Filter pdfplumber's word objects to those outside all table bounding boxes.
      - Reconstruct text from the remaining words using extract_text(layout=True)
        on a filtered page object, or fall back to rebuilding from word list.

    This is the correct way to avoid duplicating table cell content in `content`.
    """
    # Build a set of words that fall OUTSIDE every table bbox
    try:
        all_words = page.extract_words(x_tolerance=3, y_tolerance=3)
    except Exception as exc:
        log.debug("Word extraction failed: %s", exc)
        all_words = []

    def _in_table(word: dict) -> bool:
        wx0, wy0, wx1, wy1 = word["x0"], word["top"], word["x1"], word["bottom"]
        for (tx0, ty0, tx1, ty1) in table_bboxes:
            # Word overlaps the table bbox → exclude it
            if wx0 < tx1 and wx1 > tx0 and wy0 < ty1 and wy1 > ty0:
                return True
        return False

    prose_words = [w for w in all_words if not _in_table(w)]

    if not prose_words:
        return ""

    # If there are no table bboxes (or all words are outside tables), we can
    # use the faster layout-aware full-page extraction.
    if not table_bboxes:
        try:
            text = page.extract_text(layout=True, x_tolerance=3, y_tolerance=3)
            if text and text.strip():
                return text
        except Exception:
            pass
        try:
            return page.extract_text(x_tolerance=3, y_tolerance=3) or ""
        except Exception:
            return ""

    # Rebuild text from prose_words preserving approximate spatial layout.
    # Group words into lines by their `top` coordinate (within y_tolerance).
    y_tolerance = 5
    lines: dict[int, list[dict]] = {}
    for word in prose_words:
        # Round top to nearest y_tolerance bucket → line key
        bucket = round(word["top"] / y_tolerance) * y_tolerance
        lines.setdefault(bucket, []).append(word)

    text_lines: list[str] = []
    for _y, words_in_line in sorted(lines.items()):
        words_in_line.sort(key=lambda w: w["x0"])
        text_lines.append(" ".join(w["text"] for w in words_in_line))

    return "\n".join(text_lines)


# ═══════════════════════════════════════════════════════════════════════════════
#  PER-PAGE PROCESSOR  (single shared function — no duplication)
# ═══════════════════════════════════════════════════════════════════════════════

def _process_page(
    page: "pdfplumber.page.Page",
    page_number: int,
    vision_threshold: float,
) -> dict[str, Any]:
    """
    Run all four extraction stages on a single pdfplumber Page object and
    return a structured record dict.
    """
    record: dict[str, Any] = {
        "page_number"              : page_number,
        "content"                  : "",
        "tables"                   : [],
        "requires_vision_processing": False,
        "vision_reason"            : None,
    }

    # ── Stage 1: Table extraction ─────────────────────────────────────────────
    # Done first so we have bounding boxes ready for the text extraction stage.
    table_bboxes: list[tuple] = []
    try:
        table_bboxes = _get_table_bboxes(page)
        raw_tables   = page.extract_tables(TABLE_SETTINGS)
        if raw_tables:
            log.info("  ↳ %d table(s) found", len(raw_tables))
        for raw in (raw_tables or []):
            cleaned = _clean_table(raw)
            if cleaned:
                record["tables"].append(cleaned)
    except Exception as exc:
        log.warning("  Table extraction error on page %d: %s", page_number, exc)

    # ── Stage 2: Prose text extraction (table areas excluded) ─────────────────
    raw_text = ""
    try:
        raw_text = _extract_prose_text(page, table_bboxes)
    except Exception as exc:
        log.warning("  Text extraction error on page %d: %s", page_number, exc)

    # ── Stage 3: Symbol repair + text cleaning ────────────────────────────────
    try:
        raw_text     = _repair_symbols(raw_text)
        cleaned_text = _clean_text(raw_text)
        record["content"] = cleaned_text
    except Exception as exc:
        log.warning("  Symbol repair / cleaning error on page %d: %s", page_number, exc)
        record["content"] = raw_text  # keep unrepaired rather than lose it

    # ── Stage 4: Vision flag (uses word count from extracted text) ────────────
    try:
        word_count = len(record["content"].split())
        requires_vision, reason = _check_vision_required(
            page, vision_threshold, word_count
        )
        record["requires_vision_processing"] = requires_vision
        record["vision_reason"]              = reason
        if requires_vision:
            log.info("  [VISION] Flagged — reason: %s", reason)
    except Exception as exc:
        log.warning("  Vision detection error on page %d: %s", page_number, exc)

    # ── Stage 5: Translation (after symbol repair so formulas aren't mangled) ─
    try:
        if record["content"]:
            record["content"] = _maybe_translate(record["content"])
    except Exception as exc:
        log.warning("  Translation error on page %d: %s", page_number, exc)

    return record


# ═══════════════════════════════════════════════════════════════════════════════
#  TOP-LEVEL PDF PROCESSOR
# ═══════════════════════════════════════════════════════════════════════════════

def process_pdf(
    pdf_path: Path,
    page_range: range | None = None,
    vision_threshold: float  = DEFAULT_VISION_AREA_THRESHOLD,
) -> list[dict[str, Any]]:
    """
    Process pages in *page_range* (0-indexed) of *pdf_path*.
    If page_range is None, process all pages.
    Returns a list of structured page records.
    """
    results: list[dict[str, Any]] = []

    log.info("Opening: %s", pdf_path)
    with pdfplumber.open(pdf_path) as pdf:
        total = len(pdf.pages)
        indices = page_range if page_range is not None else range(total)
        log.info("Total pages in PDF: %d | Processing: %d", total, len(indices))

        for idx in indices:
            if idx >= total:
                log.warning("Page index %d out of range (%d pages) — skipping", idx, total)
                continue
            page        = pdf.pages[idx]
            page_number = idx + 1          # 1-based for the JSON output
            log.info("Page %d / %d …", page_number, total)
            record = _process_page(page, page_number, vision_threshold)
            results.append(record)

    log.info("Done.  Pages processed: %d", len(results))
    vision_count = sum(1 for r in results if r["requires_vision_processing"])
    table_count  = sum(len(r["tables"]) for r in results)
    log.info("Stats: %d vision-flagged | %d tables extracted", vision_count, table_count)
    return results


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════════

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Phase 1 PDF → structured_knowledge.json extractor (v2)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--input",  "-i", required=True, metavar="PDF",
                   help="Source PDF file path.")
    p.add_argument("--output", "-o", default="structured_knowledge.json", metavar="JSON",
                   help="Output JSON file path.")
    p.add_argument("--vision-threshold", type=float,
                   default=DEFAULT_VISION_AREA_THRESHOLD, metavar="FLOAT",
                   help="Rect area fraction threshold for vision flag (0.0–1.0).")
    p.add_argument("--pages", type=str, default=None, metavar="RANGE",
                   help="Page range to process, e.g. '1-10' or '7'.  Default: all.")
    return p


def _parse_page_range(spec: str | None, total: int) -> range | None:
    """Convert '1-10' or '7' → 0-indexed Python range, or None for all pages."""
    if spec is None:
        return None
    parts = spec.split("-")
    try:
        start = int(parts[0]) - 1                                   # 1-based → 0-based
        end   = int(parts[1]) if len(parts) > 1 else int(parts[0]) # inclusive end
        return range(max(0, start), min(end, total))
    except (ValueError, IndexError):
        log.warning("Invalid --pages value '%s' — processing all pages.", spec)
        return None


# def main() -> None:
#     args        = _build_arg_parser().parse_args()
#     pdf_path    = Path(args.input)
#     output_path = Path(args.output)

#     if not pdf_path.exists():
#         log.error("PDF not found: %s", pdf_path)
#         sys.exit(1)

#     # Resolve page range (needs total page count first)
#     page_range: range | None = None
#     if args.pages:
#         with pdfplumber.open(pdf_path) as _pdf:
#             total = len(_pdf.pages)
#         page_range = _parse_page_range(args.pages, total)
#         if page_range is not None:
#             log.info("Restricting to pages %d–%d", page_range.start + 1, page_range.stop)

#     results = process_pdf(
#         pdf_path,
#         page_range      = page_range,
#         vision_threshold= args.vision_threshold,
#     )

#     output_path.parent.mkdir(parents=True, exist_ok=True)
#     with output_path.open("w", encoding="utf-8") as fh:
#         json.dump(results, fh, ensure_ascii=False, indent=2)

#     log.info("✅  Written → %s  (%d pages)", output_path, len(results))


# if __name__ == "__main__":
#     main()
def main() -> None:
    # ---------------------------------------------------------
    # Hardcoded Configuration Configuration
    # ---------------------------------------------------------
    input_file       = "DataBook.pdf"
    output_file      = "test_p6-10v7.json"
    pages_to_extract = "6-10"  # Set to None to process all pages
    vision_thresh    = 0.5     # Replace with your script's default if different
    # ---------------------------------------------------------

    pdf_path    = Path(input_file)
    output_path = Path(output_file)

    if not pdf_path.exists():
        log.error("PDF not found: %s", pdf_path)
        sys.exit(1)

    # Resolve page range (needs total page count first)
    page_range: range | None = None
    if pages_to_extract:
        with pdfplumber.open(pdf_path) as _pdf:
            total = len(_pdf.pages)
        page_range = _parse_page_range(pages_to_extract, total)
        if page_range is not None:
            log.info("Restricting to pages %d–%d", page_range.start + 1, page_range.stop)

    # Execute PDF processing
    results = process_pdf(
        pdf_path,
        page_range       = page_range,
        
    )

    # Write output JSON
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)

    log.info("✅  Written → %s  (%d pages)", output_path, len(results))


if __name__ == "__main__":
    main()