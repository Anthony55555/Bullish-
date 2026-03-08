#!/usr/bin/env python3
"""
BULLISH - PDF-first rubric scoring with LLM and traditional NLP proxies.
"""

import argparse
import contextlib
import csv
import io
import json
import logging
import os
import re
import sys
import unicodedata
import warnings
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from openai import OpenAI

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

# Silence noisy non-fatal parser messages from some malformed PDFs.
logging.getLogger("pypdf").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message=r"Ignoring wrong pointing object.*")

CONFIG_DIR = Path(__file__).parent
ENV_FILE = CONFIG_DIR / ".env"

A_CRITERIA = [
    "Anchor & transparency",
    "Support level",
    "Right-of-reply + advertisement penalty",
]

B_CRITERIA = [
    "Attribution",
    "Single-source thought leadership",
    "Analyst dependence",
    "Corroboration",
]

C_CRITERIA = [
    "Precision without method penalty",
    "Claim revisitability penalty",
]

# Header-driven GT mapping so rubric evolution does not require hardcoded column edits.
GT_COMPARE_SPECS = [
    {
        "section_key": "article_level",
        "criterion": "Anchor & transparency",
        "header_contains": ["anchor transparency", "anchor"],
        "fallback_index": 8,
    },
    {
        "section_key": "article_level",
        "criterion": "Support level",
        "header_contains": ["support level"],
        "fallback_index": 9,
    },
    {
        "section_key": "article_level",
        "criterion": "Right-of-reply + advertisement penalty",
        "header_contains": ["right of reply", "right-of-reply"],
        "fallback_index": 10,
    },
    {
        "section_key": "support_sourcing",
        "criterion": "Attribution",
        "header_contains": ["attribution"],
        "fallback_index": 11,
    },
    {
        "section_key": "support_sourcing",
        "criterion": "Single-source thought leadership",
        "header_contains": ["single source thought leadership", "single-source"],
        "fallback_index": 12,
    },
    {
        "section_key": "support_sourcing",
        "criterion": "Analyst dependence",
        "header_contains": ["analyst dependence", "analyst"],
        "fallback_index": 13,
    },
    {
        "section_key": "support_sourcing",
        "criterion": "Corroboration",
        "header_contains": ["corroboration"],
        "fallback_index": 14,
    },
    {
        "section_key": "topic_penalties",
        "criterion": "Precision without method penalty",
        "header_contains": ["precision without method"],
        "fallback_index": 15,
    },
    {
        "section_key": "topic_penalties",
        "criterion": "Claim revisitability penalty",
        "header_contains": ["claim revisitability"],
        "fallback_index": 16,
    },
]

EVIDENCE_MARKERS = [
    "according to",
    "data",
    "report",
    "study",
    "filing",
    "court",
    "records",
    "document",
    "evidence",
    "source",
    "sources",
]

ATTRIBUTION_MARKERS = [
    "said",
    "says",
    "stated",
    "told",
    "announced",
    "wrote",
    "reported",
    "according to",
]

CLAIM_MARKERS = [
    "will",
    "must",
    "proves",
    "shows",
    "guarantees",
    "is",
    "are",
]

HEDGE_MARKERS = [
    "may",
    "might",
    "could",
    "appears",
    "likely",
    "possibly",
]

HYPE_MARKERS = [
    "shocking",
    "huge",
    "massive",
    "explosive",
    "unbelievable",
    "breakthrough",
    "guaranteed",
]

NUANCE_MARKERS = [
    "however",
    "although",
    "but",
    "while",
    "yet",
    "on the other hand",
]

CONTEXT_MARKERS = [
    "amid",
    "after",
    "before",
    "following",
    "this week",
    "this month",
    "earnings",
    "investor",
    "market",
]

REPLY_MARKERS = [
    "declined to comment",
    "did not respond",
    "no comment",
    "reached for comment",
]

CONFLICT_MARKERS = [
    "conflict of interest",
    "financial interest",
    "affiliate",
    "sponsor",
    "incentive",
]

AD_MARKERS = [
    "sponsored",
    "advertisement",
    "paid partnership",
    "promoted",
    "partner content",
]

DISCLOSURE_MARKERS = [
    "disclosure",
    "sponsored by",
    "paid content",
    "affiliate link",
]

CONSENSUS_MARKERS = [
    "experts agree",
    "most experts",
    "consensus",
]

ANALYST_MARKERS = [
    "analyst",
    "analysts",
    "price target",
    "downgrade",
    "upgrade",
]

TRACK_RECORD_MARKERS = [
    "track record",
    "historically",
    "past accuracy",
    "prior calls",
]

MOTIVE_MARKERS = [
    "stands to gain",
    "benefits from",
    "financially motivated",
    "incentive",
]

CONTROVERSY_MARKERS = [
    "controversial",
    "backlash",
    "debate",
    "critics",
    "viral",
    "trending",
]

TIMELINE_MARKERS = [
    "timeline",
    "first",
    "then",
    "later",
    "next",
    "subsequently",
]

INTERVIEW_MARKERS = [
    "interview",
    "in an interview",
    "one-on-one",
    "q&a",
    "asked",
    "answer",
]

ACADEMIC_MARKERS = [
    "university",
    "professor",
    "researcher",
    "peer-reviewed",
    "working paper",
]

MAJOR_BANK_MARKERS = [
    "goldman sachs",
    "jpmorgan",
    "morgan stanley",
    "bank of america",
    "citigroup",
    "citi",
    "ubs",
    "barclays",
    "deutsche bank",
]

PR_SOURCE_MARKERS = [
    "press release",
    "spokesperson",
    "company statement",
    "company blog",
    "pr team",
]

ROW_SCORE_MIN = 0.0
ROW_SCORE_MAX = 2.0

RUBRIC_SCORE_BOUNDS: Dict[str, tuple[float, float]] = {
    "Anchor & transparency": (0.0, 2.0),
    "Support level": (0.0, 1.0),
    "Right-of-reply + advertisement penalty": (-1.0, 0.0),
    "Attribution": (0.0, 2.0),
    "Single-source thought leadership": (0.0, 2.0),
    "Analyst dependence": (0.0, 2.0),
    "Corroboration": (0.0, 2.0),
    "Precision without method penalty": (-2.0, 0.0),
    "Claim revisitability penalty": (-2.0, 0.0),
}

SECTION_ORDER = ["article_level", "support_sourcing", "topic_penalties"]
SECTION_LABELS = {
    "article_level": "A) Article-level",
    "support_sourcing": "B) Support/Sourcing",
    "topic_penalties": "C) Topic-level penalties",
}


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(value, high))


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def avg(values: List[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def clamp_row_score(value: Any) -> float:
    return clamp(safe_float(value, 0.0), ROW_SCORE_MIN, ROW_SCORE_MAX)


def row_score_from_10(value: float) -> float:
    return clamp(value / 5.0, ROW_SCORE_MIN, ROW_SCORE_MAX)


def criterion_bounds(criterion_name: str) -> tuple[float, float]:
    return RUBRIC_SCORE_BOUNDS.get(criterion_name, (ROW_SCORE_MIN, ROW_SCORE_MAX))


def clamp_score_for_criterion(criterion_name: str, value: Any) -> float:
    low, high = criterion_bounds(criterion_name)
    default = high if high <= 0 else 0.0
    return clamp(safe_float(value, default), low, high)


def criterion_span(criterion_name: str) -> float:
    low, high = criterion_bounds(criterion_name)
    return max(high - low, 1e-9)


def norm_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (name or "").lower()).strip()


def normalize_title(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text or "")
    normalized = normalized.encode("ascii", "ignore").decode("ascii")
    normalized = normalized.replace("_", " ")
    normalized = re.sub(r"\s+", " ", normalized)
    return norm_name(normalized)


def parse_optional_float(value: str) -> float:
    cleaned = (value or "").strip().lower()
    if cleaned in {"", "na", "n/a", "null", "none", "-"}:
        return 0.0
    cleaned = cleaned.replace(",", "")
    try:
        return float(cleaned)
    except ValueError:
        return 0.0


def resolve_gt_compare_columns(header: List[str]) -> List[Dict[str, Any]]:
    resolved: List[Dict[str, Any]] = []
    used_indices = set()
    header_norm = [norm_name(col) for col in header]

    for spec in GT_COMPARE_SPECS:
        chosen_idx: Optional[int] = None
        for idx, col_norm in enumerate(header_norm):
            if idx in used_indices:
                continue
            if any(token in col_norm for token in spec["header_contains"]):
                chosen_idx = idx
                break

        if chosen_idx is None:
            fallback_idx = spec.get("fallback_index")
            if (
                isinstance(fallback_idx, int)
                and 0 <= fallback_idx < len(header)
                and fallback_idx not in used_indices
            ):
                chosen_idx = fallback_idx

        if chosen_idx is None:
            continue

        used_indices.add(chosen_idx)
        resolved.append(
            {
                "column_index": chosen_idx,
                "gt_column": header[chosen_idx],
                "section_key": spec["section_key"],
                "criterion": spec["criterion"],
            }
        )

    return resolved


def unknown(value: Optional[str]) -> bool:
    if value is None:
        return True
    cleaned = value.strip().lower()
    return cleaned in {"", "unknown", "n/a", "none", "-"}


def count_phrase_hits(text: str, phrases: List[str]) -> int:
    total = 0
    for phrase in phrases:
        pattern = r"\b" + re.escape(phrase).replace(r"\ ", r"\s+") + r"\b"
        total += len(re.findall(pattern, text, flags=re.IGNORECASE))
    return total


def extract_pdf_text(pdf_path: str) -> str:
    if PdfReader is None:
        raise RuntimeError("Missing dependency: pypdf. Install with `pip install -r requirements.txt`.")
    reader = PdfReader(pdf_path)
    pages: List[str] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages.append(text)
    return "\n\n".join(pages).strip()


def load_gt_annotations(csv_path: str) -> Dict[str, Any]:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"GT annotations file not found: {csv_path}")

    encodings = ["utf-8-sig", "utf-8", "cp1252", "latin-1"]
    last_error: Optional[Exception] = None

    for encoding in encodings:
        try:
            with path.open("r", encoding=encoding, newline="") as handle:
                rows = list(csv.reader(handle))
            if not rows:
                raise ValueError("GT annotations CSV is empty.")

            header = rows[0]
            compare_columns = resolve_gt_compare_columns(header)
            if not compare_columns:
                raise ValueError("Unable to map any rubric columns from GT annotations CSV header.")

            records: List[Dict[str, Any]] = []
            for row_idx, row in enumerate(rows[1:], start=2):
                if not any(cell.strip() for cell in row):
                    continue
                padded = row + [""] * (len(header) - len(row))
                title = padded[0].strip()
                if not title:
                    continue

                gt_scores: Dict[str, float] = {}
                for mapped in compare_columns:
                    col_idx = mapped["column_index"]
                    gt_label = mapped["gt_column"]
                    gt_scores[gt_label] = parse_optional_float(padded[col_idx] if col_idx < len(padded) else "")

                records.append(
                    {
                        "row_number": row_idx,
                        "title": title,
                        "title_norm": normalize_title(title),
                        "author": padded[1].strip() if len(padded) > 1 else "",
                        "outlet": padded[2].strip() if len(padded) > 2 else "",
                        "publisher_type": padded[3].strip() if len(padded) > 3 else "",
                        "url": padded[4].strip() if len(padded) > 4 else "",
                        "date": padded[5].strip() if len(padded) > 5 else "",
                        "topic": padded[6].strip() if len(padded) > 6 else "",
                        "article_type": padded[7].strip() if len(padded) > 7 else "",
                        "gt_scores": gt_scores,
                    }
                )

            return {
                "path": str(path),
                "encoding": encoding,
                "header_columns": len(header),
                "header": header,
                "compare_columns": compare_columns,
                "records": records,
            }
        except Exception as exc:
            last_error = exc

    raise RuntimeError(f"Failed to load GT annotations CSV: {last_error}")


def extract_title_candidates(pdf_path: str, article_text: str) -> List[str]:
    candidates: List[str] = []
    stem = Path(pdf_path).stem
    if stem:
        candidates.append(stem)

    for line in article_text.splitlines():
        cleaned = line.strip()
        if cleaned:
            candidates.append(cleaned[:220])
            break

    unique: List[str] = []
    seen = set()
    for item in candidates:
        normed = normalize_title(item)
        if normed and normed not in seen:
            unique.append(item)
            seen.add(normed)
    return unique


def match_gt_record(
    pdf_path: str,
    article_text: str,
    gt_records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    candidates = extract_title_candidates(pdf_path, article_text)
    if not gt_records:
        return {"record": None, "score": 0.0, "candidate": None}

    best_record = None
    best_score = -1.0
    best_candidate = None

    for record in gt_records:
        target = record["title_norm"]
        for cand in candidates:
            cand_norm = normalize_title(cand)
            if not cand_norm or not target:
                continue

            ratio = SequenceMatcher(None, cand_norm, target).ratio()
            contains_bonus = 0.0
            if cand_norm in target or target in cand_norm:
                contains_bonus = 0.25
            score = min(1.0, ratio + contains_bonus)

            if score > best_score:
                best_score = score
                best_record = record
                best_candidate = cand

    return {"record": best_record, "score": round(max(best_score, 0.0), 3), "candidate": best_candidate}


def score_candidates_against_record(candidates: List[str], record: Dict[str, Any]) -> Dict[str, Any]:
    target = record["title_norm"]
    best_score = 0.0
    best_candidate = None
    for cand in candidates:
        cand_norm = normalize_title(cand)
        if not cand_norm or not target:
            continue
        ratio = SequenceMatcher(None, cand_norm, target).ratio()
        if cand_norm in target or target in cand_norm:
            ratio = min(1.0, ratio + 0.25)
        if ratio > best_score:
            best_score = ratio
            best_candidate = cand
    return {"score": round(best_score, 3), "candidate": best_candidate}


def assign_unique_batch_matches(pdf_paths: List[Path], gt_records: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    pairs: List[Dict[str, Any]] = []
    for pdf_idx, pdf_path in enumerate(pdf_paths):
        candidates = extract_title_candidates(str(pdf_path), "")
        for gt_idx, record in enumerate(gt_records):
            scored = score_candidates_against_record(candidates, record)
            pairs.append(
                {
                    "pdf_idx": pdf_idx,
                    "gt_idx": gt_idx,
                    "score": scored["score"],
                    "candidate": scored["candidate"],
                }
            )

    pairs.sort(key=lambda x: x["score"], reverse=True)
    assigned_pdf = set()
    assigned_gt = set()
    matched: Dict[str, Dict[str, Any]] = {}

    for pair in pairs:
        if pair["pdf_idx"] in assigned_pdf or pair["gt_idx"] in assigned_gt:
            continue
        assigned_pdf.add(pair["pdf_idx"])
        assigned_gt.add(pair["gt_idx"])
        pdf_key = str(pdf_paths[pair["pdf_idx"]])
        matched[pdf_key] = {
            "record": gt_records[pair["gt_idx"]],
            "score": pair["score"],
            "candidate": pair["candidate"],
        }

    return matched


def metadata_from_gt_record(record: Optional[Dict[str, Any]], cli_metadata: Dict[str, str]) -> Dict[str, str]:
    if record is None:
        return dict(cli_metadata)

    merged = dict(cli_metadata)
    merged["publisher"] = record.get("outlet") or merged.get("publisher", "unknown")
    merged["published_date"] = record.get("date") or merged.get("published_date", "unknown")
    merged["article_type"] = record.get("article_type") or merged.get("article_type", "unknown")
    merged["url"] = record.get("url") or merged.get("url", "unknown")
    return merged


def get_criterion_score(report: Dict[str, Any], section_key: str, criterion_name: str) -> Optional[float]:
    section = report.get(section_key, {})
    criteria = section.get("criteria", [])
    wanted = norm_name(criterion_name)
    for item in criteria:
        if norm_name(str(item.get("name", ""))) == wanted:
            value = item.get("score")
            if value is None:
                return None
            return clamp_score_for_criterion(criterion_name, value)
    return None


def build_gt_rubric_comparison(
    llm_report: Optional[Dict[str, Any]],
    nlp_report: Optional[Dict[str, Any]],
    gt_record: Dict[str, Any],
    compare_columns: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    items: List[Dict[str, Any]] = []

    llm_abs: List[float] = []
    nlp_abs: List[float] = []
    llm_abs_by_section: Dict[str, List[float]] = {}
    nlp_abs_by_section: Dict[str, List[float]] = {}
    llm_acc_by_section: Dict[str, List[float]] = {}
    nlp_acc_by_section: Dict[str, List[float]] = {}

    def metrics_from_lists(abs_values: List[float], acc_values: List[float]) -> Dict[str, float]:
        if not abs_values:
            return {"mae": 0.0, "accuracy": 0.0}
        mae = avg(abs_values)
        return {"mae": round(mae, 3), "accuracy": round(avg(acc_values) if acc_values else 0.0, 3)}

    resolved_columns = compare_columns or []
    for mapped in resolved_columns:
        col_idx = mapped["column_index"]
        gt_label = mapped["gt_column"]
        section_key = mapped["section_key"]
        criterion_name = mapped["criterion"]
        gt_raw_unclamped = gt_record["gt_scores"].get(gt_label)
        gt_raw = round(clamp_score_for_criterion(criterion_name, gt_raw_unclamped), 2)
        llm_score = get_criterion_score(llm_report, section_key, criterion_name) if llm_report else 0.0
        nlp_score = get_criterion_score(nlp_report, section_key, criterion_name) if nlp_report else 0.0
        llm_score = 0.0 if llm_score is None else llm_score
        nlp_score = 0.0 if nlp_score is None else nlp_score

        llm_abs_diff = abs(llm_score - gt_raw)
        nlp_abs_diff = abs(nlp_score - gt_raw)
        llm_delta = round(llm_score - gt_raw, 2)
        nlp_delta = round(nlp_score - gt_raw, 2)
        llm_abs.append(llm_abs_diff)
        nlp_abs.append(nlp_abs_diff)
        llm_abs_by_section.setdefault(section_key, []).append(llm_abs_diff)
        nlp_abs_by_section.setdefault(section_key, []).append(nlp_abs_diff)

        span = criterion_span(criterion_name)
        llm_accuracy = round(clamp(1.0 - (llm_abs_diff / span), 0.0, 1.0), 3)
        nlp_accuracy = round(clamp(1.0 - (nlp_abs_diff / span), 0.0, 1.0), 3)
        llm_acc_by_section.setdefault(section_key, []).append(llm_accuracy)
        nlp_acc_by_section.setdefault(section_key, []).append(nlp_accuracy)

        items.append(
            {
                "column_index": col_idx,
                "gt_column": gt_label,
                "section_key": section_key,
                "criterion": criterion_name,
                "gt_raw": gt_raw,
                "llm_score": llm_score,
                "llm_delta": llm_delta,
                "llm_accuracy": llm_accuracy,
                "nlp_score": nlp_score,
                "nlp_delta": nlp_delta,
                "nlp_accuracy": nlp_accuracy,
            }
        )

    llm_metrics_overall = metrics_from_lists(llm_abs, [item["llm_accuracy"] for item in items])
    nlp_metrics_overall = metrics_from_lists(nlp_abs, [item["nlp_accuracy"] for item in items])
    llm_section_metrics = {
        key: metrics_from_lists(llm_abs_by_section.get(key, []), llm_acc_by_section.get(key, []))
        for key in SECTION_ORDER
    }
    nlp_section_metrics = {
        key: metrics_from_lists(nlp_abs_by_section.get(key, []), nlp_acc_by_section.get(key, []))
        for key in SECTION_ORDER
    }

    return {
        "gt_title": gt_record.get("title", ""),
        "gt_row_number": gt_record.get("row_number"),
        "mean_abs_error_llm": llm_metrics_overall["mae"],
        "mean_abs_error_nlp": nlp_metrics_overall["mae"],
        "mean_accuracy_llm": llm_metrics_overall["accuracy"],
        "mean_accuracy_nlp": nlp_metrics_overall["accuracy"],
        "metrics": {
            "llm": {
                "overall": llm_metrics_overall,
                **llm_section_metrics,
            },
            "nlp": {
                "overall": nlp_metrics_overall,
                **nlp_section_metrics,
            },
        },
        "items": items,
    }


def setup_config() -> int:
    print("BULLISH setup")
    if ENV_FILE.exists():
        overwrite = input(".env already exists. Overwrite? [y/N]: ").strip().lower()
        if overwrite != "y":
            print("Setup cancelled.")
            return 1

    openai_key = input("OpenAI API key: ").strip()
    if not openai_key:
        print("No key entered.")
        return 1

    with open(ENV_FILE, "w", encoding="utf-8") as handle:
        handle.write("# BULLISH local configuration\n")
        handle.write(f"OPENAI_API_KEY={openai_key}\n")

    print(f"Saved key to {ENV_FILE}")
    return 0


def build_llm_messages(article_text: str, metadata: Dict[str, str]) -> List[Dict[str, str]]:
    schema = {
        "article_credibility": {
            "score": "number 0-10 computed from row scores",
            "criteria": [
                {
                    "name": "one of A criteria names exactly",
                    "score": "number 0-2",
                    "justification": "specific justification linked to text or metadata",
                }
            ],
            "section_summary": "string",
        },
        "author_credulity": {
            "score": "number 0-8 computed from row scores (higher = more credulous)",
            "criteria": [
                {
                    "name": "one of B criteria names exactly",
                    "score": "number 0-2",
                    "justification": "specific justification linked to text or metadata",
                }
            ],
            "section_summary": "string",
        },
        "overall_summary": "string",
    }

    user_prompt = f"""
You are scoring one article with this rubric.

Ground truth:
A) Article Credibility (journalism quality) = /10
B) Author Credulity (face-value/hype posture) = /8, higher means more credulous

Article Credibility criteria (score all):
{json.dumps(A_CRITERIA, ensure_ascii=True)}

Author Credulity criteria:
{json.dumps(B_CRITERIA, ensure_ascii=True)}

Rules:
1) Return valid JSON only.
2) Every criterion must include score + concrete justification.
3) Use the exact criterion names provided above.
4) Score every rubric row on a strict 0-2 scale (0=poor/absent, 1=mixed/partial, 2=strong).
5) You must score every row; do not use null/NA.
6) Keep justifications concise, specific, and evidence-first.
7) Apply a skeptical newsroom standard: evaluate claims like a tough WSJ investigative reporter.
8) Default skeptical: if evidence is weak, missing, anonymous, or vague, score lower.
9) For analyst dependence, treat academics and major-bank research as stronger than company PR; penalize PR-heavy sourcing.

Expected schema:
{json.dumps(schema, ensure_ascii=True, indent=2)}

Article metadata:
{json.dumps(metadata, ensure_ascii=True, indent=2)}

Article:
[ARTICLE_START]
{article_text}
[ARTICLE_END]
""".strip()

    return [
        {
            "role": "system",
            "content": (
                "You are a skeptical financial-news evaluator with WSJ-style rigor. "
                "Interrogate every claim, punish missing evidence, and return only JSON."
            ),
        },
        {"role": "user", "content": user_prompt},
    ]


def extract_criteria(raw_items: Any, expected_names: List[str]) -> List[Dict[str, Any]]:
    if not isinstance(raw_items, list):
        raw_items = []

    normalized_candidates: Dict[str, Dict[str, Any]] = {}
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", "")).strip()
        if not name:
            continue
        normalized_candidates[norm_name(name)] = item

    out: List[Dict[str, Any]] = []
    for expected in expected_names:
        expected_norm = norm_name(expected)
        chosen = normalized_candidates.get(expected_norm)
        if chosen is None:
            for cand_norm, cand_item in normalized_candidates.items():
                if expected_norm in cand_norm or cand_norm in expected_norm:
                    chosen = cand_item
                    break

        if chosen is None:
            out.append(
                {
                    "name": expected,
                    "score": 0.0,
                    "justification": "Criterion missing in model output.",
                }
            )
            continue

        out.append(
            {
                "name": expected,
                "score": round(clamp_score_for_criterion(expected, chosen.get("score")), 2),
                "justification": str(chosen.get("justification", "")).strip()
                or "Justification missing in model output.",
            }
        )
    return out


def compute_totals_from_criteria(
    a_items: List[Dict[str, Any]],
    b_items: List[Dict[str, Any]],
    c_items: List[Dict[str, Any]],
    metadata: Optional[Dict[str, str]] = None,
) -> Dict[str, float]:
    a_scores = [clamp_score_for_criterion(x["name"], x.get("score")) for x in a_items]
    b_scores = [clamp_score_for_criterion(x["name"], x.get("score")) for x in b_items]
    c_scores = [clamp_score_for_criterion(x["name"], x.get("score")) for x in c_items]

    a_row_sum = round(sum(a_scores), 2)
    b_row_sum = round(sum(b_scores), 2)
    c_row_sum = round(sum(c_scores), 2)

    # Final rubric rule: Interview article gets (A+B)*1.2 before adding topic penalties.
    article_type = (metadata or {}).get("article_type", "") if metadata else ""
    is_interview = "interview" in (article_type or "").lower()
    ab_multiplier = 1.2 if is_interview else 1.0
    ab_score = round((a_row_sum + b_row_sum) * ab_multiplier, 2)
    total = round(ab_score + c_row_sum, 2)

    a_row_max = round(sum(criterion_bounds(x["name"])[1] for x in a_items), 2)
    a_row_min = round(sum(criterion_bounds(x["name"])[0] for x in a_items), 2)
    b_row_max = round(sum(criterion_bounds(x["name"])[1] for x in b_items), 2)
    b_row_min = round(sum(criterion_bounds(x["name"])[0] for x in b_items), 2)
    c_row_max = round(sum(criterion_bounds(x["name"])[1] for x in c_items), 2)
    c_row_min = round(sum(criterion_bounds(x["name"])[0] for x in c_items), 2)
    total_max = round((a_row_max + b_row_max) * ab_multiplier + c_row_max, 2)
    total_min = round((a_row_min + b_row_min) * ab_multiplier + c_row_min, 2)

    return {
        "a_score": a_row_sum,
        "b_score": b_row_sum,
        "c_score": c_row_sum,
        "ab_score": ab_score,
        "total": total,
        "a_row_sum": a_row_sum,
        "a_row_max": a_row_max,
        "a_row_min": a_row_min,
        "b_row_sum": b_row_sum,
        "b_row_max": b_row_max,
        "b_row_min": b_row_min,
        "c_row_sum": c_row_sum,
        "c_row_max": c_row_max,
        "c_row_min": c_row_min,
        "a_max": a_row_max,
        "b_max": b_row_max,
        "c_max": c_row_max,
        "ab_multiplier": ab_multiplier,
        "is_interview_modifier_applied": is_interview,
        "ab_score": ab_score,
        "total_max": total_max,
        "total_min": total_min,
    }


def run_llm_pipeline(
    article_text: str,
    metadata: Dict[str, str],
    api_key: str,
    model: str,
    llm_max_chars: int,
) -> Dict[str, Any]:
    truncated = False
    text_for_llm = article_text
    if len(text_for_llm) > llm_max_chars:
        text_for_llm = text_for_llm[:llm_max_chars]
        truncated = True

    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=build_llm_messages(text_for_llm, metadata),
        temperature=0.1,
        response_format={"type": "json_object"},
    )
    raw_text = response.choices[0].message.content or "{}"
    parsed = json.loads(raw_text)

    a_payload = parsed.get("article_level", parsed.get("article_credibility", {}))
    b_payload = parsed.get("support_sourcing", parsed.get("author_credulity", {}))
    c_payload = parsed.get("topic_penalties", {})

    a_items = extract_criteria(a_payload.get("criteria"), A_CRITERIA)
    b_items = extract_criteria(b_payload.get("criteria"), B_CRITERIA)
    c_items = extract_criteria(c_payload.get("criteria"), C_CRITERIA)
    totals = compute_totals_from_criteria(a_items, b_items, c_items, metadata=metadata)

    return {
        "article_level": {
            "criteria": a_items,
            "score": totals["a_score"],
            "max_score": totals["a_max"],
            "row_sum": totals["a_row_sum"],
            "row_max": totals["a_row_max"],
            "row_min": totals["a_row_min"],
            "section_summary": str(a_payload.get("section_summary", "")).strip(),
        },
        "support_sourcing": {
            "criteria": b_items,
            "score": totals["b_score"],
            "max_score": totals["b_max"],
            "row_sum": totals["b_row_sum"],
            "row_max": totals["b_row_max"],
            "row_min": totals["b_row_min"],
            "section_summary": str(b_payload.get("section_summary", "")).strip(),
        },
        "topic_penalties": {
            "criteria": c_items,
            "score": totals["c_score"],
            "max_score": totals["c_max"],
            "row_sum": totals["c_row_sum"],
            "row_max": totals["c_row_max"],
            "row_min": totals["c_row_min"],
            "section_summary": str(c_payload.get("section_summary", "")).strip(),
        },
        "overall_summary": str(parsed.get("overall_summary", "")).strip(),
        "ab_score_after_modifier": totals["ab_score"],
        "ab_multiplier": totals["ab_multiplier"],
        "is_interview_modifier_applied": totals["is_interview_modifier_applied"],
        "total_score": totals["total"],
        "total_max": totals["total_max"],
        "total_min": totals["total_min"],
        "llm_input_characters": len(text_for_llm),
        "was_truncated_for_llm": truncated,
    }


def extract_features(text: str) -> Dict[str, Any]:
    lower = text.lower()
    words = re.findall(r"[a-zA-Z0-9']+", lower)
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    entities = re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", text)
    numbers = re.findall(r"\b\d+(?:\.\d+)?%?\b", text)
    years = re.findall(r"\b(?:19|20)\d{2}\b", text)
    month_dates = re.findall(
        r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+\d{1,2}(?:,\s*\d{4})?\b",
        lower,
    )
    domains = re.findall(r"\b(?:https?://)?(?:www\.)?([a-z0-9.-]+\.[a-z]{2,})\b", lower)

    return {
        "word_count": len(words),
        "sentence_count": len(sentences),
        "entity_count": len(entities),
        "distinct_entities": len(set(entities)),
        "number_count": len(numbers),
        "date_count": len(years) + len(month_dates),
        "domain_count": len(set(domains)),
        "quote_pairs": text.count('"') // 2 + min(text.count("“"), text.count("”")),
        "evidence_hits": count_phrase_hits(lower, EVIDENCE_MARKERS),
        "attribution_hits": count_phrase_hits(lower, ATTRIBUTION_MARKERS),
        "claim_hits": count_phrase_hits(lower, CLAIM_MARKERS),
        "hedge_hits": count_phrase_hits(lower, HEDGE_MARKERS),
        "hype_hits": count_phrase_hits(lower, HYPE_MARKERS),
        "nuance_hits": count_phrase_hits(lower, NUANCE_MARKERS),
        "context_hits": count_phrase_hits(lower, CONTEXT_MARKERS),
        "reply_hits": count_phrase_hits(lower, REPLY_MARKERS),
        "conflict_hits": count_phrase_hits(lower, CONFLICT_MARKERS),
        "ad_hits": count_phrase_hits(lower, AD_MARKERS),
        "disclosure_hits": count_phrase_hits(lower, DISCLOSURE_MARKERS),
        "consensus_hits": count_phrase_hits(lower, CONSENSUS_MARKERS),
        "analyst_hits": count_phrase_hits(lower, ANALYST_MARKERS),
        "track_record_hits": count_phrase_hits(lower, TRACK_RECORD_MARKERS),
        "motive_hits": count_phrase_hits(lower, MOTIVE_MARKERS),
        "controversy_hits": count_phrase_hits(lower, CONTROVERSY_MARKERS),
        "timeline_hits": count_phrase_hits(lower, TIMELINE_MARKERS),
        "major_bank_hits": count_phrase_hits(lower, MAJOR_BANK_MARKERS),
        "pr_source_hits": count_phrase_hits(lower, PR_SOURCE_MARKERS),
        "interview_hits": count_phrase_hits(lower, INTERVIEW_MARKERS),
        "academic_hits": count_phrase_hits(lower, ACADEMIC_MARKERS),
    }


def criterion(name: str, score: float, justification: str) -> Dict[str, Any]:
    return {"score": round(clamp_score_for_criterion(name, score), 2), "justification": justification}


def run_nlp_pipeline(article_text: str, metadata: Dict[str, str]) -> Dict[str, Any]:
    f = extract_features(article_text)
    sentence_count = max(f["sentence_count"], 1)

    anchor_types = 0
    anchor_types += 1 if f["number_count"] > 0 else 0
    anchor_types += 1 if f["date_count"] > 0 else 0
    anchor_types += 1 if f["evidence_hits"] > 0 else 0
    anchor_types += 1 if f["attribution_hits"] > 0 else 0
    anchor_types += 1 if f["domain_count"] > 0 else 0
    anchor_score = row_score_from_10((anchor_types / 5.0) * 10.0)

    claim_hits = max(f["claim_hits"], 1)
    evidence_ratio = f["evidence_hits"] / claim_hits
    # Final rubric A2: binary support-level row (0 or 1).
    support_score = 1.0 if f["evidence_hits"] > 0 else 0.0

    # Final rubric A3: ad/undisclosed promotional content gets -1 penalty.
    ad_penalty = -1.0 if f["ad_hits"] > 0 and f["disclosure_hits"] == 0 else 0.0

    attribution_density = (f["attribution_hits"] + f["quote_pairs"] + min(f["distinct_entities"], 8)) / sentence_count
    attribution_score = row_score_from_10(min(10.0, attribution_density * 20.0))

    # Final rubric B2: reward source diversity, penalize one-track hype framing.
    if f["domain_count"] >= 3 and f["attribution_hits"] >= 2:
        single_source_score = 2.0
    elif f["domain_count"] >= 2 or f["attribution_hits"] >= 1:
        single_source_score = 1.0
    else:
        single_source_score = 0.0

    # Final rubric B3 exactly mirrors the PDF guidance.
    if f["major_bank_hits"] > 0 or f["academic_hits"] > 0:
        analyst_dependence_score = 2.0
    elif f["pr_source_hits"] > 0:
        analyst_dependence_score = 1.0
    elif f["attribution_hits"] == 0 and f["quote_pairs"] == 0:
        analyst_dependence_score = 0.0
    else:
        analyst_dependence_score = 1.0

    # Final rubric B4: corroboration with varied sources.
    if f["domain_count"] >= 3 and f["evidence_hits"] >= 2:
        corroboration_score = 2.0
    elif f["domain_count"] >= 2:
        corroboration_score = 1.0
    else:
        corroboration_score = 0.0

    # Final rubric C penalties.
    if f["claim_hits"] >= 5 and f["evidence_hits"] == 0:
        precision_penalty = -2.0
    elif f["claim_hits"] >= 3 and (f["evidence_hits"] == 0 or f["number_count"] == 0):
        precision_penalty = -1.0
    else:
        precision_penalty = 0.0

    measurable_signal = f["number_count"] + f["date_count"] + f["timeline_hits"]
    if f["claim_hits"] >= 5 and measurable_signal == 0:
        revisitability_penalty = -2.0
    elif f["claim_hits"] >= 3 and measurable_signal <= 1:
        revisitability_penalty = -1.0
    else:
        revisitability_penalty = 0.0

    a_map = {
        "Anchor & transparency": criterion(
            "Anchor & transparency",
            anchor_score,
            f"Anchors: channels={anchor_types}/5, numbers={f['number_count']}, dates={f['date_count']}, "
            f"evidence_hits={f['evidence_hits']}, attribution_hits={f['attribution_hits']}, domains={f['domain_count']}.",
        ),
        "Support level": criterion(
            "Support level",
            support_score,
            f"Evidence markers={f['evidence_hits']} for claim hits={claim_hits}.",
        ),
        "Right-of-reply + advertisement penalty": criterion(
            "Right-of-reply + advertisement penalty",
            ad_penalty,
            f"ad_hits={f['ad_hits']}, disclosure_hits={f['disclosure_hits']}, reply_hits={f['reply_hits']}.",
        ),
    }

    b_map = {
        "Attribution": criterion(
            "Attribution",
            attribution_score,
            f"Attribution markers={f['attribution_hits']}, quote_pairs={f['quote_pairs']}, distinct_entities={f['distinct_entities']}.",
        ),
        "Single-source thought leadership": criterion(
            "Single-source thought leadership",
            single_source_score,
            f"domain_count={f['domain_count']}, attribution_hits={f['attribution_hits']}, hype_hits={f['hype_hits']}.",
        ),
        "Analyst dependence": criterion(
            "Analyst dependence",
            analyst_dependence_score,
            f"major_bank_hits={f['major_bank_hits']}, academic_hits={f['academic_hits']}, "
            f"pr_source_hits={f['pr_source_hits']}, attribution_hits={f['attribution_hits']}.",
        ),
        "Corroboration": criterion(
            "Corroboration",
            corroboration_score,
            f"domain_count={f['domain_count']}, evidence_hits={f['evidence_hits']}, attribution_hits={f['attribution_hits']}.",
        ),
    }

    c_map = {
        "Precision without method penalty": criterion(
            "Precision without method penalty",
            precision_penalty,
            f"claim_hits={f['claim_hits']}, number_count={f['number_count']}, evidence_hits={f['evidence_hits']}.",
        ),
        "Claim revisitability penalty": criterion(
            "Claim revisitability penalty",
            revisitability_penalty,
            f"claim_hits={f['claim_hits']}, measurable_signal(numbers+dates+timeline)={measurable_signal}.",
        ),
    }

    a_items = [{"name": name, **a_map[name]} for name in A_CRITERIA]
    b_items = [{"name": name, **b_map[name]} for name in B_CRITERIA]
    c_items = [{"name": name, **c_map[name]} for name in C_CRITERIA]
    totals = compute_totals_from_criteria(a_items, b_items, c_items, metadata=metadata)

    return {
        "article_level": {
            "criteria": a_items,
            "score": totals["a_score"],
            "max_score": totals["a_max"],
            "row_sum": totals["a_row_sum"],
            "row_max": totals["a_row_max"],
            "row_min": totals["a_row_min"],
            "section_summary": (
                "A-level scores capture anchor quality, support evidence, and ad/right-of-reply penalty."
            ),
        },
        "support_sourcing": {
            "criteria": b_items,
            "score": totals["b_score"],
            "max_score": totals["b_max"],
            "row_sum": totals["b_row_sum"],
            "row_max": totals["b_row_max"],
            "row_min": totals["b_row_min"],
            "section_summary": (
                "B-level scores evaluate attribution depth, source diversity, analyst/source quality, and corroboration."
            ),
        },
        "topic_penalties": {
            "criteria": c_items,
            "score": totals["c_score"],
            "max_score": totals["c_max"],
            "row_sum": totals["c_row_sum"],
            "row_max": totals["c_row_max"],
            "row_min": totals["c_row_min"],
            "section_summary": "C-level penalties apply when methods are vague and claims are not realistically revisit-able.",
        },
        "overall_summary": "Final rubric NLP scoring completed from extracted PDF text.",
        "ab_score_after_modifier": totals["ab_score"],
        "ab_multiplier": totals["ab_multiplier"],
        "is_interview_modifier_applied": totals["is_interview_modifier_applied"],
        "total_score": totals["total"],
        "total_max": totals["total_max"],
        "total_min": totals["total_min"],
        "feature_snapshot": f,
    }


def format_score(score: Any) -> str:
    return f"{safe_float(score, 0.0):.2f}"


def print_pipeline_report(title: str, report: Dict[str, Any]) -> None:
    print("=" * 90)
    print(title)
    print("=" * 90)
    for section_key in SECTION_ORDER:
        section = report.get(section_key, {})
        if not section:
            continue
        print(SECTION_LABELS.get(section_key, section_key))
        row_min = section.get("row_min")
        row_max = section.get("row_max")
        if row_min is not None:
            print(
                f"Score: {format_score(section.get('score'))} "
                f"(range {format_score(row_min)} to {format_score(row_max)})"
            )
        else:
            print(f"Score: {format_score(section.get('score'))} / {format_score(row_max)}")
        print(f"Row sum: {format_score(section.get('row_sum'))} / {format_score(row_max)}")
        for item in section.get("criteria", []):
            print(f"- {item['name']}: {format_score(item.get('score'))}")
            print(f"  Justification: {item.get('justification', '')}")
        if section.get("section_summary"):
            print(f"Summary: {section['section_summary']}")
        print()

    if report.get("ab_score_after_modifier") is not None:
        print(
            f"A+B after interview modifier x{format_score(report.get('ab_multiplier', 1.0))}: "
            f"{format_score(report.get('ab_score_after_modifier'))}"
        )
    print(
        f"TOTAL: {format_score(report['total_score'])} "
        f"(range {format_score(report.get('total_min'))} to {format_score(report.get('total_max'))})"
    )
    if report.get("overall_summary"):
        print(f"Overall summary: {report['overall_summary']}")


def print_gt_comparison(comparison: Dict[str, Any]) -> None:
    print("GT rubric comparison (column-by-column):")
    print(f"- GT row {comparison['gt_row_number']}: {comparison['gt_title']}")
    print(
        f"- MAE vs GT (LLM): {format_score(comparison['mean_abs_error_llm'])} | "
        f"Accuracy vs GT (LLM): {format_score(comparison.get('mean_accuracy_llm'))}"
    )
    print(
        f"- MAE vs GT (NLP): {format_score(comparison['mean_abs_error_nlp'])} | "
        f"Accuracy vs GT (NLP): {format_score(comparison.get('mean_accuracy_nlp'))}"
    )
    m = comparison.get("metrics", {})
    llm_m = m.get("llm", {})
    nlp_m = m.get("nlp", {})
    llm_parts = []
    nlp_parts = []
    for key in SECTION_ORDER:
        label = SECTION_LABELS.get(key, key)
        llm_parts.append(
            f"{label}={format_score(llm_m.get(key, {}).get('mae'))}/{format_score(llm_m.get(key, {}).get('accuracy'))}"
        )
        nlp_parts.append(
            f"{label}={format_score(nlp_m.get(key, {}).get('mae'))}/{format_score(nlp_m.get(key, {}).get('accuracy'))}"
        )
    print(f"- Section MAE/Acc LLM: {', '.join(llm_parts)}")
    print(f"- Section MAE/Acc NLP: {', '.join(nlp_parts)}")
    for item in comparison["items"]:
        print(
            f"- col {item['column_index']} [{item['criterion']}]: "
            f"GT={format_score(item['gt_raw'])}, "
            f"LLM={format_score(item['llm_score'])} (acc={format_score(item.get('llm_accuracy'))}), "
            f"NLP={format_score(item['nlp_score'])} (acc={format_score(item.get('nlp_accuracy'))})"
        )


def _get_row_scores_from_report(report: Dict[str, Any]) -> List[float]:
    """Extract all criterion scores in order: A, B, C."""
    out: List[float] = []
    for section_key in SECTION_ORDER:
        section = report.get(section_key, {})
        for item in section.get("criteria", []):
            out.append(round(safe_float(item.get("score"), 0.0), 2))
    return out


def build_article_summary(doc: Dict[str, Any]) -> Dict[str, Any]:
    scores = doc.get("scores", {})
    llm = scores.get("llm", {})
    nlp = scores.get("nlp", {})
    gt_cmp = doc.get("gt_comparison", {})
    llm_a = llm.get("article_level", {})
    llm_b = llm.get("support_sourcing", {})
    llm_c = llm.get("topic_penalties", {})
    nlp_a = nlp.get("article_level", {})
    nlp_b = nlp.get("support_sourcing", {})
    nlp_c = nlp.get("topic_penalties", {})

    nlp_row_scores = _get_row_scores_from_report(nlp)

    return {
        "pdf_path": doc.get("pdf_path", ""),
        "matched_gt_title": doc.get("match", {}).get("gt_title"),
        "llm_total": round(safe_float(llm.get("total_score"), 0.0), 2),
        "nlp_total": round(safe_float(nlp.get("total_score"), 0.0), 2),
        "total_max": round(max(safe_float(llm.get("total_max"), 0.0), safe_float(nlp.get("total_max"), 0.0), 0.0), 2),
        "total_min": round(min(safe_float(llm.get("total_min"), 0.0), safe_float(nlp.get("total_min"), 0.0), 0.0), 2),
        "nlp_row_scores": nlp_row_scores,
        "llm_a_score": round(safe_float(llm_a.get("score"), 0.0), 2),
        "llm_b_score": round(safe_float(llm_b.get("score"), 0.0), 2),
        "llm_c_score": round(safe_float(llm_c.get("score"), 0.0), 2),
        "nlp_a_score": round(safe_float(nlp_a.get("score"), 0.0), 2),
        "nlp_b_score": round(safe_float(nlp_b.get("score"), 0.0), 2),
        "nlp_c_score": round(safe_float(nlp_c.get("score"), 0.0), 2),
        "llm_mae": round(safe_float(gt_cmp.get("mean_abs_error_llm"), 0.0), 3),
        "nlp_mae": round(safe_float(gt_cmp.get("mean_abs_error_nlp"), 0.0), 3),
        "llm_accuracy": round(safe_float(gt_cmp.get("mean_accuracy_llm"), 0.0), 3),
        "nlp_accuracy": round(safe_float(gt_cmp.get("mean_accuracy_nlp"), 0.0), 3),
    }


def print_batch_report(batch: Dict[str, Any]) -> None:
    print("=" * 90)
    print("BULLISH BATCH PIPELINE")
    print("=" * 90)
    print(f"Annotated dir: {batch['annotated_dir']}")
    print(f"GT csv: {batch['gt_csv']} (encoding={batch['gt_csv_encoding']})")
    checks = batch["size_checks"]
    print(
        f"Size checks: pdfs={checks['annotated_pdf_count']}, gt_rows={checks['gt_row_count']}, "
        f"gt_columns={checks['gt_header_columns']}, mapped_rubric_columns={checks['rubric_column_mapping_count']}, "
        f"mapping_ok={checks['mapping_alignment_ok']}"
    )
    print(
        f"Results: total={batch['documents_total']}, matched={batch['documents_matched']}, "
        f"failed={batch['documents_failed']}"
    )
    print()

    summaries = batch.get("article_summaries", [])
    if summaries:
        print("ARTICLE SUMMARIES (row-by-row, all 3 sections)")
        for s in summaries:
            print(f"- {s['pdf_path']}")
            row_scores = s.get("nlp_row_scores", [])
            if row_scores:
                score_str = " / ".join(format_score(x) for x in row_scores)
                print(f"  Score (row-by-row): {score_str}")
            else:
                print(
                    f"  Score (A/B/C/Total): "
                    f"{format_score(s['nlp_a_score'])} / {format_score(s['nlp_b_score'])} / "
                    f"{format_score(s['nlp_c_score'])} / {format_score(s['nlp_total'])}"
                )
            print(f"  Accuracy / MAE (NLP): {format_score(s['nlp_accuracy'])} / {format_score(s['nlp_mae'])}")
        print()

    for doc in batch["documents"]:
        print("-" * 90)
        print(f"PDF: {doc['pdf_path']}")
        if "error" in doc:
            print(f"Error: {doc['error']}")
            continue

        print(f"Extracted characters: {doc.get('extracted_characters', 0)}")
        match = doc.get("match", {})
        print(
            f"Title match: matched={match.get('matched')} score={match.get('score')} "
            f"candidate={match.get('candidate')} gt_title={match.get('gt_title')}"
        )

        scores = doc.get("scores", {})
        if "llm" in scores:
            print_pipeline_report("LLM RUBRIC REPORT", scores["llm"])
            print()
        if "nlp" in scores:
            print_pipeline_report("NLP PROXY RUBRIC REPORT", scores["nlp"])
            print()
        if "comparison" in scores:
            cmp_data = scores["comparison"]
            print("LLM vs NLP:")
            print(
                f"- totals: LLM={cmp_data['llm_total_score']:.2f}, NLP={cmp_data['nlp_total_score']:.2f}, "
                f"delta={cmp_data['delta_total_llm_minus_nlp']:.2f}"
            )
        if "gt_comparison" in doc:
            print_gt_comparison(doc["gt_comparison"])
        print()


def build_comparison(llm_report: Dict[str, Any], nlp_report: Dict[str, Any]) -> Dict[str, Any]:
    llm_tot = safe_float(llm_report.get("total_score"), 0.0)
    nlp_tot = safe_float(nlp_report.get("total_score"), 0.0)
    total_max = min(safe_float(llm_report.get("total_max"), 0.0), safe_float(nlp_report.get("total_max"), 0.0))
    criteria_delta: List[Dict[str, Any]] = []

    for key in SECTION_ORDER:
        llm_section = llm_report.get(key, {})
        nlp_section = nlp_report.get(key, {})
        llm_items = {
            x["name"]: clamp_score_for_criterion(x["name"], x.get("score"))
            for x in llm_section.get("criteria", [])
            if x.get("score") is not None
        }
        nlp_items = {
            x["name"]: clamp_score_for_criterion(x["name"], x.get("score"))
            for x in nlp_section.get("criteria", [])
            if x.get("score") is not None
        }
        for name in llm_items:
            if name in nlp_items:
                delta = round(llm_items[name] - nlp_items[name], 2)
                criteria_delta.append(
                    {
                        "section": SECTION_LABELS.get(key, key),
                        "criterion": name,
                        "llm_score": round(llm_items[name], 2),
                        "nlp_score": round(nlp_items[name], 2),
                        "delta_llm_minus_nlp": delta,
                    }
                )

    return {
        "llm_total_score": round(llm_tot, 2),
        "nlp_total_score": round(nlp_tot, 2),
        "total_max": round(total_max, 2),
        "delta_total_llm_minus_nlp": round(llm_tot - nlp_tot, 2),
        "criterion_deltas": criteria_delta,
    }


def run_scoring_pipelines(
    article_text: str,
    metadata: Dict[str, str],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {}

    if not args.skip_llm:
        api_key = args.openai_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("Missing OpenAI API key. Use --openai-key or run --setup.")
        result["llm"] = run_llm_pipeline(
            article_text=article_text,
            metadata=metadata,
            api_key=api_key,
            model=args.model,
            llm_max_chars=args.llm_max_chars,
        )

    if not args.skip_nlp:
        result["nlp"] = run_nlp_pipeline(article_text=article_text, metadata=metadata)

    if "llm" in result and "nlp" in result:
        result["comparison"] = build_comparison(result["llm"], result["nlp"])

    return result


def run_batch_annotated(args: argparse.Namespace) -> Dict[str, Any]:
    gt_data = load_gt_annotations(args.gt_csv)
    gt_records = gt_data["records"]

    annotated_dir = Path(args.annotated_dir)
    if not annotated_dir.exists() or not annotated_dir.is_dir():
        raise FileNotFoundError(f"Annotated directory not found: {annotated_dir}")

    pdf_paths = sorted(annotated_dir.rglob("*.pdf"))
    if not pdf_paths:
        raise RuntimeError(f"No PDFs found in {annotated_dir}")
    unique_matches = assign_unique_batch_matches(pdf_paths, gt_records)

    compare_columns = gt_data["compare_columns"]
    mapping_alignment_ok = len(compare_columns) > 0
    size_checks = {
        "annotated_pdf_count": len(pdf_paths),
        "gt_row_count": len(gt_records),
        "gt_header_columns": gt_data["header_columns"],
        "rubric_column_mapping_count": len(compare_columns),
        "mapping_alignment_ok": mapping_alignment_ok,
    }

    base_metadata = {
        "publisher": args.publisher,
        "publisher_location": args.publisher_location,
        "published_date": args.published_date,
        "event_date": args.event_date,
        "article_type": args.article_type,
        "url": args.url,
    }

    docs: List[Dict[str, Any]] = []
    matched = 0
    failed = 0

    for pdf_path in pdf_paths:
        item: Dict[str, Any] = {"pdf_path": str(pdf_path)}
        pre_match = unique_matches.get(str(pdf_path), {"record": None, "score": 0.0, "candidate": None})
        pre_record = pre_match["record"] if pre_match["score"] >= args.match_threshold else None
        matched_counted = False
        item["match"] = {
            "score": pre_match["score"],
            "threshold": args.match_threshold,
            "candidate": pre_match["candidate"],
            "matched": pre_record is not None,
            "gt_title": pre_record["title"] if pre_record else None,
        }
        if pre_record is not None:
            matched += 1
            matched_counted = True

        try:
            text = extract_pdf_text(str(pdf_path))
            item["extracted_characters"] = len(text)
            if not text:
                raise RuntimeError("No extractable text found.")

            match = match_gt_record(str(pdf_path), text, gt_records)
            matched_record = pre_record
            if matched_record is None and match["score"] >= args.match_threshold:
                matched_record = match["record"]
                if not matched_counted:
                    matched += 1
                    matched_counted = True
            item["match"] = {
                "score": match["score"],
                "threshold": args.match_threshold,
                "candidate": match["candidate"],
                "matched": matched_record is not None,
                "gt_title": matched_record["title"] if matched_record else None,
            }

            metadata = metadata_from_gt_record(matched_record, base_metadata)
            item["metadata"] = metadata
            item["scores"] = run_scoring_pipelines(text, metadata, args)

            if matched_record is not None:
                item["gt_comparison"] = build_gt_rubric_comparison(
                    item["scores"].get("llm"),
                    item["scores"].get("nlp"),
                    matched_record,
                    compare_columns=compare_columns,
                )
        except Exception as exc:
            failed += 1
            item["error"] = str(exc)

        docs.append(item)

    article_summaries = [build_article_summary(doc) for doc in docs if "error" not in doc]

    return {
        "mode": "batch_annotated",
        "annotated_dir": str(annotated_dir),
        "gt_csv": gt_data["path"],
        "gt_csv_encoding": gt_data["encoding"],
        "size_checks": size_checks,
        "match_threshold": args.match_threshold,
        "documents_total": len(pdf_paths),
        "documents_matched": matched,
        "documents_failed": failed,
        "article_summaries": article_summaries,
        "documents": docs,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract text from a PDF, then run LLM and NLP rubric scoring."
    )
    parser.add_argument("--pdf", type=str, default=None, help="Path to the source PDF file.")
    parser.add_argument(
        "--batch-annotated",
        action="store_true",
        help="Batch process all PDFs in --annotated-dir and compare to --gt-csv rubric columns.",
    )
    parser.add_argument(
        "--annotated-dir",
        type=str,
        default="article pdfs",
        help="Directory containing PDFs for batch mode (recurses into subdirectories).",
    )
    parser.add_argument(
        "--gt-csv",
        type=str,
        default="Article ratings - TEMPLATE RUBRIC.csv",
        help="Ground-truth annotations CSV file.",
    )
    parser.add_argument(
        "--match-threshold",
        type=float,
        default=0.40,
        help="Minimum title-match score (0-1) to accept GT row match.",
    )
    parser.add_argument("--publisher", type=str, default="unknown", help="Publisher/source name.")
    parser.add_argument("--publisher-location", type=str, default="unknown", help="Publisher location.")
    parser.add_argument("--published-date", type=str, default="unknown", help="Publication date.")
    parser.add_argument("--event-date", type=str, default="unknown", help="Event date being discussed.")
    parser.add_argument("--article-type", type=str, default="unknown", help="Article type.")
    parser.add_argument("--url", type=str, default="unknown", help="Article URL.")
    parser.add_argument("--model", type=str, default="gpt-5.2", help="OpenAI model name.")
    parser.add_argument("--llm-max-chars", type=int, default=18000, help="Max chars sent to LLM.")
    parser.add_argument("--openai-key", type=str, default=None, help="OpenAI API key override.")
    parser.add_argument("--skip-llm", action="store_true", help="Skip LLM rubric scoring.")
    parser.add_argument("--skip-nlp", action="store_true", help="Skip NLP rubric scoring.")
    parser.add_argument("--setup", action="store_true", help="Run interactive OpenAI key setup.")
    parser.add_argument("--json", action="store_true", help="Print JSON output.")
    parser.add_argument("--output", type=str, default=None, help="Write output to a file path.")
    parser.add_argument(
        "--compact-output",
        type=str,
        default="nlp_compact_scores.txt",
        help="Write compact per-article score/accuracy lines for batch mode.",
    )
    return parser


def write_output_file(path_str: str, content: str) -> None:
    path = Path(path_str)
    if path.parent and str(path.parent) not in {".", ""}:
        path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def render_batch_text(batch: Dict[str, Any]) -> str:
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        print_batch_report(batch)
    return buffer.getvalue()


def render_batch_compact_scores(batch: Dict[str, Any]) -> str:
    """Output format: Score / score / score.... (row-by-row), then Accuracy / MAE, repeat for all articles."""
    lines: List[str] = []
    lines.append("BULLISH FINAL RUBRIC - ROW-BY-ROW SCORES")
    lines.append("(A: Anchor, Support, Ad penalty | B: Attribution, Single-source, Analyst, Corroboration | C: Precision penalty, Revisitability penalty)")
    lines.append("=" * 90)
    for s in batch.get("article_summaries", []):
        lines.append(s["pdf_path"])
        row_scores = s.get("nlp_row_scores", [])
        if row_scores:
            score_str = " / ".join(format_score(x) for x in row_scores)
            lines.append(f"Score: {score_str}")
        else:
            lines.append(
                f"Score: {format_score(s.get('nlp_a_score'))} / {format_score(s.get('nlp_b_score'))} / "
                f"{format_score(s.get('nlp_c_score'))} / {format_score(s.get('nlp_total'))}"
            )
        lines.append(f"Accuracy / MAE: {format_score(s.get('nlp_accuracy'))} / {format_score(s.get('nlp_mae'))}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_single_text(result: Dict[str, Any]) -> str:
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        print("=" * 90)
        print("BULLISH PDF PIPELINE")
        print("=" * 90)
        print(f"PDF: {result['document']['pdf_path']}")
        print(f"Extracted characters: {result['document']['extracted_characters']}")
        print()

        if "llm" in result:
            print_pipeline_report("LLM RUBRIC REPORT", result["llm"])
            print()
        if "nlp" in result:
            print_pipeline_report("NLP PROXY RUBRIC REPORT", result["nlp"])
            print()
        if "comparison" in result:
            cmp_data = result["comparison"]
            print("=" * 90)
            print("COMPARISON")
            print("=" * 90)
            print(f"LLM total: {cmp_data['llm_total_score']:.2f} / {cmp_data.get('total_max', 18.0):.0f}")
            print(f"NLP total: {cmp_data['nlp_total_score']:.2f} / {cmp_data.get('total_max', 18.0):.0f}")
            print(f"Delta (LLM - NLP): {cmp_data['delta_total_llm_minus_nlp']:.2f}")
            print("Per-criterion deltas:")
            for item in cmp_data["criterion_deltas"]:
                print(
                    f"- [{item['section']}] {item['criterion']}: "
                    f"LLM={item['llm_score']:.2f}, NLP={item['nlp_score']:.2f}, "
                    f"delta={item['delta_llm_minus_nlp']:.2f}"
                )
    return buffer.getvalue()


def main() -> int:
    load_dotenv(ENV_FILE)
    args = build_parser().parse_args()

    if args.setup:
        return setup_config()

    if args.skip_llm and args.skip_nlp:
        print("Nothing to run: both pipelines were skipped.")
        return 1

    if args.batch_annotated:
        try:
            batch = run_batch_annotated(args)
        except Exception as exc:
            print(f"Batch pipeline failed: {exc}")
            return 1

        if args.json:
            payload = json.dumps(batch, ensure_ascii=True, indent=2)
            if args.output:
                write_output_file(args.output, payload + "\n")
                print(f"Wrote output to {args.output}")
            else:
                print(payload)
        else:
            text_report = render_batch_text(batch)
            if args.output:
                write_output_file(args.output, text_report)
                print(f"Wrote output to {args.output}")
            else:
                print(text_report, end="")

        if not args.skip_nlp and args.compact_output:
            compact = render_batch_compact_scores(batch)
            write_output_file(args.compact_output, compact)
            print(f"Wrote compact output to {args.compact_output}")
        return 0

    if not args.pdf:
        print("Input error: provide --pdf for single mode or use --batch-annotated.")
        return 1

    try:
        article_text = extract_pdf_text(args.pdf)
    except Exception as exc:
        print(f"PDF extraction failed: {exc}")
        return 1

    if not article_text:
        print("No extractable text found in PDF.")
        return 1

    metadata = {
        "publisher": args.publisher,
        "publisher_location": args.publisher_location,
        "published_date": args.published_date,
        "event_date": args.event_date,
        "article_type": args.article_type,
        "url": args.url,
    }

    result: Dict[str, Any] = {
        "document": {
            "pdf_path": str(Path(args.pdf)),
            "extracted_characters": len(article_text),
        }
    }

    try:
        result.update(run_scoring_pipelines(article_text=article_text, metadata=metadata, args=args))
    except Exception as exc:
        print(f"Scoring pipeline failed: {exc}")
        return 1

    if args.json:
        payload = json.dumps(result, ensure_ascii=True, indent=2)
        if args.output:
            write_output_file(args.output, payload + "\n")
            print(f"Wrote output to {args.output}")
        else:
            print(payload)
        return 0

    text_report = render_single_text(result)
    if args.output:
        write_output_file(args.output, text_report)
        print(f"Wrote output to {args.output}")
    else:
        print(text_report, end="")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
