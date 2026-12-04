"""Retrieval for Shelf Signal.

Each audit row and market signal becomes a short text document. A TF-IDF index
finds the documents closest to a question, and only those go to the LLM. That
keeps answers tied to real records and keeps each API call small.
"""

from __future__ import annotations

import re

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def _money(value) -> str:
    try:
        return f"${float(value):,.2f}"
    except (TypeError, ValueError):
        return ""


def row_to_text(r: pd.Series) -> str:
    """Turn one audit row into a sentence-like document the retriever can match."""
    parts = [
        f"{r.get('channel', '')} audit at {r.get('retailer', '')}, {r.get('page_or_store', '')}, placement: {r.get('placement', '')}.",
        f"{r.get('brand', '')} {r.get('gpu_model', '')} ({r.get('vram_gb', '')}GB) by {r.get('board_partner', '')}: {r.get('product_name', '')}.",
    ]
    if r.get("brand") and r.get("brand") != "NVIDIA":
        parts.append("Competitor brand listing.")
    else:
        parts.append("NVIDIA partner card.")
    price, prev = _money(r.get("price_usd")), _money(r.get("prev_price_usd"))
    if price and prev:
        parts.append(f"Price {price}, was {prev}, on sale, discounted, markdown.")
    elif price:
        parts.append(f"Price {price}.")
    else:
        parts.append("Price not captured.")
    promo = r.get("promo_type", "")
    if promo and promo not in ("None seen", "Unclear"):
        parts.append(f"Promotion: {promo}. {r.get('promo_detail', '')}")
    else:
        parts.append(f"No offer seen. {r.get('promo_detail', '')}")
    if r.get("sponsored") == "Yes":
        parts.append("Sponsored ad placement, paid search slot.")
    for col, label in [
        ("review_count", "Reviews"),
        ("stock_note", "Stock"),
        ("shelf_position", "Shelf position"),
        ("demo_unit", "Demo unit"),
        ("staff_knowledge", "Staff knowledge"),
        ("competitor_promo", "Competitor promotion nearby"),
        ("notes", "Notes"),
    ]:
        val = r.get(col, "")
        if isinstance(val, str) and val.strip():
            parts.append(f"{label}: {val}.")
    parts.append(f"Observed {r.get('date_observed', '')}.")
    return " ".join(p for p in parts if p).replace("..", ".")


def signal_to_text(r: pd.Series) -> str:
    return f"Market signal from {r['source']} ({r['date_published']}): {r['summary']}"


def _tokens(text: str) -> list[str]:
    """Lowercase words with a light plural fold, so "competitors" matches "competitor"."""
    out = []
    for tok in re.findall(r"[\w$]+", text.lower()):
        if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        out.append(tok)
    return out


class Retriever:
    def __init__(self, docs: list[tuple[str, str]]):
        self.ids = [d[0] for d in docs]
        self.texts = [d[1] for d in docs]
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), sublinear_tf=True, stop_words=list(ENGLISH_STOP_WORDS),
            tokenizer=_tokens, token_pattern=None, lowercase=False,
        )
        self.matrix = self.vectorizer.fit_transform(self.texts)

    def search(self, query: str, k: int = 6) -> list[dict]:
        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix).ravel()
        order = scores.argsort()[::-1][:k]
        return [
            {"id": self.ids[i], "text": self.texts[i], "score": round(float(scores[i]), 3)}
            for i in order
            if scores[i] > 0
        ]
