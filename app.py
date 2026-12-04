"""Shelf Signal: a retail intelligence tracker for GPU shelves, online and in store.

Run locally:  streamlit run app.py
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import llm
from rag import Retriever, row_to_text, signal_to_text

st.set_page_config(page_title="Shelf Signal | GPU retail intelligence", page_icon="🛒", layout="wide")

DATA_DIR = Path(__file__).parent / "data"
BRAND_ORDER = ["NVIDIA", "AMD", "Intel"]
BRAND_COLORS = ["#257de0", "#f47230", "#00b894"]  # validated categorical slots 1-3
NO_PROMO = {"None seen", "Unclear", ""}
MAX_CALLS_PER_SESSION = 12
IN_STORE_COLS = ["shelf_position", "demo_unit", "staff_knowledge", "competitor_promo", "photo_file"]

TEMPLATES = {
    "Weekly exec recap": (
        "Write a weekly retail recap for the Retail Marketing Director. Sections: "
        "Headline (one sentence), Pricing, Promotions and placement, Competitor watch, "
        "Data gaps, Recommended actions (three, each tied to a record). Under 250 words."
    ),
    "Competitor watch": (
        "Write a competitor watch note comparing NVIDIA partner listings with AMD and Intel "
        "listings. Sections: Where competitors are pushing (promo types, price points), "
        "Where NVIDIA partners are pushing, Gaps to close, What to check next week. Under 220 words."
    ),
    "Back-to-School readiness": (
        "Write a Back-to-School readiness check for students shopping for a PC upgrade. "
        "Focus on cards under $600. Sections: What a student sees today (price points, "
        "promotions, visibility), Risks for the campaign, Three fixes to brief retail "
        "partners on. Under 220 words."
    ),
}

EXAMPLE_QUESTIONS = [
    "Which RTX 5070 listings had a promotion, and what kind?",
    "Where are competitors using bundles or gift cards?",
    "Which products won the sponsored search slots?",
    "Why are RTX 5070 Ti prices so high right now?",
]


# ---------- data ----------
@st.cache_data
def load_seed() -> tuple[pd.DataFrame, pd.DataFrame]:
    audits = pd.read_csv(DATA_DIR / "audits.csv", dtype=str).fillna("")
    signals = pd.read_csv(DATA_DIR / "market_signals.csv", dtype=str).fillna("")
    return audits, signals


def init_state() -> None:
    st.session_state.setdefault("new_rows", [])
    st.session_state.setdefault("photos", {})
    st.session_state.setdefault("llm_calls", 0)
    st.session_state.setdefault("q", "")


def build_frame(seed: pd.DataFrame, imported: pd.DataFrame | None) -> pd.DataFrame:
    frames = [seed, pd.DataFrame(st.session_state.new_rows, dtype=str)]
    if imported is not None:
        frames.append(imported)
    df = pd.concat(frames, ignore_index=True)
    for col in IN_STORE_COLS:
        if col not in df.columns:
            df[col] = ""
    df = df.fillna("")
    df["price"] = pd.to_numeric(df["price_usd"], errors="coerce")
    df["prev"] = pd.to_numeric(df["prev_price_usd"], errors="coerce")
    df["discount_pct"] = ((df["prev"] - df["price"]) / df["prev"] * 100).round(1)
    df["has_promo"] = ~df["promo_type"].isin(NO_PROMO)
    return df


def compute_stats(f: pd.DataFrame) -> dict:
    """pandas does the math so the LLM only writes the words."""
    stats: dict = {
        "listings_in_view": int(len(f)),
        "by_retailer": f["retailer"].value_counts().to_dict(),
        "by_channel": f["channel"].value_counts().to_dict(),
        "listings_with_visible_promo_by_brand": {
            b: f"{int(g['has_promo'].sum())} of {len(g)}" for b, g in f.groupby("brand")
        },
        "promo_types_by_brand": {
            b: g.loc[g["has_promo"], "promo_type"].value_counts().to_dict() for b, g in f.groupby("brand")
        },
    }
    priced = f.dropna(subset=["price"])
    low = priced.loc[priced.groupby("gpu_model")["price"].idxmin()].sort_values("price")
    stats["lowest_price_by_model"] = [
        f"[{r.id}] {r.gpu_model} ({r.brand}) lowest ${r.price:,.2f} at {r.retailer}" for r in low.itertuples()
    ]
    marked = f.dropna(subset=["discount_pct"]).sort_values("discount_pct", ascending=False)
    stats["markdowns"] = [
        f"[{r.id}] {r.product_name} at {r.retailer}: {r.discount_pct}% off (${r.prev:,.2f} to ${r.price:,.2f})"
        for r in marked.itertuples()
    ]
    stats["sponsored_slots"] = [
        f"[{r.id}] {r.retailer} {r.page_or_store}: {r.product_name}" for r in f[f["sponsored"] == "Yes"].itertuples()
    ]
    stats["rows_missing_price"] = int(f["price"].isna().sum())
    stats["rows_not_yet_verified"] = int((f["verified"] != "Yes").sum())
    return stats


def can_call() -> bool:
    return st.session_state.llm_calls < MAX_CALLS_PER_SESSION


def call_llm(system: str, user: str, max_tokens: int = 900) -> str:
    st.session_state.llm_calls += 1
    return llm.complete(system, user, llm.model_name(), max_tokens)


# ---------- layout ----------
init_state()
seed, signals = load_seed()

with st.sidebar:
    st.header("Filters")
    imported_file = st.file_uploader("Add rows from an audit CSV", type="csv")
    imported = pd.read_csv(imported_file, dtype=str).fillna("") if imported_file else None
    df = build_frame(seed, imported)

    def pick(label: str, col: str) -> list[str]:
        options = sorted(v for v in df[col].unique() if v)
        return st.multiselect(label, options, placeholder="All")

    channels = pick("Channel", "channel")
    retailers = pick("Retailer", "retailer")
    brands = pick("Brand", "brand")
    models = pick("GPU", "gpu_model")
    promos = pick("Promotion type", "promo_type")
    verified_only = st.toggle("Verified rows only", value=False)

    st.divider()
    if llm.is_ready():
        st.success(f"AI features on ({llm.model_name()})", icon="✅")
    else:
        st.info("AI features are off. Add ANTHROPIC_API_KEY to Streamlit secrets to turn them on.", icon="🔑")
    st.caption(f"AI calls this session: {st.session_state.llm_calls} of {MAX_CALLS_PER_SESSION}")

mask = pd.Series(True, index=df.index)
for col, chosen in [("channel", channels), ("retailer", retailers), ("brand", brands),
                    ("gpu_model", models), ("promo_type", promos)]:
    if chosen:  # an empty selection means "all"
        mask &= df[col].isin(chosen)
f = df[mask]
if verified_only:
    f = f[f["verified"] == "Yes"]

st.title("Shelf Signal")
st.markdown(
    "A retail intelligence tracker for graphics cards: what shoppers see on shelves and "
    "product pages, which promotions are running, and where competitors are pushing."
)
st.caption(
    "Built by Sara Abia · Seed data captured from public retailer pages on Dec 4, 2026 · "
    "Independent portfolio project, not affiliated with NVIDIA or any retailer."
)

tab_overview, tab_log, tab_recap, tab_ask, tab_visit, tab_how = st.tabs(
    ["Overview", "Audit log", "AI recap", "Ask the data", "Log a store visit", "How it works"]
)

# ---------- overview ----------
with tab_overview:
    if f.empty:
        st.warning("No rows match these filters.")
    else:
        nv = f[f["brand"] == "NVIDIA"]
        comp = f[f["brand"] != "NVIDIA"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Listings in view", len(f))
        k2.metric("Retailers", f["retailer"].nunique())
        k3.metric("NVIDIA listings with a promo", f"{int(nv['has_promo'].sum())} of {len(nv)}")
        k4.metric("Competitor listings with a promo", f"{int(comp['has_promo'].sum())} of {len(comp)}")

        st.subheader("Lowest observed price by GPU")
        hide_flagship = st.toggle("Hide cards over $3,000 so the rest stay readable", value=True)
        priced = f.dropna(subset=["price"])
        hidden = priced[priced["price"] >= 3000]["gpu_model"].unique().tolist()
        chart_src = priced[priced["price"] < 3000] if hide_flagship else priced
        if chart_src.empty:
            st.info("No priced rows in view.")
        else:
            low = (
                chart_src.groupby(["gpu_model", "brand"], as_index=False)
                .agg(price=("price", "min"), listings=("id", "count"),
                     retailers=("retailer", lambda s: ", ".join(sorted(set(s)))))
            )
            low["label"] = low["price"].map(lambda v: f"${v:,.0f}")
            base = alt.Chart(low).encode(
                y=alt.Y("gpu_model:N", sort=low.sort_values("price")["gpu_model"].tolist(), title=None),
                x=alt.X("price:Q", title="Lowest observed price (USD)",
                        axis=alt.Axis(format="$,.0f", gridOpacity=0.35)),
            )
            bars = base.mark_bar(cornerRadiusEnd=4, size=14).encode(
                color=alt.Color("brand:N", scale=alt.Scale(domain=BRAND_ORDER, range=BRAND_COLORS),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=[
                    alt.Tooltip("gpu_model:N", title="GPU"),
                    alt.Tooltip("brand:N", title="Brand"),
                    alt.Tooltip("price:Q", title="Lowest price", format="$,.2f"),
                    alt.Tooltip("listings:Q", title="Priced listings"),
                    alt.Tooltip("retailers:N", title="Retailers"),
                ],
            )
            labels = base.mark_text(align="left", dx=6).encode(text="label:N")
            st.altair_chart((bars + labels).properties(height=max(180, 34 * len(low))),
                            width="stretch", theme="streamlit")
            note = f"Based on {len(chart_src)} listings with a captured price."
            if hide_flagship and hidden:
                note += f" Hidden: {', '.join(hidden)}."
            st.caption(note)

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Promotion mix")
            mix = pd.crosstab(f["promo_type"], f["brand"]).reindex(
                columns=[b for b in BRAND_ORDER if b in f["brand"].unique()])
            st.dataframe(mix, width="stretch")
        with c2:
            st.subheader("Biggest markdowns")
            md = f.dropna(subset=["discount_pct"]).sort_values("discount_pct", ascending=False)
            st.dataframe(
                md[["id", "retailer", "product_name", "price", "prev", "discount_pct"]].head(8),
                hide_index=True, width="stretch",
                column_config={
                    "id": "ID", "retailer": "Retailer", "product_name": "Product",
                    "price": st.column_config.NumberColumn("Now", format="$%.2f"),
                    "prev": st.column_config.NumberColumn("Was", format="$%.2f"),
                    "discount_pct": st.column_config.NumberColumn("Off", format="%.1f%%"),
                },
            )

        st.subheader("Market signals")
        st.dataframe(signals, hide_index=True, width="stretch",
                     column_config={"url": st.column_config.LinkColumn("Source", display_text="open"),
                                    "id": "ID", "date_published": "Published", "source": "Outlet",
                                    "summary": "What it says"})

# ---------- audit log ----------
with tab_log:
    st.markdown(f"**{len(f)} rows** match the filters. Every row links to the page it came from.")
    show_cols = ["id", "date_observed", "channel", "retailer", "placement", "brand", "gpu_model",
                 "product_name", "price", "prev", "promo_type", "promo_detail", "sponsored",
                 "shelf_position", "demo_unit", "staff_knowledge", "notes", "verified", "source_url"]
    st.dataframe(
        f[show_cols], hide_index=True, width="stretch", height=520,
        column_config={
            "id": "ID", "date_observed": "Date", "channel": "Channel", "retailer": "Retailer",
            "placement": "Placement", "brand": "Brand", "gpu_model": "GPU", "product_name": "Product",
            "price": st.column_config.NumberColumn("Price", format="$%.2f"),
            "prev": st.column_config.NumberColumn("Was", format="$%.2f"),
            "promo_type": "Promotion", "promo_detail": "Promo detail", "sponsored": "Sponsored",
            "shelf_position": "Shelf", "demo_unit": "Demo unit", "staff_knowledge": "Staff",
            "notes": "Notes", "verified": "Verified",
            "source_url": st.column_config.LinkColumn("Source", display_text="open"),
        },
    )
    export = df.drop(columns=["price", "prev", "discount_pct", "has_promo"])
    st.download_button("Download all rows as CSV", export.to_csv(index=False).encode(),
                       file_name=f"shelf_signal_{dt.date.today()}.csv", mime="text/csv")

# ---------- recap ----------
with tab_recap:
    st.markdown("Pick a template and get a recap of the rows in view. "
                "The numbers come from pandas; the AI only writes them up.")
    template = st.radio("Template", list(TEMPLATES), horizontal=True)
    stats = compute_stats(f) if not f.empty else {}
    with st.expander("Numbers the recap is built on"):
        st.json(stats)
    if st.button("Generate recap", type="primary", disabled=f.empty):
        if not llm.is_ready():
            st.info("Add an API key to generate the write-up. The numbers above are still live.")
        elif not can_call():
            st.warning("This session has used its AI calls. Refresh the page to start a new session.")
        else:
            rows_text = "\n".join(f"[{r['id']}] {row_to_text(r)}" for _, r in f.iterrows())
            sig_text = "\n".join(f"[{r['id']}] {signal_to_text(r)}" for _, r in signals.iterrows())
            user = (
                f"TEMPLATE: {template}\n{TEMPLATES[template]}\n\n"
                f"COMPUTED STATS (trust these numbers):\n{json.dumps(stats, indent=1)}\n\n"
                f"AUDIT RECORDS:\n{rows_text}\n\nMARKET SIGNALS:\n{sig_text}"
            )
            with st.spinner("Writing the recap..."):
                try:
                    st.session_state.last_recap = (template, call_llm(llm.SYSTEM_BASE, user))
                except Exception as e:  # show API errors plainly
                    st.error(f"The API call failed: {e}")
    if st.session_state.get("last_recap"):
        shown_template, text = st.session_state.last_recap
        with st.container(border=True):
            st.caption(f"{shown_template} · rows in view when generated")
            st.markdown(text)

# ---------- ask ----------
with tab_ask:
    st.markdown("Ask a question in plain English. The app first finds the most relevant "
                "records (retrieval), then the AI answers using only those records.")

    def ask(q: str | None = None) -> None:
        if q is not None:
            st.session_state.q = q
        st.session_state.ask_now = True

    ex_cols = st.columns(2)
    for i, q in enumerate(EXAMPLE_QUESTIONS):
        ex_cols[i % 2].button(q, on_click=ask, args=(q,), width="stretch")
    with st.form("ask_form", border=False):
        question = st.text_input("Your question", key="q")
        k = st.slider("Records to retrieve", 3, 12, 6)
        if st.form_submit_button("Ask", type="primary"):
            st.session_state.ask_now = True

    if st.session_state.pop("ask_now", False) and st.session_state.q:
        question = st.session_state.q
        docs = [(r["id"], row_to_text(r)) for _, r in f.iterrows()]
        docs += [(r["id"], signal_to_text(r)) for _, r in signals.iterrows()]
        hits = Retriever(docs).search(question, k=k) if docs else []
        answer, note = "", ""
        if not hits:
            note = "No matching records. Try different words or widen the filters."
        elif not llm.is_ready():
            note = "AI answers are off. Here are the records the question matched."
        elif not can_call():
            note = "This session has used its AI calls. The matching records are below."
        else:
            context = "\n".join(f"[{h['id']}] {h['text']}" for h in hits)
            user = (f"QUESTION: {question}\n\nRECORDS:\n{context}\n\n"
                    "Answer in under 150 words. Cite record IDs. If the records do not "
                    "answer the question, say what is missing.")
            with st.spinner("Answering..."):
                try:
                    answer = call_llm(llm.SYSTEM_BASE, user, max_tokens=500)
                except Exception as e:
                    note = f"The API call failed: {e}"
        st.session_state.last_answer = {"q": question, "hits": hits, "answer": answer, "note": note}

    last = st.session_state.get("last_answer")
    if last:
        with st.container(border=True):
            st.markdown(f"**Q: {last['q']}**")
            if last["answer"]:
                st.markdown(last["answer"])
            if last["note"]:
                st.info(last["note"])
        if last["hits"]:
            st.markdown("**Records used**")
            st.dataframe(
                pd.DataFrame(last["hits"])[["id", "score", "text"]],
                hide_index=True, width="stretch",
                column_config={"id": "ID", "score": st.column_config.NumberColumn("Match", format="%.2f"),
                               "text": st.column_config.TextColumn("Record", width="large")},
            )

# ---------- store visit ----------
with tab_visit:
    st.markdown("Log what you see in a store. New rows join the data right away. "
                "Download the CSV from the Audit log tab to keep them.")
    with st.form("visit", clear_on_submit=True):
        c1, c2, c3 = st.columns(3)
        visit_date = c1.date_input("Date", value=dt.date.today())
        retailer = c2.text_input("Retailer", placeholder="Best Buy")
        store = c3.text_input("Store", placeholder="Best Buy, Santa Clara")
        c4, c5, c6 = st.columns(3)
        brand = c4.selectbox("Brand", BRAND_ORDER)
        gpu = c5.text_input("GPU", placeholder="RTX 5070")
        product = c6.text_input("Product name", placeholder="MSI GeForce RTX 5070 12G GAMING TRIO OC")
        c7, c8, c9 = st.columns(3)
        price = c7.number_input("Shelf price (USD)", min_value=0.0, step=1.0, value=0.0)
        prev = c8.number_input("Was price, if shown", min_value=0.0, step=1.0, value=0.0)
        promo = c9.selectbox("Promotion", ["None seen", "Price cut", "Gift card", "Game bundle",
                                           "Bundle only", "Open box", "Other"])
        c10, c11, c12 = st.columns(3)
        shelf = c10.selectbox("Shelf position", ["Main aisle shelf", "End cap", "Locked case",
                                                 "Behind counter", "Demo station", "Not on shelf"])
        demo = c11.selectbox("Demo unit", ["Running", "Present but off", "None"])
        staff = c12.selectbox("Staff knowledge", ["Explained it well", "Basic", "Could not explain", "Did not ask"])
        competitor = st.text_input("Competitor promotion nearby", placeholder="AMD RX 9070 XT with free game")
        notes = st.text_area("Notes", placeholder="What would a shopper notice first?")
        photo = st.file_uploader("Photo", type=["jpg", "jpeg", "png"])
        submitted = st.form_submit_button("Add to audit", type="primary")
    if submitted:
        new_id = f"S{len(st.session_state.new_rows) + 1:02d}"
        if photo is not None:
            st.session_state.photos[new_id] = photo.getvalue()
        st.session_state.new_rows.append({
            "id": new_id, "date_observed": str(visit_date), "channel": "In-store",
            "retailer": retailer, "page_or_store": store, "placement": shelf, "brand": brand,
            "board_partner": product.split(" ")[0] if product else "", "gpu_model": gpu,
            "product_name": product, "vram_gb": "", "price_usd": str(price or ""),
            "prev_price_usd": str(prev or ""), "promo_type": promo, "promo_detail": "",
            "sponsored": "No", "review_count": "", "stock_note": "", "notes": notes,
            "source_url": "", "observed_by": "Store visit", "verified": "Yes",
            "shelf_position": shelf, "demo_unit": demo, "staff_knowledge": staff,
            "competitor_promo": competitor, "photo_file": photo.name if photo else "",
        })
        st.success(f"Added {new_id}.")
        st.rerun()
    if st.session_state.new_rows:
        st.markdown("**Visits logged this session**")
        for row in st.session_state.new_rows:
            with st.container(border=True):
                st.markdown(f"**{row['id']}** · {row['page_or_store']} · {row['product_name']} · "
                            f"{row['shelf_position']} · demo {row['demo_unit'].lower()}")
                if row["id"] in st.session_state.photos:
                    st.image(st.session_state.photos[row["id"]], width=240)

# ---------- how it works ----------
with tab_how:
    st.markdown(
        """
**What it does.** Shelf Signal keeps online and in-store retail audits in one place,
so a retail marketing team can see pricing, promotions and placement across retailers
and get a written recap in one click.

**How it is built**
1. **Data.** Each audit is one row: retailer, page or store, placement, product, price,
   was-price, promotion, sponsored slot, shelf position, demo unit, staff knowledge,
   notes and a source link. Online rows come from public retailer pages; in-store rows
   come from the store visit form.
2. **Numbers.** pandas computes the stats (lowest price per GPU, markdowns, promotion
   mix, sponsored slots) so the AI never does arithmetic.
3. **Retrieval (RAG).** Every row and market signal becomes a short document in a
   TF-IDF index (scikit-learn). A question pulls the closest records, and only those
   go to the model.
4. **Generation.** The Claude API writes the recap or answer from those records and
   cites record IDs, so every claim can be traced back to a row.
5. **Guardrails.** The API key lives in secrets, answers are cached, and each session
   has a call limit.

**Stack:** Python, Streamlit, pandas, scikit-learn, Altair, Claude API.
"""
    )
