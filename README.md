# Shelf Signal

A retail intelligence tracker for graphics cards. It keeps online and in-store retail
audits in one place: pricing, promotions, sponsored placements, shelf position, demo
units and staff knowledge, across retailers. It gives a written recap in one click,
and you can ask it questions in plain English.

**Live demo:** _add your Streamlit link here_
**Built by:** Sara Abia ([saraabia.github.io](https://saraabia.github.io))

Independent portfolio project. Not affiliated with NVIDIA or any retailer.

## What it does

| Tab | What you get |
|---|---|
| Overview | Lowest observed price per GPU by brand, promotion mix, biggest markdowns, market signals |
| Audit log | Every row with a link to the page it came from, plus CSV export |
| AI recap | One-click write-ups from three templates: weekly exec recap, competitor watch, Back-to-School readiness |
| Ask the data | Plain-English questions answered from retrieved records, with record IDs cited |
| Log a store visit | Form for in-store audits: shelf position, demo unit, staff knowledge, competitor promos, photo |

## How it works

1. **Data.** One row per audit observation (`data/audits.csv`) plus market news (`data/market_signals.csv`).
2. **Numbers.** pandas computes every figure (lowest prices, markdowns, promo mix, sponsored slots), so the model never does arithmetic.
3. **Retrieval (RAG).** Each row becomes a short document in a TF-IDF index (scikit-learn). A question pulls the closest records, and only those go to the model.
4. **Generation.** The Claude API writes the recap or answer from those records and cites record IDs like `[A12]`.
5. **Guardrails.** API key in Streamlit secrets, cached answers, and a per-session call limit.

Stack: Python, Streamlit, pandas, scikit-learn, Altair, Claude API.

## Data notes

- Seed rows (A01 to A29) were captured from public Best Buy, Newegg and Micro Center pages on Dec 4, 2026.
- Some pages did not load prices for automated capture. Those rows keep the placement and promotion details and leave the price blank.
- `verified = No` means the row has not been checked in a browser yet. Flip it to `Yes` once checked.
- In-store rows come from the store visit form and are marked `verified = Yes`.

## Run it locally

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY="sk-ant-..."   # optional: the app runs without it, AI tabs show matched records only
streamlit run app.py
```

## Deploy on Streamlit Community Cloud (free)

1. Create an API key in the Anthropic Console and set a low monthly spend limit.
2. Create a new public GitHub repo called `shelf-signal` and upload `app.py`, `rag.py`, `llm.py`, `requirements.txt`, `README.md` and the `data` folder.
3. Go to share.streamlit.io, sign in with GitHub, and create a new app from the repo. The main file is `app.py`.
4. Before deploying, open Advanced settings and paste this into Secrets:

   ```toml
   ANTHROPIC_API_KEY = "sk-ant-..."
   # optional: ANTHROPIC_MODEL = "claude-haiku-5-5"
   ```

5. Deploy, then click Generate recap to check the AI features are on.

## Adding your own audits

- **In store:** use the Log a store visit tab, then download the CSV from the Audit log tab and replace `data/audits.csv` in the repo so the rows stay.
- **In bulk:** upload a CSV with the same columns from the sidebar.
