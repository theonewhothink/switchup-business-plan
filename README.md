# Market-Regime & Crash-Risk Intelligence Machine

Interactive Streamlit research app that builds a historically explicit U.S. market-risk framework from **1928 to latest available data**.

## What it does

- Builds a monthly master dataset with three pillars:
  - Broad U.S. equities (official + proxy with explicit flag)
  - Nasdaq / growth-risk equities (official start preserved)
  - Credit stress (modern HY OAS + long-run proxy)
- Separates analysis into three layers:
  - Century Core (1928+)
  - Nasdaq Era (1971+)
  - Modern Tactical (1996+)
- Produces interactive visuals:
  - Multi-axis pillar chart
  - Fragility vs forward outcome scatter
  - Hazard timeline
  - Event studies for major break windows
- Includes a full data dictionary and proxy integrity flags.

## Data sources used in code

- Robert Shiller long-run data (`P`, `CAPE`)
- FRED series including: `SP500`, `NASDAQCOM`, `BAA`, `GS10`, `BAMLH0A0HYM2`, `VIXCLS`, `T10Y2Y`, `USREC`

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Integrity constraints implemented

- No fake pre-start Nasdaq history.
- No hidden substitution of official vs proxy series.
- Explicit proxy flags for broad equity pre-official era and credit pre-HY era.
- Outcome fields are derived with forward windows and clearly labeled.
