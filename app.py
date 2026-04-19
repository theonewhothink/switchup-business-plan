import io
import textwrap
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from pandas_datareader import data as pdr


st.set_page_config(page_title="Market Regime & Crash-Risk Research Machine", layout="wide")


@dataclass
class SeriesMeta:
    field_name: str
    source: str
    source_series: str
    frequency: str
    start_date: str
    transformation: str
    proxy_status: str
    notes: str


@st.cache_data(show_spinner=False)
def fetch_shiller_monthly() -> pd.DataFrame:
    """Fetch Robert Shiller long-run data and return monthly table."""
    url = "https://shillerdata.com/ie_data.xls"
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    raw = pd.read_excel(io.BytesIO(r.content), sheet_name="Data", skiprows=7)
    raw = raw.rename(columns={"Date": "date_code", "P": "price", "D": "dividend", "E": "earnings", "CAPE": "cape"})
    raw = raw[["date_code", "price", "dividend", "earnings", "cape"]].dropna(subset=["date_code"])
    raw = raw[pd.to_numeric(raw["date_code"], errors="coerce").notna()].copy()

    def parse_ym(v: float) -> pd.Timestamp:
        y = int(v)
        m = int(round((v - y) * 100))
        m = min(max(m, 1), 12)
        return pd.Timestamp(year=y, month=m, day=1)

    raw["date"] = raw["date_code"].astype(float).apply(parse_ym)
    raw = raw.drop(columns=["date_code"]).set_index("date").sort_index()
    raw = raw[raw.index >= pd.Timestamp("1928-01-01")]
    return raw


@st.cache_data(show_spinner=False)
def fetch_fred_series(series_id: str, start: str = "1928-01-01") -> pd.Series:
    s = pdr.DataReader(series_id, "fred", start=start)
    return s[series_id]


@st.cache_data(show_spinner=False)
def build_master_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    shiller = fetch_shiller_monthly()

    spx = fetch_fred_series("SP500").resample("MS").mean()
    nasdaq = fetch_fred_series("NASDAQCOM").resample("MS").mean()
    gs10 = fetch_fred_series("GS10")
    baa = fetch_fred_series("BAA")
    hy_oas = fetch_fred_series("BAMLH0A0HYM2")
    vix = fetch_fred_series("VIXCLS")
    yc = fetch_fred_series("T10Y2Y")
    usrec = fetch_fred_series("USREC")

    monthly = pd.DataFrame(index=shiller.index)
    monthly["shiller_price"] = shiller["price"]
    monthly["shiller_cape"] = shiller["cape"]
    monthly["sp500_official"] = spx.reindex(monthly.index)

    overlap = monthly[["shiller_price", "sp500_official"]].dropna()
    scale = overlap["sp500_official"].iloc[0] / overlap["shiller_price"].iloc[0]
    monthly["broad_us_equity_proxy"] = monthly["shiller_price"] * scale
    monthly["broad_us_equity"] = monthly["sp500_official"].combine_first(monthly["broad_us_equity_proxy"])
    monthly["broad_us_equity_is_proxy"] = monthly["sp500_official"].isna()

    monthly["nasdaq_composite"] = nasdaq.reindex(monthly.index)

    credit = pd.concat(
        {
            "gs10": gs10.resample("MS").mean(),
            "baa": baa.resample("MS").mean(),
            "hy_oas": hy_oas.resample("MS").mean(),
            "vix": vix.resample("MS").mean(),
            "yield_curve_10y_2y": yc.resample("MS").mean(),
            "usrec": usrec.resample("MS").max(),
        },
        axis=1,
    ).reindex(monthly.index)

    monthly = monthly.join(credit)
    monthly["credit_spread_proxy_baa_minus_10y"] = monthly["baa"] - monthly["gs10"]
    monthly["credit_spread_system"] = monthly["hy_oas"].combine_first(monthly["credit_spread_proxy_baa_minus_10y"])
    monthly["credit_spread_is_proxy"] = monthly["hy_oas"].isna()

    monthly["broad_drawdown_pct"] = monthly["broad_us_equity"] / monthly["broad_us_equity"].cummax() - 1
    monthly["nasdaq_drawdown_pct"] = monthly["nasdaq_composite"] / monthly["nasdaq_composite"].cummax() - 1
    monthly["broad_12m_return"] = monthly["broad_us_equity"].pct_change(12)
    monthly["nasdaq_12m_return"] = monthly["nasdaq_composite"].pct_change(12)
    monthly["credit_6m_change"] = monthly["credit_spread_system"].diff(6)

    monthly["forward_12m_return"] = monthly["broad_us_equity"].shift(-12) / monthly["broad_us_equity"] - 1
    monthly["forward_12m_max_drawdown"] = (
        monthly["broad_us_equity"].rolling(12, min_periods=1).min().shift(-11) / monthly["broad_us_equity"] - 1
    )
    monthly["crash_event_next_12m"] = (monthly["forward_12m_max_drawdown"] <= -0.2).astype("float")

    monthly["fragility_high"] = (monthly["shiller_cape"] >= monthly["shiller_cape"].quantile(0.85)).astype("float")
    monthly["trigger_credit_widening"] = (monthly["credit_6m_change"] >= 0.8).astype("float")
    monthly["mechanics_trend_break"] = (monthly["broad_drawdown_pct"] <= -0.1).astype("float")

    monthly["composite_hazard_score"] = (
        0.35 * monthly["fragility_high"]
        + 0.35 * monthly["trigger_credit_widening"]
        + 0.30 * monthly["mechanics_trend_break"]
    )

    dictionary = pd.DataFrame(
        [
            SeriesMeta("shiller_cape", "Shiller Data", "CAPE", "Monthly", "1928-01", "As published", "Official", "Long-run valuation anchor"),
            SeriesMeta("broad_us_equity", "FRED + Shiller", "SP500 + Shiller P", "Monthly", "1928-01", "Use SP500; backfill with scaled Shiller price", "Proxy pre-1950", "Proxy is explicit and flagged"),
            SeriesMeta("nasdaq_composite", "FRED", "NASDAQCOM", "Monthly", "1971-02", "Monthly average", "Official", "Missing pre-start by design"),
            SeriesMeta("credit_spread_proxy_baa_minus_10y", "FRED", "BAA - GS10", "Monthly", "1928-01", "Difference", "Proxy", "Long-run corporate stress proxy"),
            SeriesMeta("credit_spread_system", "FRED", "BAMLH0A0HYM2 then proxy", "Monthly", "1928-01", "Prefer HY OAS; fallback to proxy", "Hybrid", "Official modern HY spread, proxy in deep history"),
            SeriesMeta("vix", "FRED", "VIXCLS", "Monthly", "1990-01", "Monthly average", "Official", "Modern tactical stress"),
            SeriesMeta("yield_curve_10y_2y", "FRED", "T10Y2Y", "Monthly", "1976-06", "Monthly average", "Official", "Inversion stress"),
            SeriesMeta("forward_12m_max_drawdown", "Derived", "From broad_us_equity", "Monthly", "1928-01", "Future rolling trough vs current", "Derived", "Outcome variable for event testing"),
        ]
    )

    return monthly, dictionary


def event_study(df: pd.DataFrame, events: dict[str, str], window: int = 24) -> pd.DataFrame:
    rows = []
    for name, d in events.items():
        d = pd.Timestamp(d)
        if d not in df.index:
            continue
        idx = df.index.get_loc(d)
        start = max(0, idx - window)
        end = min(len(df) - 1, idx + window)
        sub = df.iloc[start : end + 1][["broad_us_equity"]].copy()
        base = sub.loc[d, "broad_us_equity"]
        sub["event"] = name
        sub["t"] = np.arange(start - idx, end - idx + 1)
        sub["cum_return_from_event"] = sub["broad_us_equity"] / base - 1
        rows.append(sub[["event", "t", "cum_return_from_event"]])
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


st.title("Market-Regime & Crash-Risk Intelligence Machine")
st.caption(f"Coverage target: January 1928 through latest available date | Generated {date.today().isoformat()}")

with st.expander("Mission Brief", expanded=False):
    st.markdown(
        textwrap.dedent(
            """
            - Build historically honest U.S. market-risk datasets with explicit era separation.
            - No fake continuity: official series are not backfilled silently.
            - Proxies are documented, flagged, and testable.
            - Separate structural fragility, trigger stress, market mechanics, and outcomes.
            """
        )
    )

try:
    master, data_dict = build_master_dataset()
except Exception as e:
    st.error(f"Data ingestion failed: {e}")
    st.stop()

# Era filters
col1, col2 = st.columns([1, 2])
with col1:
    era = st.selectbox("Choose analytical layer", ["Century Core (1928+)", "Nasdaq Era (1971+)", "Modern Tactical (1996+)"])

if era.startswith("Century"):
    view = master[master.index >= "1928-01-01"]
elif era.startswith("Nasdaq"):
    view = master[master.index >= "1971-02-01"]
else:
    view = master[master.index >= "1996-12-01"]

latest = view.dropna(subset=["composite_hazard_score"]).iloc[-1]
regime = "ELEVATED" if latest["composite_hazard_score"] >= 0.66 else "WATCH" if latest["composite_hazard_score"] >= 0.33 else "CALM"

with col2:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current Regime", regime)
    c2.metric("Hazard Score", f"{latest['composite_hazard_score']:.2f}")
    c3.metric("Broad Drawdown", f"{latest['broad_drawdown_pct']:.1%}")
    c4.metric("Credit Spread", f"{latest['credit_spread_system']:.2f}")

st.subheader("Pillar Dashboard")
fig = go.Figure()
fig.add_trace(go.Scatter(x=view.index, y=view["broad_us_equity"], name="Broad US Equity", yaxis="y1"))
fig.add_trace(go.Scatter(x=view.index, y=view["nasdaq_composite"], name="Nasdaq Composite", yaxis="y1"))
fig.add_trace(go.Scatter(x=view.index, y=view["credit_spread_system"], name="Credit Spread", yaxis="y2"))
fig.update_layout(
    hovermode="x unified",
    yaxis=dict(title="Index Level", side="left"),
    yaxis2=dict(title="Spread (%)", overlaying="y", side="right"),
    legend=dict(orientation="h", y=1.05, x=0),
    height=500,
)
st.plotly_chart(fig, use_container_width=True)

left, right = st.columns(2)
with left:
    st.subheader("Fragility vs Outcome")
    sample = view[["shiller_cape", "forward_12m_return", "crash_event_next_12m"]].dropna()
    fig_sc = px.scatter(
        sample,
        x="shiller_cape",
        y="forward_12m_return",
        color="crash_event_next_12m",
        color_continuous_scale="RdYlBu_r",
        labels={"crash_event_next_12m": "Crash next 12m"},
    )
    st.plotly_chart(fig_sc, use_container_width=True)

with right:
    st.subheader("Hazard Score Timeline")
    fig_h = px.area(view, x=view.index, y="composite_hazard_score", range_y=[0, 1])
    fig_h.add_hline(y=0.66, line_dash="dash", line_color="red")
    fig_h.add_hline(y=0.33, line_dash="dot", line_color="orange")
    st.plotly_chart(fig_h, use_container_width=True)

st.subheader("Event Study: Major Breaks")
events = {
    "1929 Crash": "1929-10-01",
    "1973 Bear": "1973-10-01",
    "Dot-com Bust": "2000-03-01",
    "GFC": "2008-09-01",
    "COVID Shock": "2020-03-01",
}
ev = event_study(master, events)
if not ev.empty:
    st.plotly_chart(px.line(ev, x="t", y="cum_return_from_event", color="event", labels={"t": "Months from event"}), use_container_width=True)

st.subheader("Data Integrity & Proxy Flags")
flags = pd.DataFrame(
    {
        "proxy_broad_equity_months": [int(master["broad_us_equity_is_proxy"].sum())],
        "proxy_credit_months": [int(master["credit_spread_is_proxy"].sum())],
        "nasdaq_available_months": [int(master["nasdaq_composite"].notna().sum())],
        "total_months": [len(master)],
    }
)
st.dataframe(flags, use_container_width=True)

st.subheader("Data Dictionary")
st.dataframe(data_dict, use_container_width=True)

st.subheader("Latest Rows")
st.dataframe(view.tail(24), use_container_width=True)

st.markdown("---")
st.markdown(
    "**Research discipline note:** This app avoids fabricating history. Missing official history remains missing unless a clearly tagged proxy is used."
)
