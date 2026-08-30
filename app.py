"""
app.py

HeatImpact AI - Streamlit demo.

Deploy via Streamlit Community Cloud (share.streamlit.io), connected to
this GitHub repo. Requires requirements.txt in the repo root.

Run locally with: streamlit run app.py
"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title="HeatImpact AI", page_icon="🌡️", layout="wide")


@st.cache_data
def load_data(path):
    df = pd.read_csv(path)

    required_cols = {"zone", "day", "pickup_count", "temp_mean_c"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required column(s): {', '.join(sorted(missing))}. "
            f"Expected columns: zone, day, pickup_count, temp_mean_c."
        )

    df["day"] = pd.to_datetime(df["day"], errors="coerce")
    if df["day"].isna().any():
        raise ValueError("Some 'day' values couldn't be parsed as dates. Expected format: YYYY-MM-DD.")

    # pickup_count must be strictly positive - log(0) or log(negative) breaks
    # the regression silently (produces inf, not a clean error), so we filter
    # rather than let that happen.
    n_before = len(df)
    df = df[df["pickup_count"] > 0].copy()
    n_dropped = n_before - len(df)
    if n_dropped > 0:
        st.warning(
            f"Dropped {n_dropped} row(s) with pickup_count <= 0 "
            f"(can't take a log of zero or negative values)."
        )

    if len(df) < 10:
        raise ValueError(
            f"Only {len(df)} valid row(s) remain after cleaning - need at least "
            f"10 to fit a meaningful model. Please check your data."
        )

    df["day_of_week"] = df["day"].dt.day_name()
    df["log_outcome"] = np.log(df["pickup_count"])
    return df


@st.cache_data
def fit_baseline(df):
    return smf.ols("log_outcome ~ temp_mean_c + C(zone) + C(day_of_week)", data=df).fit()


@st.cache_data
def scan_threshold(df, lo=None, hi=None, step=0.5):
    if lo is None:
        lo = np.floor(df["temp_mean_c"].quantile(0.1))
    if hi is None:
        hi = np.ceil(df["temp_mean_c"].quantile(0.9))
    candidates = np.arange(lo, hi, step)

    results = []
    for t in candidates:
        d = df.copy()
        d["temp_centered"] = d["temp_mean_c"] - t
        d["above"] = (d["temp_mean_c"] > t).astype(int)
        d["interact"] = d["temp_centered"] * d["above"]
        m = smf.ols(
            "log_outcome ~ temp_centered + interact + C(zone) + C(day_of_week)",
            data=d,
        ).fit()
        results.append({
            "threshold": t, "aic": m.aic,
            "slope_below": m.params["temp_centered"],
            "slope_above": m.params["temp_centered"] + m.params["interact"],
            "break_pvalue": m.pvalues["interact"],
        })
    results_df = pd.DataFrame(results).sort_values("aic").reset_index(drop=True)
    return results_df


def build_chart(df, best_threshold):
    base = smf.ols("log_outcome ~ C(zone) + C(day_of_week)", data=df).fit()
    df = df.copy()
    df["residual"] = base.resid

    t = best_threshold
    d = df.copy()
    d["temp_centered"] = d["temp_mean_c"] - t
    d["above"] = (d["temp_mean_c"] > t).astype(int)
    d["interact"] = d["temp_centered"] * d["above"]
    piecewise = smf.ols("residual ~ temp_centered + interact", data=d).fit()
    b0 = piecewise.params["Intercept"]
    b1 = piecewise.params["temp_centered"]
    b2 = piecewise.params["interact"]

    t_min, t_max = df["temp_mean_c"].min(), df["temp_mean_c"].max()
    x_below = np.linspace(t_min, t, 20)
    x_above = np.linspace(t, t_max, 20)
    y_below = b0 + b1 * (x_below - t)
    y_above = b0 + (b1 + b2) * (x_above - t)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["temp_mean_c"], y=df["residual"], mode="markers",
        marker=dict(color="rgba(42,120,214,0.4)", size=6),
        name="daily zone observations",
    ))
    fig.add_trace(go.Scatter(
        x=x_below, y=y_below, mode="lines",
        line=dict(color="#eb6834", width=3),
        name=f"below {t:.1f}C",
    ))
    fig.add_trace(go.Scatter(
        x=x_above, y=y_above, mode="lines",
        line=dict(color="#199e70", width=3),
        name=f"above {t:.1f}C",
    ))
    fig.update_layout(
        xaxis_title="Temperature (C)",
        yaxis_title="Demand (relative, log scale, zone/day-of-week removed)",
        height=450,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


# --- UI ---

st.title("🌡️ HeatImpact AI")
st.markdown(
    "**Most heat technology tells you where it is hot. "
    "HeatImpact AI tells you what that heat actually does.**"
)
st.caption("Built for FortyGuard Hackathon'26 — Track 7: Data Analysis & Correlation")

st.divider()

with st.sidebar:
    st.header("Data")
    uploaded = st.file_uploader(
        "Upload your own CSV (columns: zone, day, pickup_count, temp_mean_c)",
        type="csv",
    )
    if uploaded is not None:
        try:
            df = load_data(uploaded)
            st.success(f"Loaded {len(df)} rows from your file.")
        except ValueError as e:
            st.error(f"Couldn't load your file: {e}")
            st.info("Falling back to the included demo dataset below.")
            df = load_data("data/nyc_taxi_july2025_with_temp.csv")
    else:
        df = load_data("data/nyc_taxi_july2025_with_temp.csv")
        st.info("Using included demo dataset: NYC taxi pickups, July 2025, 6 Manhattan zones.")

    st.header("Threshold scan range")
    lo = st.slider("Lowest threshold to test (C)", 15.0, 35.0, float(np.floor(df["temp_mean_c"].quantile(0.1))))
    hi = st.slider("Highest threshold to test (C)", 15.0, 40.0, float(np.ceil(df["temp_mean_c"].quantile(0.9))))

col1, col2, col3 = st.columns(3)
col1.metric("Zone-day observations", len(df))
col2.metric("Zones", df["zone"].nunique())
col3.metric("Date range", f"{df['day'].min().date()} to {df['day'].max().date()}")

st.divider()

baseline = fit_baseline(df)
scan_results = scan_threshold(df, lo=lo, hi=hi)
best = scan_results.iloc[0]

st.subheader("Finding")

pct_below = (np.exp(best["slope_below"]) - 1) * 100
pct_above = (np.exp(best["slope_above"]) - 1) * 100
sig = "statistically significant (p < 0.05)" if best["break_pvalue"] < 0.05 else f"not conclusive (p = {best['break_pvalue']:.3f})"

st.markdown(
    f"### Inflection point: **{best['threshold']:.1f}°C**\n"
    f"- Below {best['threshold']:.1f}°C: each +1°C is associated with **{pct_below:+.1f}%** change in demand\n"
    f"- Above {best['threshold']:.1f}°C: each +1°C is associated with **{pct_above:+.1f}%** change in demand\n"
    f"- This break is **{sig}**"
)

st.info(
    f"**Why this matters:** most heat analytics tell a business it's hot. This gives them a "
    f"specific, defensible number to act on. A delivery or rideshare operator could use "
    f"**{best['threshold']:.1f}°C** as a trigger point to pre-position drivers before demand shifts, "
    f"rather than reacting after the fact. The same *method* — not just this dataset — could be "
    f"pointed at transit ridership, hospital admissions, or energy load to find their own "
    f"operational thresholds."
)

st.plotly_chart(build_chart(df, best["threshold"]), use_container_width=True)

with st.expander("See full threshold scan (not cherry-picked - this is the best of a systematic search)"):
    st.dataframe(scan_results, use_container_width=True)

with st.expander("Caveats"):
    st.markdown(
        "- This is a **correlational** finding, not a causal one.\n"
        "- Results reflect this dataset's coverage (city, zones, date range) "
        "and may not generalize beyond it without further validation.\n"
        "- Some residual autocorrelation is expected with repeated daily "
        "observations per zone, so reported p-values are likely somewhat optimistic."
    )

st.divider()
st.caption(
    "Data pipeline: NYC TLC public trip records joined against FortyGuard's "
    "hyperlocal Temperature API (daily tcm aggregate, 100m granularity). "
    "See scripts/fetch_fortyguard_daily.py for the collection code."
)