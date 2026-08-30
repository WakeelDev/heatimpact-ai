"""
heatimpact_analysis.py

HeatImpact AI - core analysis engine.

Takes a CSV of {zone, day, pickup_count (or any operational outcome),
temp_mean_c} and:
  1. Controls for zone and day-of-week (so we're not confusing "hot
     Fridays" with "just Fridays")
  2. Scans for the temperature threshold where the relationship between
     heat and demand changes
  3. Reports the slope below vs above that threshold, with significance
  4. Prints a plain-language summary a non-technical stakeholder can use

Usage:
    python heatimpact_analysis.py data/final_6zone_dataset.csv

Expects columns: zone, day, pickup_count, temp_mean_c
(day-of-week is derived automatically from the day column)
"""

import sys
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


def load_and_prepare(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["day"] = pd.to_datetime(df["day"])
    df["day_of_week"] = df["day"].dt.day_name()
    df["log_outcome"] = np.log(df["pickup_count"])
    return df


def fit_baseline_model(df: pd.DataFrame):
    """Controls for zone and day-of-week only - establishes whether
    temperature adds explanatory power at all before we look for a
    threshold."""
    model = smf.ols("log_outcome ~ temp_mean_c + C(zone) + C(day_of_week)", data=df).fit()
    return model


def scan_for_threshold(df: pd.DataFrame, candidates=None):
    """Scans candidate temperature thresholds and fits a two-slope
    (piecewise linear) model at each, controlling for zone and
    day-of-week. Returns the threshold with the best AIC, along with
    the slope below/above and the statistical significance of the
    break itself."""
    if candidates is None:
        lo, hi = df["temp_mean_c"].quantile([0.1, 0.9])
        candidates = np.arange(np.floor(lo), np.ceil(hi), 0.5)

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
            "threshold": t,
            "aic": m.aic,
            "slope_below": m.params["temp_centered"],
            "slope_above": m.params["temp_centered"] + m.params["interact"],
            "break_pvalue": m.pvalues["interact"],
        })

    results_df = pd.DataFrame(results).sort_values("aic")
    best = results_df.iloc[0]
    return best, results_df


def summarize(best_threshold_row, n_obs: int, n_zones: int):
    t = best_threshold_row["threshold"]
    slope_below = best_threshold_row["slope_below"]
    slope_above = best_threshold_row["slope_above"]
    pval = best_threshold_row["break_pvalue"]

    pct_below = (np.exp(slope_below) - 1) * 100
    pct_above = (np.exp(slope_above) - 1) * 100

    sig_note = (
        "statistically significant (p < 0.05)"
        if pval < 0.05
        else f"suggestive but not conclusive (p = {pval:.3f})"
    )

    print("=" * 60)
    print("HEATIMPACT AI - THRESHOLD ANALYSIS")
    print("=" * 60)
    print(f"Data: {n_obs} zone-day observations across {n_zones} zones")
    print()
    print(f"Inflection point: {t:.1f}C")
    print(f"  Below {t:.1f}C: each +1C is associated with "
          f"{pct_below:+.1f}% change in demand")
    print(f"  Above {t:.1f}C: each +1C is associated with "
          f"{pct_above:+.1f}% change in demand")
    print(f"  This break is {sig_note}")
    print()
    print("Caveat: this is a correlational finding, not causal. Results")
    print("reflect this dataset's coverage (dates, zones, city) and may")
    print("not generalize beyond it without further validation.")
    print("=" * 60)


def main():
    if len(sys.argv) != 2:
        print("Usage: python heatimpact_analysis.py <path_to_csv>")
        sys.exit(1)

    csv_path = sys.argv[1]
    df = load_and_prepare(csv_path)

    baseline = fit_baseline_model(df)
    print(f"Baseline model (linear, no threshold): "
          f"temp coefficient = {baseline.params['temp_mean_c']:.4f}, "
          f"p = {baseline.pvalues['temp_mean_c']:.4f}\n")

    best, all_results = scan_for_threshold(df)
    summarize(best, n_obs=len(df), n_zones=df["zone"].nunique())

    all_results.to_csv("threshold_scan_results.csv", index=False)
    print("\nFull threshold scan saved to threshold_scan_results.csv")


if __name__ == "__main__":
    main()
