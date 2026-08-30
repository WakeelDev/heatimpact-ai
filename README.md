# HeatImpact AI

**Most heat technology tells you where it is hot. HeatImpact AI tells you what that heat actually does.**

Built for FortyGuard's "Building the World's Temperature AI" Hackathon (Track 7 — Data Analysis & Correlation).

## What this does

HeatImpact AI takes real operational data (in this demo: NYC taxi pickup volume) and joins it against FortyGuard's hyperlocal temperature data to find the point where heat starts changing behavior — not just "is temperature correlated with demand," but **at what exact temperature does the relationship change**.

Rather than assuming heat always suppresses activity, the model lets the data speak: it controls for zone and day-of-week, then scans for the temperature threshold that best explains a shift in the relationship.

## Key finding (July 2025, 6 Manhattan zones)

Using ~183 zone-day observations of taxi pickup volume matched to FortyGuard's daily temperature data:

- **Below 27.5°C**: each +1°C is associated with **+9.2% more pickups**
- **Above 27.5°C**: that effect flattens to roughly **0%**
- The break is **statistically significant** (p = 0.032 on the threshold interaction term)

**Interpretation:** as it gets warmer, more people appear to substitute walking/transit for taxis — but that substitution effect saturates once it's already hot. Additional heat above ~27.5°C doesn't drive further demand increase. This is a correlational finding from one city, one month, and 6 zones — not a causal claim, and not yet validated outside this window.

This is more actionable for a real client (a rideshare company, a city transit planner) than a simple "heat reduces activity" story would have been: it identifies a concrete behavioral threshold, not just a general trend.

## How it works

1. **Data collection** (`scripts/fetch_fortyguard_daily.py`): submits daily heatmap requests to FortyGuard's Temperature API (`POST /v1/heatmap`, polled via `GET /v1/status/{activity_id}`) for each zone's centroid coordinates, extracts `stats_data.temperature_stats.mean` per zone-day.
2. **Analysis** (`heatimpact_analysis.py`):
   - Fits a baseline linear model (`log(pickups) ~ temperature + zone + day_of_week`) to confirm temperature has explanatory power once confounders are controlled for
   - Scans a grid of candidate temperature thresholds, fitting a two-slope (piecewise) model at each, controlling for zone and day-of-week
   - Selects the threshold with the best AIC (model fit) and reports the slope on each side, plus the statistical significance of the break itself

## How to run this from scratch

**Analysis + web demo (no API key needed — uses the included dataset):**
```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/heatimpact-ai.git
cd heatimpact-ai
pip install -r requirements.txt
streamlit run app.py
```
This opens the interactive demo in your browser, reproducing the finding described above using the included dataset.

To run just the CLI analysis instead of the web app:
```bash
python heatimpact_analysis.py data/nyc_taxi_july2025_with_temp.csv
```

**Collecting fresh temperature data from FortyGuard directly (requires your own API key):**
```bash
export FORTYGUARD_API_KEY="your_key_here"   # never commit this - see .gitignore
python scripts/fetch_fortyguard_daily.py <input_csv> <output_csv>
```

## Example FortyGuard API request & response

Request (`POST https://api.fortyguard.com/v1/heatmap`):
```json
{
  "polygon_aoi": {
    "type": "FeatureCollection",
    "features": [{
      "type": "Feature",
      "properties": {},
      "geometry": {
        "type": "Polygon",
        "coordinates": [[
          [-73.9860, 40.7350], [-73.9822, 40.7350],
          [-73.9822, 40.7386], [-73.9860, 40.7386],
          [-73.9860, 40.7350]
        ]]
      }
    }]
  },
  "date_time": { "start_date": "2025-07-01", "filter_type": 3 },
  "granularity": 100
}
```

Response, after polling `GET /v1/status/{activity_id}` until completed (Gramercy, NYC, 2025-07-01):
```json
{
  "error": false,
  "status_code": 200,
  "message": "Completed",
  "data": {
    "activity_id": "cebb54e3-0dd9-4bea-9428-91bc043ba6bf",
    "status": "Completed",
    "result": {
      "stats_data": {
        "temperature_stats": {
          "minimum": 27.98,
          "maximum": 28.35,
          "mean": 28.1554,
          "standard_deviation": 0.11
        }
      }
    }
  }
}
```
(Field values shown are illustrative of the real shape returned; see `scripts/fetch_fortyguard_daily.py` for the exact parsing logic, which is case-insensitive to handle both `temperature_stats` and `Temperature_stats` casing seen from the live API.)

## What doesn't work yet

- **Coverage gaps**: two candidate zones (Union Sq, Clinton East) consistently returned `n_cells: 0` from the Temperature API regardless of polygon size — likely a genuine data-void in FortyGuard's model for those specific small areas (e.g. Union Sq is a small park/plaza). We substituted Gramercy for Union Sq; Clinton East and Upper East Side North were dropped rather than chased further.
- **API credit limits**: a single daily-granularity heatmap query costs ~4,220 credits. Our API key ran out of credits partway through data collection, capping us at 6 zones (183 zone-days) instead of the originally planned 8. The dataset and finding are still statistically sound at this size, but a larger multi-city, multi-month dataset would strengthen the result further.
- **No causal validation**: the finding is correlational. We haven't tested against a held-out month/city, and haven't controlled for weather variables beyond temperature (e.g. precipitation, humidity) or one-off events (holidays, transit disruptions).
- **Single outcome variable**: only tested against NYC taxi pickup volume. The tool is designed to accept any operational CSV (deliveries, foot traffic, energy load) but hasn't been validated against a second domain yet.

## AI tool disclosure

Claude (Anthropic) was used throughout this project's development: debugging the FortyGuard API integration (async submit/poll pattern, field-name casing mismatches, timeout and rate-limit handling), writing the data collection pipeline and analysis code, building the Streamlit demo app, and drafting this documentation.

## Data

`data/nyc_taxi_july2025_with_temp.csv` — 183 rows, 6 Manhattan taxi zones (Alphabet City, East Village, Gramercy, Lincoln Square East, Midtown Center, Times Sq/Theatre District), daily pickup counts from NYC TLC's public trip record data (July 2025), joined against FortyGuard hyperlocal temperature data (`tcm` analytic, daily aggregate, 100m granularity).

`data/threshold_scan_results.csv` — the full threshold scan, showing every candidate threshold tested and its model fit, so the reported 27.5°C threshold isn't cherry-picked — it's the best of a systematic scan.

## Limitations & honest caveats

- Single city (NYC), single month (July 2025), 6 zones — findings may not generalize to other cities, seasons, or a full year of data
- Correlational, not causal — we control for zone and day-of-week, but other confounders (special events, transit disruptions, precipitation) aren't accounted for
- Some residual autocorrelation is present (expected with repeated daily observations per zone), meaning reported p-values are likely somewhat optimistic
- Taxi pickup volume is used as a proxy for "heat-sensitive operational demand" — a real deployment (logistics, delivery, transit) would use the client's own operational data, which this tool is designed to accept as a drop-in replacement

## Team / Track

Track 7 — Data Analysis & Correlation
Built by Wakeel Khan