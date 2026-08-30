"""
fetch_fortyguard_daily.py

Run this LOCALLY. Uses DAILY temperature queries (filter_type=3) instead of
hourly, and submits jobs CONCURRENTLY instead of one-at-a-time.

Why this version exists: a single hourly job took ~4 minutes to complete in
testing. At that rate, 5,944 hourly rows would take 16+ hours sequentially.
This version cuts total API calls from ~5,944 to ~248 (one call per
zone-per-day instead of per zone-per-hour) AND overlaps the ~4-minute
processing time across multiple jobs at once using a thread pool.

Bug fix from the first real response we saw: field names are lowercase
("temperature_stats", "mean") not capitalized as the docs page implied.
This version looks up keys case-insensitively so it's robust either way.

Usage:
    export FORTYGUARD_API_KEY="your_key_here"          (Mac/Linux)
    $env:FORTYGUARD_API_KEY="your_key_here"             (Windows PowerShell)
    python fetch_fortyguard_daily.py poc_zone_daily_demand.csv poc_daily_with_temp.csv

Tune MAX_WORKERS below if you see 429 (rate limit) errors in the output -
lower it. If everything is fast and error-free, you can try raising it.
"""

import os
import sys
import time
import requests
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed

API_KEY = os.environ.get("FORTYGUARD_API_KEY")
if not API_KEY:
    raise SystemExit("Set your API key first (see usage note at top of this file).")

SUBMIT_URL = "https://api.fortyguard.com/v1/heatmap"
STATUS_URL_TEMPLATE = "https://api.fortyguard.com/v1/status/{activity_id}"
HEADERS = {"api-key": API_KEY, "Content-Type": "application/json"}

COMPLETED_VALUES = {"succeeded", "completed"}
FAILED_VALUES = {"failed", "error"}

POLL_BACKOFF_START = 5
POLL_BACKOFF_MAX = 20
MAX_POLL_ATTEMPTS = 30        # ~7-8 min max wait per job before giving up
MAX_WORKERS = 4               # lowered from 8 - concurrent bursts triggered 500s from
                               # the API (single sequential requests worked fine)
SUBMIT_MAX_RETRIES = 4
SUBMIT_RETRY_BACKOFF = 5       # seconds, doubles each retry
# ~150m box was too small - it can land entirely between 100m grid tiles at some
# locations (confirmed: Union Sq returned n_cells=0 every time, while Times Sq
# worked fine at the same box size, purely from grid-alignment luck). Widened to
# reliably straddle at least one full tile regardless of alignment.
BOX_HALF_WIDTH_DEG = 0.0018   # ~400m box around each zone centroid


def build_polygon_aoi(lat: float, lon: float) -> dict:
    d = BOX_HALF_WIDTH_DEG
    coords = [[
        [lon - d, lat - d], [lon + d, lat - d],
        [lon + d, lat + d], [lon - d, lat + d], [lon - d, lat - d],
    ]]
    return {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature", "properties": {},
            "geometry": {"type": "Polygon", "coordinates": coords},
        }],
    }


def ci_get(d: dict, key: str):
    """Case-insensitive dict lookup - handles temperature_stats vs Temperature_stats."""
    if not isinstance(d, dict):
        return None
    for k, v in d.items():
        if k.lower() == key.lower():
            return v
    return None


def find_stats_data(obj):
    """Recursively search for a stats_data-like key, case-insensitively."""
    if isinstance(obj, dict):
        found = ci_get(obj, "stats_data")
        if found is not None:
            return found
        for v in obj.values():
            r = find_stats_data(v)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for item in obj:
            r = find_stats_data(item)
            if r is not None:
                return r
    return None


def submit_job(lat: float, lon: float, day: pd.Timestamp):
    payload = {
        "polygon_aoi": build_polygon_aoi(lat, lon),
        "date_time": {
            "start_date": day.strftime("%Y-%m-%d"),
            "filter_type": 3,  # entire day
        },
        "granularity": 100,
    }
    backoff = SUBMIT_RETRY_BACKOFF
    last_err = None
    for attempt in range(SUBMIT_MAX_RETRIES):
        try:
            resp = requests.post(SUBMIT_URL, headers=HEADERS, json=payload, timeout=30)
        except requests.RequestException as e:
            last_err = f"submit network error, retrying: {e}"
            if attempt < SUBMIT_MAX_RETRIES - 1:
                time.sleep(backoff)
                backoff *= 2
                continue
            break
        if resp.status_code == 200:
            try:
                return resp.json()["data"]["activity_id"], None
            except (KeyError, ValueError):
                last_err = f"unexpected submit response: {resp.text[:200]}"
                break  # not retryable - malformed success response
        # Retry on transient errors: 500 (server error) and 429 (rate limit)
        if resp.status_code in (500, 429) and attempt < SUBMIT_MAX_RETRIES - 1:
            last_err = f"submit failed ({resp.status_code}), retrying in {backoff}s: {resp.text[:150]}"
            time.sleep(backoff)
            backoff *= 2
            continue
        last_err = f"submit failed ({resp.status_code}): {resp.text[:200]}"
        break
    return None, last_err


def poll_result(activity_id: str):
    url = STATUS_URL_TEMPLATE.format(activity_id=activity_id)
    backoff = POLL_BACKOFF_START
    last_raw = None
    for _ in range(MAX_POLL_ATTEMPTS):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=30)
        except requests.RequestException as e:
            # Transient network error (timeout, connection reset, etc.) - don't
            # crash the whole batch, just count this attempt as "still waiting"
            # and keep polling.
            time.sleep(backoff)
            backoff = min(backoff * 2, POLL_BACKOFF_MAX)
            continue
        if resp.status_code != 200:
            return None, None, f"status check failed ({resp.status_code}): {resp.text[:200]}"
        data = resp.json()
        last_raw = data
        status = (ci_get(data.get("data", {}), "status") or "").lower()

        if status in COMPLETED_VALUES:
            stats_data = find_stats_data(data)
            if stats_data is None:
                return None, None, f"completed but no stats_data found: {str(data)[:400]}"
            temp_stats = ci_get(stats_data, "temperature_stats")
            if temp_stats is None:
                return None, None, f"no temperature_stats in: {str(stats_data)[:400]}"
            mean_temp = ci_get(temp_stats, "mean")
            max_temp = ci_get(temp_stats, "maximum")
            return mean_temp, max_temp, None
        elif status in FAILED_VALUES:
            return None, None, f"job failed: {str(data)[:200]}"

        time.sleep(backoff)
        backoff = min(backoff * 2, POLL_BACKOFF_MAX)

    return None, None, f"timed out. last response: {str(last_raw)[:400]}"


def process_row(idx, row):
    lat, lon, day = row["centroid_lat"], row["centroid_lon"], row["day"]
    try:
        activity_id, err = submit_job(lat, lon, day)
        if err:
            return idx, None, None, err
        mean_temp, max_temp, err = poll_result(activity_id)
        return idx, mean_temp, max_temp, err
    except Exception as e:
        # Catch-all safety net: never let one row's unexpected error kill the
        # whole batch (this is what crashed the previous run on a ReadTimeout
        # that wasn't wrapped in try/except).
        return idx, None, None, f"unexpected error: {e}"


def main(input_csv: str, output_csv: str):
    df = pd.read_csv(input_csv)
    df["day"] = pd.to_datetime(df["day"])
    df["temp_mean_c"] = None
    df["temp_max_c"] = None

    total = len(df)
    done = 0
    print(f"Submitting {total} jobs with up to {MAX_WORKERS} concurrent...")

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(process_row, idx, row): idx
            for idx, row in df.iterrows()
        }
        for future in as_completed(futures):
            try:
                idx, mean_temp, max_temp, err = future.result()
            except Exception as e:
                # Should be unreachable now that process_row catches everything,
                # but kept as a last-resort safety net.
                print(f"  Unexpected future error: {e}")
                continue
            done += 1
            zone = df.at[idx, "zone"] if "zone" in df.columns else "?"
            day = df.at[idx, "day"]
            if err:
                print(f"  [{done}/{total}] {zone} {day.date()} -> ERROR: {err[:150]}")
            else:
                print(f"  [{done}/{total}] {zone} {day.date()} -> mean={mean_temp}, max={max_temp}")
            df.at[idx, "temp_mean_c"] = mean_temp
            df.at[idx, "temp_max_c"] = max_temp

            # Save incrementally after every row - a crash or interruption no
            # longer loses all progress like it did before.
            df.to_csv(output_csv, index=False)

    missing = df["temp_mean_c"].isna().sum()
    print(f"\nDone. {missing}/{total} rows missing temperature.")
    print(f"Saved to {output_csv}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python fetch_fortyguard_daily.py <input_csv> <output_csv>")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])