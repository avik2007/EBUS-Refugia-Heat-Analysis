"""
Profile-level Argo pull from Ifremer ERDDAP (one table row per pressure level of every profile).

WHY THIS FILE EXISTS: MLD, N^2, the pycnocline and the Rossby deformation radius need individual
T/S/P profiles. The binned OHC parquets made by the ingestion pipeline cannot provide them. The
first exploration pull (2015) lived in a throwaway, gitignored script
(AEResults/aeplots/rossby_profiles_2015/pull_2015_adjusted.py); this module is its tested,
config-driven replacement. Logic is ported from that script, not imported from it.

STATUS (2026-10-07): new. Called by `ebus_core.runner._call_profile_pull` (config kind
`profile_pull`, CLI `aebus pull`). No real run yet at the time of writing; the first real run
is the 2015 californiav3 pull, which must reproduce the old exploration counts
(715,942 rows / 2,291 profiles / 55 floats).

METHOD: split the date range into calendar-month requests (small, ~5 MB, 2-6 s, individually
cacheable), download each month's CSV once into `out_dir/YYYY-MM.csv`, then concatenate them into
`out_dir/profiles.parquet`. Local only: no S3, no Coiled, no cost.

CAVEATS:
- ERDDAP URLs MUST use host erddap.ifremer.fr and pre-encoded %3E / %3C for > and <
  (fsspec/ERDDAP treat bare operators as special characters; see 02_ae_cloud_run.py).
- Ids and QC flags are kept as text so "4900815" stays an id and "1" stays a flag; numeric
  coercion would lose leading zeros and mix NaN with flags.
- The pull stores every QC flag. Filtering (lenient 1|2 or strict 1) belongs to analysis code.
"""
import datetime as dt
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

# Columns that identify a profile or locate it in space/time. Always requested.
ID_COLUMNS: list[str] = [
    "platform_number", "cycle_number", "direction", "data_mode", "time", "latitude", "longitude",
]

# (platform_number, cycle_number, direction, time) uniquely names one profile; this is the same
# key the 2015 exploration scripts grouped by.
PROFILE_KEY: list[str] = ["platform_number", "cycle_number", "direction", "time"]

# Columns that must be read as text so ids and QC flags stay exact.
TEXT_COLUMNS: tuple[str, ...] = (
    "platform_number", "direction", "data_mode",
    "pres_qc", "temp_qc", "psal_qc",
    "pres_adjusted_qc", "temp_adjusted_qc", "psal_adjusted_qc",
)

ERDDAP_BASE: str = "https://erddap.ifremer.fr/erddap/tabledap/ArgoFloats.csv?"


def request_columns(variables: list[str], use_adjusted: bool) -> list[str]:
    """
    Build the ordered ERDDAP column list for a pull.

    WHY: the config stores only base variable names; this turns them into the exact columns the
    request needs, so the manifest can record what was asked for.

    INPUTS: variables -- base names, subset of ["pres" (dbar), "temp" (degC), "psal" (PSU)].
        use_adjusted -- if True also request <var>_adjusted and <var>_adjusted_qc for each
        variable (delayed-mode corrected values and their Argo QC flags).
    OUTPUT: ID_COLUMNS followed by, per variable, the raw column then (if requested) its
        adjusted value and adjusted QC flag.
    """
    cols = list(ID_COLUMNS)
    for v in variables:
        cols.append(v)
        if use_adjusted:
            cols.extend([f"{v}_adjusted", f"{v}_adjusted_qc"])
    return cols


def build_erddap_url(
    columns: list[str],
    lat: tuple[float, float],
    lon: tuple[float, float],
    t0: str,
    t1: str,
) -> str:
    """
    Build one ERDDAP tabledap CSV request for a box and a time window.

    WHY: one URL builder for all profile pulls; the encoding rules below were learned the hard
    way (see module caveats and 02_ae_cloud_run.py).

    INPUTS: columns -- ERDDAP variable names to return. lat -- (south, north) degrees north.
        lon -- (west, east) degrees east, negative west. t0, t1 -- ISO UTC timestamps such as
        "2015-01-01T00:00:00Z" bounding the window.
    OUTPUT: the full request URL. ">" and "<" are pre-encoded as %3E / %3C.
    """
    return (
        f"{ERDDAP_BASE}{','.join(columns)}"
        f"&latitude%3E={lat[0]}&latitude%3C={lat[1]}"
        f"&longitude%3E={lon[0]}&longitude%3C={lon[1]}"
        f"&time%3E={t0}&time%3C={t1}"
    )


def month_ranges(date_start: dt.date, date_end: dt.date) -> list[tuple[str, str]]:
    """
    Split an inclusive date range into calendar-month ERDDAP time windows.

    WHY: monthly requests are small, quick and individually cacheable, so a failure repeats only
    one month.

    INPUTS: date_start, date_end -- inclusive first and last day of the pull (UTC dates).
    OUTPUT: list of (t0, t1) ISO strings. The first t0 is date_start at 00:00:00Z, the last t1 is
        date_end at 23:59:59Z, and inner boundaries fall on month edges with t1 one second before
        the next month starts, so consecutive windows never overlap.
    """
    windows: list[tuple[str, str]] = []
    cursor = date_start
    while cursor <= date_end:
        # First day of the following month: the exclusive upper edge of this month.
        nxt = (cursor.replace(day=1) + dt.timedelta(days=32)).replace(day=1)
        last_day = min(nxt - dt.timedelta(days=1), date_end)
        windows.append((f"{cursor.isoformat()}T00:00:00Z", f"{last_day.isoformat()}T23:59:59Z"))
        cursor = nxt
    return windows


def fetch_month(url: str, t0: str, out_dir: Path) -> Path:
    """
    Download one month of profile levels into the on-disk cache and return the file path.

    WHY: the download is the only network step; caching by month makes reruns instant.

    INPUTS: url -- full ERDDAP request (from build_erddap_url). t0 -- the window start timestamp;
        its first 7 characters (YYYY-MM) name the cache file. out_dir -- cache directory
        (created if missing).
    OUTPUT: path of out_dir/YYYY-MM.csv. An existing file is returned untouched (no request). On
        network errors the request is retried up to 3 times, 5 s apart, then RuntimeError is
        raised; no partial file is left behind.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{t0[:7]}.csv"
    if path.exists():
        return path
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=300)
            r.raise_for_status()  # turn HTTP errors (404, 500) into exceptions so they are retried
            path.write_bytes(r.content)
            return path
        except Exception as e:  # network hiccup: report, wait, retry, then fail loudly
            print(f"  retry {attempt + 1} for {t0[:7]}: {e}", flush=True)
            time.sleep(5)
    raise RuntimeError(f"failed to fetch {t0[:7]}")


def pull_profiles(
    lat: tuple[float, float],
    lon: tuple[float, float],
    date_start: dt.date,
    date_end: dt.date,
    columns: list[str],
    out_dir: Path,
) -> dict[str, Any]:
    """
    Pull every month in the range, consolidate to one parquet and return summary counts.

    WHY: this is the single entry point the runner calls; it returns the numbers the manifest
    records (and that we compare to earlier pulls).

    INPUTS: lat, lon -- region box in degrees (see get_ebus_registry). date_start, date_end --
        inclusive UTC dates. columns -- ERDDAP columns (request_columns). out_dir -- directory for
        the monthly CSV cache and the consolidated profiles.parquet.
    OUTPUT: dict with parquet_path (str), n_rows (profile levels), n_profiles (unique
        PROFILE_KEY groups), n_floats (unique platform_number), months (list of YYYY-MM) and
        profiles_by_data_mode (D delayed, A adjusted, R real-time; counted per profile).
    """
    frames: list[pd.DataFrame] = []
    months: list[str] = []
    for t0, t1 in month_ranges(date_start, date_end):
        url = build_erddap_url(columns, lat, lon, t0, t1)
        path = fetch_month(url, t0, out_dir)
        # skiprows=[1] drops the ERDDAP units row under the header; ids and flags stay text.
        dtypes = {c: str for c in TEXT_COLUMNS if c in columns}
        frames.append(pd.read_csv(path, skiprows=[1], dtype=dtypes))
        months.append(t0[:7])
        print(f"  {t0[:7]}: {len(frames[-1]):>7} rows", flush=True)

    df = pd.concat(frames, ignore_index=True)
    parquet_path = out_dir / "profiles.parquet"
    df.to_parquet(parquet_path, index=False)

    # data_mode is constant within a profile, so take the first per profile for the mode split.
    modes = df.groupby(PROFILE_KEY)["data_mode"].first().value_counts().to_dict()
    return {
        "parquet_path": str(parquet_path),
        "n_rows": int(len(df)),
        "n_profiles": int(df.groupby(PROFILE_KEY).ngroups),
        "n_floats": int(df["platform_number"].nunique()),
        "months": months,
        "profiles_by_data_mode": {str(k): int(v) for k, v in modes.items()},
    }
