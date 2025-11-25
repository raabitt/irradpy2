# srml.py
"""
SRML (Solar Radiation Monitoring Laboratory) data downloader.
Manual parser implementation — final version.

This module downloads SRML ASCII radiation data for a given site
and date range. It manually parses the SRML text file format,
generates local timestamps, resolves timezone issues, applies
pvlib-style clipping rules, and finally outputs a unified CSV.

Public API:
    download_srml(site_full, start_date, end_date, csv_path)

Internal helpers:
    _parse_srml_text_to_df()
    _download_one_month_df()
"""

import os
import re
from datetime import datetime
from typing import Dict, List, Tuple

import pandas as pd
import numpy as np

from necessary_main import (
    http_get_with_retry,
    ensure_dir,
    url_contact,
    tz_localize_safely,
    attach_local_and_offset,
    clip_by_local_date,
)

# ======================================================
# SRML station configuration
# ======================================================

# Directory name → file prefix (two letters)
STATION_MAP: Dict[str, str] = {
    "BUO": "BU",
    "CYW": "CY",
    "EUO": "EU",
    "HEO": "HE",
    "MDO": "MD",
    "PDO": "PD",
    "PSO": "PS",
    "SAO": "SA",
    "SIO": "SI",
    "STW": "ST",
}

# All sites use America/Los_Angeles timezone (consistent with pvlib)
STATION_TZ: Dict[str, str] = {
    key: "America/Los_Angeles" for key in STATION_MAP.keys()
}

# Element code prefixes → variable names
VARIABLE_MAP: Dict[str, str] = {
    "100": "GHI",
    "201": "DNI",
    "300": "DHI",
    "930": "TEMP",
    "933": "RH",
    "931": "DEW",
    "937": "TCELL",
    "920": "WDIR",
    "921": "WSPD",
}

# Preferred file types (minute → hourly; processed → raw)
FILETYPE_PRIORITY: List[str] = ["PO", "RO", "PF", "RF", "PQ", "RQ", "PH", "RH"]

BASE_URL = "http://solardata.uoregon.edu/download/archive"


# ======================================================
# SRML ASCII manual parser
# ======================================================

def _parse_srml_text_to_df(text: str) -> pd.DataFrame:
    """
    Parse SRML ASCII data text.

    Format:
        First line: siteID year element_code flag element_code flag ...
        Following lines: DOY, HHMM index, value1 flag1, value2 flag2 ...

    Returns:
        DataFrame indexed by naive local datetime
        Variable names mapped using VARIABLE_MAP
        Flags = 99 → missing → value = -999.99
    """
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Empty SRML text")

    # ---------- Header parsing ----------
    header = re.split(r"\s+", lines[0].strip())
    if len(header) < 4:
        raise ValueError(f"Invalid SRML header: {header}")

    year = int(header[1])
    pairs = header[2:]

    if len(pairs) % 2 != 0:
        pairs = pairs[:-1]

    element_codes = pairs[0::2]
    n_codes = len(element_codes)

    # ---------- Variable naming ----------
    from collections import defaultdict
    base_counts = defaultdict(int)
    var_names: List[str] = []

    for code in element_codes:
        base = code[:3]
        if base in VARIABLE_MAP:
            base_name = VARIABLE_MAP[base]
            idx = base_counts[base]
            base_counts[base] += 1
            name = f"{base_name}_{idx}"
        else:
            name = f"VAR{code}"
        var_names.append(name)

    # ---------- Parse data rows ----------
    doy_list = []
    raw_time_list = []
    values = {name: [] for name in var_names}

    for ln in lines[1:]:
        parts = re.split(r"\s+", ln.strip())
        if len(parts) < 2 + 2 * n_codes:
            continue

        try:
            doy = int(float(parts[0]))
            time_code = int(float(parts[1]))
        except Exception:
            continue

        doy_list.append(doy)
        raw_time_list.append(time_code)

        for j, name in enumerate(var_names):
            v_str = parts[2 + 2 * j]
            f_str = parts[2 + 2 * j + 1]

            try:
                val = float(v_str)
            except:
                val = np.nan

            try:
                flag = int(float(f_str))
            except:
                flag = 0

            if flag == 99:
                val = -999.99

            values[name].append(val)

    if not doy_list:
        raise ValueError("No SRML data rows parsed")

    # ---------- Construct timestamps ----------
    if len(raw_time_list) > 1:
        interval = raw_time_list[1] - raw_time_list[0]
    else:
        interval = 100

    adj_times = []
    for t_raw in raw_time_list:
        t = t_raw - interval
        if interval != 100 and (t % 100) > 60:
            t -= 40
        adj_times.append(t)

    timestamps = [
        f"{year}-{doy:03d}-{t:04d}" for doy, t in zip(doy_list, adj_times)
    ]

    dt_index = pd.to_datetime(timestamps, format="%Y-%j-%H%M")
    df = pd.DataFrame(values, index=dt_index)
    df.index.name = "datetime"
    return df


# ======================================================
# Download a single month of SRML data
# ======================================================

def _download_one_month_df(
    site_full: str,
    site_short: str,
    year: int,
    month: int,
) -> pd.DataFrame | None:
    """
    Attempt to download SRML data for a site for one month.
    Tries file types according to FILETYPE_PRIORITY.
    Returns DataFrame if success, otherwise None.
    """
    yy = f"{year % 100:02d}"
    mm = f"{month:02d}"

    for ft in FILETYPE_PRIORITY:
        filename = f"{site_short}{ft}{yy}{mm}.txt"

        url = url_contact(
            url_contact(
                url_contact(BASE_URL, site_full),
                f"{site_full}_{year}"
            ),
            filename,
        )

        print(f"[SRML] Trying: {url}")
        try:
            text = http_get_with_retry(url)
        except Exception as e:
            print(f"[SRML]   -> HTTP error: {e}")
            continue

        try:
            df = _parse_srml_text_to_df(text)
        except Exception as e:
            print(f"[SRML]   -> Parse error: {e}")
            continue

        print(f"[SRML]   -> Success (filetype={ft})")
        return df

    print(f"[SRML] !! No usable file for {site_full} {year}-{month:02d}")
    return None


# ======================================================
# Public API (Unified interface)
# ======================================================

def download_srml(
    site_full: str,
    start_date: str,
    end_date: str,
    csv_path: str,
) -> None:
    """
    Public SRML downloader.

    Steps performed:
        - Validate site
        - Compute all involved months
        - Download monthly SRML text blocks
        - Concatenate and sort by local datetime
        - Localize timestamps with station timezone
        - Clip by date range (pvlib style)
        - Add UTC and offset columns
        - Export CSV

    Parameters
    ----------
    site_full : str
        SRML directory name, e.g. "BUO".
    start_date : str
        Start date (YYYYMMDD).
    end_date : str
        End date (YYYYMMDD).
    csv_path : str
        Output CSV file path.
    """

    if site_full not in STATION_MAP:
        raise ValueError(f"Station not found in STATION_MAP: {site_full}")

    site_short = STATION_MAP[site_full]
    timezone_name = STATION_TZ.get(site_full, "America/Los_Angeles")

    start_dt = datetime.strptime(start_date, "%Y%m%d")
    end_dt = datetime.strptime(end_date, "%Y%m%d")

    # Compute month list
    months = []
    cur = datetime(start_dt.year, start_dt.month, 1)
    last = datetime(end_dt.year, end_dt.month, 1)

    while cur <= last:
        months.append((cur.year, cur.month))
        if cur.month == 12:
            cur = datetime(cur.year + 1, 1, 1)
        else:
            cur = datetime(cur.year, cur.month + 1, 1)

    # Download all months
    dfs = []
    for year, month in months:
        df_m = _download_one_month_df(site_full, site_short, year, month)
        if df_m is not None:
            dfs.append(df_m)

    if not dfs:
        print("[SRML] No data available.")
        return

    df_all = pd.concat(dfs).sort_index()

    # Localize timestamps
    naive_ts = df_all.index.to_series()
    local_ts = tz_localize_safely(naive_ts, timezone_name)

    # Clip by date range (pvlib method)
    mask, local_clip = clip_by_local_date(local_ts, start_date, end_date, timezone_name)
    if not mask.any():
        print("[SRML] No data in selected date range.")
        return

    df_slice = df_all.loc[mask]

    # Add Local_Time and UTC_Offset
    df_reset = df_slice.reset_index(drop=True)
    local_clip_reset = local_clip.reset_index(drop=True)

    df_with_local = attach_local_and_offset(
        df_reset,
        local_clip_reset,
        local_col="Local_Time",
        offset_col="UTC_Offset",
    )

    # Add UTC_Time
    utc_ts = local_clip_reset.dt.tz_convert("UTC")
    utc_str = utc_ts.dt.strftime("%Y/%m/%d %H:%M:00")
    df_with_local.insert(0, "UTC_Time", utc_str)

    # Export CSV
    out_dir = os.path.dirname(csv_path)
    if out_dir:
        ensure_dir(out_dir)

    df_with_local.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"[SRML] CSV saved -> {csv_path}")


# Example usage
if __name__ == "__main__":
    download_srml(
        site_full="BUO",
        start_date="20230101",
        end_date="20230131",
        csv_path="./BUO_SRML_2023.csv",
    )
