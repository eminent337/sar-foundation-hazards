#!/usr/bin/env python3
"""
Fetch real Sentinel-1 SAR RTC scene catalog over Chirano Gold Mine, Ghana
(5.29 N, 2.38 W) from Microsoft Planetary Computer STAC API.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Chirano Gold Mine, Western North Region, Ghana
CHIRANO_BBOX = (-2.45, 5.22, -2.30, 5.36)


def fetch_chirano_stac() -> Path:
    url = (
        "https://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-1-rtc/items"
        f"?bbox={CHIRANO_BBOX[0]},{CHIRANO_BBOX[1]},{CHIRANO_BBOX[2]},{CHIRANO_BBOX[3]}&limit=25"
    )
    with urllib.request.urlopen(url, timeout=30) as resp:
        stac = json.loads(resp.read())

    rows = []
    for feat in stac.get("features", []):
        props = feat.get("properties", {})
        rows.append(
            {
                "stac_id": feat.get("id"),
                "datetime": props.get("datetime"),
                "platform": props.get("platform"),
                "orbit_state": props.get("sat:orbit_state"),
                "relative_orbit": props.get("sat:relative_orbit"),
                "instrument_mode": props.get("sar:instrument_mode"),
                "polarizations": ",".join(props.get("sar:polarizations", [])),
            }
        )

    df = pd.DataFrame(rows)
    out_csv = DATA_DIR / "chirano_sentinel1_stac_catalog.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved real Chirano Sentinel-1 STAC catalog: {len(df)} scenes -> {out_csv}")
    return out_csv


if __name__ == "__main__":
    fetch_chirano_stac()
