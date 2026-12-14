#!/usr/bin/env python3
"""
Fetch two real Sentinel-1 RTC VV GeoTIFF crops over Chirano Gold Mine, Ghana
(5.25-5.33 N, 2.34-2.42 W) from Microsoft Planetary Computer STAC and compute
CUDA-accelerated backscatter log-ratio change statistics.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request

import numpy as np
import rasterio
import torch
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

CHIRANO_BBOX = (-2.42, 5.25, -2.34, 5.33)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    stac_url = (
        "https://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-1-rtc/items"
        f"?bbox={CHIRANO_BBOX[0]},{CHIRANO_BBOX[1]},{CHIRANO_BBOX[2]},{CHIRANO_BBOX[3]}&limit=5"
    )
    with urllib.request.urlopen(stac_url, timeout=30) as resp:
        feats = json.loads(resp.read())["features"]

    scenes = []
    for feat in feats:
        if "vv" in feat.get("assets", {}):
            scenes.append((feat["id"], feat["properties"]["datetime"], feat["assets"]["vv"]["href"]))
        if len(scenes) == 2:
            break

    if len(scenes) < 2:
        raise RuntimeError("Fewer than 2 Sentinel-1 VV scenes returned for Chirano bbox.")

    arrays = []
    for sid, dt, href in scenes:
        sign_url = "https://planetarycomputer.microsoft.com/api/sas/v1/sign?href=" + urllib.parse.quote(href, safe="")
        with urllib.request.urlopen(sign_url, timeout=30) as resp:
            signed_href = json.loads(resp.read())["href"]
        with rasterio.open(signed_href) as src:
            left, bottom, right, top = transform_bounds("EPSG:4326", src.crs, *CHIRANO_BBOX)
            win = from_bounds(left, bottom, right, top, transform=src.transform).round_offsets().round_lengths()
            arr = src.read(1, window=win).astype(np.float32)
        arrays.append((sid, dt, arr))
        print(f"Loaded {sid} ({dt}): shape={arr.shape}, min={np.nanmin(arr):.4f}, max={np.nanmax(arr):.4f}")

    h = min(arrays[0][2].shape[0], arrays[1][2].shape[0])
    w = min(arrays[0][2].shape[1], arrays[1][2].shape[1])

    t0 = time.time()
    x0 = torch.from_numpy(np.clip(arrays[0][2][:h, :w], 1e-6, None)).to(device)
    x1 = torch.from_numpy(np.clip(arrays[1][2][:h, :w], 1e-6, None)).to(device)
    log_ratio_db = 10.0 * torch.log10(x1 / x0)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.time() - t0) * 1000.0

    print(f"Log-ratio computed on {h}x{w} real Sentinel-1 pixels in {elapsed_ms:.2f} ms ({device})")
    print(f"Mean dB change: {log_ratio_db.mean().item():.4f} dB, Std: {log_ratio_db.std().item():.4f} dB")


if __name__ == "__main__":
    main()
