#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Download Copernicus DEM tiles intersecting an Italy bounding box (no AWS auth).

How it works:
1) Download tileList.txt from the public S3 bucket
2) Filter tiles that intersect a given bbox (EPSG:4326 degrees)
3) Download each tile GeoTIFF (COG) via plain HTTPS:
   - First try the common direct path: <tile>/<tile>.tif
   - If not found, use S3 ListObjectsV2 (XML) to list keys under <tile>/ and pick a .tif

This requires only:
  pip install requests
"""

import os
import re
import time
import argparse
import xml.etree.ElementTree as ET
from typing import List, Tuple, Optional
import requests

# Tile naming example:
# Copernicus_DSM_COG_10_N41_00_E009_00_DEM
TILE_RE = re.compile(
    r"^Copernicus_DSM_COG_(\d+)_([NS])(\d{2})_00_([EW])(\d{3})_00_DEM$"
)

def fetch_text(url: str, timeout: int = 120) -> str:
    """Download a text file and return its content."""
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    return r.text

def parse_tile_latlon(tile_name: str) -> Optional[Tuple[int, int, int]]:
    """
    Parse tile name and return (res_arcsec, lat_int, lon_int).

    The tile footprint is:
      lon_int .. lon_int+1  (degrees)
      lat_int .. lat_int+1  (degrees)
    """
    m = TILE_RE.match(tile_name.strip())
    if not m:
        return None
    res, ns, lat_s, ew, lon_s = m.groups()
    res = int(res)

    lat = int(lat_s)
    lon = int(lon_s)

    if ns == "S":
        lat = -lat
    if ew == "W":
        lon = -lon

    return res, lat, lon

def bbox_intersects_tile(bbox: Tuple[float, float, float, float], lat: int, lon: int) -> bool:
    """
    bbox: (west, south, east, north) in degrees (EPSG:4326)
    tile: [lon, lon+1] x [lat, lat+1]
    """
    west, south, east, north = bbox
    tile_w, tile_s, tile_e, tile_n = lon, lat, lon + 1, lat + 1
    return not (tile_e <= west or tile_w >= east or tile_n <= south or tile_s >= north)

def http_exists(url: str, timeout: int = 60) -> bool:
    """Return True if the URL exists (HTTP 200)."""
    r = requests.head(url, timeout=timeout, allow_redirects=True)
    return r.status_code == 200

def s3_list_keys(bucket: str, prefix: str, timeout: int = 120) -> List[str]:
    """
    List keys using S3 ListObjectsV2 via plain HTTPS (no auth):
      https://<bucket>.s3.amazonaws.com/?list-type=2&prefix=<prefix>

    Returns a list of object keys (strings).
    """
    url = f"https://{bucket}.s3.amazonaws.com/?list-type=2&prefix={prefix}"
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()

    # Parse the XML response
    root = ET.fromstring(r.text)

    # Handle XML namespace if present
    ns = ""
    if root.tag.startswith("{"):
        ns = root.tag.split("}")[0] + "}"

    keys: List[str] = []
    for c in root.findall(f".//{ns}Contents"):
        k = c.find(f"{ns}Key")
        if k is not None and k.text:
            keys.append(k.text)

    return keys

def pick_best_tif_key(keys: List[str], tile: str) -> Optional[str]:
    """
    Pick the most likely DEM .tif from a list of keys under a tile prefix.

    Heuristics:
    - consider only .tif
    - ignore AUXFILES
    - prefer exact "<tile>.tif"
    - otherwise prefer keys ending with "_DEM.tif"
    - else take the first .tif
    """
    tif_keys = [k for k in keys if k.lower().endswith(".tif")]
    tif_keys = [k for k in tif_keys if "/AUXFILES/" not in k]

    preferred = [k for k in tif_keys if k.endswith(f"{tile}.tif")]
    if preferred:
        return preferred[0]

    preferred = [k for k in tif_keys if k.endswith("_DEM.tif")]
    if preferred:
        return preferred[0]

    return tif_keys[0] if tif_keys else None

def download_stream(url: str, out_path: str, timeout: int = 300, retries: int = 3, backoff: float = 2.0) -> bool:
    """
    Stream-download a file to disk.
    Returns True on success, False on 404, raises on repeated other errors.
    """
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=timeout) as r:
                if r.status_code == 404:
                    return False
                r.raise_for_status()

                tmp_path = out_path + ".part"
                with open(tmp_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)

                os.replace(tmp_path, out_path)
                return True

        except requests.RequestException as e:
            if attempt == retries:
                raise
            sleep_s = backoff ** attempt
            print(f"Network error ({attempt}/{retries}) on {url}: {e} -> retry in {sleep_s:.1f}s")
            time.sleep(sleep_s)

    return False

def main():
    parser = argparse.ArgumentParser(
        description="Download Copernicus DEM tiles intersecting an Italy bbox (no auth) from AWS Open Data."
    )
    parser.add_argument(
        "--res", type=int, choices=[10, 30], default=10,
        help="10 = GLO-30 (30m), 30 = GLO-90 (90m). Default: 10"
    )
    parser.add_argument(
        "--out", type=str, default="dem_tiles_it",
        help="Output folder. Default: dem_tiles_it"
    )

    # Approx Italy bbox in degrees (EPSG:4326). Includes Sicily and Sardinia.
    parser.add_argument("--west", type=float, default=6.0)
    parser.add_argument("--south", type=float, default=35.0)
    parser.add_argument("--east", type=float, default=19.5)
    parser.add_argument("--north", type=float, default=48.0)

    parser.add_argument(
        "--limit", type=int, default=0,
        help="Download only the first N tiles (for testing). 0 = all."
    )

    args = parser.parse_args()

    res = args.res
    bucket = "copernicus-dem-30m" if res == 10 else "copernicus-dem-90m"
    tilelist_url = f"https://{bucket}.s3.amazonaws.com/tileList.txt"

    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)

    bbox = (args.west, args.south, args.east, args.north)

    print(f"Bucket: {bucket}")
    print(f"tileList: {tilelist_url}")
    print(f"BBOX (deg): west={bbox[0]}, south={bbox[1]}, east={bbox[2]}, north={bbox[3]}")
    print("Downloading tileList.txt...")

    tilelist = fetch_text(tilelist_url)
    tiles_all = [t.strip() for t in tilelist.splitlines() if t.strip()]

    # Filter tiles by resolution and bbox intersection
    selected: List[Tuple[str, int, int]] = []
    for t in tiles_all:
        parsed = parse_tile_latlon(t)
        if not parsed:
            continue
        r, lat, lon = parsed
        if r != res:
            continue
        if bbox_intersects_tile(bbox, lat, lon):
            selected.append((t, lat, lon))

    # Sort: north->south then west->east (nice ordering)
    selected.sort(key=lambda x: (-x[1], x[2]))

    if args.limit and args.limit > 0:
        selected = selected[:args.limit]

    print(f"Selected tiles: {len(selected)}")

    downloaded = 0
    skipped = 0

    for i, (tile, lat, lon) in enumerate(selected, 1):
        # IMPORTANT: tile names already end with "_DEM", so do NOT append another "_DEM"
        # Common direct file path is: <tile>/<tile>.tif
        direct_key = f"{tile}/{tile}.tif"
        direct_url = f"https://{bucket}.s3.amazonaws.com/{direct_key}"
        out_path = os.path.join(out_dir, f"{tile}.tif")

        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            print(f"[{i}/{len(selected)}] already exists: {os.path.basename(out_path)}")
            downloaded += 1
            continue

        print(f"[{i}/{len(selected)}] {tile} (lat={lat}, lon={lon})")

        # 1) Try direct URL
        if http_exists(direct_url):
            print(f"  -> downloading direct: {direct_key}")
            got = download_stream(direct_url, out_path)
            if got:
                downloaded += 1
            else:
                skipped += 1
            continue

        # 2) Fallback: list keys under tile prefix and pick a .tif
        print("  -> direct not found, listing S3 prefix...")
        keys = s3_list_keys(bucket, prefix=f"{tile}/")
        tif_key = pick_best_tif_key(keys, tile)

        if not tif_key:
            print("  -> no .tif found under prefix (skipped)")
            skipped += 1
            continue

        tif_url = f"https://{bucket}.s3.amazonaws.com/{tif_key}"
        print(f"  -> downloading from listing: {tif_key}")
        got = download_stream(tif_url, out_path)
        if got:
            downloaded += 1
        else:
            skipped += 1

    print("\n=== DONE ===")
    print(f"Downloaded: {downloaded}")
    print(f"Skipped: {skipped}")
    print(f"Output folder: {os.path.abspath(out_dir)}")

# To lunch the script : python3 download_dem.py --res 10 --out dem_it_30m
if __name__ == "__main__":
    main()
