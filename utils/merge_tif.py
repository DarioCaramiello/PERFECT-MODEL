#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Merge (mosaic) many GeoTIFF tiles into a single GeoTIFF, preserving georeferencing.

Requirements:
  pip install rasterio numpy

Example:
  python merge_dem.py --input dem_it_30m --output dem_italy.tif
  python merge_dem.py --input dem_it_30m --output dem_italy_cog.tif --cog
"""

import os
import glob
import argparse
import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.enums import Resampling

def main():
    parser = argparse.ArgumentParser(description="Merge GeoTIFF tiles into a single georeferenced GeoTIFF.")
    parser.add_argument("--input", required=True, help="Input folder containing .tif tiles")
    parser.add_argument("--output", required=True, help="Output GeoTIFF path (e.g., dem_italy.tif)")
    parser.add_argument("--pattern", default="*.tif", help="Glob pattern for input tiles (default: *.tif)")
    parser.add_argument("--resampling", default="nearest",
                        choices=["nearest", "bilinear", "cubic"],
                        help="Resampling method if needed (default: nearest)")
    parser.add_argument("--cog", action="store_true",
                        help="Write output as a Cloud Optimized GeoTIFF (COG)")
    parser.add_argument("--compress", default="deflate",
                        choices=["deflate", "lzw", "zstd", "none"],
                        help="Compression for output (default: deflate)")
    parser.add_argument("--bigtiff", action="store_true", help="Force BigTIFF output (recommended for large mosaics)")
    args = parser.parse_args()

    in_pattern = os.path.join(args.input, args.pattern)
    files = sorted(glob.glob(in_pattern))

    if not files:
        raise SystemExit(f"No files found: {in_pattern}")

    resampling_map = {
        "nearest": Resampling.nearest,
        "bilinear": Resampling.bilinear,
        "cubic": Resampling.cubic,
    }
    resampling = resampling_map[args.resampling]

    # Open all datasets
    srcs = [rasterio.open(fp) for fp in files]

    # Basic checks: all CRS should match (Copernicus DEM tiles normally do)
    crs_set = {str(s.crs) for s in srcs}
    if len(crs_set) != 1:
        for s in srcs:
            print(f"{os.path.basename(s.name)} CRS: {s.crs}")
        raise SystemExit("Input tiles have different CRS. Reproject first (or add a reprojection step).")

    # Merge into one array + transform
    # NOTE: merge returns (mosaic, out_transform). Mosaic shape: (bands, height, width)
    mosaic, out_transform = merge(srcs, resampling=resampling)

    # Use metadata from the first tile as a base
    meta = srcs[0].meta.copy()
    meta.update({
        "height": mosaic.shape[1],
        "width": mosaic.shape[2],
        "transform": out_transform,
        "count": mosaic.shape[0],
    })

    # Output options
    compress = None if args.compress == "none" else args.compress
    if args.cog:
        meta["driver"] = "COG"
        if compress:
            meta["compress"] = compress
        if args.bigtiff:
            meta["bigtiff"] = "YES"
    else:
        meta["driver"] = "GTiff"
        meta["tiled"] = True
        if compress:
            meta["compress"] = compress
        if args.bigtiff:
            meta["bigtiff"] = "YES"

    # Keep nodata if present in source
    # (Copernicus DEM often has nodata; this preserves it)
    nodata = srcs[0].nodata
    if nodata is not None:
        meta["nodata"] = nodata

    # Write output
    out_path = args.output
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    with rasterio.open(out_path, "w", **meta) as dst:
        dst.write(mosaic)

        # Preserve common tags if present
        # (Not all tags are critical; georeferencing is already in CRS/transform)
        try:
            dst.update_tags(**srcs[0].tags())
        except Exception:
            pass

    for s in srcs:
        s.close()

    print(f"Done. Wrote: {os.path.abspath(out_path)}")
    print(f"CRS: {meta.get('crs')}")
    print(f"Transform: {out_transform}")


# To lunch script : python3 merge_tif.py --input dem_it_30m --output dem_italy.tif --bigtiff
if __name__ == "__main__":
    main()
