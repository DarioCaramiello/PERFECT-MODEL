"""
Compute SCS Curve Number (CNII) raster from:
- CORINE Land Cover raster (CLC codes)
- Hydrologic Soil Group (HSG) raster coded as: 1=A, 2=B, 3=C, 4=D

Output:
- cn.tif (uint8), nodata=255

"""
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
import argparse


def parse_args():
    parser = argparse.ArgumentParser(description=" ")
    parser.add_argument("--landcover", type=str, default="land_cover.tif", help=" ")
    parser.add_argument("--soil", type=str, default="soil.tif", help=" ")
    parser.add_argument("--out-cn", type=str, default="cn.tif", help=" ")

    return parser.parse_args()

# ---------------------------
# Lookup table: (CLC_code, HSG_code) -> CN (CNII)
# HSG_code: 1=A, 2=B, 3=C, 4=D
#
# NOTE:
# This is an example crosswalk consistent with common SCS-CN practice
# adapted to CORINE classes. If your project requires a specific official
# table, replace values accordingly.
# ---------------------------
cn_lookup = {
    # 1) ARTIFICIAL SURFACES
    (111, 1): 77, (111, 2): 85, (111, 3): 90, (111, 4): 92,
    (112, 1): 72, (112, 2): 81, (112, 3): 88, (112, 4): 91,

    (121, 1): 81, (121, 2): 88, (121, 3): 91, (121, 4): 93,
    (122, 1): 81, (122, 2): 88, (122, 3): 91, (122, 4): 93,
    (123, 1): 81, (123, 2): 88, (123, 3): 91, (123, 4): 93,
    (124, 1): 77, (124, 2): 85, (124, 3): 90, (124, 4): 92,

    # Transport units / road and rail networks, port areas, airports (highly impervious)
    (131, 1): 98, (131, 2): 98, (131, 3): 98, (131, 4): 98,
    (132, 1): 98, (132, 2): 98, (132, 3): 98, (132, 4): 98,
    (133, 1): 98, (133, 2): 98, (133, 3): 98, (133, 4): 98,

    # Mineral extraction sites / dump sites / construction sites (treated as disturbed ground)
    (141, 1): 77, (141, 2): 86, (141, 3): 91, (141, 4): 94,
    (142, 1): 77, (142, 2): 86, (142, 3): 91, (142, 4): 94,

    # 2) AGRICULTURAL AREAS
    (211, 1): 67, (211, 2): 78, (211, 3): 85, (211, 4): 89,
    (212, 1): 67, (212, 2): 78, (212, 3): 85, (212, 4): 89,
    (213, 1): 67, (213, 2): 78, (213, 3): 85, (213, 4): 89,

    (221, 1): 64, (221, 2): 75, (221, 3): 82, (221, 4): 86,
    (222, 1): 64, (222, 2): 75, (222, 3): 82, (222, 4): 86,
    (223, 1): 64, (223, 2): 75, (223, 3): 82, (223, 4): 86,

    (231, 1): 49, (231, 2): 69, (231, 3): 79, (231, 4): 84,

    (241, 1): 57, (241, 2): 73, (241, 3): 82, (241, 4): 86,
    (242, 1): 57, (242, 2): 73, (242, 3): 82, (242, 4): 86,
    (243, 1): 57, (243, 2): 73, (243, 3): 82, (243, 4): 86,

    # 3) FORESTS AND SEMI-NATURAL AREAS
    (311, 1): 30, (311, 2): 55, (311, 3): 70, (311, 4): 77,
    (312, 1): 36, (312, 2): 60, (312, 3): 73, (312, 4): 79,
    (313, 1): 32, (313, 2): 58, (313, 3): 72, (313, 4): 78,

    (321, 1): 39, (321, 2): 61, (321, 3): 74, (321, 4): 80,
    (322, 1): 49, (322, 2): 69, (322, 3): 79, (322, 4): 84,
    (323, 1): 45, (323, 2): 67, (323, 3): 78, (323, 4): 83,
    (324, 1): 45, (324, 2): 67, (324, 3): 78, (324, 4): 83,

    # 4) WETLANDS
    (411, 1): 100, (411, 2): 100, (411, 3): 100, (411, 4): 100,
    (412, 1): 100, (412, 2): 100, (412, 3): 100, (412, 4): 100,

    # 5) WATER BODIES
    (511, 1): 100, (511, 2): 100, (511, 3): 100, (511, 4): 100,
    (512, 1): 100, (512, 2): 100, (512, 3): 100, (512, 4): 100,
    (521, 1): 100, (521, 2): 100, (521, 3): 100, (521, 4): 100,
    (522, 1): 100, (522, 2): 100, (522, 3): 100, (522, 4): 100,
    (523, 1): 100, (523, 2): 100, (523, 3): 100, (523, 4): 100,
}


def align_hsg_to_landcover(hsg_src, lc_profile):
    """
    Reproject/resample the HSG raster onto the landcover grid.
    Uses nearest-neighbor because HSG is categorical.
    """
    hsg_aligned = np.full((lc_profile["height"], lc_profile["width"]), 0, dtype=np.int16)

    reproject(
        source=rasterio.band(hsg_src, 1),
        destination=hsg_aligned,
        src_transform=hsg_src.transform,
        src_crs=hsg_src.crs,
        dst_transform=lc_profile["transform"],
        dst_crs=lc_profile["crs"],
        dst_nodata=0,
        resampling=Resampling.nearest,
    )
    return hsg_aligned


def main():
    args = parse_args()
    # Read landcover
    with rasterio.open(args.landcover) as lc_src:
        lc = lc_src.read(1)
        lc_profile = lc_src.profile.copy()
        lc_nodata = lc_src.nodata

        # Read and align HSG to landcover grid
        with rasterio.open(args.soil) as hsg_src:
            hsg = align_hsg_to_landcover(hsg_src, lc_profile)
            hsg_nodata = hsg_src.nodata

    # Prepare output CN array
    out_nodata = 255  # common choice for uint8 nodata
    cn = np.full(lc.shape, out_nodata, dtype=np.uint8)
    #cn = np.zeros(lc.shape, dtype=np.uint8)

    # Build valid mask (exclude nodata and invalid HSG)
    valid = np.ones(lc.shape, dtype=bool)

    if lc_nodata is not None:
        valid &= (lc != lc_nodata)

    if hsg_nodata is not None:
        valid &= (hsg != hsg_nodata)

    valid &= np.isin(hsg, [1, 2, 3, 4])

    # Compute CN by applying the lookup table
    # This loops over keys but is still efficient for categorical rasters.
    for (clc_code, hsg_code), cn_val in cn_lookup.items():
        mask = valid & (lc == clc_code) & (hsg == hsg_code)
        if np.any(mask):
            cn[mask] = np.uint8(cn_val)

    # Optional: warn if some valid pixels remain unmapped (CLC code not in lookup)
    unmapped = valid & (cn == out_nodata)
    if np.any(unmapped):
        unique_unmapped = np.unique(lc[unmapped])
        print(
            "WARNING: Some CLC codes present in the raster were not found in cn_lookup.\n"
            f"Unmapped CLC codes (unique): {unique_unmapped.tolist()}\n"
            "Those pixels were set to nodata=255."
        )

    # Write output GeoTIFF
    out_profile = lc_profile.copy()
    out_profile.update(
        dtype=rasterio.uint8,
        count=1,
        nodata=out_nodata,
        compress="deflate",
        predictor=2,
        tiled=True,
    )

    with rasterio.open(args.out_cn, "w", **out_profile) as dst:
        dst.write(cn, 1)

    print(f"Done. Wrote CN raster: {args.out_cn}")


if __name__ == "__main__":
    main()

