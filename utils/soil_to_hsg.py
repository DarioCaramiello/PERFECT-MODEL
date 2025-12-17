import numpy as np
import rasterio
import argparse


def parse_args():
    parser = argparse.ArgumentParser(description=" ")
    parser.add_argument("--soil-path", type=str, default="soil.tif", help=" ")
    parser.add_argument("--hsg-out", type=str, default="hsg_out.tif", help=" ")

    return parser.parse_args()


# Output encoding:
# 1 = A, 2 = B, 3 = C, 4 = D, 0 = NoData
OUT_NODATA = 0

def read_unique_codes(src, band=1):
    """Read unique soil codes efficiently by scanning block windows."""
    nodata = src.nodata
    codes = set()

    for _, window in src.block_windows(band):
        a = src.read(band, window=window)

        # Remove NoData if defined
        if nodata is not None:
            a = a[a != nodata]

        # Skip empty blocks
        if a.size == 0:
            continue

        codes.update(np.unique(a).tolist())

    return sorted(codes)

def build_soil_to_hsg_heuristic(codes):
    """
    Build a heuristic mapping soil_code -> HSG_code (A=1,B=2,C=3,D=4).

    Heuristic assumption: lower soil codes = more permeable (A),
                          higher soil codes = less permeable (D).
    This is NOT guaranteed unless your dataset is designed that way.
    """
    n = len(codes)
    if n == 0:
        return {}

    # If only 1 code, map it to B by default (neutral choice)
    if n == 1:
        return {codes[0]: 2}

    # Split codes into 4 groups as evenly as possible
    # Example: if you have 9 codes, boundaries distribute them across A,B,C,D.
    idx = np.linspace(0, n, 5, dtype=int)  # 0..n split into 4 bins
    bins = [
        codes[idx[0]:idx[1]],  # A
        codes[idx[1]:idx[2]],  # B
        codes[idx[2]:idx[3]],  # C
        codes[idx[3]:idx[4]],  # D
    ]

    soil_to_hsg = {}
    for code in bins[0]:
        soil_to_hsg[code] = 1
    for code in bins[1]:
        soil_to_hsg[code] = 2
    for code in bins[2]:
        soil_to_hsg[code] = 3
    for code in bins[3]:
        soil_to_hsg[code] = 4

    return soil_to_hsg

def write_hsg_raster(soil_path, out_path, soil_to_hsg):
    """Create HSG.tif aligned with soil.tif using a lookup dictionary."""
    with rasterio.open(soil_path) as src:
        soil_nodata = src.nodata

        # Prepare output profile: same georeferencing as input
        profile = src.profile.copy()
        profile.update(
            dtype=rasterio.uint8,
            count=1,
            nodata=OUT_NODATA,
            compress="deflate"
        )

        with rasterio.open(out_path, "w", **profile) as dst:
            for _, window in src.block_windows(1):
                soil = src.read(1, window=window)

                # Initialize output block with NoData
                hsg = np.full(soil.shape, OUT_NODATA, dtype=np.uint8)

                # Valid mask (exclude input NoData)
                valid = np.ones(soil.shape, dtype=bool)
                if soil_nodata is not None:
                    valid &= (soil != soil_nodata)

                # Apply mapping
                # Note: any valid soil code not present in soil_to_hsg will remain OUT_NODATA
                for soil_code, hsg_code in soil_to_hsg.items():
                    hsg[valid & (soil == soil_code)] = hsg_code

                dst.write(hsg, 1, window=window)


def main():
    args = parse_args()
    with rasterio.open(args.soil_path) as src:
        codes = read_unique_codes(src)

    print("Unique soil codes found:", codes)

    SOIL_TO_HSG = build_soil_to_hsg_heuristic(codes)

    print("\nHeuristic SOIL_TO_HSG mapping (edit if needed):")
    for k in sorted(SOIL_TO_HSG.keys()):
        print(f"  {k} -> {SOIL_TO_HSG[k]}")

    write_hsg_raster(args.soil_path, args.hsg_out, SOIL_TO_HSG)
    print("\nCreated:", args.hsg_out)



if __name__ == '__main__':
    main()
