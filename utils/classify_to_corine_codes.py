import argparse
import sys
import numpy as np
import rasterio

#(1,...,44) -> (1,...,44) Corine codes.
CLC_MAP = {
    1: 111,  2: 112,  3: 121,  4: 122,  5: 123,  6: 124,
    7: 131,  8: 132,  9: 133, 10: 141, 11: 142,
    12: 211, 13: 212, 14: 213, 15: 221, 16: 222, 17: 223,
    18: 231, 19: 241, 20: 242, 21: 243, 22: 244,
    23: 311, 24: 312, 25: 313, 26: 321, 27: 322, 28: 323, 29: 324,
    30: 331, 31: 332, 32: 333, 33: 334, 34: 335,
    35: 411, 36: 412, 37: 421, 38: 422, 39: 423,
    40: 511, 41: 512, 42: 521, 43: 522, 44: 523
}

def parse_args():
    parser = argparse.ArgumentParser(description="Reclassify a land-cover raster (classes 1..44) to CORINE/CLC Level 3 codes.")
    parser.add_argument("--raster", type=str, default="raset_1_44_base.tif", help=" ")
    parser.add_argument("--out-corine", type=str, default="raset_1_44_corine.tif", help=" ")
    
    return parser.parse_args()



def build_lut(max_val: int) -> np.ndarray:
    """Costruisce una lookup table (LUT) per riclassificare velocemente."""
    lut = np.zeros(max_val + 1, dtype=np.uint16)
    for k, v in CLC_MAP.items():
        if k <= max_val:
            lut[k] = np.uint16(v)
    return lut

def main():
    args = parse_args()
    with rasterio.open(args.raster) as src:
        arr = src.read(1)
        meta = src.meta.copy()
        nodata = src.nodata

    # NoData mask (if defined)
    if nodata is not None:
        nodata_mask = (arr == nodata)
    else:
        nodata_mask = np.zeros(arr.shape, dtype=bool)

    # Check for unexpected values
    valid_mask = ~nodata_mask
    if valid_mask.any():
        values = np.unique(arr[valid_mask])
        invalid = values[(values < 1) | (values > 44)]
        if invalid.size > 0:
            msg = (
                f"Found values outside range 1..44 (excluding NoData): "
                f"{invalid[:20]}{'...' if invalid.size > 20 else ''}"
            )
            if args.strict:
                print("ERROR:", msg, file=sys.stderr)
                sys.exit(2)
            else:
                print("WARNING:", msg, file=sys.stderr)
                print("Out-of-range values will be set to 0 in the output.", file=sys.stderr)

    # Reclassification using LUT
    max_val = int(np.nanmax(arr[~nodata_mask])) if (~nodata_mask).any() else 0
    lut = build_lut(max_val=max(max_val, 44))
    out = np.zeros(arr.shape, dtype=np.uint16)

    # LUT indexing requires non-negative integers
    arr_int = arr.astype(np.int64, copy=False)
    safe = (~nodata_mask) & (arr_int >= 0) & (arr_int < lut.size)
    out[safe] = lut[arr_int[safe]]

    # Restore NoData in output (if input had it)
    out_nodata = 0
    if nodata is not None:
        out[nodata_mask] = out_nodata

    # Write output raster
    meta.update(
        dtype=rasterio.uint16,
        nodata=out_nodata,
        compress="DEFLATE",
        predictor=2
    )

    with rasterio.open(args.out_corine, "w", **meta) as dst:
        dst.write(out, 1)

    print(f"Done: {args.out_corine}")
    if nodata is not None:
        print(f"Output NoData value = {out_nodata}")


if __name__ == '__main__':
    main()
