import argparse
import numpy as np
import rasterio


def parse_args():
    parser = argparse.ArgumentParser(description=" ")
    parser.add_argument("--soil-path", type=str, default="soil.tif", help=" ")
    return parser.parse_args()


def show_soil_codes(soil_path: str):
    vals = set()
    with rasterio.open(soil_path) as src:
        nodata = src.nodata
        for _, w in src.block_windows(1):
            a = src.read(1, window=w)
            if nodata is not None:
                a = a[a != nodata]
            vals.update(np.unique(a).tolist())
    return sorted(vals)


def main():
    args = parse_args()
    print(f"Codes founded : {show_soil_codes(args.soil_path)}")

if __name__ == '__main__':
    main()
