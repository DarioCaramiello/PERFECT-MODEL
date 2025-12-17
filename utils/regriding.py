import argparse
import rasterio
from rasterio.warp import reproject, Resampling
import numpy as np



def parse_args():

    parser = argparse.ArgumentParser(description="")

    parser.add_argument("--target", type=str)
    parser.add_argument("--regriding", type=str)
    parser.add_argument("--out", type=str)


    return parser.parse_args()


def main():

    args = parse_args()

    print("===========Regriding================")
    print(f"DEM: {args.target}")
    print(f"FILE: {args.regriding}")
    print(f"OUT: {args.out}")
    print("=====================================")

    target = args.target        
    regriding = args.regriding 

    with rasterio.open(target) as src_ref:
        profile = src_ref.profile
        transform = src_ref.transform
        crs = src_ref.crs
        width = src_ref.width
        height = src_ref.height

    with rasterio.open(regriding) as src:
        data = src.read(1)

        # array di output con dimensioni del raster piccolo
        out = np.empty((height, width), dtype=data.dtype)

        reproject(
            source=data,
            destination=out,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=transform,
            dst_crs=crs,
            resampling=Resampling.bilinear
        )

    # salvo il raster ricampionato
    with rasterio.open(args.out, "w", **profile) as dst:
        dst.write(out, 1)


if __name__ == "__main__":
    main()