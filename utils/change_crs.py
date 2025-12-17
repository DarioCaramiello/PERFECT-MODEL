import argparse
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling


def parse_args():
    parser = argparse.ArgumentParser(description=" ")
    parser.add_argument("--path-in", type=str, default="./input.tif", help=" ")
    parser.add_argument("--path-out", type=str, default="./output.tif", help=" ")
    parser.add_argument("--new-crs", type=str, default="EPSG:4326", help="New pojection (ex. EPSG:4326).")
    parser.add_argument("--resampling", type=str) 

    return parser.parse_args()


def reproject_geotiff(
    in_tif: str,
    out_tif: str,
    dst_crs: str = "EPSG:4326",
    resampling=Resampling.nearest
):
    with rasterio.open(in_tif) as src:
        # Calcola transform, width, height del raster riproiettato
        transform, width, height = calculate_default_transform(
            src.crs,
            dst_crs,
            src.width,
            src.height,
            *src.bounds
        )

        # Copia il profilo e aggiorna i parametri
        profile = src.profile.copy()
        profile.update({
            "crs": dst_crs,
            "transform": transform,
            "width": width,
            "height": height
        })

        with rasterio.open(out_tif, "w", **profile) as dst:
            for i in range(1, src.count + 1):
                reproject(
                    source=rasterio.band(src, i),
                    destination=rasterio.band(dst, i),
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=transform,
                    dst_crs=dst_crs,
                    resampling=resampling
                )



def main():
    args = parse_args()
    reproject_geotiff(args.path_in, args.path_out, args.new_crs, Resampling.bilinear)


if __name__ == '__main__':
    main()
