import argparse
import rasterio
from rasterio.windows import from_bounds
from rasterio.enums import Resampling


def parser_args():
    parser = argparse.ArgumentParser(description=" ")
    parser.add_argument("--path-in", type=str, default="input.tif", help="Input .tif/.tiff file.")
    parser.add_argument("--path-out", type=str, default="output.tiff", help="Output .tif/.tiff file.")
    parser.add_argument("--box-minx", type=float, default=3952097.76, help="Coordinate Ovest in your CRS.")
    parser.add_argument("--box-miny", type=float, default=1327857.87, help="Coordinate Sud in your CRS.")
    parser.add_argument("--box-maxx", type=float, default=5149353.00, help="Coordinate Est in your CRS.")
    parser.add_argument("--box-maxy", type=float, default=2806039.77, help="Coordinate Nord in your CRS.")

    return parser.parse_args()

def crop_geotiff_by_bbox(
    in_tif: str,
    out_tif: str,
    bbox: tuple[float, float, float, float],  # (minx, miny, maxx, maxy) nel CRS del raster
    clamp_to_raster: bool = True
):
    minx, miny, maxx, maxy = bbox

    with rasterio.open(in_tif) as src:
        # Crea la "window" (finestra) dal bounding box usando transform del raster
        win = from_bounds(minx, miny, maxx, maxy, transform=src.transform)

        # (Opzionale) limita la finestra ai bordi del raster per evitare errori se sfora
        if clamp_to_raster:
            win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))

        # Legge i dati nella finestra
        data = src.read(window=win)

        # Calcola il nuovo transform della porzione estratta
        new_transform = src.window_transform(win)

        # Prepara il profilo di output mantenendo CRS, dtype, ecc.
        profile = src.profile.copy()
        profile.update({
            "height": data.shape[1],
            "width": data.shape[2],
            "transform": new_transform
        })

        # Scrive il nuovo GeoTIFF georeferenziato
        with rasterio.open(out_tif, "w", **profile) as dst:
            dst.write(data)


def main():
    args = parser_args()
    crop_geotiff_by_bbox(in_tif=args.path_in, out_tif=args.path_out, bbox=(args.box_minx, args.box_miny, args.box_maxx, args.box_maxy)) 

if __name__ == '__main__':
    main()

