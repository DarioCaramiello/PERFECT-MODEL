import os
import rasterio
import numpy as np   
from rasterio.warp import reproject, Resampling
import pyflwdir
from tqdm import tqdm
import netCDF4

CF_CONVENTIONS = "CF-1.8"

def run_pipeline(path_input, path_out, dem_path, cn_path):
    # Load all file names into a list 
    list_radar_images = load_file_names(path_input)

    print(f"\n======= LIST OF INPUT FILES ========")
    for x in list_radar_images:
        print(f"- {x}")
    print("=====================================\n")


    for x in list_radar_images:
        runoff_t = task_runoff_on_radar(f"{path_input}{os.path.sep}{x}", cn_path, dem_path)

        print("\n=========== RUNOFF INFO ========")
        print(f"data: {runoff_t}")
        print(f"data.shape: {runoff_t.shape}")
        print(f"data.type: {type(runoff_t)}")
        print("======================================\n")

        print(f"- Runoff of {x} Finished.")
        print(f"- Save runoff_0 in a file.")
        file_runoff_name = f"runoff0_{x}.nc"
        path_file_runoff = f"{path_out}{os.path.sep}{file_runoff_name}"
        save_as_netcdf(runoff_t, path_file_runoff, cn_path)
        runoff_acc, profile_dem= task_D8_on_radar(runoff_t, dem_path, path_out)
        print(f"- Cumulated Runoff of {x} Finished.")

        print("\n=========== CUMULATED RUNOFF INFO ========")
        print(f"data: {runoff_acc}")
        print(f"data.shape: {runoff_acc.shape}")
        print(f"data.type: {type(runoff_acc)}")
        print("======================================\n")

        file_runoff_name = f"runoff_acc_{x}.nc"
        path_file_runoff = f"{path_out}{os.path.sep}{file_runoff_name}"
        print(f"- Save runoff at {path_file_runoff} into a netcdf file ..")
        #write_runoff_netcdf(runoff_acc, profile_dem, path_file_runoff)
        save_as_netcdf(runoff_acc, path_file_runoff, cn_path)
        print(f"- Runoff {file_runoff_name} saved!")
        break

        

def task_runoff_on_radar(path, cn_path, dem_path):
    
    '''
    1) Load .tiff file 
    2) Load cn.tiff file
    3) Load dem.tiff file
    4) From VMI to Rain 
    '''

    data_vmi, profile = load_data(path)              # data_vmi --> 2D
    cn, profile = load_data(cn_path)                 # cn --> 2D
    dem, profile = load_data(dem_path)               # data_rain --> 2D
    mask = make_mask(dem)                            # mask -> 2D

    # Check if it is necessary to perform regriding operation
    if data_vmi.shape != dem.shape:
        print(f"The data.shape is different from dem.shape !.")
        print(f"data.shape: {data_vmi.shape} - dem.shape: {dem.shape}")
        print(f"- Performing regriding of radar image on DEM.shape ...")
        data_vmi = regriding(dem_path, path)
    
    print("\n=========== RADAR IMAGE INFO - VMI ========")
    print(f"data: {data_vmi}")
    print(f"data.shape: {data_vmi.shape}")
    print(f"data.type: {type(data_vmi)}")
    print("======================================")
    
    print(f"- Converting from VMI to Rain ...")
    data_rain = from_vmi_to_rain(data_vmi)               # data_rain --> 2D

    '''
    5) Calculate runoff 
        data_rain --> 2D
        cn --> 2D
    '''

    print("\n=========== RADAR IMAGE INFO - RAIN ========")
    print(f"data: {data_rain}")
    print(f"data.shape: {data_rain.shape}")
    print(f"data.type: {type(data_rain)}")
    print("======================================\n")
    print(f"- Calculating runoff of radar image : {path}")

    return runoff(data_rain, cn, mask)
    

def task_D8_on_radar(runoff, dem_path, path_out):

    '''
    6) Calculate or load flow direction 
    7) Calculate D8
    8) Calculate runoff accumulated 
    '''

    # Load dem --> 2D 
    dem, profile_dem = load_data(dem_path)

    # Load or Calculate Flow Direction 
    flow_dir, profile_flowdir = None, None
    print(f"- Calculating the FlwdirRaster object from DEM... ")

    flw_filename = "flw_saved.pkl"
    path_flw = f"{os.path.dirname(dem_path)}{os.path.sep}{flw_filename}"

    # Only for test - in order to not compute at each time the flw. In production flw must be calculate at each time
    flw = None
    if os.path.exists(path_flw) : 
        print("- FlwdirRaster .pkl found ! .. Load .pkl file")
        flw = pyflwdir.FlwdirRaster.load(path_flw)
    else:
        print("- FlwdirRaster .pkl not found ! .. Start to calculate FlwdirRaster object from DEM")
        flw = pyflwdir.from_dem(data=dem, transform=profile_dem['transform'], latlon=True)
        print(f"- FlwdirRaster finished. Saved on .pkl file at : {path_flw}")
        flw.dump(path_flw)

        
    filename_flow_dir = "flow_dir.tiff"          #TODO: To parametrize
    flow_dir_path = f"{os.path.dirname(dem_path)}{os.path.sep}{filename_flow_dir}"


    print(f"- Search Flow Direction .tiff file in {flow_dir_path} ... ")
    if os.path.exists(flow_dir_path):
        print(f"- Flow direction (.tiff) found ...")
        print(f"- Load .tiff flow direction ...")
        flow_dir, profile_flowdir = load_data(flow_dir_path)
    else:
        print(f"- Flow direction (.tiff) not found ... Start of flow direction calculation.")
        with tqdm(total=2, desc="D8") as pbar:

            # flw = pyflwdir.from_dem(data=dem, transform=profile_dem['transform'], latlon=True)
            # pbar.update(1)

            # Calculate D8 -> flow_dir 2D
            flow_dir = flw.to_array(ftype="d8")
            profile_flowdir = profile_dem
            pbar.update(1)
            
            save_tiff(flow_dir, flow_dir_path, profile_dem, filename_flow_dir)
            pbar.update(1)
        
        print(f"- Flow direction calculation finished.")
        print(f"- Flow direction file saved at {flow_dir_path}")

    print("\n=========== FLOWDIR INFO ==========")
    print(f"data: {flow_dir}")
    print(f"data.shape: {flow_dir.shape}")
    print(f"data.type: {type(flow_dir)}")
    print("======================================\n")

    # Calculate accumulated runoff -> runoff_acc 2D
    print(f"Start runoff accumulated calculation ...")
    runoff_acc = flw.accuflux(runoff)
    # save_tiff(runoff_acc, os.path.dirname(dem_path))
    return runoff_acc, profile_dem





#TODO: To separate in another file
# =================
# ==== UTILS ======
# =================

def load_file_names(path):
    return [f for f in os.listdir(path) if f.lower().endswith(".tiff")]

def load_data(path):
    with rasterio.open(path) as src:
        # Read first band into a 2D array.
        data = src.read(1)
        # Copy the metadata profile (CRS, transform, etc.)
        profile = src.profile
    
    return data, profile

def from_vmi_to_rain(V):
    #TODO: to parametrize constants 'a' and 'b'
    a = 200.0
    b = 1.6
    Z = 10 ** (V / 10.0)
    return (Z / a) ** (1.0 / b)

def regriding(dem_path, radar_path):
    with rasterio.open(dem_path) as src:
        profile = src.profile
        transform = src.transform
        crs = src.crs
        width = src.width
        height = src.height

    with rasterio.open(radar_path) as src:
        data = src.read(1) 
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

    return out 
    
# Return -> runoff_mm : np.ndarray 2D , unit mm
def runoff(rain, cn, mask, ia_frac=0.2):

    alpha = 1000.0              #TODO: to parametrize
    beta = 10.0                 #TODO: to parametrize 

    # Pre-processing 
    cn = np.where( (cn <= 0) | (mask ==0), 1e-6, cn)
    rain = np.where(mask==0, 0, rain)

    # cn_mask = np.where(cn <= 0, np.nan, cn)
    #S = alpha / cn_mask - beta
    S = np.maximum( ((alpha / cn) - beta), 0 )
    Ia = ia_frac * S 
    runoff = np.zeros_like(rain, dtype=np.float32)
    valid_mask = (rain > Ia) & (mask == 1)
    runoff[valid_mask] = ((rain[valid_mask] - ia_frac * S[valid_mask]) ** 2) / (rain[valid_mask] + 0.8 * S[valid_mask] + 1e-6)
    #runoff_mm = np.where(rain > Ia, (rain - Ia) ** 2 / (rain - Ia + S), 0.0)

    return runoff



#TODO: To separate in another file
# =====================================
# ====== FILE MANIPULATION ============
# =====================================
# data --> 2D 
def save_tiff(data, store_path, profile_dem, name_file="flow_dir.tiff"):

    with rasterio.open(
        store_path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype=data.dtype,
        crs=profile_dem['crs'],
        transform=profile_dem['transform'],
    ) as dst:
        dst.write(data, 1)

def make_mask(dem):
    return (dem > 0).astype(np.uint8)


def save_as_netcdf(data, output_path, reference_file, variable_name="runoff", timestamp=None):
    """
    Salva un array NumPy come file NetCDF (.nc) in formato CF-like, assicurando che la
    variabile principale sia geo2D/geo3D (time, latitude, longitude) e che siano scritte
    le statistiche pixel-wise (min/mean/max) come variabili 2D (latitude, longitude).

    Parametri:
        data: array 2D (y,x) oppure 3D (time,y,x). Se 2D viene convertito a (1,y,x).
        output_path: percorso del file di output (es. "out.nc")
        reference_file: file raster (tiff) di riferimento per georeferenziazione
        variable_name: nome della variabile principale (es. "runoff" o "floodrisk")
        timestamp: None, singolo valore (str/int/datetime) o lista di valori con lunghezza == time
                   - se None verrà impostata una dimensione time con valori placeholder 0..nt-1
                   - per stringhe formato accettato: "YYYYmmddZHHMM" oppure ISO parsable

    Ritorna:
        dict con chiavi:
          - "pixel_min", "pixel_mean", "pixel_max": numpy array 2D delle statistiche per pixel
          - "output_path": percorso del file scritto
    """

    # Normalizza la forma dei dati: 2D -> 3D con dimensione time = 1
    arr = np.asarray(data)
    if arr.ndim == 2:
        data3 = arr[np.newaxis, :, :].astype(np.float32)
    elif arr.ndim == 3:
        data3 = arr.astype(np.float32)
    else:
        raise ValueError("`data` deve essere 2D (y,x) o 3D (time,y,x)")

    nt, nrows, ncols = data3.shape

    # Ottieni georeferenziazione e CRS dal file di riferimento
    with rasterio.open(reference_file) as src:
        transform = src.transform
        crs = src.crs
        x_min, y_max = transform * (0, 0)
        x_max, y_min = transform * (ncols, nrows)

    # Creiamo i vettori lon/lat dal transform (lineari)
    lon = np.linspace(x_min, x_max, ncols, dtype=np.float32)
    lat = np.linspace(y_max, y_min, nrows, dtype=np.float32)

    # Helper per convertire timestamp in "hours since 1900-01-01"
    def to_hours_since_1900(t):
        ref_date = datetime(1900, 1, 1)
        if isinstance(t, int):
            return int(t)
        if isinstance(t, str):
            # prova formato YYYYmmddZHHMM altrimenti ISO
            try:
                dt = datetime.strptime(t, "%Y%m%dZ%H%M")
            except Exception:
                dt = datetime.fromisoformat(t)
        elif isinstance(t, datetime):
            dt = t
        else:
            dt = datetime.fromisoformat(str(t))
        return int((dt - ref_date).total_seconds() / 3600)

    # Apri NetCDF e scrivi i dati in formato CF-like
    with netCDF4.Dataset(output_path, "w", format="NETCDF4") as nc:
        # Dimensioni
        nc.createDimension("time", nt)
        nc.createDimension("latitude", nrows)
        nc.createDimension("longitude", ncols)

        # Variabili coordinate
        time_var = nc.createVariable("time", "i4", ("time",))
        lat_var = nc.createVariable("latitude", "f4", ("latitude",))
        lon_var = nc.createVariable("longitude", "f4", ("longitude",))

        # Attributi delle coordinate
        lat_var.units = "degrees_north"
        lat_var.standard_name = "latitude"
        lon_var.units = "degrees_east"
        lon_var.standard_name = "longitude"

        lat_var[:] = lat
        lon_var[:] = lon

        # Gestione della variabile time
        time_var.units = "hours since 1900-01-01 00:00:0.0"
        time_var.long_name = "time"
        if timestamp is None:
            time_var[:] = np.arange(nt, dtype=np.int32)
        else:
            # se timestamp è una lista/array con lunghezza nt -> converti
            if hasattr(timestamp, "__len__") and not isinstance(timestamp, (str, bytes)):
                if len(timestamp) != nt:
                    raise ValueError("Lunghezza di `timestamp` diversa dalla dimensione time dei dati")
                time_var[:] = np.array([to_hours_since_1900(t) for t in timestamp], dtype=np.int32)
            else:
                base = to_hours_since_1900(timestamp)
                time_var[:] = np.arange(base, base + nt, dtype=np.int32)

        # Variabile principale (time, latitude, longitude)
        main_var = nc.createVariable(variable_name, "f4", ("time", "latitude", "longitude"), zlib=True, complevel=4)
        # Impostazione units: compatibile con il tuo uso (runoff in mm, floodrisk normalizzato)
        if variable_name.lower() in ("floodrisk", "flood"):
            main_var.units = "normalized_flood"
        else:
            main_var.units = "mm"
        main_var.long_name = f"{variable_name} per pixel"
        main_var.coordinates = "latitude longitude"

        # Aggiungi info CRS se disponibile (scrive WKT come variabile 'crs' se possibile)
        if crs is not None:
            try:
                crs_var = nc.createVariable("crs", "i4")
                crs_var.spatial_ref = crs.to_wkt()
                main_var.grid_mapping = "crs"
            except Exception:
                # non critico se fallisce
                pass

        # Scrivi i dati (ordine: time, latitude, longitude)
        main_var[:, :, :] = data3

        # Calcola statistiche pixel-wise lungo la dimensione time
        pix_min = np.min(data3, axis=0).astype(np.float32)
        pix_mean = np.mean(data3, axis=0).astype(np.float32)
        pix_max = np.max(data3, axis=0).astype(np.float32)

        # Scrivi le statistiche come variabili 2D (latitude, longitude)
        vmin = nc.createVariable(f"{variable_name}_min", "f4", ("latitude", "longitude"), zlib=True, complevel=4)
        vmean = nc.createVariable(f"{variable_name}_mean", "f4", ("latitude", "longitude"), zlib=True, complevel=4)
        vmax = nc.createVariable(f"{variable_name}_max", "f4", ("latitude", "longitude"), zlib=True, complevel=4)

        units = main_var.units
        vmin.units = units
        vmean.units = units
        vmax.units = units

        vmin.long_name = f"Pixel-wise minimum of {variable_name} over time"
        vmean.long_name = f"Pixel-wise mean of {variable_name} over time"
        vmax.long_name = f"Pixel-wise maximum of {variable_name} over time"

        vmin[:, :] = pix_min
        vmean[:, :] = pix_mean
        vmax[:, :] = pix_max

    # Ritorna le statistiche (pixel-wise) insieme al percorso del file creato
    return {
        "pixel_min": pix_min,
        "pixel_mean": pix_mean,
        "pixel_max": pix_max,
        "output_path": output_path
    }