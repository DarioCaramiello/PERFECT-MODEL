

1. Load the python 3.11 module ( to Rainbow )
```bash
module load python/3.11.14
```

2. Load the openssl Module ( to Rainbow )
```bash
module load openssl/3.6.0
```

3. Active virtual environmnet 
```bash
. venv/bin/activate
```

4. download DEM 
```bash
python3 download_dem.py --res 10 --out dem_it_30m
```
or 

```bash
python3 download_dem.py --res 30 --out dem_it_90m
```

5. download most recent Land Cover 
    https://land.copernicus.eu/en/products/corine-land-cover/clc2018#download

6. Clip the LAND to extract only the Italy ( or other )


7. Perform regriding of Land Cover on the DEM 
```bash
python3 utils/regriding.py --target DEM --regriding LAND_CLIPPED --out land_regrid.py
```

8. 
