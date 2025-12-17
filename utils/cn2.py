import numpy as np
import pandas as pd
import rasterio
import argparse


# ----------------------------
# 1) CN table (TR-55 derived, ARC/AMC II)
#    Source commonly reproduced from TR-55 tables. :contentReference[oaicite:2]{index=2}
# ----------------------------
CN_TR55_SIMPLE = {
    # key: {HSG_letter: CN2}
    "open_space": {"A": 44, "B": 65, "C": 77, "D": 82},
    "meadow":     {"A": 30, "B": 58, "C": 71, "D": 78},
    "agriculture_generic": {"A": 59, "B": 71, "C": 79, "D": 83},
    "forest":     {"A": 36, "B": 60, "C": 73, "D": 79},
    "commercial_85imp": {"A": 89, "B": 92, "C": 94, "D": 95},
    "industrial_72imp": {"A": 81, "B": 88, "C": 91, "D": 93},
    "institutional_50imp": {"A": 71, "B": 82, "C": 88, "D": 90},

    # residenziale per "lot size" / % impervious (scelta che impatta parecchio!)
    "res_1_8ac_or_less_65imp": {"A": 77, "B": 85, "C": 90, "D": 92},
    "res_1_8_to_1_3ac_34imp": {"A": 59, "B": 74, "C": 82, "D": 87},
    "res_1_3_to_1ac_23imp":   {"A": 53, "B": 69, "C": 80, "D": 85},
    "res_1_to_4ac_12imp":     {"A": 46, "B": 66, "C": 78, "D": 82},

    # superfici totalmente impermeabili (TR-55: CN ~98)
    "impervious": {"A": 98, "B": 98, "C": 98, "D": 98},
}


def parse_args():
    parser = argparse.ArgumentParser(description=" ")
    parser.add_argument("--landcover", type=str, default="land.tif", help=" ")
    parser.add_argument("--hsg", type=str, default="hsg.tif", help=" ")
    parser.add_argument("--lookup-table", type=str, default="lookup_table.csv", help=" ")
    parser.add_argument("--out-cn", type=str, default="cn.tif", help=" ")

    return parser.parse_args()

# ----------------------------
# 2) CORINE -> TR-55 cover key (DEFAULT crosswalk)
#    Questa parte NON è "ufficiale TR-55": è una convenzione ragionevole e modificabile.
# ----------------------------
def default_corine_to_tr55_key(urban_res_key="res_1_8_to_1_3ac_34imp"):
    """
    urban_res_key: scegli come trattare il residenziale 'discontinuous' (112).
    Opzioni utili:
      - "res_1_8ac_or_less_65imp"
      - "res_1_8_to_1_3ac_34imp"
      - "res_1_3_to_1ac_23imp"
      - "res_1_to_4ac_12imp"
    """
    m = {}

    # --- Artificial surfaces ---
    m[111] = "impervious"            # Continuous urban fabric
    m[112] = urban_res_key           # Discontinuous urban fabric (scelta!)
    m[121] = "industrial_72imp"       # Industrial or commercial units
    m[122] = "commercial_85imp"       # Road and rail networks (proxy impervious/commercial-ish)
    m[123] = "commercial_85imp"       # Port areas
    m[124] = "commercial_85imp"       # Airports
    m[131] = "impervious"            # Mineral extraction sites (spesso nudo/compattato: proxy alta risposta)
    m[132] = "impervious"            # Dump sites
    m[133] = "impervious"            # Construction sites
    m[141] = "open_space"            # Green urban areas
    m[142] = "open_space"            # Sport and leisure facilities

    # --- Agricultural areas ---
    # (qui uso "agriculture_generic" come default semplice)
    for code in [211, 212, 213, 221, 222, 223, 231, 241, 242, 243, 244]:
        m[code] = "agriculture_generic"

    # --- Forest and semi natural areas ---
    for code in [311, 312, 313]:
        m[code] = "forest"
    for code in [321, 322, 323, 324]:
        m[code] = "meadow"           # grassland/heath/sclerophyllous -> proxy prato/pascolo (semplice)
    for code in [331, 332, 333, 334, 335]:
        m[code] = "impervious"       # rocce/sabbie/bruciato/ghiacci: proxy runoff alto (semplice)

    # --- Wetlands / Water bodies ---
    for code in [411, 412, 421, 422, 423]:
        m[code] = "impervious"       # in pratica spesso water/wet -> non CN classico; qui proxy alto

    for code in [511, 512, 521, 522, 523]:
        m[code] = "impervious"       # acqua -> proxy alto (se hai acqua, spesso la mascheri fuori)

    return m


# ----------------------------
# 3) Utilities
# ----------------------------
def hsg_to_letter(hsg_value, mapping=None):
    """
    mapping di default: 1->A, 2->B, 3->C, 4->D
    """
    if mapping is None:
        mapping = {1: "A", 2: "B", 3: "C", 4: "D"}
    return mapping.get(int(hsg_value), None)


def build_lookup_and_cn_raster(
    land_path: str,
    hsg_path: str,
    out_lookup_csv: str = "lookup_table.csv",
    out_cn_tif: str = "cn.tif",
    nodata_land=None,
    nodata_hsg=None,
    cn_nodata: int = 255,
    urban_res_key: str = "res_1_8_to_1_3ac_34imp",
):
    corine2tr55 = default_corine_to_tr55_key(urban_res_key=urban_res_key)

    with rasterio.open(land_path) as src_land, rasterio.open(hsg_path) as src_hsg:
        land = src_land.read(1)
        hsg  = src_hsg.read(1)
        profile = src_land.profile.copy()

        # nodata
        if nodata_land is None:
            nodata_land = src_land.nodata
        if nodata_hsg is None:
            nodata_hsg = src_hsg.nodata

    mask = np.ones(land.shape, dtype=bool)
    if nodata_land is not None:
        mask &= (land != nodata_land)
    if nodata_hsg is not None:
        mask &= (hsg != nodata_hsg)

    land_v = land[mask].astype(np.int32)
    hsg_v  = hsg[mask].astype(np.int32)

    # unique pairs
    pairs = np.unique(np.stack([land_v, hsg_v], axis=1), axis=0)
    df = pd.DataFrame(pairs, columns=["corine_code", "hsg_raw"])
    df["hsg"] = df["hsg_raw"].apply(hsg_to_letter)

    # map CORINE -> TR55 key
    df["tr55_key"] = df["corine_code"].map(corine2tr55)

    # compute CN2
    def compute_cn(row):
        k = row["tr55_key"]
        g = row["hsg"]
        if (k is None) or (pd.isna(k)) or (g is None) or (pd.isna(g)):
            return np.nan
        tab = CN_TR55_SIMPLE.get(k)
        if tab is None:
            return np.nan
        return tab.get(g, np.nan)

    df["cn2"] = df.apply(compute_cn, axis=1)

    # notes for missing mappings
    df["notes"] = ""
    df.loc[df["tr55_key"].isna(), "notes"] = "MISSING_CORINE_TO_TR55"
    df.loc[df["cn2"].isna() & df["tr55_key"].notna(), "notes"] = "MISSING_CN_FOR_TR55_KEY_OR_HSG"

    df = df.sort_values(["corine_code", "hsg_raw"]).reset_index(drop=True)
    df[["corine_code", "hsg_raw", "hsg", "tr55_key", "cn2", "notes"]].to_csv(out_lookup_csv, index=False)

    # --- build CN raster applying lookup ---
    # create dict (corine_code, hsg_raw) -> cn2
    lut = {(int(r.corine_code), int(r.hsg_raw)): r.cn2 for r in df.itertuples(index=False)}

    cn = np.full(land.shape, cn_nodata, dtype=np.uint8)

    # apply where valid
    idx = np.where(mask)
    for i, j in zip(idx[0], idx[1]):
        key = (int(land[i, j]), int(hsg[i, j]))
        val = lut.get(key, np.nan)
        if not np.isnan(val):
            v = int(round(val))
            if 0 <= v <= 100:
                cn[i, j] = np.uint8(v)

    profile.update(dtype=rasterio.uint8, nodata=cn_nodata, count=1, compress="lzw")

    with rasterio.open(out_cn_tif, "w", **profile) as dst:
        dst.write(cn, 1)

    # quick report
    missing = df[df["cn2"].isna()]
    print(f"Saved: {out_lookup_csv}")
    print(f"Saved: {out_cn_tif}")
    print(f"Total pairs: {len(df)} | Missing CN pairs: {len(missing)}")
    if len(missing) > 0:
        print("Example missing rows (first 10):")
        print(missing.head(10).to_string(index=False))


if __name__ == "__main__":
    args = parse_args()
    build_lookup_and_cn_raster(
        land_path=args.landcover,
        hsg_path=args.hsg,
        out_lookup_csv=args.lookup_table,
        out_cn_tif=args.out_cn,
        urban_res_key="res_1_8_to_1_3ac_34imp",  # <-- cambia qui se vuoi
    )

