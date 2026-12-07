"""Generate a synthetic dataset for the drilling-forecast notebook.

The notebook in this repository was developed against a commercial well and
production database that cannot be redistributed. This script writes a synthetic
dataset with the same file names, columns and dtypes, so the notebook runs end to
end without it.

Nothing here is derived from the commercial records. The field is a plain
rectangle, wells sit on a simulated drilling programme, and every distribution is
a smooth analytic form chosen so the orders of magnitude are plausible for an
onshore unconventional play: roughly 33,000 wells drilled between 2010 and 2025
over about 56,000 km2, laterals near 1,900 m, true vertical depths between about
6,000 and 13,500 ft, and three-month oil yields of a few thousand barrels per
1,000 ft of lateral.

The point of the simulation is the spatiotemporal structure rather than the
values. Drilling starts from a handful of cores, spreads outward year by year,
and infills behind the front, so distance to the front, angular coverage and
cumulative well count all carry signal. A model fitted to purely random well
locations would score at chance and tell you nothing.

Usage
-----
    python make_example_data.py [--outdir example_data] [--seed 42]

Writes
------
    <outdir>/wells.geojson
    <outdir>/trend_areas.geojson
    <outdir>/rigs.geojson
    <outdir>/well_permits.csv
    <outdir>/production.csv
    <outdir>/cities.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from shapely.geometry import LineString, Point, box

# --------------------------------------------------------------------------
# Field geometry. UTM zone 14N, south Texas latitudes.
# --------------------------------------------------------------------------
CRS_UTM = 32614
CRS_WGS = 4326

X_MIN, Y_MIN = 300_000.0, 3_050_000.0
FIELD_W_M, FIELD_H_M = 400_000.0, 140_000.0     # 400 km x 140 km = 56,000 km2
SIM_CELL_M = 1_000.0                            # simulation raster resolution

# Trend sectors tile the field; fluid window follows depth from west to east.
SECTORS_X, SECTORS_Y = 17, 5                    # 85 sectors
FLUID_BANDS = [(0.00, 0.20, "Black Oil"),
               (0.20, 0.45, "Volatile Oil"),
               (0.45, 0.65, "Condensate"),
               (0.65, 0.85, "Wet Gas"),
               (0.85, 1.01, "Dry Gas")]

# --------------------------------------------------------------------------
# Activity. Shape follows the boom, the 2015-16 downturn, and the 2020 dip.
# --------------------------------------------------------------------------
WELLS_PER_YEAR = {2010: 900, 2011: 2350, 2012: 3700, 2013: 4150, 2014: 4850,
                  2015: 2300, 2016: 1050, 2017: 1950, 2018: 2200, 2019: 2100,
                  2020: 830, 2021: 1150, 2022: 1750, 2023: 1550, 2024: 1430,
                  2025: 1240}
WELLS_PER_PAD = (1, 8)                          # uniform, so about 4 per pad

# --------------------------------------------------------------------------
# Well and completion properties.
# --------------------------------------------------------------------------
LATERAL_MEDIAN_M, LATERAL_SIGMA = 1_900.0, 0.42   # lognormal
LATERAL_AZIMUTH_DEG, LATERAL_AZIMUTH_SD = 125.0, 12.0
TVD_SHALLOW_FT, TVD_DEEP_FT, TVD_NOISE_FT = 6_000.0, 13_500.0, 700.0

# Three-month yields per 1,000 ft of lateral, by fluid window.
OIL_BY_FLUID = {"Black Oil": 7_000, "Volatile Oil": 8_500, "Condensate": 5_000,
                "Wet Gas": 2_000, "Dry Gas": 400}
GAS_BY_FLUID = {"Black Oil": 2_500, "Volatile Oil": 6_000, "Condensate": 14_000,
                "Wet Gas": 30_000, "Dry Gas": 60_000}
YIELD_SIGMA = 0.55                                # lognormal scatter

PRODUCTION_COVERAGE = 0.65                        # share of wells with a production row
H2S_FRACTION = 0.85                               # share of permits inside the H2S area

N_OPERATORS, N_TOP_OPERATORS = 150, 125
N_COUNTIES = 34
N_CITIES = 500
RIG_START_YEAR = 2014                             # rig records begin part-way through

FORMATIONS = ["Lower Eagle Ford", "Upper Eagle Ford", "Austin Chalk",
              "Buda", "Woodbine", "Pearsall"]
FORMATION_WEIGHTS = [0.62, 0.16, 0.11, 0.05, 0.04, 0.02]
RESERVE_CATEGORIES = [("Pdp", "SEASONED PDP"), ("Pdp", "FLUSH PDP"),
                      ("Pdsi", "PDSI"), ("Puc", "PUC")]


# ==========================================================================
# Static surfaces
# ==========================================================================
def make_grid():
    """Cell-centre coordinates of the simulation raster."""
    nx = int(FIELD_W_M // SIM_CELL_M)
    ny = int(FIELD_H_M // SIM_CELL_M)
    xs = X_MIN + (np.arange(nx) + 0.5) * SIM_CELL_M
    ys = Y_MIN + (np.arange(ny) + 0.5) * SIM_CELL_M
    return nx, ny, xs, ys


def fluid_window_at(x_frac):
    """Fluid window for a fractional position along the long axis."""
    for lo, hi, name in FLUID_BANDS:
        if lo <= x_frac < hi:
            return name
    return FLUID_BANDS[-1][2]


def productivity_surface(nx, ny, rng):
    """Smooth 0-1 sweet-spot surface: a few broad highs plus correlated noise."""
    field = np.zeros((ny, nx))
    yy, xx = np.mgrid[0:ny, 0:nx]
    for _ in range(7):
        cx, cy = rng.uniform(0, nx), rng.uniform(0, ny)
        sx, sy = rng.uniform(25, 60), rng.uniform(12, 30)
        field += rng.uniform(0.5, 1.0) * np.exp(-(((xx - cx) / sx) ** 2 +
                                                  ((yy - cy) / sy) ** 2))
    field += 0.35 * gaussian_filter(rng.normal(size=(ny, nx)), sigma=8)
    field -= field.min()
    return field / field.max()


def h2s_surface(nx, ny, rng):
    """Boolean H2S region covering roughly H2S_FRACTION of the field."""
    smooth = gaussian_filter(rng.normal(size=(ny, nx)), sigma=14)
    return smooth > np.quantile(smooth, 1.0 - H2S_FRACTION)


# ==========================================================================
# Drilling programme
# ==========================================================================
def simulate_drilling(nx, ny, productivity, rng):
    """Simulate pad locations year by year.

    Year one seeds cores on the best acreage. Afterwards the attractiveness of a
    cell is its productivity weighted by how much drilling already sits nearby,
    so the programme spreads outward from established areas and infills behind
    the front. A small floor keeps rank wildcats possible.
    """
    cumulative = np.zeros((ny, nx))
    pads = []                                    # (year, ix, iy, n_wells)

    for year, n_wells in WELLS_PER_YEAR.items():
        if cumulative.sum() == 0:
            attract = productivity ** 6          # cores only on the best rock
        else:
            nearby = gaussian_filter(cumulative, sigma=4.0)
            nearby /= nearby.max()
            attract = productivity ** 2 * (0.10 + nearby) + 0.002

        weights = (attract / attract.sum()).ravel()
        # rng.integers is half-open, so the mean pad size is (lo + hi - 1) / 2
        mean_pad = (WELLS_PER_PAD[0] + WELLS_PER_PAD[1] - 1) / 2
        n_pads = max(1, int(round(n_wells / mean_pad)))
        picks = rng.choice(weights.size, size=n_pads, p=weights, replace=True)

        drilled = 0
        for flat in picks:
            iy, ix = divmod(int(flat), nx)
            k = int(rng.integers(*WELLS_PER_PAD))
            if drilled + k > n_wells:
                k = n_wells - drilled
            if k <= 0:
                break
            pads.append((year, ix, iy, k))
            cumulative[iy, ix] += k
            drilled += k

    return pads


# ==========================================================================
# Tables
# ==========================================================================
def build_wells(pads, xs, ys, h2s, rng):
    """One row per well, with surface and bottomhole locations."""
    rows = []
    for year, ix, iy, n_wells in pads:
        pad_x = xs[ix] + rng.uniform(-SIM_CELL_M / 2, SIM_CELL_M / 2)
        pad_y = ys[iy] + rng.uniform(-SIM_CELL_M / 2, SIM_CELL_M / 2)
        azimuth = np.radians(rng.normal(LATERAL_AZIMUTH_DEG, LATERAL_AZIMUTH_SD))

        for w in range(n_wells):
            # wells on a pad are offset perpendicular to the lateral
            offset = (w - (n_wells - 1) / 2) * 250.0
            sx = pad_x + offset * np.cos(azimuth + np.pi / 2)
            sy = pad_y + offset * np.sin(azimuth + np.pi / 2)
            length = float(rng.lognormal(np.log(LATERAL_MEDIAN_M), LATERAL_SIGMA))
            length = float(np.clip(length, 600, 5_000))
            bx, by = sx + length * np.cos(azimuth), sy + length * np.sin(azimuth)

            x_frac = float(np.clip((bx - X_MIN) / FIELD_W_M, 0, 1))
            tvd = (TVD_SHALLOW_FT + x_frac * (TVD_DEEP_FT - TVD_SHALLOW_FT)
                   + rng.normal(0, TVD_NOISE_FT))

            spud = (pd.Timestamp(f"{year}-01-01")
                    + pd.Timedelta(days=int(rng.integers(0, 365))))
            rows.append({
                "spud_date": spud,
                "surface_x": sx, "surface_y": sy,
                "bottomhole_x": bx, "bottomhole_y": by,
                "lateral_m": length,
                "true_vertical_depth": round(tvd, 2),
                "fluid_window": fluid_window_at(x_frac),
                "in_h2s": bool(h2s[min(iy, h2s.shape[0] - 1),
                                    min(ix, h2s.shape[1] - 1)]),
            })

    wells = pd.DataFrame(rows).sort_values("spud_date").reset_index(drop=True)

    # identifiers and administrative columns
    county_idx = np.clip(((wells.bottomhole_x - X_MIN) / FIELD_W_M * N_COUNTIES)
                         .astype(int), 0, N_COUNTIES - 1)
    wells["county"] = ["County " + chr(65 + i % 26) + str(i // 26) for i in county_idx]
    wells["api14"] = ["42{:03d}{:07d}00".format(c, i)
                      for i, c in enumerate(county_idx, start=1)]
    wells["api10"] = wells["api14"].str[:10]
    wells["well_name"] = ["EXAMPLE UNIT " + str(1000 + i) for i in range(len(wells))]
    wells["well_number"] = (np.arange(len(wells)) % 12 + 1).astype(str)
    wells["state"] = "TX"

    # operators follow a power law so the notebook's top-N filter is meaningful
    op_weights = 1.0 / np.arange(1, N_OPERATORS + 1) ** 1.15
    op_weights /= op_weights.sum()
    op_idx = rng.choice(N_OPERATORS, size=len(wells), p=op_weights)
    wells["operator"] = ["Operator {:03d}".format(i + 1) for i in op_idx]

    wells["formation_reservoir"] = rng.choice(FORMATIONS, size=len(wells),
                                              p=FORMATION_WEIGHTS)
    cat_idx = rng.integers(0, len(RESERVE_CATEGORIES), size=len(wells))
    wells["er_reserve_category"] = [RESERVE_CATEGORIES[i][0] for i in cat_idx]
    wells["er_reserve_category_detail"] = [RESERVE_CATEGORIES[i][1] for i in cat_idx]

    wells["permit_date"] = wells.spud_date - pd.to_timedelta(
        rng.integers(30, 400, size=len(wells)), unit="D")
    wells["spud_to_completion_days"] = rng.integers(60, 400, size=len(wells))
    wells["spud_to_rig_release_days"] = rng.integers(8, 120, size=len(wells))
    wells["completion_date"] = wells.spud_date + pd.to_timedelta(
        wells.spud_to_completion_days, unit="D")
    return wells


def to_lonlat(x, y):
    """Project UTM easting/northing arrays to WGS84 longitude/latitude."""
    pts = gpd.GeoSeries([Point(a, b) for a, b in zip(x, y)], crs=CRS_UTM).to_crs(CRS_WGS)
    return pts.x.to_numpy(), pts.y.to_numpy()


def wells_geojson(wells, trend):
    """Well table in the layout the notebook expects."""
    s_lon, s_lat = to_lonlat(wells.surface_x, wells.surface_y)
    b_lon, b_lat = to_lonlat(wells.bottomhole_x, wells.bottomhole_y)
    t_lon, t_lat = to_lonlat((wells.surface_x + wells.bottomhole_x) / 2,
                             (wells.surface_y + wells.bottomhole_y) / 2)

    out = gpd.GeoDataFrame({
        "api14": wells.api14, "api10": wells.api10,
        "well_name": wells.well_name, "well_number": wells.well_number,
        "trend_area_id": sectors_for(wells.bottomhole_x, wells.bottomhole_y, trend),
        "er_reserve_category": wells.er_reserve_category,
        "er_reserve_category_detail": wells.er_reserve_category_detail,
        "true_vertical_depth": wells.true_vertical_depth,
        "state": wells.state, "county": wells.county,
        "permit_date": wells.permit_date.dt.strftime("%m/%d/%Y"),
        "spud_date": wells.spud_date.dt.strftime("%m/%d/%Y"),
        "completion_date": wells.completion_date.dt.strftime("%m/%d/%Y"),
        "operator": wells.operator,
        "formation_reservoir": wells.formation_reservoir,
        "surface_latitude": s_lat, "surface_longitude": s_lon,
        "first_take_point_latitude": t_lat, "first_take_point_longitude": t_lon,
        "bottomhole_latitude": b_lat, "bottomhole_longitude": b_lon,
    }, geometry=[LineString([(a, b), (c, d)])
                 for a, b, c, d in zip(s_lon, s_lat, b_lon, b_lat)], crs=CRS_WGS)
    return out


def build_trend_areas():
    """Rectangular sectors tiling the field, labelled by fluid window."""
    w, h = FIELD_W_M / SECTORS_X, FIELD_H_M / SECTORS_Y
    recs = []
    for cx in range(SECTORS_X):
        for cy in range(SECTORS_Y):
            x0, y0 = X_MIN + cx * w, Y_MIN + cy * h
            recs.append({
                "trend_area_id": str(100 + cx * SECTORS_Y + cy),
                "fluid_window": fluid_window_at((cx + 0.5) / SECTORS_X),
                "geometry": box(x0, y0, x0 + w, y0 + h),
            })
    return gpd.GeoDataFrame(recs, crs=CRS_UTM).to_crs(CRS_WGS)


def sectors_for(x, y, trend):
    """Trend sector id containing each bottomhole point."""
    tr = trend.to_crs(CRS_UTM)
    w, h = FIELD_W_M / SECTORS_X, FIELD_H_M / SECTORS_Y
    cx = np.clip(((x - X_MIN) // w).astype(int), 0, SECTORS_X - 1)
    cy = np.clip(((y - Y_MIN) // h).astype(int), 0, SECTORS_Y - 1)
    ids = tr.trend_area_id.to_numpy()
    lookup = {(int(i) // SECTORS_Y, int(i) % SECTORS_Y): v
              for i, v in zip([int(t) - 100 for t in ids], ids)}
    return [lookup[(a, b)] for a, b in zip(cx, cy)]


def build_production(wells, rng):
    """Three-month yields for a subset of wells.

    Wellhead liquids percentage is computed from the oil and gas volumes on a
    barrel-of-oil-equivalent basis rather than drawn independently, so the three
    columns stay mutually consistent.
    """
    keep = rng.random(len(wells)) < PRODUCTION_COVERAGE
    w = wells.loc[keep].copy()

    oil_base = w.fluid_window.map(OIL_BY_FLUID).to_numpy(dtype=float)
    gas_base = w.fluid_window.map(GAS_BY_FLUID).to_numpy(dtype=float)
    scatter = rng.lognormal(0.0, YIELD_SIGMA, size=len(w))

    oil = oil_base * scatter
    gas = gas_base * rng.lognormal(0.0, YIELD_SIGMA, size=len(w))
    oil_boe, gas_boe = oil, gas / 6.0
    whl_pct = 100.0 * oil_boe / np.maximum(oil_boe + gas_boe, 1e-9)
    first_prod = w.completion_date + pd.to_timedelta(
        rng.integers(0, 30, size=len(w)), unit="D")

    return pd.DataFrame({
        "Unformatted_API_UWI_14": w.api14.to_numpy(),
        "First3MonthOil_BBLPer1000FT": np.round(oil, 1),
        "First3MonthGas_MCFPer1000FT": np.round(gas, 1),
        "WHLiquids_PCT": np.round(whl_pct, 1),
        "FirstProdDate": first_prod.dt.strftime("%Y-%m-%d").to_numpy(),
        "SpudToRigRelease_DAYS": w.spud_to_rig_release_days.to_numpy(),
        "SpudToCompletion_DAYS": w.spud_to_completion_days.to_numpy(),
        "MD_FT": np.round(w.true_vertical_depth.to_numpy()
                          + w.lateral_m.to_numpy() * 3.281, 0),
        "TVD_FT": np.round(w.true_vertical_depth.to_numpy(), 0),
        "RawOperator": w.operator.str.upper().to_numpy(),
    })


def build_permits(wells):
    """Permit table.

    The notebook strips two characters from each end of the permit API, which
    matches the quoted form the source export uses; the same wrapper is written
    here so that step still recovers the API.
    """
    return pd.DataFrame({
        "api14": ['="' + a + '";' for a in wells.api14],
        "is_in_h2s_area": wells.in_h2s.astype(int).to_numpy(),
    })


def build_rigs(wells, rng):
    """Rig jobs sited near that year's drilling, starting part-way through."""
    recs = []
    for year, grp in wells.groupby(wells.spud_date.dt.year):
        if year < RIG_START_YEAR:
            continue
        n_jobs = max(1, int(len(grp) * 1.1))
        pick = grp.sample(n=n_jobs, replace=True, random_state=int(year))
        jitter_x = rng.normal(0, 1_500, size=n_jobs)
        jitter_y = rng.normal(0, 1_500, size=n_jobs)
        starts = (pd.Timestamp(f"{year}-01-01")
                  + pd.to_timedelta(rng.integers(0, 365, size=n_jobs), unit="D"))
        ends = starts + pd.to_timedelta(rng.integers(1, 45, size=n_jobs), unit="D")
        recs.append(pd.DataFrame({
            "x": pick.surface_x.to_numpy() + jitter_x,
            "y": pick.surface_y.to_numpy() + jitter_y,
            "rig_job_first_day": starts.strftime("%Y-%m-%d"),
            "rig_job_last_day": ends.strftime("%Y-%m-%d"),
        }))

    rigs = pd.concat(recs, ignore_index=True)
    return gpd.GeoDataFrame(
        rigs.drop(columns=["x", "y"]),
        geometry=[Point(a, b) for a, b in zip(rigs.x, rigs.y)],
        crs=CRS_UTM).to_crs(CRS_WGS)


def build_cities(rng):
    """Settlements over and around the field, in projected coordinates."""
    x = rng.uniform(X_MIN - 40_000, X_MIN + FIELD_W_M + 40_000, N_CITIES)
    y = rng.uniform(Y_MIN - 40_000, Y_MIN + FIELD_H_M + 40_000, N_CITIES)
    return pd.DataFrame({"name": [f"Township {i + 1}" for i in range(N_CITIES)],
                         "x_utm": np.round(x, 1), "y_utm": np.round(y, 1)})


# ==========================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outdir", default="example_data", type=Path)
    ap.add_argument("--seed", default=42, type=int)
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    nx, ny, xs, ys = make_grid()
    print(f"field {FIELD_W_M/1000:.0f} x {FIELD_H_M/1000:.0f} km "
          f"({FIELD_W_M*FIELD_H_M/1e6:,.0f} km2), raster {nx} x {ny}")

    productivity = productivity_surface(nx, ny, rng)
    h2s = h2s_surface(nx, ny, rng)

    pads = simulate_drilling(nx, ny, productivity, rng)
    print(f"pads {len(pads):,}")

    wells = build_wells(pads, xs, ys, h2s, rng)
    print(f"wells {len(wells):,} spudded {wells.spud_date.dt.year.min()}"
          f"-{wells.spud_date.dt.year.max()}")

    trend = build_trend_areas()
    gdf_wells = wells_geojson(wells, trend)
    production = build_production(wells, rng)
    permits = build_permits(wells)
    rigs = build_rigs(wells, rng)
    cities = build_cities(rng)

    gdf_wells.to_file(args.outdir / "wells.geojson", driver="GeoJSON")
    trend.to_file(args.outdir / "trend_areas.geojson", driver="GeoJSON")
    rigs.to_file(args.outdir / "rigs.geojson", driver="GeoJSON")
    permits.to_csv(args.outdir / "well_permits.csv", index=False)
    production.to_csv(args.outdir / "production.csv", index=False)
    cities.to_csv(args.outdir / "cities.csv", index=False)

    print(f"trend sectors {len(trend)}, production rows {len(production):,}, "
          f"rig jobs {len(rigs):,}, cities {len(cities)}")
    print(f"written to {args.outdir.resolve()}")


if __name__ == "__main__":
    main()
