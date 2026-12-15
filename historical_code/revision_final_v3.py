"""Editorial edition from frozen Astra tables. Default action only inspects input data."""

import argparse
import hashlib
import importlib.util
import json
import os
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, font_manager, ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text
import matplotlib.patheffects as pe
from pyproj import Geod
from pypdf import PdfReader, PdfWriter

HERE = Path(__file__).resolve().parent
SOURCE_DIR = HERE / "fuentes"
ORDER = "P02 P03 P05 P06 P06B P14 P07 P15 P08 P16 P09 P17 P10".split()
PUBLIC = {old: f"P{n:02d}" for n, old in enumerate(ORDER, 1)}
WEST_ARCHIVED = set("P02 P03 P04 P05 P06 P07 P08 P09 P10".split())
WEST = WEST_ARCHIVED.intersection(ORDER)
PE, CH, AT, OSC, US = SOURCES = [
    "PERU_GJI_2026",
    "CHILE_ESSD_2026",
    "ATACAMA_TEMP",
    "OSC",
    "USGS_2018_2025",
]
NAMES = dict(zip(SOURCES, ["Peru", "Chile", "Atacama", "OSC", "USGS"]))
MARK = dict(zip(SOURCES, ["v", "o", "s", "D", "^"]))
CUT = {PE: 2023, CH: 2020, AT: 2022}
INK, GEOD, SLAB = "#000000", "#23685f", "#43667d"
REG = {
    "intraslab": "#716887",
    "interface": "#327a74",
    "unclassified": "#506778",
    "upper_plate": "#a05035",
}
REGNAME = {
    "intraslab": "Intraslab",
    "interface": "Interface",
    "unclassified": "Unclassified",
    "upper_plate": "Upper plate",
}
GEO = Geod(ellps="WGS84")
EDGES = np.arange(-77.5, 78.0, 5.0)
BANDS = ["western", "transition", "interior"]
BOX = (-74.0, -64.0, -27.0, -14.0)


def read_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def apply_style():
    font_manager.findfont("Arial", fallback_to_default=False)
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "text.color": "black",
            "axes.labelcolor": "black",
            "axes.titlecolor": "black",
            "xtick.color": "black",
            "ytick.color": "black",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "axes.grid": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
        }
    )


def standardize(fig):
    for ax in fig.axes:
        ax.tick_params(labelsize=8, labelcolor="black")
    for t in fig.findobj(Text):
        t.set_fontfamily("Arial")
        t.set_fontsize(8)
        t.set_color("black")
        # Arial on Windows lacks the superscript minus and subscript one.
        label = t.get_text().replace(" yr⁻¹", "/yr").replace("W₁", "W1")
        if label != t.get_text():
            t.set_text(label)


def export(fig, out, name, dpi):
    out.mkdir(parents=True, exist_ok=True)
    standardize(fig)
    for ext in ("pdf", "svg", "png", "tif"):
        kwargs = {"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tif" else {}
        fig.savefig(out / (name + "." + ext), dpi=dpi, **kwargs)
        print("Guardado:", (out / (name + "." + ext)).resolve(), flush=True)
    print("Guardado:", (out / (name + ".png")).resolve(), flush=True)
    plt.close(fig)


def heading(ax, letter, txt):
    ax.set_title(f"{letter}   {txt}", loc="left", fontweight="bold", pad=5)


def symbol(color, marker, label, hollow=False):
    return Line2D(
        [],
        [],
        ls="",
        marker=marker,
        mfc="white" if hollow else color,
        mec=color,
        ms=4,
        label=label,
    )


def volcanoes(base):
    rows = []
    for epoch in ("Holocene", "Pleistocene"):
        data = json.loads(
            (SOURCE_DIR / (epoch + ".geojson")).read_text(encoding="utf-8-sig")
        )
        assert (
            int(data["numberMatched"])
            == len(data["features"])
            == int(data["numberReturned"])
        )
        for feat in data["features"]:
            v = feat["properties"]
            x, y = feat["geometry"]["coordinates"][:2]
            if BOX[0] <= x <= BOX[1] and BOX[2] <= y <= BOX[3]:
                rows.append(
                    dict(
                        number=int(v["Volcano_Number"]),
                        name=v["Volcano_Name"],
                        epoch=epoch,
                        lon=x,
                        lat=y,
                    )
                )
    v = pd.DataFrame(rows)
    assert v.number.is_unique
    ref = pd.read_csv(base / "06_interior_volcanic/volcanic_reference_centres.csv")
    v["proximity_case"] = v.number.isin(ref.gvp_id)
    assert v.proximity_case.sum() == len(ref) == 9
    return v


def axis_xy(site, x):
    x = np.asarray(x, float)
    return GEO.fwd(
        np.full(x.shape, site.lon),
        np.full(x.shape, site.lat),
        site.az + np.where(x >= 0, 90.0, -90.0),
        1000 * np.abs(x),
    )[:2]


def native_coverage(data):
    q = pd.read_csv(
        data / "07_volcanic_partitioning/longitude_latitude_tensor_summary.csv"
    )
    return q[(q.scale == 10) & (q.metric == "norm")].copy()


def sector_table(cover):
    index = pd.MultiIndex.from_product(
        [range(14, 27), BANDS], names=["sector", "longitude_band"]
    )
    table = cover.set_index(index.names).reindex(index)
    table["native_support"] = table.pixels.notna()
    table["pixels"] = table.pixels.fillna(0).astype(int)
    table["area_km2"] = table.area_km2.fillna(0.0)
    return table.reset_index()


def load_inputs(root):
    r = root / "resultados"
    s = (
        pd.read_csv(r / "06_interior_volcanic/all_P_sections.csv")
        .set_index("id")
        .loc[ORDER]
    )
    assert len(s.drop_duplicates(["lat", "lon", "az"])) == 13
    a = r / "08_profile_atlas"
    events = {i: pd.read_csv(a / (i + "_hypocentres.csv.gz")) for i in ORDER}
    prof = {i: pd.read_csv(a / (i + "_profile.csv")) for i in ORDER}
    counts = (
        pd.DataFrame({i: e.source.value_counts() for i, e in events.items()})
        .T.reindex(index=ORDER, columns=SOURCES)
        .fillna(0)
        .astype(int)
    )
    archived = pd.read_csv(a / "profile_atlas_audit.csv").set_index("id").loc[ORDER]
    np.testing.assert_array_equal(counts.sum(axis=1), archived.records)
    ceiling = 50 * int(
        np.ceil(
            max(
                max(events[i].depth.max(), (prof[i].slab + prof[i].slab_unc).max())
                for i in ORDER
            )
            / 50
        )
    )
    assert all(events[i].depth.ge(0).all() for i in ORDER)
    return SimpleNamespace(
        base=root,
        r=r,
        registry=s,
        e=events,
        p=prof,
        counts=counts,
        v=volcanoes(r),
        ceiling=ceiling,
        cover=native_coverage(r),
        legacy=read_module(root / "05_systematic_tectonic.py"),
    )


def depth_limits(events, profile, shallow=False):
    depth = (
        events.loc[events.depth.between(0, 60), "depth"] if shallow else events.depth
    )
    if shallow:
        if depth.empty:
            return 0, 60, 15
        lo = max(0, 5 * int(np.floor((depth.min() - 2) / 5)))
        hi = min(60, 5 * int(np.ceil((depth.max() + 2) / 5)))
        return lo, hi, 5 if hi - lo <= 30 else 10
    maximum = max(depth.max(), (profile.slab + profile.slab_unc).max())
    hi = 25 * int(np.ceil((maximum + 2) / 25))
    return 0, hi, 25 if hi <= 225 else 50


def format_depth(ax, limits):
    lo, hi, step = limits
    ticks = np.unique(np.r_[lo, np.arange(np.ceil(lo / step) * step, hi, step), hi])
    if len(ticks) > 2 and ticks[-1] - ticks[-2] < step * 0.45:
        ticks = np.delete(ticks, -2)
    if len(ticks) > 2 and ticks[1] - ticks[0] < step * 0.45:
        ticks = np.delete(ticks, 1)
    ax.set_yticks(ticks)
    ax.set_ylim(hi, lo)
    ax.set_ylabel("Depth (km)")


def plot_quakes(ax, e, limit):
    for regime, col in REG.items():
        for src, marker in MARK.items():
            q = e[
                (e["class"] == regime) & (e.source == src) & e.depth.between(0, limit)
            ]
            if q.empty:
                continue
            known = q.mag.notna()
            d = q[known]
            sizes = np.select(
                [d.mag < 2.5, d.mag < 4, d.mag < 5], [5, 12, 25], default=48
            )
            ax.scatter(
                d.x,
                d.depth,
                s=sizes,
                marker=marker,
                color=col,
                lw=0,
                alpha=0.48 if regime == "intraslab" else 0.80,
                rasterized=True,
            )
            d = q[~known]
            if len(d):
                ax.scatter(
                    d.x,
                    d.depth,
                    s=9,
                    marker=marker,
                    facecolors="none",
                    edgecolors=col,
                    lw=0.65,
                    rasterized=True,
                )


def slab(ax, p):
    ax.fill_between(
        p.x,
        np.maximum(0, p.slab - p.slab_unc),
        p.slab + p.slab_unc,
        color="#cad7dd",
        alpha=0.55,
        lw=0,
    )
    ax.plot(p.x, p.slab, color=SLAB, lw=0.9)


def dist_inputs(ctx, i):
    a = ctx.r / "08_profile_atlas"
    return pd.read_csv(a / (i + "_distributions.csv")), pd.read_csv(
        a / (i + "_metrics.csv")
    )


def mass_panel(ax, d, m, src):
    g = d[d.source.eq(src)]
    geo = g[g.regime.eq("upper_plate")].sort_values("x")
    for key, col, ls in (
        ("area_mass", "#6b6b6b", ":"),
        ("strain_mass", GEOD, "-"),
        ("excess_mass", GEOD, "--"),
    ):
        ax.stairs(geo[key].to_numpy(), EDGES, color=col, linestyle=ls, lw=1.0)
    for k, (regime, color) in enumerate(REG.items()):
        q = g[g.regime.eq(regime)].sort_values("x")
        row = m[(m.source == src) & (m.regime == regime)].iloc[0]
        if row.estimable:
            ax.stairs(
                q.seismic_mass.to_numpy(),
                EDGES,
                color=color,
                lw=1,
                linestyle="-." if regime == "interface" else "-",
            )
        elif row.records:
            xx = q.loc[q.record_count.gt(0), "x"]
            ax.plot(
                xx,
                np.full(len(xx), 0.025 + 0.025 * k),
                "|",
                color=color,
                ms=3,
                transform=ax.get_xaxis_transform(),
            )
    ax.set_ylim(bottom=0)


def x_axis(ax):
    ax.set_xlim(-77.5, 77.5)
    ax.set_xticks([-75, -50, -25, 0, 25, 50, 75])


def plate(ctx, i, out, dpi):
    p, z, s = ctx.p[i], ctx.e[i], ctx.registry.loc[i]
    d, m = dist_inputs(ctx, i)
    fig, axes = plt.subplots(
        5,
        2,
        figsize=(8.27, 11.7),
        gridspec_kw={"height_ratios": [0.85, 1, 1, 1.65, 1.16]},
    )
    fig.subplots_adjust(
        top=0.925, bottom=0.19, left=0.105, right=0.97, wspace=0.32, hspace=0.54
    )
    A, B, C, D, E, F, G, H, I, J = axes.ravel()
    nshort = int(z.depth.between(0, 60).sum())
    fig.text(
        0.105,
        0.974,
        f"{PUBLIC[i]}     {abs(s.lat):g}°S, {abs(s.lon):g}°W",
        weight="bold",
    )
    for ax in axes.flat:
        x_axis(ax)
    for ax in axes[:-1, :].flat:
        ax.tick_params(labelbottom=False)
    for ax in (C, D, E, F, I, J):
        for x in p.loc[~p.valid, "x"]:
            ax.axvspan(x - 2.5, x + 2.5, color="#e8e8e8", lw=0)
    heading(A, "a", "Elevation along the axis")
    A.set_ylabel("Elevation (km)")
    A.fill_between(p.x, 0, p.elevation, color="#e1dfd8")
    A.plot(p.x, p.elevation, c="#68665e", lw=0.9)
    v = ctx.v
    az, _, distance = GEO.inv(
        np.full(len(v), s.lon), np.full(len(v), s.lat), v.lon, v.lat
    )
    x = distance / 1000 * np.sin(np.deg2rad(az - s.az))
    y = distance / 1000 * np.cos(np.deg2rad(az - s.az))
    for epoch, fill in (("Holocene", "#6c5740"), ("Pleistocene", "white")):
        sel = (v.epoch == epoch) & (abs(x) < 77.5) & (abs(y) <= 25)
        A.scatter(
            x[sel],
            np.full(sel.sum(), 0.91),
            s=14,
            marker="^",
            facecolors=fill,
            edgecolors="#6c5740",
            lw=0.65,
            transform=A.get_xaxis_transform(),
        )
    heading(B, "b", "Geodetic support")
    B.set_ylabel("Pixel centres / bin")
    B.bar(p.x, p.pixels, width=4.4, color=np.where(p.valid, "#a6b8b4", "#dedede"))
    B.axhline(3, color="#777777", ls=":", lw=0.8)
    for a, k, letter, name in (
        (C, "velocity_normal", "c", "Normal velocity"),
        (D, "velocity_parallel", "d", "Parallel velocity"),
    ):
        heading(a, letter, name)
        a.set_ylabel("mm yr⁻¹")
        a.fill_between(p.x, p[k + "_q25"], p[k + "_q75"], color="#dbe5e2")
        a.plot(p.x, p[k], c=GEOD, lw=1.2)
    heading(E, "e", "Normal strain rate")
    heading(F, "f", "Dilatation and shear")
    for a in (E, F):
        a.axhline(0, c="#8b8b8b", lw=0.65)
        a.set_ylabel("nstrain yr⁻¹")
    E.fill_between(p.x, p.nn10_q25, p.nn10_q75, color="#dbe5e2")
    for k, ls in ((5, ":"), (10, "-"), (20, "--")):
        E.plot(p.x, p[f"nn{k}"], c=GEOD, ls=ls, lw=1.25)
    F.plot(p.x, p.dilat10, c="#313131")
    F.plot(p.x, p.shear10, c="#6f6583", ls="--")
    heading(G, "g", f"Full depth   ·   n = {len(z):,}")
    heading(H, "h", f"0–60 km   ·   n = {nshort:,}")
    for a, shallow in ((G, False), (H, True)):
        limits = depth_limits(z, p, shallow)
        limit = limits[1]
        slab(a, p)
        plot_quakes(a, z, limit)
        format_depth(a, limits)
    G.axhline(60, c="#444444", ls=":", lw=0.75)
    if nshort == 0:
        H.text(0.04, 0.90, "0 records in window", transform=H.transAxes)
    rank = ctx.counts.loc[i].sort_values(ascending=False, kind="stable")
    available = rank[rank.gt(0)].index.tolist()
    first = s.source if s.source in available else available[0]
    show = [first] + [v for v in available if v != first][:1]
    for a, letter, src in zip((I, J), "ij", show):
        heading(a, letter, f"{NAMES[src]}   ·   n = {ctx.counts.loc[i, src]:,}")
        mass_panel(a, d, m, src)
        a.set(xlabel="Transverse distance (km)", ylabel="Mass / 5 km")
    if len(show) < 2:
        J.set_visible(False)
    keys = [symbol(c, "o", REGNAME[r]) for r, c in REG.items()]
    fig.legend(handles=keys, loc="lower center", bbox_to_anchor=(0.52, 0.138), ncol=4)
    fig.legend(
        handles=[symbol("#555555", MARK[s], NAMES[s]) for s in SOURCES],
        loc="lower center",
        bbox_to_anchor=(0.52, 0.115),
        ncol=5,
    )
    fig.legend(
        handles=[
            Line2D([], [], color=GEOD, ls=ls, label=f"{k} km")
            for k, ls in [(5, ":"), (10, "-"), (20, "--")]
        ]
        + [
            Patch(color="#dbe5e2", label="Spatial IQR"),
            Line2D([], [], color=SLAB, label="Slab2"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.52, 0.084),
        ncol=5,
    )
    fig.legend(
        handles=[
            Line2D([], [], color=c, ls=ls, label=name)
            for c, ls, name in [
                (INK, "-", "Dilatation"),
                ("#6f6583", "--", "Maximum shear"),
                (GEOD, "-", "Strain × area"),
                (GEOD, "--", "Flank excess"),
                ("#666666", ":", "Area"),
            ]
        ],
        loc="lower center",
        bbox_to_anchor=(0.52, 0.056),
        ncol=5,
    )
    export(fig, out, "Atlas_" + PUBLIC[i], dpi)
    fig, axs = plt.subplots(2, 3, figsize=(9.0, 5.4), layout="constrained", sharex=True)
    for ax, src in zip(axs.flat, SOURCES):
        heading(ax, "", NAMES[src] + f"   ·   n = {ctx.counts.loc[i, src]:,}")
        mass_panel(ax, d, m, src)
        x_axis(ax)
        ax.set_ylabel("Mass / 5 km")
        ax.set_xlabel("Transverse km")
    key = axs.flat[-1]
    key.axis("off")
    handles = keys + [
        Line2D([], [], c=c, ls=ls, label=l)
        for c, ls, l in [
            (GEOD, "-", "|Normal strain| × area"),
            (GEOD, "--", "Flank excess × area"),
            ("#666666", ":", "Area"),
        ]
    ]
    key.legend(handles=handles, loc="center left")
    fig.suptitle(PUBLIC[i] + "   Transverse distributions by catalogue")
    export(fig, out, "Distribuciones_" + PUBLIC[i], dpi)


def geographic(ctx, out, dpi, input_zip):
    import rasterio
    from rasterio.features import rasterize

    def load_boundaries():
        try:
            countries = json.loads((SOURCE_DIR / "countries.geojson").read_text(encoding="utf-8"))["features"]
            lakes = json.loads((SOURCE_DIR / "lakes.geojson").read_text(encoding="utf-8"))["features"]
            return countries, lakes
        except FileNotFoundError:
            return [], []

    def _coords_from_geometry(geometry):
        if not geometry:
            return []
        gtype = geometry.get("type")
        coords = geometry.get("coordinates", [])
        if gtype == "LineString":
            return [np.asarray(coords)[:, :2]]
        if gtype == "MultiLineString":
            return [np.asarray(c)[:, :2] for c in coords if len(c)]
        if gtype == "Polygon":
            return [np.asarray(coords[0])[:, :2]] if coords else []
        if gtype == "MultiPolygon":
            out = []
            for poly in coords:
                if poly:
                    out.append(np.asarray(poly[0])[:, :2])
            return out
        if gtype == "GeometryCollection":
            out = []
            for g in geometry.get("geometries", []):
                out.extend(_coords_from_geometry(g))
            return out
        return []

    def load_faults():
        out = []
        patterns = ["*fault*", "*Fault*", "*falla*", "*Falla*", "*fallas*", "*faults*"]
        cand = []
        for pat in patterns:
            cand.extend(SOURCE_DIR.rglob(pat))
        seen = set()
        for p in cand:
            if p.is_dir() or p.suffix.lower() not in {".geojson", ".json", ".shp", ".gpkg"}:
                continue
            key = str(p.resolve())
            if key in seen:
                continue
            seen.add(key)
            try:
                if p.suffix.lower() in {".geojson", ".json"}:
                    data = json.loads(p.read_text(encoding="utf-8-sig"))
                    feats = data.get("features", []) if isinstance(data, dict) else []
                    for feat in feats:
                        out.extend(_coords_from_geometry(feat.get("geometry")))
                else:
                    import fiona
                    with fiona.open(p) as ds:
                        for feat in ds:
                            out.extend(_coords_from_geometry(feat.get("geometry")))
            except Exception:
                continue
        return out

    def draw_professional_relief(ax, dem, bounds, countries, lakes):
        arr = np.asarray(dem, float)
        arr[~np.isfinite(arr)] = np.nan
        good = np.isfinite(arr)
        fill_value = np.nanmedian(arr[good]) if np.any(good) else 0.0
        filled = np.where(good, arr, fill_value)
        dy, dx = np.gradient(filled)
        slope = np.hypot(dx, dy)
        hill = np.clip((-0.60 * dx + 0.80 * dy) * 2.8, -0.55, 0.55)
        slope_scaled = np.clip(slope / np.nanpercentile(slope, 98), 0, 1) if np.any(good) else slope
        base = colors.LinearSegmentedColormap.from_list(
            "andean_relief", ["#eef3e7", "#d8e4cf", "#bdcfad", "#d4c2a2", "#ddc4b0", "#f6f2ec"]
        )
        rgb = base(np.clip(np.nan_to_num(arr) / 6000.0, 0, 1))[..., :3]
        rgb = np.clip(rgb + hill[..., None] * 0.34 - slope_scaled[..., None] * 0.03, 0, 1)
        land = np.ones(arr.shape, dtype=bool)
        lake = np.zeros(arr.shape, dtype=bool)
        from rasterio.transform import from_bounds
        tr = from_bounds(bounds.left, bounds.bottom, bounds.right, bounds.top, arr.shape[1], arr.shape[0])
        if countries:
            land = rasterize([(f["geometry"], 1) for f in countries], out_shape=arr.shape, transform=tr, fill=0).astype(bool)
        if lakes:
            lake = rasterize([(f["geometry"], 1) for f in lakes], out_shape=arr.shape, transform=tr, fill=0).astype(bool)
        water = np.array([0.83, 0.92, 0.96])
        lake_rgb = np.array([0.73, 0.86, 0.91])
        rgb[~land] = water
        rgb[lake] = lake_rgb
        rgb[~good & land] = [0.95, 0.95, 0.94]
        ax.imshow(
            rgb,
            extent=[bounds.left, bounds.right, bounds.bottom, bounds.top],
            interpolation="antialiased",
            zorder=0,
        )
        for feats, face, edge, lw in ((countries, None, "#58625c", 0.70), (lakes, "#d7e9ed", "#6c9199", 0.45)):
            for feat in feats:
                geo = feat["geometry"]
                polys = geo["coordinates"] if geo["type"] == "MultiPolygon" else [geo["coordinates"]]
                for poly in polys:
                    xy = np.asarray(poly[0])
                    xx, yy = xy[:, 0], xy[:, 1]
                    if face is not None:
                        ax.fill(xx, yy, color=face, zorder=1, lw=0)
                    ax.plot(xx, yy, color=edge, lw=lw, zorder=2)
        return base

    fig, (m, mat) = plt.subplots(
        1, 2, figsize=(10.8, 6.3), gridspec_kw={"width_ratios": [1.08, 0.90]}
    )
    fig.subplots_adjust(left=0.065, right=0.987, top=0.90, bottom=0.19, wspace=0.20)
    g = pd.read_csv(ctx.r / "01_audit/native_geodetic.csv.gz", usecols=["lon", "lat"])
    lons = np.arange(round(g.lon.min() * 1000), round(g.lon.max() * 1000) + 1, 20) / 1000
    lats = np.arange(round(g.lat.min() * 1000), round(g.lat.max() * 1000) + 1, 20) / 1000
    field = np.zeros((len(lats), len(lons)))
    jj = np.rint((g.lon - lons[0]) / 0.02).astype(int)
    ii = np.rint((g.lat - lats[0]) / 0.02).astype(int)
    field[ii, jj] = 1
    countries, lakes = load_boundaries()
    faults = load_faults()
    with zipfile.ZipFile(input_zip) as z:
        name = next(k for k in z.namelist() if k.endswith("/DEM_FULL_RECTANGLE_UNMASKED_GEOREFERENCED.tif"))
        with rasterio.io.MemoryFile(z.read(name)) as mem, mem.open() as dem:
            h = dem.read(1, masked=True, out_shape=(750, 750)).astype(float).filled(np.nan)
            pal = draw_professional_relief(m, h, dem.bounds, countries, lakes)
    for xy in faults:
        if len(xy) < 2:
            continue
        m.plot(xy[:, 0], xy[:, 1], color="#8e5c48", lw=0.65, alpha=0.75, zorder=2.7)
    m.contour(
        np.r_[lons[0] - 0.02, lons, lons[-1] + 0.02],
        np.r_[lats[0] - 0.02, lats, lats[-1] + 0.02],
        np.pad(field, 1),
        levels=[0.5],
        colors=GEOD,
        linewidths=1.0,
        zorder=3.2,
    )
    for lon in (-69.5, -68.25):
        m.axvline(lon, color="#566160", ls=":", lw=0.8, zorder=2.8)
    for epoch, face, size in (("Pleistocene", "white", 15), ("Holocene", "#7b5b3c", 18)):
        q = ctx.v[ctx.v.epoch == epoch]
        m.scatter(q.lon, q.lat, marker="^", s=size, facecolor=face, edgecolor="#7b5b3c", lw=0.55, zorder=4)
    halo = [pe.withStroke(linewidth=2.4, foreground="white"), pe.Normal()]
    for id_, s in ctx.registry.iterrows():
        xx, yy = axis_xy(s, [-77.5, 77.5])
        interior = id_ in ("P14", "P15", "P16", "P17")
        m.plot(xx, yy, c="#1f2628", lw=1.0, zorder=5)
        j = 1 if interior else 0
        text = m.annotate(
            PUBLIC[id_],
            (xx[j], yy[j]),
            xytext=(3 if interior else -3, 0),
            textcoords="offset points",
            va="center",
            ha="left" if interior else "right",
            zorder=6,
        )
        text.set_path_effects(halo)
    for label, lon, lat in (("PERU", -71.7, -15.4), ("BOLIVIA", -65.5, -18.6), ("CHILE", -70.1, -26.3), ("ARGENTINA", -65.6, -25.7)):
        txt = m.text(lon, lat, label, ha="center", va="center", fontsize=7.6, color="#34403e", zorder=4)
        txt.set_path_effects(halo)
    m.set(xlim=BOX[:2], ylim=BOX[2:])
    m.set_aspect(1 / np.cos(np.deg2rad(-20.5)))
    m.set_facecolor("#d8eef6")
    m.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{abs(v):g}°W"))
    m.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{abs(v):g}°S"))
    heading(m, "a", "Native footprint and transects")

    shallow_rows, deep_rows = [], []
    for ident in ORDER:
        e = ctx.e[ident]
        shallow_rows.append(e[e.depth.le(60)].source.value_counts().reindex(SOURCES, fill_value=0).to_numpy())
        deep_rows.append(e[e.depth.gt(60)].source.value_counts().reindex(SOURCES, fill_value=0).to_numpy())
    shallow = np.asarray(shallow_rows)
    deep = np.asarray(deep_rows)
    np.testing.assert_array_equal(shallow + deep, ctx.counts.to_numpy())
    data = np.stack([shallow, deep], axis=-1).reshape(len(ORDER), 2 * len(SOURCES))
    vmax = max(1.0, np.log1p(data.max()))
    rgba = np.ones((*data.shape, 3))
    for j, end in enumerate(("#a8c8c0", "#d9c0a2")):
        mix = (np.log1p(data[:, j::2]) / vmax)[..., None]
        rgba[:, j::2, :] = 1 - mix + mix * np.array(colors.to_rgb(end))
    mat.imshow(rgba, aspect="auto", interpolation="nearest")
    fsize = 7.4 if len(ORDER) <= 13 else 7.0
    for row, col in np.ndindex(data.shape):
        mat.text(col, row, f"{data[row, col]:,}", ha="center", va="center", fontsize=fsize)
    for pos in np.arange(1.5, data.shape[1] - 0.5, 2):
        mat.axvline(pos, lw=1.15, c="white")
    mat.set_yticks(range(len(ORDER)), [PUBLIC[i] for i in ORDER])
    mat.set_xticks(range(data.shape[1]), ["≤60", ">60"] * len(SOURCES))
    mat.xaxis.tick_top()
    mat.tick_params(length=0, axis="x", pad=1.5)
    for k, src_name in enumerate([NAMES[s] for s in SOURCES]):
        mat.text(2 * k + 0.5, 1.055, src_name, transform=mat.get_xaxis_transform(), ha="center", weight="bold")
    mat.set_title("b   Records by catalogue and depth (km)", loc="left", y=1.11, fontweight="bold")

    handles = [
        Line2D([], [], color=GEOD, label="Native geodetic footprint"),
        Line2D([], [], color="#8e5c48", lw=0.9, label="Faults"),
        Line2D([], [], color="#566160", ls=":", label="Band boundary"),
        Line2D([], [], color="#58625c", label="National boundary"),
        symbol("#7b5b3c", "^", "Holocene"),
        symbol("#7b5b3c", "^", "Pleistocene", True),
    ]
    fig.legend(handles=handles, ncol=2, loc="lower center", bbox_to_anchor=(0.76, 0.08), columnspacing=1.6, handletextpad=0.8)
    mpos = m.get_position()
    cb = fig.add_axes([mpos.x0 + 0.02, 0.11, mpos.width - 0.04, 0.012])
    fig.colorbar(
        plt.cm.ScalarMappable(norm=colors.Normalize(0, 6000), cmap=pal),
        cax=cb, orientation="horizontal", ticks=[0, 2000, 4000, 6000], label="Elevation (m)"
    )
    idx = pd.Index([PUBLIC[i] for i in ORDER], name="profile")
    cols = pd.MultiIndex.from_product([[NAMES[s] for s in SOURCES], ["0–60 km", ">60 km"]])
    pd.DataFrame(data, index=idx, columns=cols).to_csv(out / "records_by_depth.csv")
    export(fig, out, "M1_Geometry_coverage", dpi)


def w1_table(ctx):
    """Reuse the nine archived comparisons. Apply the identical record statistic to the diagnostic corridors."""
    stats = pd.read_csv(
        ctx.r / "05_release/publication_regional_summary.csv"
    ).set_index("id")
    gains = pd.read_csv(ctx.r / "09_contrastes/early_reference_tests.csv").query(
        "policy=='all' and weight=='record'"
    )
    ranges = pd.read_csv(ctx.r / "09_contrastes/spatial_block_deletion.csv")
    ctx.gain_samples = {}
    rows = []
    for ident in ORDER:
        old = ident in WEST
        z = ctx.e[ident]
        ctxs = [ctx.registry.loc[ident, "source"]] if old else [PE, CH, AT]
        d, _ = dist_inputs(ctx, ident)
        common = d[(d.source == CH) & d.regime.eq("upper_plate")].sort_values("x")
        area = common.area_mass.fillna(0).to_numpy()
        strain = common.strain_mass.fillna(0).to_numpy()
        for src in ctxs:
            q = z[z.source.eq(src) & z.depth.between(0, 700, inclusive="left")].copy()
            early = q[q.time.str[:4].astype(int) < CUT[src]]
            late = q[
                (q.time.str[:4].astype(int) >= CUT[src]) & q["class"].eq("upper_plate")
            ]
            hist = lambda q: np.histogram(q.x, EDGES)[0]

            def supported(q):
                return (
                    len(q) >= 10
                    and q.pixel.nunique() >= 5
                    and np.count_nonzero(hist(q)) >= 3
                )

            ref_upper = early[early["class"].eq("upper_plate")]
            ref_tect = early[
                early["class"].isin(["upper_plate", "interface", "intraslab"])
            ]
            geo_ok = (
                common.valid.sum() >= 24
                and common[common.x.le(-50)].valid.sum() >= 3
                and common[common.x.ge(50)].valid.sum() >= 3
            )
            ok = geo_ok and supported(late)
            early_offset = (
                ctx.legacy.quant(hist(ref_upper)) - ctx.legacy.quant(strain)
                if geo_ok and supported(ref_upper)
                else np.nan
            )
            late_offset = (
                ctx.legacy.quant(hist(late)) - ctx.legacy.quant(strain)
                if ok
                else np.nan
            )
            for ref, cnt in (
                ("area", area),
                ("early_tectonic", hist(ref_tect) if supported(ref_tect) else None),
                ("early_upper", hist(ref_upper) if supported(ref_upper) else None),
            ):
                gain = (
                    ctx.legacy.metrics(strain, hist(late), cnt)["gain_km"]
                    if ok and cnt is not None
                    else np.nan
                )
                if old:
                    val = gains.loc[
                        (gains.id == ident) & (gains.reference == ref), "gain_km"
                    ].item()
                    np.testing.assert_allclose(
                        [val, stats.loc[ident, "late_offset"]],
                        [gain, late_offset],
                        atol=2e-7,
                    )
                    np.testing.assert_allclose(
                        stats.loc[ident, "early_offset"], early_offset, atol=2e-7
                    )
                lo = hi = np.nan
                if old:
                    v = ranges.loc[
                        (ranges.id == ident) & (ranges.reference == ref), "gain_km"
                    ]
                    lo, hi = v.min(), v.max()
                    ctx.gain_samples[(ident, src, ref)] = v.dropna().to_numpy()
                elif ok and cnt is not None:
                    bid = np.floor((late.x + 77.5) / 25) * 10 + np.floor(
                        (late.y + 25) / 25
                    )
                    vals = [
                        ctx.legacy.metrics(strain, hist(late[bid != k]), cnt)["gain_km"]
                        for k in bid.unique()
                        if supported(late[bid != k])
                    ]
                    if vals:
                        lo, hi = min(vals), max(vals)
                        ctx.gain_samples[(ident, src, ref)] = np.array(vals)
                rows.append(
                    dict(
                        id=ident,
                        source=src,
                        reference=ref,
                        eligible_screen=old,
                        display=old or src == CH,
                        early_upper=len(ref_upper),
                        late_upper=len(late),
                        late_pixels=late.pixel.nunique(),
                        late_bins=np.count_nonzero(hist(late)),
                        early_offset=early_offset,
                        late_offset=late_offset,
                        gain_km=gain,
                        block_low=lo,
                        block_high=hi,
                    )
                )
    return pd.DataFrame(rows)


def reference(ctx, out, dpi):
    t = w1_table(ctx)
    t.assign(original_id=t.id, id=t.id.map(PUBLIC)).to_csv(
        out / "W1_by_profile_catalogue.csv", index=False
    )
    t = t[t.display].set_index(["id", "reference"])
    valid = [
        ident
        for ident in ORDER
        if (ident, "area") in t.index and np.isfinite(t.loc[(ident, "area"), "late_offset"])
    ]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.7, 5.1), sharey=True)
    fig.subplots_adjust(left=0.29, right=0.98, bottom=0.15, top=0.93, wspace=0.14)
    for ax in (a, b):
        ax.axvline(0, c="#929292", lw=0.7)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e6e6e6", lw=0.45)
    y = np.arange(len(valid))
    a.set_ylim(len(y) - 0.45, -0.55)
    labels = []
    for i, ident in enumerate(valid):
        r = t.loc[(ident, "area")]
        labels.append(f"{PUBLIC[ident]}{'' if ident in WEST else '*'}   {NAMES[r.source]}")
        a.barh(i - 0.18, r.early_offset, height=0.32, color="#c7d5d0", edgecolor="#667f77", linewidth=0.45)
        a.barh(i + 0.18, r.late_offset, height=0.32, color=GEOD)
        for dy, ref, c in ((-0.21, "area", GEOD), (0, "early_tectonic", "#776787"), (0.21, "early_upper", "#a05035")):
            v = t.loc[(ident, ref)]
            if np.isfinite(v.gain_km):
                vals = ctx.gain_samples.get((ident, r.source, ref), [])
                if len(vals) >= 3:
                    horizontal_box(b, vals, i + dy, c, 0.17)
                b.plot(v.gain_km, i + dy, marker="|", color=INK, ms=5)
    a.set_yticks(y, labels)
    heading(a, "a", "Seismic minus geodetic median")
    heading(b, "b", "Gain over reference")
    a.set_xlabel("Transverse distance (km)")
    b.set_xlabel("Reference W₁ minus geodetic W₁ (km)")
    fig.legend(
        handles=[
            Patch(fc="#c7d5d0", label="Early"),
            Patch(fc=GEOD, label="Late"),
            Patch(fc=GEOD, label="Area"),
            Patch(fc="#776787", label="Early tectonic"),
            Patch(fc="#a05035", label="Early upper plate"),
            Line2D([], [], ls="", marker="|", color=INK, label="Full estimate"),
        ],
        ncol=6, loc="lower center", bbox_to_anchor=(0.5, 0.02)
    )
    export(fig, out, "M5_Transverse_comparison", dpi)


def horizontal_box(ax, values, y, color, height):
    ax.boxplot(
        np.asarray(values),
        positions=[y],
        vert=False,
        widths=height,
        patch_artist=True,
        manage_ticks=False,
        showfliers=False,
        whis=(10, 90),
        boxprops=dict(facecolor=color, edgecolor=color, alpha=0.66),
        medianprops=dict(color=INK, linewidth=0.85),
        whiskerprops=dict(color=color, lw=0.85),
        capprops=dict(color=color, lw=0.7),
    )


def bands(ctx, out, dpi):
    def draw_summary(ax, values, y, color, offset, linestyle, median_marker, mean_marker, label_box=False):
        vals = np.asarray(values, float)
        vals = vals[np.isfinite(vals)]
        if not len(vals):
            return np.nan, np.nan
        q10, q25, q50, q75, q90 = np.percentile(vals, [10, 25, 50, 75, 90])
        mean = vals.mean()
        yy = y + offset
        ax.plot([q10, q90], [yy, yy], color=color, lw=1.2, ls=linestyle, solid_capstyle="round", zorder=2)
        ax.plot([q25, q75], [yy, yy], color=color, lw=4.0 if linestyle == '-' else 2.6, ls=linestyle, solid_capstyle="round", zorder=3)
        ax.plot(q50, yy, marker=median_marker, ms=4.2, mfc='white' if linestyle == '--' else color, mec=color, mew=1.0, ls='', zorder=4)
        ax.plot(mean, yy, marker=mean_marker, ms=3.8, color=INK, ls='', zorder=4)
        return q50, mean

    pixels = pd.read_csv(ctx.r / "09_contrastes/regional_rank_pixel_values.csv.gz")
    table = pd.read_csv(ctx.r / "09_contrastes/regional_rank_by_band.csv")
    t = table[table.scale.eq(10)]
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 5.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.25, right=0.985, top=0.88, bottom=0.17, wspace=0.23)
    pairs = [
        (s, r)
        for s in SOURCES
        for r in ("upper_plate", "interface", "intraslab", "unclassified")
        if ((t.source == s) & (t.regime == r)).any()
    ]
    dom = ctx.cover.groupby("longitude_band").agg(pixels=("pixels", "sum"), sectors=("sector", "size"))
    styles = {
        'native': dict(color='#a05035', offset=-0.17, linestyle='-', median_marker='o', mean_marker='D'),
        'occupied': dict(color=GEOD, offset=0.17, linestyle='--', median_marker='s', mean_marker='D'),
    }
    for j, (ax, band) in enumerate(zip(axes, BANDS)):
        ax.axvline(0, c="#949494", lw=0.7, zorder=1)
        ax.set_axisbelow(True)
        for y in range(len(pairs)):
            if y % 2 == 0:
                ax.axhspan(y - 0.5, y + 0.5, color="#f7f7f7", zorder=0)
        sec = dom.loc[band]
        heading(ax, "abc"[j], f"{band.capitalize()}\n{sec.pixels:,} pixels · {sec.sectors}/13 sectors")
        for y, (s, r) in enumerate(pairs):
            v = t[(t.source == s) & (t.regime == r) & (t.band == band)].set_index("reference")
            # Respect the original eligibility mask: a NaN archived estimate
            # is not an estimable comparison, even if pixel values exist.
            if "native" not in v.index or not np.isfinite(v.loc["native", "shift_pp"]):
                ax.text(0.03, y, "—", va="center", transform=ax.get_yaxis_transform())
                continue
            medians = {}
            q = pixels[(pixels.source == s) & (pixels["class"] == r) & (pixels.band == band)]
            for ref in ("native", "occupied"):
                if ref not in v.index:
                    continue
                expected = v.loc[ref, "shift_pp"]
                if not np.isfinite(expected):
                    continue
                vals = q[ref + "10"].dropna().to_numpy(dtype=float)
                # Keep the scientific validation for every eligible estimate.
                if not len(vals) or not np.isfinite(vals).all():
                    raise ValueError(f"M3: invalid pixel values for {s} / {r} / {band} / {ref}")
                np.testing.assert_allclose(vals.mean(), expected, atol=1e-7,
                    err_msg=f"M3: {s} / {r} / {band} / {ref}")
                med, mean = draw_summary(ax, vals, y, **styles[ref])
                medians[ref] = med
            if len(medians) == 2 and np.all(np.isfinite(list(medians.values()))):
                ax.plot([medians['native'], medians['occupied']], [y + styles['native']['offset'], y + styles['occupied']['offset']], color='#b3bcba', lw=0.8, zorder=1.5)
        ax.set_ylim(len(pairs) - 0.5, -0.5)
        ax.grid(axis="x", lw=0.35, c="#dfdfdf")
        ax.set_xlabel("Rank departure (pp)")
    axes[0].set_xlim(-52, 52)
    axes[0].set_yticks(range(len(pairs)), [NAMES[s] + " · " + REGNAME[r] for s, r in pairs])
    fig.legend(
        handles=[
            Line2D([], [], color=styles['native']['color'], lw=4.0, label='Native area · IQR'),
            Line2D([], [], color=styles['native']['color'], lw=1.2, label='Native area · 10–90%'),
            Line2D([], [], color=styles['occupied']['color'], lw=2.6, ls='--', label='Catalogue footprint · IQR'),
            Line2D([], [], color=styles['occupied']['color'], lw=1.2, ls='--', label='Catalogue footprint · 10–90%'),
            Line2D([], [], ls='', marker='o', mfc=styles['native']['color'], mec=styles['native']['color'], ms=5, label='Median (native)'),
            Line2D([], [], ls='', marker='s', mfc='white', mec=styles['occupied']['color'], ms=5, label='Median (footprint)'),
            Line2D([], [], ls='', marker='D', ms=4, c=INK, label='Mean'),
        ],
        ncol=4, loc='lower center', bbox_to_anchor=(0.53, 0.03), columnspacing=1.3
    )
    t.to_csv(out / "Band_support_and_results.csv", index=False)
    export(fig, out, "M3_Regional_bands", dpi)


def cross_sections(ctx, out, dpi):
    import rasterio

    ids = ["P05", "P08", "P16"]
    fig, axs = plt.subplots(
        2,
        3,
        figsize=(9.8, 6.0),
        sharex=True,
        sharey=False,
        gridspec_kw={"height_ratios": [1, 1.65]},
    )
    fig.subplots_adjust(
        left=0.10, right=0.98, top=0.92, bottom=0.22, hspace=0.28, wspace=0.25
    )
    lows = []
    highs = []
    summaries = []
    with rasterio.open(ctx.base / "externos/Moho_SAm_v2019Mar25.grd") as ds:
        grid = ds.read(1, masked=True).astype(float).filled(np.nan)
        for j, i in enumerate(ids):
            p, e, s = ctx.p[i], ctx.e[i], ctx.registry.loc[i]
            a, b = axs[:, j]
            heading(a, "abc"[j], f"{PUBLIC[i]}   {abs(s.lat):g}°S, {abs(s.lon):g}°W")
            a.fill_between(p.x, p.nn10_q25, p.nn10_q75, color="#dbe5e2")
            a.plot(p.x, p.nn10, color=GEOD, lw=1.25)
            a.axhline(0, c="#929292", lw=0.7)
            lows.append(p.nn10_q25.min())
            highs.append(p.nn10_q75.max())
            for x in p.loc[~p.valid, "x"]:
                a.axvspan(x - 2.5, x + 2.5, color="#e7e7e7", lw=0)
            xx, yy = axis_xy(s, p.x)
            rr, cc = rasterio.transform.rowcol(ds.transform, xx, yy)
            h = grid[np.asarray(rr), np.asarray(cc)]
            b.fill_between(
                p.x,
                np.minimum(h, h - p.elevation) - 10,
                np.maximum(h, h - p.elevation) + 10,
                step="mid",
                color="#e4d6b9",
                alpha=0.65,
                lw=0,
            )
            slab(b, p)
            limits = depth_limits(e, p)
            plot_quakes(b, e, limits[1])
            format_depth(b, limits)
            x_axis(b)
            sub = e[(e.source == CH) & e["class"].eq("intraslab")]
            summaries.append(
                dict(
                    profile=PUBLIC[i],
                    catalogue=CH,
                    regime="intraslab",
                    records=len(sub),
                    median_depth_km=sub.depth.median(),
                )
            )
            heading(
                b,
                "def"[j],
                f"{PUBLIC[i]}   Hypocentres",
            )
            if j == 0:
                a.set_ylabel("Normal strain rate\n(nstrain yr⁻¹)")
            else:
                b.set_ylabel("")
            b.set_xlabel("Transverse distance (km)")

    handles = [symbol(c, "o", REGNAME[k]) for k, c in REG.items()]
    handles += [
        Line2D([], [], c=SLAB, label="Slab2"),
        Patch(fc="#e4d6b9", label="Moho bracket"),
    ]
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.54, 0.105), ncol=6
    )
    fig.legend(
        handles=[symbol("#666666", MARK[s], NAMES[s]) for s in SOURCES],
        loc="lower center",
        bbox_to_anchor=(0.54, 0.066),
        ncol=5,
    )
    pd.DataFrame(summaries).to_csv(
        out / "Section_depth_same_catalogue.csv", index=False
    )
    export(fig, out, "M4_Surface_to_depth", dpi)


def join_pdf(folder, items, path):
    writer = PdfWriter()
    for stem in items:
        pages = PdfReader(folder / (stem + ".pdf")).pages
        if len(pages) != 1:
            raise ValueError(stem)
        writer.add_page(pages[0])
        writer.add_outline_item(stem, len(writer.pages) - 1)
    writer.write(path)
    if len(PdfReader(path).pages) != len(items):
        raise ValueError(path)


def inventory(ctx):
    cite = ctx.v.groupby("epoch").size().to_dict()
    print(
        "Profiles:",
        ", ".join(ORDER),
        "| distinct traces:",
        len(ctx.registry.drop_duplicates(["lon", "lat", "az"])),
    )
    print("Depth axes are local to each section.")
    print("GVP map rectangle:", cite)
    print(
        ctx.cover.groupby("longitude_band")[["pixels", "area_km2"]]
        .sum()
        .round()
        .to_string()
    )
    ref = pd.read_csv(ctx.r / "09_contrastes/early_reference_tests.csv")
    assert set(ref.id) == WEST_ARCHIVED
    assert ctx.cover.pixels.sum() == 107320 and len(ctx.cover) == 34
    assert len(cite) == 2
    for i in ORDER:
        e = ctx.e[i]
        p = ctx.p[i]
        d, m = dist_inputs(ctx, i)
        assert np.array_equal(p.x.to_numpy(), (EDGES[1:] + EDGES[:-1]) / 2)
        assert len(d) == 31 * len(SOURCES) * len(REG) and len(m) == len(SOURCES) * len(
            REG
        )
        assert ctx.ceiling >= e.depth.max()
    print("Inputs, font, registry, masks and profile tables checked.")


def render(ctx, out, input_zip, dpi):
    main = out / "principales"
    sup = out / "suplemento"
    atlas = sup / "atlas"
    main.mkdir(parents=True)
    sup.mkdir()
    geographic(ctx, main, dpi, input_zip)
    extra = read_module(ctx.base / "11_results_figures.py")
    apply_style()
    rename = {
        "A_Velocities_and_GNSS": "M2_Velocities_GNSS",
        "E_Horizontal_tensor": "S_Tensor",
        "C_Depth_relative_to_Moho": "S_Moho",
        "D_Observed_LOS_series": "S_LOS",
    }
    extra.save = lambda f, o, n, d: export(f, o, rename[n], d)
    arg = SimpleNamespace(input=input_zip, out=ctx.r, dpi=dpi)
    extra.velocity(arg, main)
    bands(ctx, main, dpi)
    cross_sections(ctx, main, dpi)
    reference(ctx, main, dpi)
    extra.tensors(arg, sup)
    extra.moho(arg, sup, ctx.r / "09_contrastes")
    extra.series(arg, sup)
    for ident in ORDER:
        plate(ctx, ident, atlas, dpi)
        print("Atlas", ident, flush=True)
    ctx.v.to_csv(out / "GVP_map_extent.csv", index=False)
    ctx.counts.rename(index=PUBLIC).to_csv(
        out / "coverage_counts.csv", index_label="id"
    )
    ctx.registry.assign(original_id=ctx.registry.index).rename(index=PUBLIC).to_csv(
        out / "profile_ids.csv", index_label="profile"
    )
    sector_table(ctx.cover).to_csv(out / "native_area_by_band_sector.csv", index=False)
    join_pdf(
        main,
        [
            "M1_Geometry_coverage",
            "M2_Velocities_GNSS",
            "M3_Regional_bands",
            "M4_Surface_to_depth",
            "M5_Transverse_comparison",
        ],
        out / "Figuras_principales.pdf",
    )
    join_pdf(
        atlas, ["Atlas_" + PUBLIC[i] for i in ORDER], out / f"Atlas_{len(ORDER)}_perfiles.pdf"
    )
    join_pdf(
        atlas,
        ["Distribuciones_" + PUBLIC[i] for i in ORDER],
        out / "Atlas_distribuciones.pdf",
    )


def is_results_base(p):
    p = Path(p)
    return all((p / f).is_file() for f in (
        "resultados/06_interior_volcanic/all_P_sections.csv",
        "resultados/input_sha256.json",
        "05_systematic_tectonic.py",
        "11_results_figures.py",
    ))


def is_sources_dir(p):
    return all((Path(p) / f).is_file() for f in (
        "Holocene.geojson", "Pleistocene.geojson",
    ))


def unique_paths(paths):
    seen = set()
    for p in paths:
        p = Path(p).expanduser().resolve()
        key = os.path.normcase(str(p))
        if key not in seen:
            seen.add(key)
            yield p


def search_tree(roots, predicate, target_name, max_depth=8):
    matches = []
    skip = {"$recycle.bin", "system volume information", "windows", "appdata",
            "program files", "program files (x86)", "node_modules", ".git",
            "__pycache__", ".venv", "venv", "site-packages"}
    for root in unique_paths(roots):
        if not root.is_dir():
            continue
        print("Buscando", target_name, "en", root, flush=True)
        for directory, dirs, files in os.walk(root, followlinks=False, onerror=lambda e: None):
            current = Path(directory)
            depth = len(current.relative_to(root).parts)
            dirs[:] = [d for d in dirs if d.lower() not in skip and not d.startswith(".")]
            if depth >= max_depth:
                dirs[:] = []
            if predicate(current):
                matches.append(current)
                dirs[:] = []
        if matches:
            break
    return list(unique_paths(matches))


def choose_directory(matches, option, description):
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise SystemExit(description + " múltiples. Especifica " + option + ":\n" + "\n".join(str(p) for p in matches))
    raise SystemExit("No se encontró " + description + ". Indica su ruta con " + option + ".")


def resolve_base(explicit):
    if explicit is not None:
        p = explicit.expanduser().resolve()
        if p.name.lower() == "resultados":
            p = p.parent
        if not is_results_base(p):
            raise SystemExit(f"--base no contiene el proyecto de resultados completo: {p}")
        return p
    # Reutilizar primero el proyecto hermano de la edición original.
    original = HERE.parent / "Andes_Astra_Resultados"
    if is_results_base(original):
        return original.resolve()
    candidates = [HERE, HERE / "Andes_Astra_Resultados",
                  Path("D:/Andes_Astra_Resultados"), Path("D:/ANDES_ASTRA_RESULTS"),
                  Path("D:/Andes_Astra_Research"), Path.cwd()]
    found = [p for p in unique_paths(candidates) if is_results_base(p)]
    if found:
        return choose_directory(found, "--base", "directorios de resultados")
    roots = [HERE, Path("D:/"), Path.home() / "Documents", Path.home() / "Desktop", Path.home() / "Downloads"]
    return choose_directory(search_tree(roots, is_results_base, "resultados originales"),
                            "--base", "directorio de resultados original")


def resolve_sources(explicit, base):
    if explicit is not None:
        p = explicit.expanduser().resolve()
        if not is_sources_dir(p):
            raise SystemExit(f"--sources debe contener Holocene.geojson y Pleistocene.geojson: {p}")
        return p
    # Prioridad absoluta a las fuentes de la carpeta editorial actual.
    local = HERE / "fuentes"
    if is_sources_dir(local):
        return local.resolve()
    candidates = [base / "fuentes", base.parent / "fuentes"]
    try:
        candidates += [p / "fuentes" for p in base.parent.iterdir() if p.is_dir()]
    except OSError:
        pass
    found = [p for p in unique_paths(candidates) if is_sources_dir(p)]
    if found:
        return choose_directory(found, "--sources", "carpetas de fuentes")
    roots = [base.parent, HERE, Path.home() / "Documents", Path.home() / "Desktop", Path.home() / "Downloads"]
    return choose_directory(search_tree(roots, is_sources_dir, "fuentes originales"), "--sources", "carpeta fuentes original")


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def resolve_zip(explicit, base):
    expected = json.loads((base / "resultados/input_sha256.json").read_text())["sha256"]
    if explicit is not None:
        candidates = [explicit]
    else:
        candidates = [Path("D:/ANDES_STAGE2_INPUTS_COMPLETE (2).zip"), Path("D:/ANDES_STAGE2_INPUTS_COMPLETE.zip")]
        for folder in unique_paths([HERE, base, base.parent, Path("D:/"), Path.home() / "Downloads", Path.home() / "Documents"]):
            if folder.is_dir():
                candidates.extend(folder.glob("ANDES_STAGE2_INPUTS_COMPLETE*.zip"))
    for p in unique_paths(candidates):
        if p.is_file():
            print("Verificando ZIP:", p, flush=True)
            if sha256_file(p) == expected:
                return p
    raise SystemExit("No se encontró el ZIP Stage 2 original con SHA-256 coincidente. Usa --input RUTA_DEL_ZIP.")


def main():
    global SOURCE_DIR
    parser = argparse.ArgumentParser(description="Reedición de figuras a partir de los resultados originales, sin recalcular los datos científicos.")
    parser.add_argument("--base", type=Path, default=None)
    parser.add_argument("--sources", type=Path, default=None)
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--render", action="store_true", help="Compatibilidad: las figuras se generan por defecto.")
    parser.add_argument("--inspect-only", action="store_true", help="Solo verificar entradas, sin generar figuras.")
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()
    base = resolve_base(args.base)
    SOURCE_DIR = resolve_sources(args.sources, base)
    out = args.out.expanduser().resolve() if args.out else HERE / ("edicion_corregida_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    print("RESULTADOS ORIGINALES:", base, flush=True)
    print("FUENTES ORIGINALES:", SOURCE_DIR, flush=True)
    print("SALIDA:", out, flush=True)
    apply_style()
    ctx = load_inputs(base)
    apply_style()
    inventory(ctx)
    if args.inspect_only:
        print("Revisión de entradas completada; no se generaron figuras.", flush=True)
        return
    input_zip = resolve_zip(args.input, base)
    if out.exists() and any(out.iterdir()):
        parser.error("Selecciona un directorio de salida vacío.")
    print("Generando figuras...", flush=True)
    render(ctx, out, input_zip, args.dpi)
    print("\nFINALIZADO. Figuras principales:", out / "Figuras_principales.pdf", flush=True)
    print("Carpeta de imágenes:", out / "principales", flush=True)


if __name__ == "__main__":
    main()
