"""Composites on the EUMETNET OPERA grid, to compare with OPERA's own products (OPERA Open Radar Data, CC BY 4.0).

OPERA's composites (CIRRUS, ``OPERA@YYYYmmddTHHMM@0@DBZH|RATE|ACRR.h5``) are ODIM HDF5 images on a Lambert
azimuthal equal-area grid of 3800 x 4400 pixels at 1 km (``+proj=laea +lat_0=55 +lon_0=10 +x_0=1950000
+y_0=-2100000``); DBZH is the *maximum* reflectivity composite over the 10 minutes ending at the nominal time, with a
quality field (``qi_total``). Here: read that grid and product, map each radar's lowest-elevation reflectivity onto it
(inverse mapping: every pixel looks up the nearest gate, so there are no holes), and take the maximum over radars and
volumes, as OPERA's MAX product does.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

OPERA_PROJ = "+proj=laea +lat_0=55.0 +lon_0=10.0 +x_0=1950000.0 +y_0=-2100000.0 +units=m +ellps=WGS84"


@dataclass
class OperaGrid:
    """Pixel centres of an OPERA composite: ``x`` (west to east) and ``y`` (north to south, row order), metres."""

    x: np.ndarray
    y: np.ndarray
    proj: str = OPERA_PROJ

    @property
    def shape(self):
        return self.y.size, self.x.size

    def window(self, lon: float, lat: float, radius_km: float):
        """Row and column slices of the pixels within ``radius_km`` (square) of a point."""
        from pyproj import Transformer

        x0, y0 = Transformer.from_crs("EPSG:4326", self.proj, always_xy=True).transform(lon, lat)
        r = radius_km * 1e3
        cols = np.flatnonzero(np.abs(self.x - x0) <= r)
        rows = np.flatnonzero(np.abs(self.y - y0) <= r)
        if not cols.size or not rows.size:
            return slice(0, 0), slice(0, 0)
        return slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1)


def read_opera_composite(path: str):
    """(data, quality, grid, attrs) of an OPERA composite file; nodata and undetect become NaN and -32 dBZ (or 0 for
    RATE/ACRR) respectively, so that "measured, no echo" stays distinguishable from "not covered"."""
    import h5py
    from pyproj import Transformer

    with h5py.File(path, "r") as f:
        w = f["where"].attrs
        proj = w["projdef"].decode() if isinstance(w["projdef"], bytes) else str(w["projdef"])
        nx, ny, dx, dy = int(w["xsize"]), int(w["ysize"]), float(w["xscale"]), float(w["yscale"])
        what = f["dataset1/data1/what"].attrs
        q = what["quantity"].decode() if isinstance(what["quantity"], bytes) else str(what["quantity"])
        raw = f["dataset1/data1/data"][:].astype("float64")
        data = raw * float(what.get("gain", 1.0)) + float(what.get("offset", 0.0))
        data[raw == what["nodata"]] = np.nan
        data[raw == what.get("undetect", np.nan)] = -32.0 if q == "DBZH" else 0.0
        quality = None
        if "dataset1/data1/quality1/data" in f:
            quality = f["dataset1/data1/quality1/data"][:].astype("float64")
            qnodata = f["dataset1/data1/quality1/what"].attrs.get("nodata")
            if qnodata is not None:
                quality[quality == qnodata] = np.nan
        dsw = f["dataset1/what"].attrs
        attrs = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in dsw.items()}
        attrs["quantity"] = q
        ulx, uly = Transformer.from_crs("EPSG:4326", proj, always_xy=True).transform(float(w["UL_lon"]), float(w["UL_lat"]))
    grid = OperaGrid(x=ulx + (np.arange(nx) + 0.5) * dx, y=uly - (np.arange(ny) + 0.5) * dy, proj=proj)
    return data, quality, grid, attrs


def lowest_sweep(volume, moment: str = "DBZH", max_elevation: float = 5.0):
    """The sweep with the lowest fixed angle that has ``moment`` (vertical-pointing scans excluded)."""
    from radarwow.core import sweep_names

    best = None
    for n in sweep_names(volume):
        ds = volume[n].to_dataset()
        if moment not in ds:
            continue
        el = float(ds["sweep_fixed_angle"]) if "sweep_fixed_angle" in ds else float(np.nanmedian(ds["elevation"]))
        if el <= max_elevation and (best is None or el < best[0]):
            best = (el, ds)
    return best[1] if best else None


def sweep_to_opera(ds, grid: OperaGrid, lon: float, lat: float, moment: str = "DBZH", max_km: float | None = None,
                   with_height: bool = False):
    """One sweep on the OPERA grid by inverse mapping. Returns (values, (row slice, col slice)) for the window around
    the radar; pixels beyond the sweep's last gate are NaN, gates without echo keep the sweep's own value or NaN.
    ``with_height``: also return the beam-centre height above the radar (m, 4/3 earth radius) per pixel."""
    from pyproj import Transformer

    rng = ds["range"].values
    max_km = max_km or rng[-1] / 1e3
    rows, cols = grid.window(lon, lat, max_km)
    xx, yy = np.meshgrid(grid.x[cols], grid.y[rows])
    to_aeqd = Transformer.from_crs(grid.proj, f"+proj=aeqd +lat_0={lat} +lon_0={lon} +ellps=WGS84 +units=m", always_xy=True)
    ex, ny_ = to_aeqd.transform(xx, yy)
    ground = np.hypot(ex, ny_)
    az = np.degrees(np.arctan2(ex, ny_)) % 360
    el = np.deg2rad(float(np.nanmedian(ds["elevation"].values)))
    slant = ground / np.cos(el)  # flat-earth inversion is good to ~0.1 % at these angles and ranges
    dr = float(rng[1] - rng[0])
    gate = np.round((slant - rng[0]) / dr).astype(int)
    azs = ds["azimuth"].values
    order = np.argsort(azs)
    a_sorted = azs[order]
    k = np.searchsorted(a_sorted, az) % a_sorted.size
    k_prev = (k - 1) % a_sorted.size
    d_k = np.abs((a_sorted[k] - az + 180) % 360 - 180)
    d_p = np.abs((a_sorted[k_prev] - az + 180) % 360 - 180)
    ray = order[np.where(d_p < d_k, k_prev, k)]
    vals = ds[moment].values
    ok = (gate >= 0) & (gate < rng.size) & (ground <= max_km * 1e3)
    out = np.full(xx.shape, np.nan)
    out[ok] = vals[ray[ok], gate[ok]]
    if with_height:
        ke = 4.0 / 3.0 * 6371000.0
        height = np.sqrt(slant**2 + ke**2 + 2 * slant * ke * np.sin(el)) - ke
        return out, (rows, cols), np.where(ground <= max_km * 1e3, height, np.nan)
    return out, (rows, cols)


def max_composite(volumes, grid: OperaGrid, moment: str = "DBZH", no_echo: float = -32.0, qc=None):
    """Maximum of the lowest-elevation ``moment`` over several volumes (radars and times), on ``grid``.

    ``qc``: optional function ``qc(sweep, band=...)`` applied to each sweep before mapping, e.g. `default_qc`.

    Each volume's covered pixels (within its last gate) count as measured: gates without echo there become
    ``no_echo``, so the result separates "no echo" from "outside every radar" (NaN), as OPERA's undetect/nodata."""
    comp = np.full(grid.shape, np.nan)
    for v in volumes:
        ds = lowest_sweep(v, moment)
        if ds is None:
            continue
        if qc is not None:
            ds = qc(ds, band=v.attrs.get("radarwow_band") or "C")
        lon, lat = float(v["longitude"].values), float(v["latitude"].values)
        vals, (rows, cols) = sweep_to_opera(ds, grid, lon, lat, moment)
        covered = _covered(ds, grid, lon, lat, rows, cols)
        vals = np.where(covered & ~np.isfinite(vals), no_echo, vals)
        sub = comp[rows, cols]
        comp[rows, cols] = np.fmax(sub, vals)
    return comp


def marshall_palmer_rate(dbz, a: float = 200.0, b: float = 1.6, z_max_dbz: float = 55.0):
    """Rain rate (mm/h) from reflectivity by Z = a R^b (Marshall & Palmer 1948 by default), capped at ``z_max_dbz``
    against hail; no echo (NaN) stays NaN."""
    z = 10 ** (np.minimum(dbz, z_max_dbz) / 10)
    return (z / a) ** (1 / b)


def lowest_beam_composite(volumes, grid: OperaGrid, moment: str = "DBZH", to_value=None, qc=None, no_echo: float = 0.0):
    """Each pixel from the radar whose lowest beam is lowest above sea level there ("minimum distance to earth",
    OPERA's MDE compositing for RATE and ACRR). ``to_value`` converts the moment first (e.g. `marshall_palmer_rate`).
    Returns (values, beam height above sea level in m). Covered pixels without echo get ``no_echo``."""
    comp = np.full(grid.shape, np.nan)
    best = np.full(grid.shape, np.inf)
    for v in volumes:
        ds = lowest_sweep(v, moment)
        if ds is None:
            continue
        if qc is not None:
            ds = qc(ds, band=v.attrs.get("radarwow_band") or "C")
        lon, lat = float(v["longitude"].values), float(v["latitude"].values)
        alt = float(v["altitude"].values) if "altitude" in v else 0.0
        vals, (rows, cols), h = sweep_to_opera(ds, grid, lon, lat, moment, with_height=True)
        if to_value is not None:
            vals = to_value(vals)
        vals = np.where(np.isfinite(h) & ~np.isfinite(vals), no_echo, vals)
        h = h + alt
        sub_b = best[rows, cols]
        take = np.isfinite(h) & (h < sub_b)
        comp[rows, cols] = np.where(take, vals, comp[rows, cols])
        best[rows, cols] = np.where(take, h, sub_b)
    return comp, np.where(np.isfinite(best), best, np.nan)


def despike(field, min_value: float = 20.0, ratio: float = 5.0, min_neighbours: int = 2):
    """Replace isolated extreme pixels of a composite (rain rate) by the median of their 8 neighbours: pixels above
    ``min_value`` with fewer than ``min_neighbours`` neighbours within a factor ``ratio`` of them. A convective core,
    even at its corners, has several strong neighbours and is kept; single-pixel or two-pixel clutter and hot spots
    are not. NaN (not covered) stays NaN."""
    f = np.nan_to_num(field)
    pad = np.pad(f, 1)
    nbrs = np.stack([pad[1 + di:pad.shape[0] - 1 + di, 1 + dj:pad.shape[1] - 1 + dj]
                     for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di, dj) != (0, 0)])
    strong = (nbrs >= f / ratio).sum(0)
    spike = np.isfinite(field) & (f > min_value) & (strong < min_neighbours)
    return np.where(spike, np.median(nbrs, axis=0), field)


def default_qc(ds, band="C"):
    """radar-wow QC before compositing: interference spikes (rays filled with echo far beyond the storm), thin radial
    lines (emitters, sun; reflectivity only), then speckle (echo patches of fewer than 10 gates). Masks DBZH (and
    other moments) in place of rejected gates."""
    from radarwow.qc import Despeckle, InterferenceSpikes, RadialLines

    for step in (InterferenceSpikes(mask_output=True), RadialLines(), Despeckle()):
        try:
            ds = step(ds, band=band)
        except KeyError:  # a step that needs a moment this radar does not send is skipped
            pass
    return ds


def _covered(ds, grid, lon, lat, rows, cols):
    from pyproj import Transformer

    xx, yy = np.meshgrid(grid.x[cols], grid.y[rows])
    ex, ny_ = Transformer.from_crs(grid.proj, f"+proj=aeqd +lat_0={lat} +lon_0={lon} +ellps=WGS84 +units=m",
                                   always_xy=True).transform(xx, yy)
    return np.hypot(ex, ny_) <= float(ds["range"].values[-1])


def compare(ours: np.ndarray, theirs: np.ndarray, threshold: float = 7.0, mask=None) -> dict:
    """Pixel agreement where both products cover: correlation and mean difference where either has echo above
    ``threshold``; probability of detection, false alarm ratio and critical success index of echo above it."""
    both = np.isfinite(ours) & np.isfinite(theirs)
    if mask is not None:
        both &= mask
    a, b = ours[both], theirs[both]
    ea, eb = a >= threshold, b >= threshold
    hits, misses, false = int((ea & eb).sum()), int((~ea & eb).sum()), int((ea & ~eb).sum())
    sel = ea | eb
    return dict(pixels=int(both.sum()), echo_pixels=int(sel.sum()),
                corr=float(np.corrcoef(np.clip(a[sel], threshold - 5, None), np.clip(b[sel], threshold - 5, None))[0, 1]) if sel.sum() > 2 else np.nan,
                mean_diff=float(np.mean(a[ea & eb] - b[ea & eb])) if hits else np.nan,
                pod=hits / max(hits + misses, 1), far=false / max(hits + false, 1), csi=hits / max(hits + misses + false, 1))
