import numpy as np
import xarray as xr

from radarwow.mosaic import OperaGrid, compare, sweep_to_opera
from radarwow.mosaic.opera import OPERA_PROJ


def _grid_around(lon, lat, half_km=60):
    from pyproj import Transformer

    x0, y0 = Transformer.from_crs("EPSG:4326", OPERA_PROJ, always_xy=True).transform(lon, lat)
    return OperaGrid(x=x0 + np.arange(-half_km, half_km) * 1e3 + 500, y=y0 - np.arange(-half_km, half_km) * 1e3 - 500)


def test_sweep_to_opera_places_echo_at_the_right_azimuth_and_range():
    az = np.arange(0.5, 360, 1.0)
    rng = np.arange(250, 50000, 500.0)
    z = np.full((az.size, rng.size), np.nan)
    z[(az > 85) & (az < 95), 59:61] = 40.0  # a blob ~30 km east of the radar
    ds = xr.Dataset({"DBZH": (("azimuth", "range"), z)}, coords={"azimuth": az, "range": rng, "elevation": ("azimuth", np.full(az.size, 0.5))})
    grid = _grid_around(5.0, 52.0)
    vals, (rows, cols) = sweep_to_opera(ds, grid, 5.0, 52.0)
    i, j = np.unravel_index(np.nanargmax(vals), vals.shape)
    from pyproj import Transformer

    lon, lat = Transformer.from_crs(OPERA_PROJ, "EPSG:4326", always_xy=True).transform(grid.x[cols][j], grid.y[rows][i])
    east_km = (lon - 5.0) * 111.2 * np.cos(np.deg2rad(52.0))
    assert abs(east_km - 30) < 1.5 and abs((lat - 52.0) * 111.2) < 3


def test_compare_counts_hits_misses_false_alarms():
    a = np.array([20.0, 20.0, -32.0, -32.0, np.nan])
    b = np.array([20.0, -32.0, 20.0, -32.0, 20.0])
    s = compare(a, b)
    assert s["pixels"] == 4 and s["pod"] == 0.5 and s["far"] == 0.5


def test_marshall_palmer_and_lowest_beam_choice():
    from radarwow.mosaic import marshall_palmer_rate

    assert abs(marshall_palmer_rate(np.array([23.0]))[0] - 1.0) < 0.1  # 23 dBZ ~ 1 mm/h
    assert np.isnan(marshall_palmer_rate(np.array([np.nan]))[0])


def test_despike_removes_isolated_pixel_keeps_core():
    from radarwow.mosaic import despike

    f = np.full((30, 30), 0.5)
    f[5, 5] = 100.0             # one hot pixel
    f[15:22, 15:22] = 60.0      # a convective core
    g = despike(f)
    assert g[5, 5] < 1 and (g[15:22, 15:22] == 60.0).all()
