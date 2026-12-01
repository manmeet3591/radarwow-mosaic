# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # Europe from raw volumes, part 2: OPERA's rain rate and hourly accumulation
#
# **OPERA's products** (NIMBUS chain, 2 km grid of 1900 x 2200 pixels, unlike the 1 km reflectivity composite):
# `RATE`, the instantaneous rain rate, and `ACRR`, the 1-hour accumulation, both composited by "minimum distance to
# earth" (`camethod=MDE`): each pixel comes from the radar whose beam is lowest there.
#
# **Ours.** For every radar: a static clutter map built from one scan per hour of another day (30 Nov 2026;
# `scripts/opera_fetch_hourly.py`, `scripts/opera_clutter_maps.py`), then the lowest elevation with DBZH after
# radar-wow QC (interference spikes, thin radial lines, speckle),
# rain rate by Marshall-Palmer (Z = 200 R^1.6, capped at 55 dBZ), mapped onto the OPERA grid, each pixel taken from
# the radar with the lowest beam (`radarwow.mosaic.lowest_beam_composite`). The hour is the mean of the twelve
# 5-minute composites, each cleaned of isolated extreme pixels (`despike`), scaled to the hour where at least 9 of
# 12 are present.
#
# **Timing.** OPERA's RATE labelled 18:00 matches the volumes that *start* at 17:55 best (tested on nine radars
# 17:50-18:05); the hour 17-18 UTC therefore uses the volumes starting 16:55 ... 17:50.

# %%
# Colab: uncomment to install
# !pip install -q pyproj h5py "git+https://github.com/manmeet3591/radarwow-mosaic"

# %%
import glob
import os
import warnings

warnings.filterwarnings("ignore")
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from pyproj import Transformer

from radarwow.core import open_volume, opera_files
from radarwow.mosaic import compare, default_qc, despike, lowest_beam_composite, marshall_palmer_rate, read_opera_composite
from radarwow.qc import ClutterMap

ROOT = os.path.expanduser("~/.cache/radarwow/opera")
FIG = "../docs/figures"
COMP = f"{ROOT}/2026/11/28/OPERA/COMP"
sites = sorted({os.path.basename(p).split("@")[0] for p in glob.glob(f"{ROOT}/2026/11/28/*/*/**/*@20261128T17*.h5", recursive=True)})
cycles = pd.date_range("2026-11-28 16:55", "2026-11-28 17:50", freq="5min")
by_site = {s: dict(opera_files(s, cycles[0], cycles[-1] + pd.Timedelta(minutes=5), ROOT)) for s in sites}
CLUTTER = os.path.expanduser("~/.cache/radarwow/clutter/opera_20261130")  # python scripts/opera_clutter_maps.py 20261130 <dir>
cmaps = {s: ClutterMap.load(f"{CLUTTER}/{s}.npz") for s in sites if os.path.exists(f"{CLUTTER}/{s}.npz")}


def volumes_at(c):
    out = []
    for s in sites:
        p = by_site[s].get(c)
        if p is not None:
            try:
                v = open_volume(p)
            except Exception:  # noqa: BLE001 - a damaged or unusual file
                continue
            out.append(cmaps[s].apply_volume(v) if s in cmaps else v)
    return out


# %% [markdown]
# ## 1. Rain rate at 18:00 and the hour 17-18 UTC

# %%
rate_op, _, grid, _ = read_opera_composite(f"{COMP}/OPERA@20261128T1800@0@RATE.h5")
acrr_op, _, grid_a, _ = read_opera_composite(f"{COMP}/OPERA@20261128T1800@0@ACRR.h5")
acc, n, rate_ours, counts = np.zeros(grid.shape), np.zeros(grid.shape), None, []
for c in cycles:
    vols = volumes_at(c)
    counts.append(len(vols))
    r, _ = lowest_beam_composite(vols, grid, to_value=marshall_palmer_rate, qc=default_qc)
    r = despike(r)
    ok = np.isfinite(r)
    acc[ok] += r[ok] * 5 / 60
    n[ok] += 1
    if c == cycles[-1]:
        rate_ours = r
acrr_ours = np.where(n >= 9, acc * 12 / np.maximum(n, 1), np.nan)
display(Markdown(f"Radars per 5-minute cycle: {min(counts)}-{max(counts)} (of {len(sites)}); clutter maps for {len(cmaps)}"))

res = []
for name, ours, theirs in [("RATE 18:00 (mm/h)", rate_ours, rate_op), ("ACRR 17-18 UTC (mm)", acrr_ours, acrr_op)]:
    both = np.isfinite(ours) & np.isfinite(theirs) & ((ours > 0.1) | (theirs > 0.1))
    for thr in (0.1, 1.0):
        s = compare(ours, theirs, threshold=thr)
        res.append(dict(product=name, threshold=thr, total_ratio=np.nansum(ours[both]) / np.nansum(theirs[both]),
                        **{k: s[k] for k in ("pixels", "corr", "pod", "far", "csi")}))
display(Markdown("**radar-wow vs OPERA, all of Europe that both cover**\n\n" + pd.DataFrame(res).round(3).to_markdown(index=False)))

# %% [markdown]
# ## 2. By country (pixels assigned to the nearest radar, within 200 km)

# %%
tr = Transformer.from_crs("EPSG:4326", grid.proj, always_xy=True)
X, Y = np.meshgrid(grid.x, grid.y)
dmin = np.full(grid.shape, np.inf)
who = np.full(grid.shape, "", dtype=object)
for c_dir in glob.glob(f"{ROOT}/2026/11/28/*/*/"):
    cn, site = c_dir.rstrip("/").split("/")[-2:]
    p = by_site.get(site, {}).get(cycles[-1])
    if cn == "OPERA" or p is None:
        continue
    try:
        v = open_volume(p)
    except Exception:  # noqa: BLE001
        continue
    x0, y0 = tr.transform(float(v["longitude"].values), float(v["latitude"].values))
    d = np.hypot(X - x0, Y - y0) / 1e3
    m = d < dmin
    dmin[m], who[m] = d[m], cn
rows = []
for cn in sorted(set(who[np.isfinite(acrr_ours) & (dmin < 200)])):
    m = (who == cn) & (dmin < 200) & np.isfinite(acrr_ours) & np.isfinite(acrr_op)
    a, b = acrr_ours[m], acrr_op[m]
    e = (a > 0.1) | (b > 0.1)
    if e.sum() < 200:
        continue
    rows.append(dict(country=cn, rain_pixels=int(e.sum()), ratio=a[e].sum() / b[e].sum(), corr=np.corrcoef(a[e], b[e])[0, 1],
                     corr_log=np.corrcoef(np.log1p(a[e]), np.log1p(b[e]))[0, 1], opera_max_mm=b[e].max(), ours_max_mm=a[e].max()))
display(Markdown("**Hourly accumulation 17-18 UTC by country** (corr_log: correlation of log(1 + mm), less dominated by a few "
                 "extreme pixels)\n\n" + pd.DataFrame(rows).sort_values("rain_pixels", ascending=False).round(2).to_markdown(index=False)))

# %%
rr = np.flatnonzero(np.isfinite(acrr_ours).any(1))
cc = np.flatnonzero(np.isfinite(acrr_ours).any(0))
sl = (slice(rr[0], rr[-1] + 1), slice(cc[0], cc[-1] + 1))
fig, ax = plt.subplots(1, 2, figsize=(15, 8))
for a, d, t in [(ax[0], acrr_ours, "radar-wow, from raw volumes"), (ax[1], acrr_op, "OPERA NIMBUS ACRR")]:
    m = a.imshow(np.where(d[sl] < 0.1, np.nan, d[sl]), norm=matplotlib.colors.LogNorm(0.1, 20), cmap="turbo", interpolation="nearest")
    a.set_title(f"{t}: rain 17-18 UTC, 28 Nov 2026")
    a.set_xticks([]), a.set_yticks([])
fig.colorbar(m, ax=ax, shrink=0.6, label="mm")
fig.savefig(f"{FIG}/05_opera_acrr.png", dpi=90, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Takeaways
# - **The hour's rain matches OPERA's pattern** wherever the open archive has the radars: totals are 0.65-0.95 of
#   OPERA's in most countries, and the correlation of hourly totals is 0.65-0.85 where rain is widespread (Iceland,
#   France, the Netherlands, Malta). Great Britain's rain is in OPERA's map but its radars are not in the open data.
# - **What closed part of the gap** (same hour, before -> after): clutter maps from another day and the spike filter
#   removed every impossible pixel of ours (hourly maximum 100 -> 16 mm; no pixel above 40 mm), and raised the
#   correlation in Ireland 0.31 -> 0.53, Spain 0.33 -> 0.47, Belgium 0.45 -> 0.53, Norway 0.38 -> 0.46.
# - **Romania** is limited by OPERA's own artefacts: 44 isolated spikes up to 249 mm in the hour; without them the
#   correlation there is 0.39 instead of 0.06. Our field also reaches further east than OPERA's.
# - **Rain rate at one instant is noisy** on a 2 km grid (pixel correlation about 0.5 near the radars), but totals near
#   the radars agree within a few percent, which suggests OPERA's NIMBUS uses a relation close to Marshall-Palmer.
# - **Still different, not explained by clutter**: weak echo (10-15 dBZ, 50-200 km from the radar) that OPERA sets
#   to "no echo" in Spain, Ireland, Iceland and western France; Croatia at a third of OPERA's total; Benelux 6-10 dB
#   lower in reflectivity. OPERA's quality field (qi_total) is defined for only 9 % of pixels and does not explain them.
