"""Clutter map per OPERA radar from one cycle per hour of a day. Usage: python opera_clutter_maps.py DAY(YYYYMMDD) OUTDIR"""
import warnings, sys, glob, os
warnings.filterwarnings('ignore')
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
day, out = sys.argv[1], sys.argv[2]
ROOT=os.path.expanduser("~/.cache/radarwow/opera")
def one(site):
    warnings.filterwarnings('ignore')
    from radarwow.core import open_volume, opera_files
    from radarwow.qc import ClutterMap
    vols=[]
    for c,p in opera_files(site, pd.Timestamp(day), pd.Timestamp(day)+pd.Timedelta(days=1), ROOT):
        if c.minute!=0: continue
        try: vols.append(open_volume(p))
        except Exception: pass
    if len(vols)<12: return site, len(vols), None
    cm=ClutterMap.from_volumes(vols, threshold_dbz=15.0, min_frac=0.6, dilate=1)
    cm.save(f"{out}/{site}.npz")
    return site, len(vols), {a:int(m.sum()) for a,m in sorted(cm.maps.items())[:2]}
if __name__=="__main__":
    os.makedirs(out,exist_ok=True)
    d=f"{day[:4]}/{day[4:6]}/{day[6:]}"
    sites=sorted({os.path.basename(p).split("@")[0] for p in glob.glob(f"{ROOT}/{d}/*/*/**/*.h5", recursive=True)})
    with ProcessPoolExecutor(8) as ex:
        for site,n,info in ex.map(one,sites):
            print(site,n,info,flush=True)
