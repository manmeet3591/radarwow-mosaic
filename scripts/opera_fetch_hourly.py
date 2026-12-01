"""One 5-minute cycle per hour, every OPERA radar, reflectivity files only (for clutter maps).
Usage: python opera_capture_hourly.py YYYY/MM/DD MINUTE   (e.g. 00 -> HH:00-HH:05 for every hour)"""
import boto3, os, re, sys
from concurrent.futures import ThreadPoolExecutor
from botocore import UNSIGNED
from botocore.config import Config
s3=boto3.client("s3",endpoint_url="https://object-store.os-api.cci1.ecmwf.int",config=Config(signature_version=UNSIGNED,connect_timeout=20,read_timeout=180,retries={"max_attempts":5},max_pool_connections=32),region_name="us-east-1")
B="openradar-24h-backup"; C=os.path.expanduser("~/.cache/radarwow/opera"); day,mm=sys.argv[1],int(sys.argv[2])
def want(key):
    m=re.search(r"@\d{8}T(\d{2})(\d{2})@[^@]*@([A-Z_]+)\.h5$",key)
    return m and mm<=int(m.group(2))<mm+5 and "DBZH" in m.group(3).split("_")
countries=[p["Prefix"].split("/")[-2] for p in s3.list_objects_v2(Bucket=B,Prefix=f"{day}/",Delimiter="/")["CommonPrefixes"]]
jobs=[]
for cn in countries:
    if cn=="OPERA": continue
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=B,Prefix=f"{day}/{cn}/"):
        jobs+=[o["Key"] for o in page.get("Contents",[]) if want(o["Key"])]
print("files to fetch:",len(jobs),flush=True)
def get(k):
    p=os.path.join(C,k); os.makedirs(os.path.dirname(p),exist_ok=True)
    if not os.path.exists(p): s3.download_file(B,k,p)
with ThreadPoolExecutor(16) as ex:
    for i,_ in enumerate(ex.map(get,jobs)):
        if i%500==0: print(i,flush=True)
print("done",len(jobs),flush=True)
