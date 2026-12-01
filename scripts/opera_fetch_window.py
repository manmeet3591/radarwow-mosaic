"""Fetch every OPERA radar's reflectivity files for one time window from the open 24 h archive (CC BY 4.0).
Usage: python opera_capture_window.py YYYY/MM/DD HHMM_START HHMM_END"""
import boto3, os, re, sys
from concurrent.futures import ThreadPoolExecutor
from botocore import UNSIGNED
from botocore.config import Config
s3=boto3.client("s3",endpoint_url="https://object-store.os-api.cci1.ecmwf.int",config=Config(signature_version=UNSIGNED,connect_timeout=20,read_timeout=180,retries={"max_attempts":5},max_pool_connections=32),region_name="us-east-1")
B="openradar-24h-backup"; C=os.path.expanduser("~/.cache/radarwow/opera"); day,t0,t1=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
def want(key):
    m=re.search(r"@\d{8}T(\d{4})@[^@]*@([A-Z_]+)\.h5$",key)
    return m and t0<=int(m.group(1))<t1 and "DBZH" in m.group(2).split("_")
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
        if i%200==0: print(i,flush=True)
print("done",len(jobs),flush=True)
