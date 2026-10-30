# Download Medicare Part D Prescribers - by Geography and Drug (state rows only), 2013-2024, through the data.cms.gov API.
# Usage: python3 tools/download_medicare_partd.py   (writes data/raw/medicare_partd/medicare_partd_geo_drug_<year>.csv)
# State rows only. Safe to rerun: finished years are skipped.
import sys, os, json, re, time, csv, urllib.request, urllib.parse
OUT=sys.argv[1] if len(sys.argv)>1 else os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","data","raw","medicare_partd"); os.makedirs(OUT,exist_ok=True)
TITLE="Medicare Part D Prescribers - by Geography and Drug"
def get(url,tries=5):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"research-download"}),timeout=120) as r: return json.load(r)
        except Exception as e:
            print("  retry",i+1,"after error:",e,flush=True); time.sleep(5*(i+1))
    raise SystemExit("failed: "+url)
print("reading the data.cms.gov catalog ...",flush=True)
cat=get("https://data.cms.gov/data.json")
# The catalog lists one entry per year ("<TITLE> : 2013-12-31") and/or one entry with a distribution per year (temporal field).
ds=[d for d in cat["dataset"] if d.get("title","").strip().startswith(TITLE)]
if not ds: raise SystemExit("dataset not found in catalog")
years={}
for d in ds:
    for dist in d.get("distribution",[]):
        u=dist.get("accessURL","") or dist.get("downloadURL","")
        m=re.search(r"/data-api/v1/dataset/([0-9a-f-]{36})/data",u)
        if not m: continue
        txt=" ".join(str(x) for x in [dist.get("temporal",""),dist.get("title",""),d.get("title",""),d.get("temporal","")])
        y=re.search(r"(20\d\d)",txt)
        if y: years.setdefault(int(y.group(1)),m.group(1))
print("years found:",sorted(years),flush=True)
for y in sorted(years):
    if not 2013<=y<=2024: continue
    fn=f"{OUT}/medicare_partd_geo_drug_{y}.csv"
    if os.path.exists(fn) and os.path.getsize(fn)>1000: print(y,"exists, skipped"); continue
    base=f"https://data.cms.gov/data-api/v1/dataset/{years[y]}/data"
    flt="&"+urllib.parse.urlencode({"filter[Prscrbr_Geo_Lvl]":"State"})
    try: print(y,"dataset",years[y],"total rows (all levels):",get(base+"/stats").get("total_rows"),flush=True)
    except SystemExit: pass
    test=get(base+"?size=5"+flt)
    use_filter=len(test)>0
    if not use_filter: print(y,"server filter returned nothing; downloading all rows and keeping state rows locally",flush=True)
    off=0; n=0; w=None; f=open(fn+".part","w",newline="")
    while True:
        rows=get(f"{base}?size=5000&offset={off}"+(flt if use_filter else ""))
        if not rows: break
        if w is None: w=csv.DictWriter(f,fieldnames=list(rows[0].keys()),extrasaction="ignore"); w.writeheader()
        for r in rows:
            if use_filter or r.get("Prscrbr_Geo_Lvl")=="State": w.writerow(r); n+=1
        off+=len(rows)
        if off%50000==0: print(f"  {y}: {off} rows read, {n} kept",flush=True)
    f.close(); os.replace(fn+".part",fn); print(y,"done:",n,"state rows",flush=True)
print("ALL DONE")
