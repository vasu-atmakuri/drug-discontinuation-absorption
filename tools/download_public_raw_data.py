"""Download the public raw files used by both studies into the project-level raw/ folder.

Files written (same names the pipelines expect):
  raw/sdud2013.csv ... raw/sdud2025.csv        Medicaid State Drug Utilization Data, CMS (data.medicaid.gov)
  raw/drug_rebate/drugproducts-current.csv     Drug Products in the Medicaid Drug Rebate Program, CMS (current release)
  raw/drug-enforcement.json                    openFDA drug enforcement reports (recalls)
  raw/drug-ndc.json                            openFDA NDC directory
  raw/drug-shortages.json                      openFDA drug shortages

Sources are found through the publishers' own catalogs (data.medicaid.gov/data.json, with catalog.data.gov as a
fallback, and api.fda.gov/download.json), so the script keeps working when CMS renames a file
(for example sdud2024_updatedJuly2026.csv).

Vintage note. CMS and openFDA revise these files over time, so a new download is usually a newer release than the
one analysed. The exact files used in the papers are fingerprinted in
work/fda_recall_dispensing_loss/provenance/raw_sha256.txt; this script reports for every file whether it matches the
recorded fingerprint. Both pipelines read reduced extracts that are kept with the studies
(work/fda_recall_dispensing_loss/cache/ and work/drug_discontinuation_absorption/data/raw/sdud_state/ plus
data/inputs/), so the published results do not depend on re-downloading. The historical MDRP snapshots
drugproducts-2022.csv, -2023.csv, -2024.csv and drugproducts3q_2025Updated11132025.csv were used only for a
consistency check whose result is cached in work/fda_recall_dispensing_loss/cache/rebate_check.json.

Usage (from the study folder or anywhere):
  python3 tools/download_public_raw_data.py                 # everything (about 7 GB)
  python3 tools/download_public_raw_data.py --only sdud --years 2022-2024
  python3 tools/download_public_raw_data.py --only openfda
  python3 tools/download_public_raw_data.py --list          # show the source URLs without downloading
Set SCM_RAW to write somewhere other than the project-level raw/ folder. Finished files are skipped on rerun.
Standard library only.
"""
import os, re, io, sys, json, time, zipfile, hashlib, argparse, shutil, urllib.request, urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
PROJECT = os.path.dirname(os.path.dirname(STUDY))
RAW = os.environ.get("SCM_RAW", os.path.join(PROJECT, "raw"))
PROVENANCE = os.path.join(PROJECT, "work", "fda_recall_dispensing_loss", "provenance", "raw_sha256.txt")
UA = {"User-Agent": "research-data-download"}
SDUD_TITLE = "State Drug Utilization Data"
MDRP_TITLE = "Drug Products in the Medicaid Drug Rebate Program"


def get(url, tries=5, as_json=True):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=180) as r:
                data = r.read()
            return json.loads(data) if as_json else data
        except Exception as e:
            print(f"  retry {i + 1} after error: {e}", flush=True)
            time.sleep(5 * (i + 1))
    raise SystemExit("failed: " + url)


def download(url, dest):
    """Stream url to dest through a .part file; skip if dest already exists."""
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"  exists, skipped: {dest}")
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    for i in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r, open(part, "wb") as f:
                total = int(r.headers.get("Content-Length") or 0)
                done, last = 0, time.time()
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if time.time() - last > 15:
                        pct = f" ({done / total:.0%})" if total else ""
                        print(f"  {done / 1e6:,.0f} MB{pct}", flush=True)
                        last = time.time()
            os.replace(part, dest)
            return dest
        except Exception as e:
            print(f"  retry {i + 1} after error: {e}", flush=True)
            time.sleep(10 * (i + 1))
    raise SystemExit("download failed: " + url)


def medicaid_catalog():
    """(title, downloadURL) for every CSV distribution in the data.medicaid.gov DCAT catalog."""
    out = []
    try:
        cat = get("https://data.medicaid.gov/data.json")
        for d in cat.get("dataset", []):
            for dist in d.get("distribution", []):
                u = dist.get("downloadURL") or ""
                if u.lower().split("?")[0].endswith(".csv"):
                    out.append((d.get("title", "").strip(), u))
    except SystemExit:
        print("  data.medicaid.gov catalog not reachable; using catalog.data.gov", flush=True)
    return out


def ckan_lookup(title):
    q = urllib.parse.urlencode({"q": f'title:"{title}"', "rows": 20})
    res = get("https://catalog.data.gov/api/3/action/package_search?" + q)["result"]["results"]
    for p in res:
        if p.get("title", "").strip().lower() == title.lower():
            for r in p.get("resources", []):
                u = r.get("url") or ""
                if u.lower().split("?")[0].endswith(".csv"):
                    return u
    return None


def find_csv(catalog, title):
    hits = [u for t, u in catalog if t.lower() == title.lower()]
    return hits[0] if hits else ckan_lookup(title)


def openfda_files():
    """{name: [zip urls]} for drug enforcement, ndc and shortages from the openFDA download manifest."""
    m = get("https://api.fda.gov/download.json")["results"]["drug"]
    return {k: [p["file"] for p in m[k]["partitions"]] for k in ("enforcement", "ndc", "shortages") if k in m}


def fetch_openfda(name, urls, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"  exists, skipped: {dest}")
        return dest
    results, meta = [], None
    for u in urls:
        print(f"  {u}", flush=True)
        z = zipfile.ZipFile(io.BytesIO(get(u, as_json=False)))
        for member in z.namelist():
            js = json.loads(z.read(member))
            meta = meta or js.get("meta")
            results.extend(js.get("results", []))
    tmp = dest + ".part"
    with open(tmp, "w") as f:
        json.dump({"meta": meta, "results": results}, f)
    os.replace(tmp, dest)
    print(f"  {name}: {len(results):,} records", flush=True)
    return dest


def recorded_hashes():
    h = {}
    if os.path.exists(PROVENANCE):
        for line in open(PROVENANCE):
            parts = line.split()
            if len(parts) == 2:
                h[parts[1]] = parts[0]
    return h


def check(path, recorded):
    rel = os.path.relpath(path, RAW)
    if rel not in recorded:
        print(f"  {rel}: no recorded fingerprint (new file name)")
        return
    s = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            s.update(chunk)
    same = s.hexdigest() == recorded[rel]
    print(f"  {rel}: {'identical to the analysed file' if same else 'newer release than the analysed file'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["sdud", "mdrp", "openfda"], action="append")
    ap.add_argument("--years", default="2013-2025")
    ap.add_argument("--list", action="store_true", help="print source URLs only")
    a = ap.parse_args()
    parts = set(a.only or ["sdud", "mdrp", "openfda"])
    y0, y1 = (int(x) for x in a.years.split("-"))
    os.makedirs(RAW, exist_ok=True)
    recorded = recorded_hashes()
    print(f"raw folder: {RAW}", flush=True)
    written = []

    if parts & {"sdud", "mdrp"}:
        print("reading the data.medicaid.gov catalog ...", flush=True)
        cat = medicaid_catalog()
        if "sdud" in parts:
            for y in range(y0, y1 + 1):
                url = find_csv(cat, f"{SDUD_TITLE} {y}")
                if not url:
                    print(f"SDUD {y}: not found in either catalog; download it by hand from "
                          "https://www.medicaid.gov/medicaid/prescription-drugs/state-drug-utilization-data/index.html")
                    continue
                print(f"SDUD {y}: {url}", flush=True)
                if not a.list:
                    written.append(download(url, os.path.join(RAW, f"sdud{y}.csv")))
        if "mdrp" in parts:
            url = find_csv(cat, MDRP_TITLE)
            print(f"MDRP drug products: {url}", flush=True)
            if url and not a.list:
                written.append(download(url, os.path.join(RAW, "drug_rebate", "drugproducts-current.csv")))

    if "openfda" in parts:
        print("reading the openFDA download manifest ...", flush=True)
        files = openfda_files()
        for key, dest in (("enforcement", "drug-enforcement.json"), ("ndc", "drug-ndc.json"),
                          ("shortages", "drug-shortages.json")):
            print(f"openFDA {key}: {len(files.get(key, []))} file(s)", flush=True)
            if not a.list and key in files:
                written.append(fetch_openfda(key, files[key], os.path.join(RAW, dest)))

    if written:
        print("\nComparison with the files analysed in the papers:")
        for p in written:
            check(p, recorded)
    print("done")


if __name__ == "__main__":
    main()
