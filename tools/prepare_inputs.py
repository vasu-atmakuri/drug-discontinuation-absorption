"""Rebuild every input of the discontinuation pipeline from the public raw downloads.

Inputs rebuilt (written under data/rebuild/ unless --install is given):
  data/raw/sdud_state/st{YEAR}.csv.gz   SDUD state rows reduced to state x 9-digit product x quarter x utilization type
  data/inputs/mkeys.csv                  product -> molecule key (active ingredients # unit form)
  data/inputs/rep_codes.csv              repackager and distributor labeler codes
  data/inputs/nat_grid.csv.gz            national (State = XX) prescriptions by product and quarter
  data/inputs/mdrp/rebate_pq.csv         MDRP product snapshots by quarter
  data/inputs/mdrp/rebate_static.csv     MDRP product attributes
  data/inputs/ndc_epc.csv                established pharmacologic class and mechanism per product (openFDA NDC directory)
  data/inputs/drug-shortages.json        openFDA drug shortages (copied)
  data/inputs/fda_recall_events.csv      recall cohort from the companion study (copied from its pipeline output)

Molecule keys, repackager codes, the national grid and the MDRP extracts are built with the data functions of the
companion recall study's pipeline, so that both studies use identical definitions. An unmodified copy of that pipeline
is kept in tools/companion_recall_pipeline/. The recall cohort is an output of the companion study; it is copied from
that study's folder when present (RECALL_STUDY) and otherwise the committed copy in data/inputs/ is kept.

Usage (from the study folder):
  python3 -u tools/prepare_inputs.py            # rebuild into data/rebuild/ and compare with the current inputs
  python3 -u tools/prepare_inputs.py --install  # rebuild and replace the current inputs

Paths: raw downloads in SCM_RAW (default: ../../raw from the study folder); companion study folder in RECALL_STUDY
(default: ../fda_recall_dispensing_loss), used only for the recall cohort.
"""
import os, sys, json, shutil, argparse, importlib.util, hashlib
import numpy as np, pandas as pd

STUDY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.environ.get("SCM_RAW", os.path.join(os.path.dirname(os.path.dirname(STUDY)), "raw"))
RECALL = os.environ.get("RECALL_STUDY", os.path.join(os.path.dirname(STUDY), "fda_recall_dispensing_loss"))
YEARS = range(2013, 2026)

def reduce_sdud_state(year, out):
    cols = ["Utilization Type", "State", "Labeler Code", "Product Code", "Year", "Quarter", "Suppression Used",
            "Units Reimbursed", "Number of Prescriptions", "Total Amount Reimbursed", "Medicaid Amount Reimbursed"]
    parts = []
    for c in pd.read_csv(os.path.join(RAW, f"sdud{year}.csv"), usecols=cols, chunksize=1_000_000,
                         dtype={"Labeler Code": str, "Product Code": str, "State": str, "Utilization Type": str, "Suppression Used": str}):
        c = c[c.State != "XX"]
        c["supp"] = (c["Suppression Used"].str.lower() == "true").astype("int8")
        c["ndc9"] = c["Labeler Code"].str.zfill(5) + c["Product Code"].str.zfill(4)
        for k in ["Units Reimbursed", "Number of Prescriptions", "Total Amount Reimbursed", "Medicaid Amount Reimbursed"]:
            c[k] = pd.to_numeric(c[k], errors="coerce").fillna(0)
        parts.append(c.groupby(["State", "ndc9", "Year", "Quarter", "Utilization Type"], sort=False).agg(
            rx=("Number of Prescriptions", "sum"), units=("Units Reimbursed", "sum"), amt=("Total Amount Reimbursed", "sum"),
            med=("Medicaid Amount Reimbursed", "sum"), rows=("supp", "size"), nsupp=("supp", "sum")).reset_index())
    g = pd.concat(parts).groupby(["State", "ndc9", "Year", "Quarter", "Utilization Type"], sort=False).sum().reset_index()
    g.to_csv(out, index=False, compression="gzip")
    print("sdud state", year, len(g), flush=True)

def companion_pipeline(cache):
    spec = importlib.util.spec_from_file_location("recall_pipeline", os.path.join(STUDY, "tools", "companion_recall_pipeline", "recall_dispensing_pipeline.py"))
    p = importlib.util.module_from_spec(spec); spec.loader.exec_module(p)
    p.RAW = RAW; p.REBATE_DIR = os.path.join(RAW, "drug_rebate"); p.SDUD_YEARS = tuple(YEARS); p.CACHE = cache
    os.makedirs(cache, exist_ok=True)
    return p

def ndc_epc(out):
    rows = []   # one row per NDC directory record, in file order (a product can have several records)
    for x in json.load(open(os.path.join(RAW, "drug-ndc.json")))["results"]:
        o = x.get("openfda") or {}; pc = x.get("pharm_class") or []
        rows.append((x["product_ndc"], "|".join(o.get("pharm_class_epc") or [c for c in pc if c.endswith("[EPC]")]),
                     "|".join(o.get("pharm_class_moa") or []), x.get("generic_name") or ""))
    pd.DataFrame(rows, columns=["product_ndc", "epc", "moa", "generic_name"]).to_csv(out, index=False)

KEYS = {"st": ["State", "ndc9", "Year", "Quarter", "Utilization Type"], "nat_grid": ["product_ndc", "tq"]}

def frame(path):
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    name = os.path.basename(path)
    keys = (KEYS["st"] if name.startswith("st") else KEYS["nat_grid"] if name.startswith("nat_grid")
            else ["event_id", "product_ndc"] if name == "fda_recall_events.csv" else list(d.columns))
    return d.sort_values(keys).reset_index(drop=True)

def same(a, b):
    """Compare two tables by content (row order and number formatting ignored)."""
    if a.endswith(".json"):
        return hashlib.md5(open(a, "rb").read()).hexdigest() == hashlib.md5(open(b, "rb").read()).hexdigest()
    x, y = frame(a), frame(b)
    if list(x.columns) != list(y.columns) or len(x) != len(y):
        return False
    for c in x.columns:
        if x[c].equals(y[c]):
            continue
        u, v = pd.to_numeric(x[c], errors="coerce"), pd.to_numeric(y[c], errors="coerce")
        text = u.isna() | v.isna()            # non-numeric or empty cells must match exactly
        if not x[c][text].equals(y[c][text]):
            return False
        if not np.allclose(u[~text], v[~text], rtol=0, atol=1e-6):   # numbers may differ only in formatting
            return False
    return True

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--install", action="store_true"); a = ap.parse_args()
    out = os.path.join(STUDY, "data", "rebuild"); os.makedirs(os.path.join(out, "sdud_state"), exist_ok=True)
    os.makedirs(os.path.join(out, "mdrp"), exist_ok=True)
    built = {}
    for y in YEARS:
        f = os.path.join(out, "sdud_state", f"st{y}.csv.gz"); reduce_sdud_state(y, f)
        built[f] = os.path.join(STUDY, "data", "raw", "sdud_state", f"st{y}.csv.gz")
    p = companion_pipeline(os.path.join(out, "companion_cache"))
    p.cache_rebate(); p.cache_directory()
    grid = p.load_grid(); reb = p.Rebate(); dirx = p.load_directory(); mol = p.Molecules(dirx, reb)
    rep = p.rep_labeler_codes(reb, dirx); market = p.Market(grid, mol, rep)
    inp = os.path.join(STUDY, "data", "inputs")
    pd.DataFrame({"product_ndc": list(market.key), "mkey": list(market.key.values())}).to_csv(os.path.join(out, "mkeys.csv"), index=False)
    pd.Series(sorted(rep)).to_csv(os.path.join(out, "rep_codes.csv"), index=False)
    grid.q.to_csv(os.path.join(out, "nat_grid.csv.gz"), index=False)
    for n in ["rebate_pq.csv", "rebate_static.csv"]:
        shutil.copy(os.path.join(p.CACHE, n), os.path.join(out, "mdrp", n))
        built[os.path.join(out, "mdrp", n)] = os.path.join(inp, "mdrp", n)
    ndc_epc(os.path.join(out, "ndc_epc.csv"))
    shutil.copy(os.path.join(RAW, "drug-shortages.json"), os.path.join(out, "drug-shortages.json"))
    cohort = os.path.join(RECALL, "runs", "full_history_2013_2025", "events_v3.csv")
    names = ["mkeys.csv", "rep_codes.csv", "nat_grid.csv.gz", "ndc_epc.csv", "drug-shortages.json"]
    if os.path.exists(cohort):
        shutil.copy(cohort, os.path.join(out, "fda_recall_events.csv")); names.append("fda_recall_events.csv")
    else:
        print("companion study not found; keeping the committed recall cohort data/inputs/fda_recall_events.csv", flush=True)
    for n in names:
        built[os.path.join(out, n)] = os.path.join(inp, n)
    print("\ncomparison with the current inputs:")
    ok = True
    for new, cur in built.items():
        r = same(new, cur) if os.path.exists(cur) else None
        ok &= bool(r); print(("IDENTICAL" if r else "MISSING" if r is None else "DIFFERENT").ljust(10), os.path.relpath(cur, STUDY), flush=True)
    if a.install:
        for new, cur in built.items():
            os.makedirs(os.path.dirname(cur), exist_ok=True); shutil.copy(new, cur)
        print("installed rebuilt inputs")
    print("ALL IDENTICAL" if ok else "SOME INPUTS DIFFER", flush=True)

if __name__ == "__main__":
    main()
