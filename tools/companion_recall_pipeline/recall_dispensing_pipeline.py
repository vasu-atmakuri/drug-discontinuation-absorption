#!/usr/bin/env python3
"""
Paths updated 2026-10-27 when the study folder was reorganized (runs/, cache/); the analysis is unchanged.
Original file name: pipeline_v3.py. Output folders v3 and v3_full are now runs/development_2022_2024 and runs/full_history_2013_2025.

pipeline_v3.py: data stage of the FDA recall -> Medicaid dispensing pipeline, with fixes A1-A5.
pipeline.py and pipeline_v2.py are left untouched. Every output of this script goes to work/v3/.

Changes from pipeline_v2.py
 A1  One script builds every table in work/v3/report_data.md. Inputs are checked and the run
     stops on a failed check (SDUD schema and national rows per year, rebate snapshot
     consistency). work/v3/manifest.json records input files, settings and counts.
 A2  Product status and market structure come from the Medicaid Drug Rebate Program quarterly
     snapshots (raw/drug_rebate/), not from the current NDC directory:
       - drug category (S single source, I innovator multi-source, N non-innovator) and COD
         status are read from the snapshot of quarter t-1 (point in time);
       - excluded: products not active in the t-1 snapshot, and products whose termination
         date is already reported in any snapshot up to t-1 (discontinuation known before the
         recall);
       - molecule = NDC-directory ingredients (time invariant), else the unique ingredient set of
         the product's FDA application number, else ingredients named in the rebate FDA product
         name; salts stripped; form = rebate unit type. The source of each molecule is recorded;
       - the in_directory flag is no longer computed or used.
 A3  Firm exit: at least 80% of the labeler's other products active at t-1 are gone from the
     rebate file by t+4 (minimum 5 products). Flagged events are excluded from the primary cohort
     and reported separately. The same rule is applied to controls.
 A4  Firm features use the product's labeler code: labeler name from the rebate file, prior
     recall events counted over products of that labeler. Records filed by repackagers or
     distributors (recalling firm name) are excluded, as are repackager-labeled products.
 A5  The FDA recall event is the unit of inference: tables report events (recall x product),
     recall events and labelers; tests use one median per recall event; CIs resample whole
     recall events.
  +  Suppressed national SDUD rows are counted as 0 (as v2). A bound is reported: depth_lb treats
     every suppressed row in the post quarters as 10 prescriptions.

Run on a machine with a 3-minute command limit, one step per call:
  python3 pipeline_v3.py --cache-year 2022      (and 2023, 2024)
  python3 pipeline_v3.py --cache-rebate
  python3 pipeline_v3.py --check-rebate
  python3 pipeline_v3.py --cache-directory
  python3 pipeline_v3.py --stage data       events, controls, descriptives          (A1-A5)
  python3 pipeline_v3.py --stage causal     matched-control event study, excess depth (B6, B7)
  python3 pipeline_v3.py --stage models     ladder, tests, recovery, decision layer  (B8, B9, C)
  python3 pipeline_v3.py --stage robustness firm-grouped CV check                    (C6)
Without a time limit, `python3 pipeline_v3.py` runs every step in order.
The analysis is pre-specified in work/v3/analysis_plan.md.
Dependencies: numpy, pandas; scikit-learn for --stage models (matplotlib optional, figures only).
"""
import os, re, sys, json, time, argparse, glob
import numpy as np
import pandas as pd

HERE  = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)                # work/fda_recall_dispensing_loss
RAW   = os.environ.get("SCM_RAW",  os.path.join(os.path.dirname(os.path.dirname(STUDY)), "raw"))   # project-level raw/
WORK  = os.environ.get("SCM_WORK", os.path.join(STUDY, "runs"))
OUT   = os.path.join(WORK, "development_2022_2024")   # --out changes this (e.g. full_history_2013_2025); the cache is shared
CACHE = os.path.join(STUDY, "cache")
REBATE_DIR = os.path.join(RAW, "drug_rebate")

# ------------------------------------------------------------------ settings (frozen)
SDUD_YEARS   = (2022, 2023, 2024)
H            = 2          # post-recall horizon, quarters t+1..t+H (recall quarter t excluded)
PRE_Q        = 4          # baseline quarters t-PRE_Q..t-1
MIN_PRE      = 3          # minimum observed baseline quarters
MIN_BASE     = 100        # minimum baseline prescriptions per quarter (primary)
BASE_SENS    = (50, 200)  # sensitivity thresholds
PRE_SENS     = (2, 2)     # (PRE_Q, MIN_PRE) for the short-baseline sensitivity
REC_THR      = 0.80       # recovered = back to 80% of baseline
REC_MAX      = 4          # recovery follow-up cap, quarters after the fall
EXIT_H       = 4          # firm-exit look-ahead in rebate quarters
EXIT_SHARE   = 0.80       # share of a labeler's other active products gone by t+EXIT_H
EXIT_MIN     = 5          # minimum other active products for the firm-exit rule
SUPP_UB      = 10         # suppressed SDUD rows hold 1..10 prescriptions
TOP_FIRMS    = 3
N_BOOT       = 2000
SEED         = 0

FLAGS = {
    "f_cgmp":        r"cgmp|gmp deviation|good manufacturing",
    "f_temperature": r"temperature|cold chain|refrigerat|excursion|freez|stored (?:outside|above|below)",
    "f_sterility":   r"steril|endotoxin|aseptic|microbial",
    "f_particulate": r"particulate|foreign (?:matter|material|substance)|glass|metal particle",
    "f_potency":     r"subpotent|superpotent|potency|assay|impurit|degrad|out of specification",
    "f_dissolution": r"dissolution",
    "f_mislabel":    r"mislabel|label mix|incorrect label|wrong label|labeling error|mixed strength",
    "f_stability":   r"stability|shelf.?life|expir",
    "f_nitrosamine": r"nitrosamine|ndma|ndea|nmba",
    "f_packaging":   r"packag|container|closure|seal",
    "f_unapproved":  r"unapproved|not approved|adulterat",
    "f_inspection":  r"inspection|483|warning letter",
}

# repackagers, relabelers and distributors; matched on labeler name and on recalling firm name
REPACK = re.compile(
    r"prepack|re-?pack|relabel|repackag|bryant ranch|a-s medication|proficient rx|direct[_ ]?rx|"
    r"nucare|preferred pharmaceuticals|quality care products|rebel distributors|aphena|pd-rx|"
    r"lake erie medical|st\.? ?mary'?s medical park|unit dose services|american health packaging|"
    r"medsource pharmaceuticals|northwind pharmaceuticals|asclemed|denton pharma|remedyrepack|"
    r"aidarex|liberty pharmaceuticals|golden state medical supply|advanced rx|med-health pharma|"
    r"altura pharmaceuticals|safecor health|physicians total care|dispensing solutions|"
    r"legacy pharmaceutical packaging|ncs healthcare|henry schein|major pharmaceuticals|"
    r"cardinal health|mckesson|medvantx|keltman|clinical solutions wholesale|coupler|"
    r"amerisource|cencora|harvard drug group",
    re.I)

SALTS = (r"HYDROCHLORIDE|DIHYDROCHLORIDE|HCL|HYDROBROMIDE|SODIUM|POTASSIUM|CALCIUM|MAGNESIUM|"
         r"SULFATE|BISULFATE|ACETATE|MALEATE|BESYLATE|TARTRATE|BITARTRATE|SUCCINATE|MESYLATE|"
         r"DIMESYLATE|CITRATE|PHOSPHATE|FUMARATE|HEMIFUMARATE|BROMIDE|CHLORIDE|NITRATE|LACTATE|"
         r"GLUCONATE|TROMETHAMINE|MONOHYDRATE|DIHYDRATE|TRIHYDRATE|SESQUIHYDRATE|HEMIHYDRATE|"
         r"ANHYDROUS|HYCLATE|PAMOATE|DECANOATE|ENANTHATE|CYPIONATE|PROPIONATE|VALERATE|"
         r"DIPROPIONATE|XINAFOATE|TOSYLATE|SALICYLATE|OLAMINE|MEGLUMINE|ERBUMINE|AXETIL|"
         r"MEDOXOMIL|DISODIUM|TRISODIUM")
SALT_RE = re.compile(r"\b(?:" + SALTS + r")\b")
MOL_STOP = {"WATER", "ALCOHOL", "GLYCERIN", "OXYGEN", "NITROGEN", "DEXTROSE", "SUCROSE", "STERILE"}

STRUCT = ["cls_num", "mandated", "press", "nationwide", "log_qty", "n_products_in_event",
          "labeler_prior_events", "cat_S", "cat_I", "is_generic", "log_supp", "own_share", "hhi",
          "log_mol_rx", "log_pre", "pre_cv", "pre_trend"]
TEXT = list(FLAGS) + ["n_flags", "reason_len"]


# ------------------------------------------------------------------ helpers
def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

def tq_from_date(s):            # 'YYYYMMDD' -> quarter index year*4+q
    return int(s[:4]) * 4 + (int(s[4:6]) - 1) // 3 + 1

def tq_str(t):
    t = int(t)
    return f"{(t - 1) // 4}Q{(t - 1) % 4 + 1}"

def pnorm(a, b):
    return str(a).strip().zfill(5) + "-" + str(b).strip().zfill(4)

def norm_firm(s):
    s = re.sub(r"[^a-z0-9 ]", " ", (s or "").lower())
    s = re.sub(r"\b(inc|incorporated|llc|l l c|ltd|limited|corp|corporation|co|company|usa|us|"
               r"plc|lp|l p|pvt|private|gmbh|sa|ag|the)\b", " ", s)
    return " ".join(s.split())

def md_table(df, floatfmt="{:.3f}"):
    if df is None or len(df) == 0:
        return "_(empty)_\n"
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"

def cluster_boot(groups, fn, n=N_BOOT, seed=SEED):
    """Percentile 95% CI for fn(index_array), resampling whole clusters."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    ug = np.unique(groups)
    by = {g: np.flatnonzero(groups == g) for g in ug}
    stats = [fn(np.concatenate([by[g] for g in rng.choice(ug, size=len(ug), replace=True)]))
             for _ in range(n)]
    stats = np.asarray(stats, float)
    return np.nanpercentile(stats, 2.5), np.nanpercentile(stats, 97.5)

def mann_whitney(x, y):
    """Two-sided Mann-Whitney U, normal approximation with tie correction."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return np.nan, np.nan
    r = pd.Series(np.concatenate([x, y])).rank().to_numpy()
    u = r[:n1].sum() - n1 * (n1 + 1) / 2
    _, cnt = np.unique(np.concatenate([x, y]), return_counts=True)
    n = n1 + n2
    sd = np.sqrt(n1 * n2 / 12 * ((n + 1) - (cnt ** 3 - cnt).sum() / (n * (n - 1))))
    z = (u - n1 * n2 / 2) / sd if sd > 0 else np.nan
    from math import erfc, sqrt
    return u, erfc(abs(z) / sqrt(2))

def fail(msg):
    sys.exit("INPUT CHECK FAILED: " + msg)


# ------------------------------------------------------------------ 1. SDUD (national rows)
SDUD_COLS = ["State", "Labeler Code", "Product Code", "Year", "Quarter",
             "Suppression Used", "Number of Prescriptions"]

def sdud_files():
    found = {}
    for f in sorted(os.listdir(RAW)):
        m = re.match(r"sdud(\d{4}).*\.csv$", f)
        if m and int(m.group(1)) in SDUD_YEARS:
            found[int(m.group(1))] = os.path.join(RAW, f)
    missing = [y for y in SDUD_YEARS if y not in found]
    if missing:
        fail(f"missing SDUD years in {RAW}: {missing}")
    return found

def cache_sdud_year(year, path):
    cp = os.path.join(CACHE, f"sdud{year}_xx.csv")
    mp = os.path.join(CACHE, f"sdud{year}_meta.json")
    if os.path.exists(cp) and os.path.exists(mp):
        return pd.read_csv(cp, dtype={"product_ndc": str})
    header = pd.read_csv(path, nrows=0).columns.str.strip().tolist()
    miss = [c for c in SDUD_COLS if c not in header]
    if miss:
        fail(f"{os.path.basename(path)} lacks columns {miss}")
    log(f"extracting national (XX) rows from {os.path.basename(path)} ...")
    parts, n_rows, years = [], 0, set()
    for ch in pd.read_csv(path, usecols=SDUD_COLS, dtype=str, chunksize=1_000_000):
        n_rows += len(ch)
        years |= set(ch["Year"].str.strip().unique())
        parts.append(ch[ch["State"].str.strip() == "XX"])
    d = pd.concat(parts, ignore_index=True)
    if len(d) == 0:
        fail(f"{os.path.basename(path)} has no national (State = XX) rows")
    if years != {str(year)}:
        fail(f"{os.path.basename(path)} holds years {sorted(years)}, expected {year}")
    d["product_ndc"] = d["Labeler Code"].str.strip().str.zfill(5) + "-" + d["Product Code"].str.strip().str.zfill(4)
    d["tq"] = d["Year"].astype(int) * 4 + d["Quarter"].astype(int)
    d["rx"] = pd.to_numeric(d["Number of Prescriptions"], errors="coerce").fillna(0.0)
    d["supp"] = d["Suppression Used"].str.strip().str.lower().eq("true").astype(int)
    g = (d.groupby(["product_ndc", "tq"], as_index=False)
           .agg(rx=("rx", "sum"), supp_rows=("supp", "sum"), rows=("supp", "size")))
    os.makedirs(CACHE, exist_ok=True)
    g.to_csv(cp + ".tmp", index=False)
    os.replace(cp + ".tmp", cp)
    meta = dict(file=os.path.basename(path), rows=n_rows, xx_rows=len(d), xx_suppressed=int(d.supp.sum()),
                quarters=sorted(int(x) for x in d.Quarter.unique()), product_quarters=len(g))
    json.dump(meta, open(mp, "w"), indent=1)
    return g

class Grid:
    """Product x quarter national Medicaid prescriptions, zero-filled after first appearance."""
    def __init__(self, q):
        self.t0, self.t1 = int(q.tq.min()), int(q.tq.max())
        cols = np.arange(self.t0, self.t1 + 1)
        W = q.pivot_table(index="product_ndc", columns="tq", values="rx", aggfunc="sum").reindex(columns=cols)
        S = q.pivot_table(index="product_ndc", columns="tq", values="supp_rows", aggfunc="sum") \
             .reindex(index=W.index, columns=cols).fillna(0)
        first = q.groupby("product_ndc").tq.min().reindex(W.index).to_numpy()
        arr = W.to_numpy(float)
        self.arr = np.where(np.isnan(arr) & (cols[None, :] >= first[:, None]), 0.0, arr)
        self.supp = S.to_numpy(float)
        self.idx = {p: i for i, p in enumerate(W.index)}
        self.products = list(W.index)

    def _k(self, p, t):
        k = t - self.t0
        if p not in self.idx or k < 0 or k > self.t1 - self.t0:
            return None
        return self.idx[p], k

    def val(self, p, t):
        ik = self._k(p, t)
        return np.nan if ik is None else self.arr[ik]

    def sval(self, p, t):
        ik = self._k(p, t)
        return 0.0 if ik is None else self.supp[ik]

def load_grid():
    q = pd.concat([cache_sdud_year(y, p) for y, p in sdud_files().items()], ignore_index=True)
    q = q.groupby(["product_ndc", "tq"], as_index=False)[["rx", "supp_rows", "rows"]].sum()
    g = Grid(q)
    g.supp_share = q.supp_rows.sum() / q.rows.sum()
    g.q = q
    return g


# ------------------------------------------------------------------ 2. Medicaid Drug Rebate snapshots
REB_COLS = ["Year", "Quarter", "Labeler Name", "Labeler Code", "Product Code", "Drug Category",
            "Termination Date", "Unit Type", "FDA Product Name", "COD Status", "FDA Application Number"]

def rebate_files():
    fs = sorted(glob.glob(os.path.join(REBATE_DIR, "*.csv")))
    if not fs:
        fail(f"no rebate files in {REBATE_DIR}")
    return fs

def rebate_main_file():
    """The file covering the most quarters (the newest full-history release)."""
    best, nq = None, -1
    for f in rebate_files():
        yq = pd.read_csv(f, usecols=["Year", "Quarter"], dtype=str).drop_duplicates()
        if len(yq) > nq:
            best, nq = f, len(yq)
    return best

def cache_rebate():
    cp, sp = os.path.join(CACHE, "rebate_pq.csv"), os.path.join(CACHE, "rebate_static.csv")
    if os.path.exists(cp) and os.path.exists(sp):
        return
    path = rebate_main_file()
    log(f"reading rebate snapshots from {os.path.basename(path)} ...")
    header = pd.read_csv(path, nrows=0).columns.str.strip().tolist()
    miss = [c for c in REB_COLS if c not in header]
    if miss:
        fail(f"{os.path.basename(path)} lacks columns {miss}")
    pq, st = [], []
    for ch in pd.read_csv(path, usecols=REB_COLS, dtype=str, keep_default_na=False, chunksize=400_000):
        ch["p"] = ch["Labeler Code"].str.strip().str.zfill(5) + "-" + ch["Product Code"].str.strip().str.zfill(4)
        ch["yq"] = ch["Year"].astype(int) * 4 + ch["Quarter"].astype(int)
        ch["td"] = pd.to_datetime(ch["Termination Date"].str.strip(), format="%m/%d/%Y", errors="coerce")
        ch["cod"] = ch["COD Status"].str.strip().str.zfill(2).where(ch["COD Status"].str.strip() != "", "")
        pq.append(ch.groupby(["p", "yq"], as_index=False).agg(
            n_pkg=("td", "size"), n_td=("td", "count"), td=("td", "max"),
            cat=("Drug Category", "first"), cod=("cod", "first")))
        st.append(ch.sort_values("yq").groupby("p", as_index=False).agg(
            yq=("yq", "max"), labeler_name=("Labeler Name", "last"), unit=("Unit Type", "last"),
            fda_name=("FDA Product Name", "last"), appl=("FDA Application Number", "last")))
    pq = pd.concat(pq).groupby(["p", "yq"], as_index=False).agg(
        n_pkg=("n_pkg", "sum"), n_td=("n_td", "sum"), td=("td", "max"), cat=("cat", "first"), cod=("cod", "first"))
    # a product is terminated when every package carries a termination date
    pq["td"] = pq.td.where(pq.n_td == pq.n_pkg).dt.strftime("%Y%m%d").fillna("")
    st = pd.concat(st).sort_values("yq").drop_duplicates("p", keep="last")
    os.makedirs(CACHE, exist_ok=True)
    pq[["p", "yq", "cat", "cod", "td"]].to_csv(cp, index=False)
    st.to_csv(sp, index=False)
    log(f"rebate: {pq.p.nunique()} products, {len(pq)} product-quarters, "
        f"{tq_str(pq.yq.min())} to {tq_str(pq.yq.max())}")

def check_rebate():
    """Every other rebate file must agree with the main file on rows per quarter it covers."""
    cp = os.path.join(CACHE, "rebate_check.json")
    if os.path.exists(cp):
        return json.load(open(cp))
    main = rebate_main_file()
    ref = pd.read_csv(main, usecols=["Year", "Quarter"], dtype=str).value_counts()
    res = dict(main=os.path.basename(main), files={})
    for f in rebate_files():
        if f == main:
            continue
        c = pd.read_csv(f, usecols=["Year", "Quarter"], dtype=str).value_counts()
        diff = {f"{y}Q{q}": int(n - ref.get((y, q), 0)) for (y, q), n in c.items() if n != ref.get((y, q), 0)}
        res["files"][os.path.basename(f)] = dict(quarters=len(c), rows=int(c.sum()), quarters_with_row_differences=diff)
    json.dump(res, open(cp, "w"), indent=1)
    bad = {k: v for k, v in res["files"].items() if v["quarters_with_row_differences"]}
    if bad:
        log("WARNING rebate files disagree on some quarters:", bad)
    return res

class Rebate:
    def __init__(self):
        pq = pd.read_csv(os.path.join(CACHE, "rebate_pq.csv"), dtype={"p": str, "cat": str, "cod": str, "td": str},
                         keep_default_na=False)
        self.st = pd.read_csv(os.path.join(CACHE, "rebate_static.csv"), dtype=str, keep_default_na=False).set_index("p")
        self.q0, self.q1 = int(pq.yq.min()), int(pq.yq.max())
        self.key = {(p, int(y)): (c, o) for p, y, c, o in zip(pq.p, pq.yq, pq.cat, pq.cod)}
        self.active = {}
        for p, y in zip(pq.p, pq.yq):
            self.active.setdefault(p, set()).add(int(y))
        t = pq[pq.td != ""]
        self.td_first_q = t.groupby("p").yq.min().to_dict()          # first snapshot reporting a termination
        self.by_lab = {}
        for p in self.active:
            self.by_lab.setdefault(p[:5], []).append(p)
        names = self.st.labeler_name.groupby(self.st.index.str[:5]).agg(lambda s: s.mode().iat[0])
        self.lab_name = names.to_dict()

    def is_active(self, p, q):
        return q in self.active.get(p, ())

    def cat(self, p, q):
        return self.key.get((p, q), ("", ""))[0]

    def cod(self, p, q):
        return self.key.get((p, q), ("", ""))[1]

    def term_known(self, p, q):
        return self.td_first_q.get(p, 10 ** 9) <= q

    def labeler_exit(self, lab, t, exclude=()):
        """(share of the labeler's other products active at t-1 gone by t+EXIT_H, n such products)."""
        q_end = min(t + EXIT_H, self.q1)
        act = [p for p in self.by_lab.get(lab, []) if p not in exclude and (t - 1) in self.active[p]]
        if not act:
            return np.nan, 0
        gone = sum(1 for p in act if not any(q in self.active[p] for q in range(q_end, self.q1 + 1)))
        return gone / len(act), len(act)


# ------------------------------------------------------------------ 3. NDC directory and molecules
def cache_directory():
    cp = os.path.join(CACHE, "ndc_directory.csv")
    if os.path.exists(cp):
        return
    log("reading NDC directory ...")
    nd = json.load(open(os.path.join(RAW, "drug-ndc.json")))["results"]
    rows = []
    for p in nd:
        a, b = ((p.get("product_ndc") or "").split("-") + [""])[:2]
        if not a or not b:
            continue
        ing = sorted({(x.get("name") or "").upper().strip() for x in (p.get("active_ingredients") or [])} - {""})
        rows.append((pnorm(a, b), a.zfill(5), "|".join(ing), (p.get("dosage_form") or "").upper(),
                     (p.get("marketing_category") or "").upper(), p.get("labeler_name") or "",
                     p.get("marketing_end_date") or "", (p.get("product_type") or "").upper(),
                     re.sub(r"\D", "", p.get("application_number") or "")))
    del nd
    d = pd.DataFrame(rows, columns=["product_ndc", "labeler_code", "ingredients", "dosage_form",
                                    "marketing_category", "labeler", "mkt_end", "product_type", "appl"])
    os.makedirs(CACHE, exist_ok=True)
    d.drop_duplicates("product_ndc").to_csv(cp, index=False)

def load_directory():
    d = pd.read_csv(os.path.join(CACHE, "ndc_directory.csv"), dtype=str, keep_default_na=False)
    d["repackager"] = d.labeler.str.contains(REPACK)
    return d

def base_ing(s):
    s = re.sub(r"[^A-Z0-9 ]", " ", str(s).upper())
    b = " ".join(SALT_RE.sub(" ", s).split())
    return b if b else " ".join(s.split())      # e.g. POTASSIUM CHLORIDE keeps its name

def mol_key_from(ings):
    k = sorted({base_ing(i) for i in ings} - {""} - MOL_STOP)
    return "|".join(k)

class Molecules:
    """Molecule (base ingredient set) for every product, from three sources in priority order."""
    def __init__(self, dirx, reb):
        self.dir_mol = {p: mol_key_from(i.split("|")) for p, i in zip(dirx.product_ndc, dirx.ingredients) if i}
        self.dir_mol = {p: k for p, k in self.dir_mol.items() if k}
        app = {}
        for a, i in zip(dirx.appl, dirx.ingredients):
            if a and i:
                k = mol_key_from(i.split("|"))
                if k:
                    app.setdefault(a.zfill(7), set()).add(k)
        self.app_mol = {a: next(iter(s)) for a, s in app.items() if len(s) == 1}
        vocab = set()
        for i in dirx.ingredients:
            for x in i.split("|"):
                b = base_ing(x)
                if len(b) >= 5 and b not in MOL_STOP:
                    vocab.add(b)
        self.vocab = vocab
        self.maxw = max(len(v.split()) for v in vocab)
        self.st = reb.st

    def from_name(self, name):
        w = base_ing(name).split()
        hits = set()
        for n in range(self.maxw, 0, -1):
            for i in range(len(w) - n + 1):
                g = " ".join(w[i:i + n])
                if g in self.vocab and not any(g in h for h in hits):
                    hits.add(g)
        return "|".join(sorted(hits))

    def resolve(self, p):
        if p in self.dir_mol:
            return self.dir_mol[p], "directory"
        if p in self.st.index:
            a = self.st.at[p, "appl"].strip()
            if a.strip("0") and a.zfill(7) in self.app_mol:
                return self.app_mol[a.zfill(7)], "application"
            k = self.from_name(self.st.at[p, "fda_name"])
            if k:
                return k, "rebate_name"
        return "", "none"

    def form(self, p):
        return self.st.at[p, "unit"].strip() if p in self.st.index else ""


# ------------------------------------------------------------------ 4. recalls
NDC_HY = re.compile(r"(?<![\d-])(\d{4,5})-(\d{3,4})-(\d{1,2})(?![\d-])")
NDC_PR = re.compile(r"\bNDC\W{0,4}(?:No\.?\W{0,3})?(\d{4,5})-(\d{3,4})(?![\d-])", re.I)
NDC_11 = re.compile(r"\bNDC\W{0,4}(?:No\.?\W{0,3})?(\d{11})(?!\d)", re.I)
OK3, OK2 = {(4, 4, 2), (5, 3, 2), (5, 4, 1), (5, 4, 2)}, {(4, 4), (5, 3), (5, 4)}

def parse_ndcs(text):
    out = set()
    for a, b, c in NDC_HY.findall(text):
        if (len(a), len(b), len(c)) in OK3:
            out.add(pnorm(a, b))
    for a, b in NDC_PR.findall(text):
        if (len(a), len(b)) in OK2:
            out.add(pnorm(a, b))
    for s in NDC_11.findall(text):
        out.add(pnorm(s[:5], s[5:9]))
    return out

def load_recalls(valid):
    """One row per (FDA recall event, product). valid = known product NDCs (SDUD, directory, rebate),
    used to reject number strings that only look like NDCs."""
    rc = json.load(open(os.path.join(RAW, "drug-enforcement.json")))["results"]
    rows, n_rec = [], {"matched": 0, "parsed": 0, "none": 0}
    for r in rc:
        init = r.get("recall_initiation_date") or ""
        if not re.fullmatch(r"\d{8}", init):
            continue
        of = (r.get("openfda") or {}).get("product_ndc") or []
        if of:
            ndcs = {pnorm(*n.split("-")[:2]) for n in of if n.count("-") >= 1}
            src = "matched"
        else:
            ndcs = parse_ndcs((r.get("product_description") or "") + " " + (r.get("code_info") or "")) & valid
            src = "parsed"
        n_rec[src if ndcs else "none"] += 1
        firm = r.get("recalling_firm") or ""
        base = dict(recall_number=r.get("recall_number"), event_id=str(r.get("event_id") or r.get("recall_number")),
                    init=init, tq=tq_from_date(init), classification=r.get("classification") or "",
                    voluntary=r.get("voluntary_mandated") or "", notification=r.get("initial_firm_notification") or "",
                    firm=firm, firm_norm=norm_firm(firm),
                    reason=(r.get("reason_for_recall") or "").replace("\n", " "),
                    descr=(r.get("product_description") or "").replace("\n", " "),
                    qty=r.get("product_quantity") or "", distribution=r.get("distribution_pattern") or "",
                    source=src)
        for n in ndcs:
            rows.append({**base, "product_ndc": n})
    rec = pd.DataFrame(rows)
    rec["labeler_code"] = rec.product_ndc.str[:5]
    # one row per (event, product): prefer matched over parsed, earliest record, most severe class
    cls_rank = rec.classification.map({"Class I": 3, "Class II": 2, "Class III": 1}).fillna(0)
    rec = (rec.assign(_src=(rec.source == "matched").astype(int), _cls=cls_rank)
              .sort_values(["event_id", "product_ndc", "_src", "init", "_cls"], ascending=[True, True, False, True, False])
              .drop_duplicates(["event_id", "product_ndc"]).drop(columns=["_src", "_cls"]).reset_index(drop=True))
    rec["ev_init"] = rec.groupby("event_id").init.transform("min")
    rec["n_products_in_event"] = rec.groupby("event_id").product_ndc.transform("nunique")
    # A4: prior recall events of the product's labeler, strictly earlier initiation
    le = rec[["labeler_code", "event_id", "ev_init"]].drop_duplicates()
    le["labeler_prior_events"] = (le.groupby("labeler_code").ev_init.rank(method="min") - 1).astype(int)
    rec = rec.merge(le[["labeler_code", "event_id", "labeler_prior_events"]], on=["labeler_code", "event_id"], how="left")
    rec["recaller_repack"] = rec.firm.str.contains(REPACK)
    return rec, n_rec


# ------------------------------------------------------------------ 5. metrics per product and date
def product_metrics(grid, p, t, pre_q, min_pre):
    pre = np.array([grid.val(p, t - j) for j in range(pre_q, 0, -1)])
    post = np.array([grid.val(p, t + j) for j in range(1, H + 1)])
    obs = ~np.isnan(pre)
    m = dict(n_pre=int(obs.sum()), complete=bool(t + H <= grid.t1 and not np.isnan(post).any()))
    if m["n_pre"] < min_pre or not m["complete"]:
        return m
    pv = pre[obs]
    m["pre_mean"] = pv.mean()
    m["pre_sd"] = pv.std(ddof=1) if len(pv) > 1 else 0.0
    x = np.arange(-pre_q, 0)[obs]
    m["pre_slope"] = np.polyfit(x, pv, 1)[0] if len(pv) > 1 else 0.0
    if m["pre_mean"] <= 0:
        return m
    m["post_min"], m["post_mean"] = post.min(), post.mean()
    m["depth"] = float(np.clip(1 - post.min() / m["pre_mean"], 0, 1))
    post_ub = post + SUPP_UB * np.array([grid.sval(p, t + j) for j in range(1, H + 1)])
    m["depth_lb"] = float(np.clip(1 - post_ub.min() / m["pre_mean"], 0, 1))
    m["change"] = post.mean() / m["pre_mean"] - 1
    for k in range(-pre_q, H + 1):
        m[f"r{k:+d}"] = grid.val(p, t + k) / m["pre_mean"]
    thr = REC_THR * m["pre_mean"]
    fall = next((j for j in range(1, H + 1) if grid.val(p, t + j) < thr), None)
    m["fell"] = int(fall is not None)
    m["rec_dur"], m["rec_event"] = 0, 0
    if fall is not None:
        for j in range(1, REC_MAX + 1):
            tt = t + fall + j
            if tt > grid.t1:
                break
            m["rec_dur"] = j
            if grid.val(p, tt) >= thr:
                m["rec_event"] = 1
                break
    return m

class Market:
    """Supplier structure of a product's molecule x unit type over the baseline quarters (SDUD volume)."""
    def __init__(self, grid, mol, rep_codes):
        self.grid, self.mol = grid, mol
        self.key, self.src = {}, {}
        for p in grid.products:
            k, s = mol.resolve(p)
            self.src[p] = s
            if k:
                self.key[p] = k + "#" + mol.form(p)
        self.members = {}
        for p, k in self.key.items():
            if p[:5] not in rep_codes:
                self.members.setdefault(k, []).append(p)

    def compute(self, p, t, pre_q):
        nan = dict(n_suppliers=np.nan, own_share=np.nan, hhi=np.nan, molecule_rx=np.nan)
        k = self.key.get(p)
        if k is None:
            return nan
        quarters = [t - j for j in range(1, pre_q + 1) if t - j >= self.grid.t0]
        members = set(self.members.get(k, [])) | {p}
        vol, own = {}, 0.0
        for q in members:
            v = np.nansum([self.grid.val(q, tt) for tt in quarters])
            vol[q[:5]] = vol.get(q[:5], 0.0) + v
            if q == p:
                own = v
        tot = sum(vol.values())
        if tot <= 0:
            return nan
        shares = np.array([v / tot for v in vol.values() if v > 0])
        return dict(n_suppliers=int(len(shares)), own_share=own / tot,
                    hhi=float(((shares * 100) ** 2).sum()), molecule_rx=tot / len(quarters))


def build_events(rec, grid, reb, dirx, market, pre_q=PRE_Q, min_pre=MIN_PRE):
    flow = []
    def step(name, d):
        c = d.source.value_counts()
        flow.append(dict(step=name, matched=int(c.get("matched", 0)), parsed=int(c.get("parsed", 0)),
                         recall_events=d.event_id.nunique(), labelers=d.labeler_code.nunique()))
    d = rec.copy()
    step("recall x product pairs (deduplicated within FDA event)", d)

    d = d.sort_values(["product_ndc", "init", "event_id"])
    prev_tq = d.groupby("product_ndc").tq.shift(1)
    d["contaminated"] = prev_tq.notna() & (prev_tq >= d.tq - pre_q)

    # complete windows need min_pre baseline quarters in SDUD, H post quarters, and a rebate snapshot at t-1
    lo, hi = max(grid.t0 + min_pre, reb.q0 + 1), grid.t1 - H
    d = d[(d.tq >= lo) & (d.tq <= hi)]
    step(f"recall initiated {tq_str(lo)} to {tq_str(hi)} (quarters with complete windows)", d)

    d = d[d.product_ndc.isin(grid.idx)]
    step("product present in Medicaid SDUD", d)

    d = d[~d.recaller_repack]
    step("recalling firm is not a repackager or distributor", d)

    d["labeler"] = d.labeler_code.map(reb.lab_name).fillna("")
    dl = dirx.groupby("labeler_code").labeler.agg(lambda s: s.mode().iat[0])
    d["labeler"] = d.labeler.where(d.labeler != "", d.labeler_code.map(dl).fillna(""))
    rep_codes = rep_labeler_codes(reb, dirx)
    d = d[~d.labeler_code.isin(rep_codes)]
    step("product labeler is not a repackager", d)

    d = d[[reb.is_active(p, t - 1) for p, t in zip(d.product_ndc, d.tq)]]
    step("product active in the rebate snapshot of quarter t-1", d)

    d = d[[not reb.term_known(p, t - 1) for p, t in zip(d.product_ndc, d.tq)]]
    step("no termination date reported in any snapshot up to t-1", d)

    d = d[~d.contaminated]
    step(f"no earlier recall of the product in the {pre_q} baseline quarters", d)

    ms = [product_metrics(grid, r.product_ndc, r.tq, pre_q, min_pre) for r in d.itertuples()]
    d = pd.concat([d.reset_index(drop=True), pd.DataFrame(ms)], axis=1)
    d = d[(d.n_pre >= min_pre) & d.complete & d.pre_mean.notna() & (d.pre_mean > 0)]
    step(f"complete windows ({min_pre}+ baseline quarters, {H} post quarters)", d)
    for b in sorted({min(BASE_SENS), MIN_BASE, max(BASE_SENS)}):
        step(f"baseline >= {b} prescriptions per quarter", d[d.pre_mean >= b])
    d = d[d.pre_mean >= min(BASE_SENS)].copy()

    d = add_context(d, reb, market, pre_q, event_products=d.groupby("event_id").product_ndc.agg(set).to_dict())
    step(f"baseline >= {MIN_BASE} and labeler not exiting (A3; primary)", d[(d.pre_mean >= MIN_BASE) & (d.firm_exit == 0)])
    return add_features(d), pd.DataFrame(flow)

def rep_labeler_codes(reb, dirx):
    codes = {lab for lab, n in reb.lab_name.items() if REPACK.search(n or "")}
    return codes | set(dirx.loc[dirx.repackager, "labeler_code"])

def add_context(d, reb, market, pre_q, event_products=None):
    """Point-in-time rebate status, molecule market structure, firm exit and rebate exit outcomes."""
    d = d.copy()
    d["drug_cat"] = [reb.cat(p, t - 1) for p, t in zip(d.product_ndc, d.tq)]
    cod = [reb.cod(p, t - 1) for p, t in zip(d.product_ndc, d.tq)]
    d["cod"] = cod
    d["is_generic"] = [1.0 if c in ("01", "04") else (0.0 if c in ("02", "03") else np.nan) for c in cod]
    ex = []
    for r in d.itertuples():
        excl = event_products.get(r.event_id, {r.product_ndc}) if event_products is not None else {r.product_ndc}
        ex.append(reb.labeler_exit(r.product_ndc[:5], r.tq, exclude=excl))
    d["labeler_gone_share"] = [e[0] for e in ex]
    d["labeler_other_active"] = [e[1] for e in ex]
    d["firm_exit"] = ((d.labeler_other_active >= EXIT_MIN) & (d.labeler_gone_share >= EXIT_SHARE)).astype(int)
    d["rb_exit_h2"] = [int(not reb.is_active(p, t + H)) if t + H <= reb.q1 else np.nan for p, t in zip(d.product_ndc, d.tq)]
    d["rb_exit_h4"] = [int(not any(reb.is_active(p, q) for q in range(t + 4, reb.q1 + 1))) if t + 4 <= reb.q1 else np.nan
                       for p, t in zip(d.product_ndc, d.tq)]
    mk = pd.DataFrame([market.compute(p, t, pre_q) for p, t in zip(d.product_ndc, d.tq)], index=d.index)
    d = pd.concat([d, mk], axis=1)
    d["mol_src"] = d.product_ndc.map(market.src).fillna("none")
    d["molecule"] = d.product_ndc.map(market.key).fillna("")
    return d

def build_control(grid, reb, dirx, rec, market, event_tqs, pre_q=PRE_Q, min_pre=MIN_PRE):
    """Never-recalled, non-repackager products at pseudo-recall dates drawn from the event dates,
    with the same rebate filters as events."""
    rng = np.random.default_rng(SEED)
    rep_codes = rep_labeler_codes(reb, dirx)
    ever = set(rec.product_ndc)
    cands = [p for p in grid.products if p not in ever and p[:5] not in rep_codes]
    ts = rng.choice(np.asarray(event_tqs), size=len(cands))
    rows = []
    for p, t in zip(cands, ts):
        t = int(t)
        if not reb.is_active(p, t - 1) or reb.term_known(p, t - 1):
            continue
        m = product_metrics(grid, p, t, pre_q, min_pre)
        if m.get("depth") is not None and m["pre_mean"] >= min(BASE_SENS):
            rows.append(dict(product_ndc=p, tq=t, event_id="ctrl_" + p, **m))
    c = pd.DataFrame(rows)
    c = add_context(c, reb, market, pre_q)
    return c


# ------------------------------------------------------------------ 6. features
def add_features(df):
    reason = df["reason"].fillna("").str.lower()
    for k, pat in FLAGS.items():
        df[k] = reason.str.contains(pat, regex=True).astype(int)
    df["n_flags"] = df[list(FLAGS)].sum(axis=1)
    df["reason_len"] = reason.str.len()
    qty = df["qty"].astype(str).str.extract(r"(\d[\d,]*)")[0].str.replace(",", "", regex=False)
    df["log_qty"] = np.log1p(pd.to_numeric(qty, errors="coerce"))
    df["nationwide"] = df["distribution"].fillna("").str.contains("nationwide", case=False).astype(int)
    df["mandated"] = df["voluntary"].fillna("").str.contains("FDA", case=False).astype(int)
    df["press"] = df["notification"].fillna("").str.contains("press", case=False).astype(int)
    df["cls_num"] = df["classification"].map({"Class I": 3, "Class II": 2, "Class III": 1})
    df["cat_S"] = (df.drug_cat == "S").astype(int)
    df["cat_I"] = (df.drug_cat == "I").astype(int)
    df["log_pre"] = np.log1p(df["pre_mean"])
    df["pre_cv"] = (df["pre_sd"] / df["pre_mean"]).clip(0, 5)
    df["pre_trend"] = (df["pre_slope"] / df["pre_mean"]).clip(-2, 2)
    df["log_mol_rx"] = np.log1p(df["molecule_rx"])
    df["log_supp"] = np.log1p(df["n_suppliers"])
    return df


# ------------------------------------------------------------------ 7. descriptives (A5: event level)
def top_cgmp_labelers(d, k=TOP_FIRMS):
    return list(d[d.f_cgmp == 1].labeler_code.value_counts().index[:k])

def ev_median(d, col="depth"):
    return d.groupby("event_id")[col].median()

def describe(d, ctrl, title, lab_name, firm_contrast=True):
    L = [f"\n## {title}\n",
         f"Events {len(d)}, FDA recall events {d.event_id.nunique()}, labelers {d.labeler_code.nunique()}, "
         f"products {d.product_ndc.nunique()}. Recall quarters {tq_str(d.tq.min())} to {tq_str(d.tq.max())}. "
         f"Controls {len(ctrl)}.\n"]
    em, cm = ev_median(d), ctrl.depth
    _, p_ev = mann_whitney(em, cm)
    _, p_ev_lb = mann_whitney(ev_median(d, "depth_lb"), ctrl.depth_lb)
    def row(g, x, unit):
        return dict(group=g, unit=unit, n=len(x), median_change=x.change.median(), median_depth=x.depth.median(),
                    median_depth_lb=x.depth_lb.median(), fell_50=(x.depth > 0.5).mean(), fell_80=(x.depth > 0.8).mean(),
                    rebate_exit_by_t2=x.rb_exit_h2.mean(), rebate_exit_by_t4=x.rb_exit_h4.mean())
    evd = d.groupby("event_id")[["change", "depth", "depth_lb", "rb_exit_h2", "rb_exit_h4"]].median()
    es = pd.DataFrame([row("recalled", d, "product"), row("recalled", evd, "recall event (median)"),
                       row("control (never recalled)", ctrl, "product")])
    L += ["### Event study\n", md_table(es),
          f"\nMann-Whitney, one median per recall event (n = {len(em)}) vs controls: depth p = {p_ev:.2e}; "
          f"suppression lower bound depth_lb p = {p_ev_lb:.2e}.\n"]

    c = d.groupby("classification").apply(lambda s: pd.Series(dict(
        n=len(s), recall_events=s.event_id.nunique(), labelers=s.labeler_code.nunique(),
        median_depth=s.depth.median(), event_median_depth=ev_median(s).median(),
        fell_80=(s.depth > 0.8).mean())), include_groups=False).reset_index()
    L += ["\n### By FDA classification\n", md_table(c)]

    rows = []
    for f in list(FLAGS) + ["none"]:
        s = d[d.n_flags == 0] if f == "none" else d[d[f] == 1]
        if len(s) == 0:
            continue
        rows.append(dict(flag=f, n=len(s), recall_events=s.event_id.nunique(), labelers=s.labeler_code.nunique(),
                         largest_event_share=s.event_id.value_counts().iat[0] / len(s),
                         median_depth=s.depth.median(), event_median_depth=ev_median(s).median(),
                         fell_80=(s.depth > 0.8).mean()))
    L += ["\n### By text flag (reason_for_recall only; flags overlap)\n",
          md_table(pd.DataFrame(rows).sort_values("event_median_depth", ascending=False))]

    c2 = d.groupby(d.drug_cat.replace("", "unknown")).apply(lambda s: pd.Series(dict(
        n=len(s), recall_events=s.event_id.nunique(), median_depth=s.depth.median(),
        event_median_depth=ev_median(s).median())), include_groups=False).reset_index()
    L += ["\n### By rebate drug category at t-1 (S single source, I innovator multi-source, N generic)\n", md_table(c2)]

    def contrast(sub, label):
        if sub.f_cgmp.sum() < 5 or (sub.f_cgmp == 0).sum() < 5:
            return dict(contrast=label, n_cgmp=int(sub.f_cgmp.sum()), n_other=int((sub.f_cgmp == 0).sum()))
        y, f = sub.depth.to_numpy(), sub.f_cgmp.to_numpy()
        fn = lambda ix: np.median(y[ix][f[ix] == 1]) - np.median(y[ix][f[ix] == 0]) \
            if (f[ix] == 1).any() and (f[ix] == 0).any() else np.nan
        lo, hi = cluster_boot(sub.event_id.to_numpy(), fn)
        return dict(contrast=label, n_cgmp=int(f.sum()), events_cgmp=sub[sub.f_cgmp == 1].event_id.nunique(),
                    n_other=int((f == 0).sum()), events_other=sub[sub.f_cgmp == 0].event_id.nunique(),
                    median_cgmp=np.median(y[f == 1]), median_other=np.median(y[f == 0]),
                    diff=np.median(y[f == 1]) - np.median(y[f == 0]), ci_lo=lo, ci_hi=hi)
    rows_c = [contrast(d, "this cohort"), contrast(d[d.classification == "Class II"], "Class II only")]
    note = "\n"
    if firm_contrast:
        top = top_cgmp_labelers(d)
        ex = d[~d.labeler_code.isin(top)]
        rows_c += [contrast(ex, f"excluding top {len(top)} CGMP labelers")]
        note = "Top CGMP labelers excluded in the last row: " + ", ".join(f"{lab_name.get(t, t)} ({t})" for t in top) + "\n\n"
    L += ["\n### CGMP vs not, median depth difference (95% CI, bootstrap over FDA recall events)\n",
          note, md_table(pd.DataFrame(rows_c))]
    return "\n".join(L)

def survival_km(d, label):
    s = d[(d.fell == 1) & (d.rec_dur >= 1)]
    rows = []
    for name, sub in [("all", s), ("CGMP", s[s.f_cgmp == 1]), ("not CGMP", s[s.f_cgmp == 0])]:
        surv, row = 1.0, dict(cohort=label, group=name, n_fell=len(sub), recall_events=sub.event_id.nunique())
        for j in range(1, REC_MAX + 1):
            at_risk = (sub.rec_dur >= j).sum()
            ev = ((sub.rec_dur == j) & (sub.rec_event == 1)).sum()
            if at_risk > 0:
                surv *= 1 - ev / at_risk
            row[f"recovered_by_q{j}"] = 1 - surv
            row[f"at_risk_q{j}"] = int(at_risk)
        rows.append(row)
    return pd.DataFrame(rows)

def figure(d, ctrl, path, pre_q=PRE_Q):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        log("matplotlib not available, figure skipped")
        return
    ks = list(range(-pre_q, H + 1))
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for df_, lab in [(d, f"Recalled (n={len(d)}, {d.event_id.nunique()} recall events)"),
                     (ctrl, f"Never recalled (n={len(ctrl)})")]:
        ax.plot(ks, [df_[f"r{k:+d}"].median() for k in ks], marker="o", label=lab)
    ax.axvline(0, ls="--", c="grey", lw=1)
    ax.set_xlabel("Quarter relative to recall initiation")
    ax.set_ylabel("Prescriptions / baseline (median)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ 8. QA
def qa_section(grid, reb, mol, market, rec, ev, n_rec, rcheck):
    L = ["\n## Input and construction checks\n"]
    rows = []
    for y in SDUD_YEARS:
        m = json.load(open(os.path.join(CACHE, f"sdud{y}_meta.json")))
        rows.append(dict(year=y, file=m["file"], rows=m["rows"], national_rows=m["xx_rows"],
                         national_suppressed_share=m["xx_suppressed"] / m["xx_rows"], quarters=str(m["quarters"]),
                         product_quarters=m["product_quarters"]))
    L += ["### SDUD files\n", md_table(pd.DataFrame(rows))]
    L += [f"\nRebate snapshots: main file {rcheck['main']}, {tq_str(reb.q0)} to {tq_str(reb.q1)}, "
          f"{len(reb.active)} products.\n"]
    rc = pd.DataFrame([dict(file=k, quarters=v["quarters"], rows=v["rows"],
                            quarters_with_row_differences=len(v["quarters_with_row_differences"]))
                       for k, v in rcheck["files"].items()])
    L += ["Other rebate files compared with the main file, rows per quarter:\n", md_table(rc)]

    # molecule sources: share of SDUD volume per year by source, and agreement where sources overlap
    q = grid.q.copy()
    q["src"] = q.product_ndc.map(market.src).fillna("none")
    q["yr"] = (q.tq - 1) // 4
    v = q.pivot_table(index="yr", columns="src", values="rx", aggfunc="sum").fillna(0)
    v = v.div(v.sum(axis=1), axis=0).reset_index()
    L += ["\n### Molecule source, share of national Medicaid prescriptions by year\n", md_table(v, "{:.4f}")]
    both = [p for p in grid.products if p in mol.dir_mol and p in mol.st.index]
    agree_app, n_app, agree_nm, n_nm = 0, 0, 0, 0
    for p in both:
        a = mol.st.at[p, "appl"].strip()
        if a.strip("0") and a.zfill(7) in mol.app_mol:
            n_app += 1
            agree_app += mol.app_mol[a.zfill(7)] == mol.dir_mol[p]
        k = mol.from_name(mol.st.at[p, "fda_name"])
        if k:
            n_nm += 1
            agree_nm += set(k.split("|")) <= set(mol.dir_mol[p].split("|"))
    L += [f"\nValidation on SDUD products that have a directory molecule: application-number molecule equals it "
          f"for {agree_app} of {n_app} ({agree_app / max(n_app, 1):.1%}); molecule read from the rebate product name "
          f"is contained in it for {agree_nm} of {n_nm} ({agree_nm / max(n_nm, 1):.1%}).\n"]
    p = ev[ev.pre_mean >= MIN_BASE]
    ms = p.groupby("mol_src").apply(lambda s: pd.Series(dict(n=len(s), recall_events=s.event_id.nunique(),
                                    median_depth=s.depth.median())), include_groups=False).reset_index()
    L += ["\nEvents (baseline >= 100, before firm-exit exclusion) by molecule source:\n", md_table(ms)]
    fe = p[p.firm_exit == 1]
    if len(fe):
        t = fe.groupby(["labeler_code", "labeler"]).agg(events=("depth", "size"), recall_events=("event_id", "nunique"),
                                                        median_depth=("depth", "median"),
                                                        other_products=("labeler_other_active", "max"),
                                                        gone_share=("labeler_gone_share", "max")).reset_index()
        L += [f"\nFirm exits (A3) among these events, excluded from the primary cohort:\n", md_table(t)]
    same = [f.split()[0] in (lab or "").lower() if f else False for f, lab in zip(p.firm_norm, p.labeler)]
    L += [f"\nRecalling firm name differs from the product's labeler (first-word test) for "
          f"{len(p) - sum(same)} of {len(p)} events; firm features use the labeler.\n"]
    L += [f"\nRecall records with any NDC: matched {n_rec['matched']}, parsed from text {n_rec['parsed']}, "
          f"none {n_rec['none']} (all years, before filters).\n"]
    return "\n".join(L)


# ------------------------------------------------------------------ 9. causal stage (B6, B7; pandas only)
CAP_R = 3.0      # ratios r_k above 3x baseline are capped
K_NN  = 5        # matched controls per treated product
RK    = list(range(-PRE_Q, H + 1))

def primary_of(ev):
    return ev[(ev.pre_mean >= MIN_BASE) & (ev.firm_exit == 0)].copy()

def control_pool(grid, reb, rep_codes, ever, tqs, pre_q=PRE_Q, min_pre=MIN_PRE):
    """Never-recalled products at every recall quarter t, with the same filters as treated events."""
    A, prods = grid.arr, np.array(grid.products)
    ok = np.array([(p not in ever) and (p[:5] not in rep_codes) for p in prods])
    lab_exit, rows = {}, []
    x_all = np.arange(-pre_q, 0, dtype=float)
    for t in sorted(set(int(v) for v in tqs)):
        k0 = t - grid.t0
        col = lambda i: A[:, i] if 0 <= i < A.shape[1] else np.full(len(prods), np.nan)
        pre = np.column_stack([col(k0 - j) for j in range(pre_q, 0, -1)])
        if k0 + H > A.shape[1] - 1:
            continue
        post = A[:, [k0 + j for j in range(1, H + 1)]]
        n_pre = (~np.isnan(pre)).sum(1)
        with np.errstate(all="ignore"):
            pm = np.nanmean(pre, 1)
        sel = ok & (n_pre >= min_pre) & ~np.isnan(post).any(1) & (pm >= min(BASE_SENS))
        for i in np.flatnonzero(sel):
            p = prods[i]
            if not reb.is_active(p, t - 1) or reb.term_known(p, t - 1):
                continue
            lab = p[:5]
            if (lab, t) not in lab_exit:
                lab_exit[(lab, t)] = reb.labeler_exit(lab, t)
            g, n = lab_exit[(lab, t)]
            if n >= EXIT_MIN and g >= EXIT_SHARE:
                continue
            m = ~np.isnan(pre[i])
            xs, ys = x_all[m], pre[i][m]
            slope = ((xs - xs.mean()) * (ys - ys.mean())).sum() / ((xs - xs.mean()) ** 2).sum() if m.sum() > 1 else 0.0
            r = {f"r{k:+d}": (col(k0 + k)[i] / pm[i]) for k in RK}
            rows.append(dict(product_ndc=p, tq=t, labeler_code=lab, drug_cat=reb.cat(p, t - 1), pre_mean=pm[i],
                             pre_trend=float(np.clip(slope / pm[i], -2, 2)),
                             depth=float(np.clip(1 - post[i].min() / pm[i], 0, 1)), **r))
    return pd.DataFrame(rows)

def match_controls(tr, pool, spec):
    """For each treated row, K_NN controls with the same recall quarter and drug category (with replacement)."""
    pool = pool.reset_index(drop=True)
    lp = np.log1p(pool.pre_mean.to_numpy())
    pt = pool.pre_trend.to_numpy()
    sd_l, sd_t = lp.std(), pt.std()
    cells = {k: g.index.to_numpy() for k, g in pool.groupby(["tq", "drug_cat"])}
    by_t = {k: g.index.to_numpy() for k, g in pool.groupby("tq")}
    out, fallback = [], 0
    for r in tr.itertuples():
        c = cells.get((r.tq, r.drug_cat))
        if c is None or len(c) < K_NN:
            c, fallback = by_t[r.tq], fallback + 1
        dist = np.abs(lp[c] - np.log1p(r.pre_mean)) / sd_l
        if spec == 2:
            dist = np.sqrt(dist ** 2 + ((pt[c] - r.pre_trend) / sd_t) ** 2)
        out.append(c[np.argsort(dist)[:K_NN]])
    return out, fallback

def att_table(tr, pool, idx):
    """Per-treated differences against the mean of its matched controls."""
    rcols = [f"r{k:+d}" for k in RK]
    T = tr[rcols].clip(upper=CAP_R).to_numpy(float)
    C = pool[rcols].clip(upper=CAP_R).to_numpy(float)
    cm = np.vstack([np.nanmean(C[i], 0) for i in idx])
    D = pd.DataFrame(T - cm, columns=[f"d{c}" for c in rcols], index=tr.index)
    cd = np.array([pool.depth.to_numpy()[i].mean() for i in idx])
    cf = np.array([(pool.depth.to_numpy()[i] > 0.8).mean() for i in idx])
    ct = np.array([pool.pre_trend.to_numpy()[i].mean() for i in idx])
    D["excess_depth"] = tr.depth.to_numpy() - cd
    D["excess_fell80"] = (tr.depth.to_numpy() > 0.8).astype(float) - cf
    D["pretrend_diff"] = tr.pre_trend.to_numpy() - ct
    D["ctrl_depth"], D["event_id"] = cd, tr.event_id.to_numpy()
    return D

def summarise_att(D, label):
    g = D.event_id.to_numpy()
    rows = []
    cols = [c for c in D.columns if c.startswith("dr")] + ["excess_depth", "excess_fell80", "pretrend_diff"]
    for c in cols:
        y = D[c].to_numpy(float)
        ok = ~np.isnan(y)
        lo, hi = cluster_boot(g[ok], lambda ix, yy=y[ok]: np.mean(yy[ix]))
        ev = D[ok].groupby("event_id")[c].mean()
        elo, ehi = cluster_boot(ev.index.to_numpy(), lambda ix, yy=ev.to_numpy(): np.mean(yy[ix]))
        rows.append(dict(cohort=label, quantity=c.replace("dr", "ATT r"), n=int(ok.sum()),
                         recall_events=int(len(ev)), mean=float(np.mean(y[ok])), ci_lo=lo, ci_hi=hi,
                         event_weighted_mean=float(ev.mean()), ev_ci_lo=elo, ev_ci_hi=ehi,
                         event_median=float(ev.median())))
    return pd.DataFrame(rows)

def figure_att(tabs, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for lab, t in tabs.items():
        t = t[t.quantity.str.startswith("ATT r")]
        ks = [int(q.replace("ATT r", "")) for q in t.quantity]
        ax.errorbar(np.array(ks) + 0.06 * len(ax.lines), t["mean"], yerr=[t["mean"] - t.ci_lo, t.ci_hi - t["mean"]],
                    marker="o", capsize=3, label=lab)
    ax.axhline(0, c="grey", lw=1)
    ax.axvline(0, ls="--", c="grey", lw=1)
    ax.set_xlabel("Quarter relative to recall initiation")
    ax.set_ylabel("Treated - matched controls\n(prescriptions / baseline)")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)

def stage_causal():
    grid, reb, dirx = load_grid(), Rebate(), load_directory()
    rec, _ = load_recalls(set(grid.idx) | set(dirx.product_ndc) | set(reb.active))
    rep_codes = rep_labeler_codes(reb, dirx)
    ev = pd.read_csv(os.path.join(OUT, "events_v3.csv"), dtype={"product_ndc": str, "event_id": str,
                                                                 "labeler_code": str, "drug_cat": str})
    prim = primary_of(ev)
    pool = control_pool(grid, reb, rep_codes, set(rec.product_ndc), prim.tq.unique())
    pool.to_csv(os.path.join(OUT, "control_pool_causal.csv"), index=False)
    log(f"control pool: {len(pool)} product-quarters, {pool.product_ndc.nunique()} products")
    cohorts = {"primary, spec 1": (prim, 1), "primary, spec 2 (pre-trend matched)": (prim, 2),
               "matched NDC only, spec 1": (prim[prim.source == "matched"], 1),
               "matched NDC only, spec 2": (prim[prim.source == "matched"], 2),
               "parsed NDC only, spec 1": (prim[prim.source == "parsed"], 1),
               "parsed NDC only, spec 2": (prim[prim.source == "parsed"], 2)}
    tabs, notes, allD = {}, [], []
    for name, (tr, spec) in cohorts.items():
        tr = tr.reset_index(drop=True)
        idx, fb = match_controls(tr, pool, spec)
        D = att_table(tr, pool, idx)
        tabs[name] = summarise_att(D, name)
        notes.append(f"- {name}: {len(tr)} treated, {tr.event_id.nunique()} recall events; "
                     f"{fb} treated matched on recall quarter only (fewer than {K_NN} controls in the drug-category cell).")
        if name == "primary, spec 1":
            m = pd.DataFrame({"event_id": tr.event_id, "product_ndc": tr.product_ndc, "tq": tr.tq,
                              "controls": [";".join(pool.product_ndc.to_numpy()[i]) for i in idx]})
            m.to_csv(os.path.join(OUT, "causal_matches.csv"), index=False)
            D2 = D.assign(rb_exit_h4=tr.rb_exit_h4.to_numpy(), source=tr.source.to_numpy())
            for lab, sub in [("primary, spec 1: product still in rebate file at t+4", D2[D2.rb_exit_h4 == 0]),
                             ("primary, spec 1: product gone from rebate file by t+4", D2[D2.rb_exit_h4 == 1])]:
                if len(sub) >= 5:
                    t2 = summarise_att(sub, lab)
                    tabs[lab] = t2[t2.quantity.isin(["excess_depth", "excess_fell80", "pretrend_diff"])]
        allD.append(D.assign(cohort=name))
    att = pd.concat(tabs.values(), ignore_index=True)
    att.to_csv(os.path.join(OUT, "att.csv"), index=False)
    figure_att({k: v for k, v in tabs.items() if k in cohorts and "spec 1" in k}, os.path.join(OUT, "att_event_study.png"))
    R = ["# pipeline_v3 report: recall effect against matched controls (B6, B7)\n",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')}. Plan: analysis_plan.md. Control pool: {len(pool)} "
         f"never-recalled product-quarters ({pool.product_ndc.nunique()} products), same rebate, repackager and "
         f"firm-exit filters as treated. {K_NN} nearest controls, same recall quarter and drug category, with "
         f"replacement. Spec 1 matches on log baseline only; spec 2 also on pre-trend. r_k capped at {CAP_R}.\n",
         "ATT r_k = mean over treated of (r_k - mean of matched controls' r_k). CIs resample recall events. "
         "event_weighted_mean gives each recall event equal weight. pretrend_diff = treated minus controls "
         "baseline slope per quarter (share of baseline); a CI excluding 0 fails the parallel-trends check.\n",
         "\n".join(notes) + "\n"]
    for name, t in tabs.items():
        R += [f"\n## {name}\n", md_table(t.drop(columns=["cohort"]))]
    with open(os.path.join(OUT, "report_causal.md"), "w") as f:
        f.write("\n".join(R))
    log("written:", os.path.join(OUT, "report_causal.md"))


# ------------------------------------------------------------------ 10. models stage (B8, B9, C; needs scikit-learn)
HGB = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20,
           l2_regularization=1.0, random_state=SEED)
CV_FOLDS, CV_REPEATS, N_PERM = 5, 5, 200
TEMPORAL_SPLIT_DEV = 2023 * 4 + 3   # development run (7 recall quarters): train on recall quarters <= 2023Q3

def temporal_split(tqs):
    """C5: last 12 recall quarters are the test set when at least 24 quarters exist, else the development split."""
    q = sorted(set(int(t) for t in tqs))
    return q[-13] if len(q) >= 24 else TEMPORAL_SPLIT_DEV
CRIT = (0.50, 0.75, 0.90, 0.95)     # newsvendor critical ratios cu/(cu+co); cu/co = 1, 3, 9, 19
RUNGS = ["1. mean", "2. FDA class only", "3. structured", "4. structured + text", "5. tf-idf text only"]
RFS_NAME = "6. Recall Fragility Score (RFS)"
RFS_COLS = ["cat_S", "cat_I", "log_supp", "own_share", "hhi_s", "log_mol_rx", "is_generic", "log_pre", "pre_cv",
            "pre_trend", "log_n_products", "log_prior_events"]          # C1: fixed, no FDA class, no text

def add_rfs_cols(d):
    d = d.copy()
    d["hhi_s"] = d.hhi / 10000
    d["log_n_products"] = np.log1p(d.n_products_in_event)
    d["log_prior_events"] = np.log1p(d.labeler_prior_events)
    return d

def rfs_model():
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))

def read_model_input(name):
    d = pd.read_csv(os.path.join(OUT, name), dtype={"event_id": str, "labeler_code": str, "product_ndc": str,
                    "source": str, "classification": str, "reason": str, "labeler": str, "firm_norm": str,
                    "mol_src": str}, keep_default_na=False, na_values=[""])
    d["reason"] = d.reason.fillna("")
    return d

def _fit_predict(rung, tr, te, task, alpha=None):
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge, LogisticRegression
    y = tr.y.to_numpy()
    if task == "quantile":
        if rung == "1. mean":
            return np.full(len(te), np.quantile(y, alpha))
        if rung == "2. FDA class only":
            qc = tr.groupby("cls_num").y.quantile(alpha)
            return te.cls_num.map(qc).fillna(np.quantile(y, alpha)).to_numpy()
        cols = STRUCT if rung.startswith("3") else STRUCT + TEXT
        m = make_pipeline(SimpleImputer(strategy="median"),
                          HistGradientBoostingRegressor(loss="quantile", quantile=alpha, **HGB))
        return m.fit(tr[cols], y).predict(te[cols]).clip(0, 1)
    if rung == RFS_NAME:
        if len(np.unique(y)) < 2:
            return np.full(len(te), y.mean())
        return rfs_model().fit(tr[RFS_COLS], y).predict_proba(te[RFS_COLS])[:, 1]
    if rung == "1. mean":
        return np.full(len(te), y.mean())
    if rung == "2. FDA class only":
        return te.cls_num.map(tr.groupby("cls_num").y.mean()).fillna(y.mean()).to_numpy()
    if rung.startswith("5"):
        tf = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        X = tf.fit_transform(tr.reason)
        if task == "clf":
            if len(np.unique(y)) < 2:
                return np.full(len(te), y.mean())
            return LogisticRegression(C=1.0, max_iter=5000).fit(X, y).predict_proba(tf.transform(te.reason))[:, 1]
        return Ridge(alpha=1.0).fit(X, y).predict(tf.transform(te.reason)).clip(0, 1)
    cols = STRUCT if rung.startswith("3") else STRUCT + TEXT
    if task == "clf":
        if len(np.unique(y)) < 2:
            return np.full(len(te), y.mean())
        m = make_pipeline(SimpleImputer(strategy="median"), HistGradientBoostingClassifier(**HGB))
        return m.fit(tr[cols], y).predict_proba(te[cols])[:, 1]
    m = make_pipeline(SimpleImputer(strategy="median"), HistGradientBoostingRegressor(**HGB))
    return m.fit(tr[cols], y).predict(te[cols]).clip(0, 1)

def grouped_splits(d, repeats=CV_REPEATS):
    from sklearn.model_selection import GroupKFold
    out = []
    for r in range(repeats):
        gkf = GroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED + r)
        out.append(list(gkf.split(d, groups=d.event_id)))
    return out

def oof(d, rung, task, splits, alpha=None):
    P = np.full((len(splits), len(d)), np.nan)
    for r, sp in enumerate(splits):
        for tr_i, te_i in sp:
            P[r, te_i] = _fit_predict(rung, d.iloc[tr_i], d.iloc[te_i], task, alpha)
    return P

def oof_fn(d, fn, splits):
    """Out-of-fold predictions from fn(train_df, test_df, fold_seed) for every repeat."""
    P = np.full((len(splits), len(d)), np.nan)
    for r, sp in enumerate(splits):
        for f, (tr_i, te_i) in enumerate(sp):
            P[r, te_i] = fn(d.iloc[tr_i], d.iloc[te_i], SEED + 100 * r + f)
    return P

def cqr(cols, alpha):
    """C2: one-sided split-conformal quantile regression; calibration split by recall event inside the training fold."""
    def fn(tr, te, seed):
        from sklearn.pipeline import make_pipeline
        from sklearn.impute import SimpleImputer
        from sklearn.ensemble import HistGradientBoostingRegressor
        rng = np.random.default_rng(seed)
        ev = tr.event_id.unique()
        cal_ev = set(rng.choice(ev, size=max(1, int(round(0.25 * len(ev)))), replace=False))
        cal = tr.event_id.isin(cal_ev).to_numpy()
        m = make_pipeline(SimpleImputer(strategy="median"),
                          HistGradientBoostingRegressor(loss="quantile", quantile=alpha, **HGB))
        m.fit(tr[~cal][cols], tr.y[~cal])
        e = tr.y[cal].to_numpy() - m.predict(tr[cal][cols])
        n = len(e)
        corr = np.quantile(e, min(1.0, np.ceil((n + 1) * alpha) / n), method="higher")
        return np.clip(m.predict(te[cols]) + corr, 0, 1)
    return fn

def rfs_tercile_quantile(alpha):
    """C2: CR-quantile of training depth within the event's RFS tercile (cuts from training-fold RFS)."""
    def fn(tr, te, seed):
        sev = tr.severe.to_numpy()
        if len(np.unique(sev)) < 2:
            return np.full(len(te), np.quantile(tr.y, alpha))
        m = rfs_model().fit(tr[RFS_COLS], sev)
        ptr, pte = m.predict_proba(tr[RFS_COLS])[:, 1], m.predict_proba(te[RFS_COLS])[:, 1]
        cuts = np.quantile(ptr, [1 / 3, 2 / 3])
        gtr, gte = np.digitize(ptr, cuts), np.digitize(pte, cuts)
        qs = {g: np.quantile(tr.y.to_numpy()[gtr == g], alpha) for g in np.unique(gtr)}
        return np.array([qs.get(g, np.quantile(tr.y, alpha)) for g in gte])
    return fn

def rfs_coefficients(d, n_boot=1000):
    """C1: standardised RFS coefficients on all primary events, CIs from refits resampling recall events."""
    m = rfs_model().fit(d[RFS_COLS], d.severe)
    coef = m[-1].coef_[0]
    rng = np.random.default_rng(SEED)
    ev = d.event_id.unique()
    by = {e: np.flatnonzero(d.event_id.to_numpy() == e) for e in ev}
    B = []
    for _ in range(n_boot):
        ix = np.concatenate([by[e] for e in rng.choice(ev, size=len(ev), replace=True)])
        if d.severe.iloc[ix].nunique() < 2:
            continue
        B.append(rfs_model().fit(d.iloc[ix][RFS_COLS], d.severe.iloc[ix])[-1].coef_[0])
    B = np.asarray(B)
    return pd.DataFrame({"feature": RFS_COLS, "std_coef": coef, "ci_lo": np.percentile(B, 2.5, 0),
                         "ci_hi": np.percentile(B, 97.5, 0), "odds_ratio_per_sd": np.exp(coef)}) \
             .sort_values("std_coef", ascending=False)

def drop_column_importance(d, splits):
    """C4: increase in depth MAE (repeated grouped CV) when one STRUCT feature is removed from rung 3."""
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.ensemble import HistGradientBoostingRegressor
    y = d.depth.to_numpy()
    def mae(cols):
        fn = lambda tr, te, seed: make_pipeline(SimpleImputer(strategy="median"), HistGradientBoostingRegressor(**HGB)) \
            .fit(tr[cols], tr.depth).predict(te[cols]).clip(0, 1)
        P = oof_fn(d, fn, splits)
        return np.mean([np.abs(P[r] - y).mean() for r in range(len(P))])
    full = mae(STRUCT)
    rows = [dict(feature=f, mae_without=mae([c for c in STRUCT if c != f])) for f in STRUCT]
    out = pd.DataFrame(rows)
    out["mae_increase"] = out.mae_without - full
    return out.sort_values("mae_increase", ascending=False), full

def clf_metrics(y, p):
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan
    brier = np.mean((p - y) ** 2)
    bins = np.clip((p * 5).astype(int), 0, 4)
    ece = sum(abs(y[bins == b].mean() - p[bins == b].mean()) * (bins == b).mean() for b in range(5) if (bins == b).any())
    from sklearn.linear_model import LogisticRegression
    lp = np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))).reshape(-1, 1)
    slope = LogisticRegression(C=1e6, max_iter=5000).fit(lp, y).coef_[0][0] if len(np.unique(y)) > 1 and lp.std() > 0 else np.nan
    return auc, brier, ece, slope

def paired_delta(y, Pa, Pb, groups, kind):
    """Mean over rows of (loss_a - loss_b), each row's loss averaged over CV repeats; cluster CI."""
    f = (lambda P: np.abs(P - y[None, :])) if kind == "mae" else (lambda P: (P - y[None, :]) ** 2)
    la, lb = np.nanmean(f(Pa), 0), np.nanmean(f(Pb), 0)
    dlt = la - lb
    lo, hi = cluster_boot(groups, lambda ix: np.mean(dlt[ix]))
    return float(np.mean(dlt)), lo, hi

def permutation_p(d, task, kind, splits1, n_perm=N_PERM):
    """Shuffle the text block across recall events (event-level), refit rung 4; one CV repeat."""
    y = d.y.to_numpy()
    loss = (lambda p: np.abs(p - y).mean()) if kind == "mae" else (lambda p: ((p - y) ** 2).mean())
    p3 = oof(d, "3. structured", task, splits1)[0]
    p4 = oof(d, "4. structured + text", task, splits1)[0]
    obs = loss(p3) - loss(p4)
    evs = d.event_id.unique()
    blk = d.groupby("event_id")[TEXT].first()
    rng = np.random.default_rng(SEED)
    null = []
    for _ in range(n_perm):
        perm = dict(zip(evs, rng.permutation(evs)))
        dp = d.copy()
        dp[TEXT] = blk.loc[d.event_id.map(perm)].to_numpy()
        null.append(loss(p3) - loss(oof(dp, "4. structured + text", task, splits1)[0]))
    null = np.asarray(null)
    return float(obs), float((1 + (null >= obs).sum()) / (1 + n_perm)), float(np.percentile(null, 95))

def hazard_auc(d):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    s = d[(d.fell == 1) & (d.rec_dur >= 1)].reset_index(drop=True)
    pp = [dict(i=i, j=j, y=int(r.rec_event == 1 and j == r.rec_dur)) for i, r in s.iterrows() for j in range(1, int(r.rec_dur) + 1)]
    pp = pd.DataFrame(pp)
    X0 = s.loc[pp.i].reset_index(drop=True)
    for j in range(2, REC_MAX + 1):
        X0[f"k{j}"] = (pp.j == j).astype(int).to_numpy()
    kc = [f"k{j}" for j in range(2, REC_MAX + 1)]
    rows = []
    for name, cols in [("2. FDA class only", ["cls_num"]), ("3. structured", STRUCT), ("4. structured + text", STRUCT + TEXT)]:
        cols = cols + kc
        o = np.full(len(pp), np.nan)
        for tr, te in GroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED).split(X0, groups=X0.event_id):
            if pp.y.iloc[tr].nunique() < 2:
                continue
            m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=5000, C=0.5))
            o[te] = m.fit(X0.iloc[tr][cols], pp.y.iloc[tr]).predict_proba(X0.iloc[te][cols])[:, 1]
        ok = ~np.isnan(o)
        rows.append(dict(model=name, products_fell=len(s), recall_events=s.event_id.nunique(), product_quarters=len(pp),
                         recoveries=int(pp.y.sum()),
                         cv_auc=roc_auc_score(pp.y[ok], o[ok]) if pp.y[ok].nunique() > 1 else np.nan))
    return pd.DataFrame(rows)

def stage_models():
    t0 = time.time()
    d = add_rfs_cols(primary_of(read_model_input("model_input_pre4.csv")).reset_index(drop=True))
    d["severe"] = ((d.depth >= 0.8) | (d.rb_exit_h2 == 1)).astype(int)
    g = d.event_id.to_numpy()
    splits = grouped_splits(d)
    R = ["# pipeline_v3 report: models and decision layer (B8, B9, C)\n",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')}. Plan: analysis_plan.md (written before this run). Primary cohort: "
         f"{len(d)} events, {d.event_id.nunique()} recall events, {d.labeler_code.nunique()} labelers. "
         f"{CV_FOLDS}-fold CV grouped by recall event, {CV_REPEATS} repeats; CIs resample recall events "
         f"({N_BOOT} draws); permutation tests {N_PERM} event-level shuffles of the text block. Gradient boosting {HGB}, "
         f"median imputation inside folds.\n",
         f"Change log C1-C5 applied (analysis_plan.md). SDUD years {SDUD_YEARS}.\n",
         f"Severe loss (depth >= 0.8 or gone from rebate file at t+2): {int(d.severe.sum())} events "
         f"({d.severe.mean():.1%}), {d[d.severe == 1].event_id.nunique()} recall events.\n"]

    # (c) depth, all events; (a) severe; (b) depth among non-severe
    tasks = {"depth (all events)": (d.assign(y=d.depth), "reg"),
             "severe loss": (d.assign(y=d.severe), "clf"),
             "depth among non-severe": (d[d.severe == 0].assign(y=lambda x: x.depth).reset_index(drop=True), "reg")}
    P, lad = {}, []
    for tname, (dd, task) in tasks.items():
        sp = splits if tname != "depth among non-severe" else grouped_splits(dd)
        P[tname] = {}
        for rung in RUNGS + ([RFS_NAME] if task == "clf" else []):
            M = oof(dd, rung, task, sp)
            P[tname][rung] = (M, dd)
            row = dict(target=tname, model=rung, n=len(dd), recall_events=dd.event_id.nunique())
            y = dd.y.to_numpy()
            if task == "reg":
                maes = [np.abs(M[r] - y).mean() for r in range(len(M))]
                row.update(MAE=np.mean(maes), MAE_sd_over_repeats=np.std(maes),
                           spearman=np.mean([pd.Series(y).corr(pd.Series(M[r]), method="spearman") for r in range(len(M))]))
            else:
                ms = np.array([clf_metrics(y, M[r]) for r in range(len(M))])
                row.update(AUC=ms[:, 0].mean(), Brier=ms[:, 1].mean(), ECE=ms[:, 2].mean(), calib_slope=ms[:, 3].mean())
            lad.append(row)
        log("ladder done:", tname)
    lad = pd.DataFrame(lad)
    lad.to_csv(os.path.join(OUT, "ladder.csv"), index=False)

    comps = []
    for tname, kind in [("depth (all events)", "mae"), ("severe loss", "brier"), ("depth among non-severe", "mae")]:
        for a, b in [("3. structured", "4. structured + text"), ("2. FDA class only", "3. structured"),
                     ("1. mean", "2. FDA class only")]:
            (Ma, dd), (Mb, _) = P[tname][a], P[tname][b]
            dl, lo, hi = paired_delta(dd.y.to_numpy(), Ma, Mb, dd.event_id.to_numpy(), kind)
            comps.append(dict(target=tname, comparison=f"{kind.upper()}({a}) - {kind.upper()}({b})", delta=dl, ci_lo=lo, ci_hi=hi,
                              n=len(dd), recall_events=dd.event_id.nunique()))
    for a, b in [("2. FDA class only", RFS_NAME), ("3. structured", RFS_NAME)]:
        (Ma, dd), (Mb, _) = P["severe loss"][a], P["severe loss"][b]
        dl, lo, hi = paired_delta(dd.y.to_numpy(), Ma, Mb, dd.event_id.to_numpy(), "brier")
        comps.append(dict(target="severe loss", comparison=f"BRIER({a}) - BRIER({b})", delta=dl, ci_lo=lo, ci_hi=hi,
                          n=len(dd), recall_events=dd.event_id.nunique()))
    comps = pd.DataFrame(comps)

    s1 = grouped_splits(d, 1)
    tests = []
    for hname, tname, task, kind in [("H1", "depth (all events)", "reg", "mae"), ("H2", "severe loss", "clf", "brier")]:
        dd = tasks[tname][0]
        obs, p, q95 = permutation_p(dd, task, kind, s1)
        c = comps[(comps.target == tname) & comps.comparison.str.contains(r"\(3\. structured\) -")].iloc[0]
        tests.append(dict(hypothesis=hname, target=tname, delta_repeated_cv=c.delta, ci_lo=c.ci_lo, ci_hi=c.ci_hi,
                          delta_single_split=obs, permutation_p=p, null_95th_pct=q95,
                          supported=bool(c.ci_lo > 0 and p < 0.05)))
        log("permutation done:", hname)
    c = comps[(comps.target == "depth (all events)") & comps.comparison.str.startswith("MAE(2.")].iloc[0]
    tests.append(dict(hypothesis="H3", target="depth (all events)", delta_repeated_cv=c.delta, ci_lo=c.ci_lo, ci_hi=c.ci_hi,
                      supported=bool(c.ci_lo > 0)))
    c = comps[comps.comparison == f"BRIER(2. FDA class only) - BRIER({RFS_NAME})"].iloc[0]
    tests.append(dict(hypothesis="H4", target="severe loss", delta_repeated_cv=c.delta, ci_lo=c.ci_lo, ci_hi=c.ci_hi,
                      supported=bool(c.ci_lo > 0)))
    tests = pd.DataFrame(tests)
    tests.to_csv(os.path.join(OUT, "tests.csv"), index=False)

    # temporal holdout (secondary)
    split_q = temporal_split(d.tq)
    tr_i, te_i = np.flatnonzero(d.tq <= split_q), np.flatnonzero(d.tq > split_q)
    th = []
    for tname, task in [("depth (all events)", "reg"), ("severe loss", "clf")]:
        dd = tasks[tname][0]
        for rung in RUNGS:
            p = _fit_predict(rung, dd.iloc[tr_i], dd.iloc[te_i], task)
            y = dd.y.to_numpy()[te_i]
            row = dict(target=tname, model=rung, n_train=len(tr_i), n_test=len(te_i),
                       test_recall_events=dd.iloc[te_i].event_id.nunique())
            if task == "reg":
                row["MAE"] = np.abs(p - y).mean()
            else:
                a, b, e, s = clf_metrics(y, p)
                row.update(AUC=a, Brier=b)
            th.append(row)
    th = pd.DataFrame(th)

    hz = hazard_auc(d)
    coefs = rfs_coefficients(d)
    coefs.to_csv(os.path.join(OUT, "rfs_coefficients.csv"), index=False)
    log("RFS coefficients done")
    imp, full_mae = drop_column_importance(d, splits)
    imp.to_csv(os.path.join(OUT, "feature_importance.csv"), index=False)
    log("feature importance done")
    rfs_oof = np.nanmean(P["severe loss"][RFS_NAME][0], 0)
    pd.DataFrame({"event_id": d.event_id, "product_ndc": d.product_ndc, "tq": d.tq, "classification": d.classification,
                  "depth": d.depth, "severe": d.severe, "rfs_oof": rfs_oof}).to_csv(os.path.join(OUT, "rfs_oof.csv"), index=False)

    # C: newsvendor decision layer
    y = d.depth.to_numpy()
    dec = []
    for cr in CRIT:
        cu = cr / (1 - cr)
        cost = lambda q: cu * np.maximum(y[None, :] - q, 0) + np.maximum(q - y[None, :], 0)
        dy = d.assign(y=d.depth)
        pol = {"none (q = 0)": np.zeros((1, len(d))),
               "unconditional quantile": oof(dy, "1. mean", "quantile", splits, cr),
               "FDA class quantile (incumbent)": oof(dy, "2. FDA class only", "quantile", splits, cr),
               "RFS tercile quantile": oof_fn(dy, rfs_tercile_quantile(cr), splits),
               "structured quantile model (uncalibrated)": oof(dy, "3. structured", "quantile", splits, cr),
               "structured + text quantile model (uncalibrated)": oof(dy, "4. structured + text", "quantile", splits, cr),
               "structured quantile model, conformal": oof_fn(dy, cqr(STRUCT, cr), splits),
               "structured + text quantile model, conformal": oof_fn(dy, cqr(STRUCT + TEXT, cr), splits),
               "oracle (q = s)": y[None, :]}
        base = np.nanmean(cost(pol["FDA class quantile (incumbent)"]), 0)
        for name, Q in pol.items():
            c = np.nanmean(cost(Q), 0)
            dlt = c - base
            lo, hi = cluster_boot(g, lambda ix: np.mean(dlt[ix]))
            dec.append(dict(cost_ratio_cu_co=round(cu, 1), critical_ratio=cr, policy=name, mean_cost=c.mean(),
                            cost_vs_incumbent=dlt.mean(), ci_lo=lo, ci_hi=hi,
                            relative_to_incumbent=c.mean() / base.mean() if base.mean() > 0 else np.nan,
                            stockout_rate=float(np.mean(np.nanmean((y[None, :] > Q + 1e-9).astype(float), 0))),
                            mean_buffer=float(np.nanmean(Q))))
        log("decision done: critical ratio", cr)
    dec = pd.DataFrame(dec)
    dec.to_csv(os.path.join(OUT, "decision.csv"), index=False)

    R += ["\n## B9. Pre-specified tests\n",
          "delta > 0 means the second model has lower loss. H1/H2 require CI > 0 and permutation p < 0.05; H3 requires CI > 0.\n",
          md_table(tests, "{:.4f}"),
          "\n## B8. Baseline ladder, repeated grouped CV (primary evaluation)\n", md_table(lad, "{:.4f}"),
          "\n## Paired comparisons (delta = loss(first) - loss(second); 95% CI over recall events)\n", md_table(comps, "{:.4f}"),
          f"\n## Temporal holdout (secondary): train recall quarters <= {tq_str(split_q)}, test later\n", md_table(th, "{:.4f}"),
          "\n## Recovery to 80% of baseline: discrete-time hazard, CV grouped by recall event\n", md_table(hz, "{:.4f}"),
          f"\n## C1. Recall Fragility Score: standardised logistic coefficients for severe loss (all {len(d)} primary events; "
          "95% CI from 1000 refits resampling recall events; positive = more likely severe)\n", md_table(coefs, "{:.3f}"),
          f"\n## C4. Drop-column importance, rung 3 depth model (full-model MAE {full_mae:.4f}; positive = feature helps)\n",
          md_table(imp, "{:.4f}"),
          "\n## C. Decision layer: newsvendor buffer for the recalled product\n",
          "Shortfall s = depth (share of one quarter's baseline demand). Cost = cu*max(s-q,0) + co*max(q-s,0), co = 1. "
          "All policies out-of-fold. cost_vs_incumbent < 0 means cheaper than the FDA-class policy (95% CI over recall events). "
          "Conformal = one-sided split-conformal correction (C2); stockout_rate should be close to 1 - critical_ratio. "
          "Assumptions: single period, buyer exposed to the recalled product only, cost ratio unknown so swept.\n",
          md_table(dec, "{:.4f}")]
    with open(os.path.join(OUT, "report_models.md"), "w") as f:
        f.write("\n".join(R))
    log(f"written: {os.path.join(OUT, 'report_models.md')} ({time.time() - t0:.0f}s)")


# ------------------------------------------------------------------ 11. robustness stage (C6; needs scikit-learn)
def stage_robustness():
    """C6: CV grouped by the product's labeler (all recalls of a firm in one fold); CIs resample labelers."""
    from sklearn.model_selection import GroupKFold
    d = add_rfs_cols(primary_of(read_model_input("model_input_pre4.csv")).reset_index(drop=True))
    d["severe"] = ((d.depth >= 0.8) | (d.rb_exit_h2 == 1)).astype(int)
    lab = d.labeler_code.to_numpy()
    splits = [list(GroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED + r).split(d, groups=lab))
              for r in range(CV_REPEATS)]
    rows = []
    for tname, task, kind, pairs in [
            ("depth (all events)", "reg", "mae", [("3. structured", "4. structured + text"), ("2. FDA class only", "3. structured")]),
            ("severe loss", "clf", "brier", [("3. structured", "4. structured + text"), ("2. FDA class only", RFS_NAME)])]:
        dd = d.assign(y=d.depth if task == "reg" else d.severe)
        y = dd.y.to_numpy()
        M = {r: oof(dd, r, task, splits) for r in {x for p in pairs for x in p}}
        for a, b in pairs:
            dl, lo, hi = paired_delta(y, M[a], M[b], lab, kind)
            rows.append(dict(target=tname, comparison=f"{kind.upper()}({a}) - {kind.upper()}({b})", delta=dl,
                             ci_lo=lo, ci_hi=hi, n=len(d), labelers=len(np.unique(lab)),
                             recall_events=d.event_id.nunique()))
        log("robustness done:", tname)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "robustness_firm_cv.csv"), index=False)
    R = ["# pipeline_v3 report: C6 firm-grouped robustness check\n",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')}. Plan: analysis_plan.md, change log C6. Primary cohort "
         f"{len(d)} events, {d.event_id.nunique()} recall events, {len(np.unique(lab))} labelers. {CV_FOLDS}-fold CV grouped "
         f"by labeler, {CV_REPEATS} repeats; 95% CIs resample labelers. delta > 0 means the second model has lower loss.\n",
         md_table(t, "{:.4f}")]
    with open(os.path.join(OUT, "report_robustness.md"), "w") as f:
        f.write("\n".join(R))
    log("written:", os.path.join(OUT, "report_robustness.md"))


# ------------------------------------------------------------------ main
MODEL_COLS = ["event_id", "labeler_code", "labeler", "firm_norm", "product_ndc", "tq", "source", "pre_mean",
              "classification", "firm_exit", "mol_src", "depth", "depth_lb", "fell", "rec_dur", "rec_event",
              "rb_exit_h2", "reason"] + STRUCT + TEXT

def cohorts_of(ev4, ev2):
    base = ev4[ev4.pre_mean >= MIN_BASE]
    prim = base[base.firm_exit == 0]
    top = top_cgmp_labelers(prim)
    return {
        "primary: matched + parsed NDC, baseline >= 100, firm exits excluded": (prim, MIN_BASE, True),
        "sensitivity: matched NDC only": (prim[prim.source == "matched"], MIN_BASE, True),
        "sensitivity: parsed NDC only": (prim[prim.source == "parsed"], MIN_BASE, True),
        "sensitivity: firm exits included": (base, MIN_BASE, True),
        f"sensitivity: excluding top {TOP_FIRMS} CGMP labelers": (prim[~prim.labeler_code.isin(top)], MIN_BASE, False),
        "sensitivity: baseline >= 50": (ev4[(ev4.pre_mean >= 50) & (ev4.firm_exit == 0)], 50, True),
        "sensitivity: baseline >= 200": (ev4[(ev4.pre_mean >= 200) & (ev4.firm_exit == 0)], 200, True),
        "sensitivity: 2-quarter baseline": (ev2[(ev2.pre_mean >= MIN_BASE) & (ev2.firm_exit == 0)], MIN_BASE, True),
    }

def file_info(p):
    s = os.stat(p)
    return dict(path=os.path.relpath(p, os.path.dirname(RAW)), bytes=s.st_size,
                modified=time.strftime("%Y-%m-%d %H:%M", time.localtime(s.st_mtime)))

def stage_data():
    t_start = time.time()
    for need in ["rebate_pq.csv", "rebate_static.csv", "ndc_directory.csv"] + \
                [f"sdud{y}_meta.json" for y in SDUD_YEARS]:
        if not os.path.exists(os.path.join(CACHE, need)):
            fail(f"cache file {need} missing; run the cache steps first (see docstring)")
    grid = load_grid()
    log(f"SDUD grid: {len(grid.products)} products, {tq_str(grid.t0)} to {tq_str(grid.t1)}, "
        f"{grid.supp_share:.1%} of national rows suppressed")
    reb = Rebate()
    rcheck = check_rebate()
    dirx = load_directory()
    mol = Molecules(dirx, reb)
    rec, n_rec = load_recalls(set(grid.idx) | set(dirx.product_ndc) | set(reb.active))
    log(f"recall records with NDCs: matched {n_rec['matched']}, parsed {n_rec['parsed']}, none {n_rec['none']}")
    rep_codes = rep_labeler_codes(reb, dirx)
    market = Market(grid, mol, rep_codes)
    pd.DataFrame(sorted((c, reb.lab_name.get(c, "")) for c in rep_codes), columns=["labeler_code", "labeler"]) \
        .to_csv(os.path.join(OUT, "excluded_labelers.csv"), index=False)

    ev4, flow = build_events(rec, grid, reb, dirx, market, PRE_Q, MIN_PRE)
    ev2, flow2 = build_events(rec, grid, reb, dirx, market, *PRE_SENS)
    prim_tqs = ev4[(ev4.pre_mean >= MIN_BASE) & (ev4.firm_exit == 0)].tq.to_numpy()
    ctrl = build_control(grid, reb, dirx, rec, market, prim_tqs, PRE_Q, MIN_PRE)
    ctrl2 = build_control(grid, reb, dirx, rec, market,
                          ev2[(ev2.pre_mean >= MIN_BASE) & (ev2.firm_exit == 0)].tq.to_numpy(), *PRE_SENS)
    ctrl = ctrl[ctrl.firm_exit == 0]
    ctrl2 = ctrl2[ctrl2.firm_exit == 0]
    ev4.to_csv(os.path.join(OUT, "events_v3.csv"), index=False)
    ev2.to_csv(os.path.join(OUT, "events_v3_pre2.csv"), index=False)
    ctrl.to_csv(os.path.join(OUT, "control_v3.csv"), index=False)
    flow.to_csv(os.path.join(OUT, "flow_pre4.csv"), index=False)
    flow2.to_csv(os.path.join(OUT, "flow_pre2.csv"), index=False)
    ev4[MODEL_COLS].round(4).to_csv(os.path.join(OUT, "model_input_pre4.csv"), index=False)
    ev2[MODEL_COLS].round(4).to_csv(os.path.join(OUT, "model_input_pre2.csv"), index=False)

    cohorts = cohorts_of(ev4, ev2)
    R = ["# pipeline_v3 report: data and descriptives\n",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by pipeline_v3.py. SDUD years {SDUD_YEARS}, national (XX) "
         f"rows only; {grid.supp_share:.1%} of national product-quarter rows contain suppressed cells (counted as 0; "
         f"depth_lb counts each as {SUPP_UB}).\n",
         f"Depth = 1 - min(rx in quarters t+1..t+{H}) / mean rx of quarters t-{PRE_Q}..t-1 (min {MIN_PRE} observed); "
         f"recall quarter t excluded. Recovery threshold {REC_THR:.0%}, follow-up cap {REC_MAX} quarters after the fall. "
         f"Rebate exit by t+k = product absent from the Medicaid Drug Rebate snapshot of quarter t+k and later.\n",
         "Unit of independence: the FDA recall event (event_id). Counts are events (recall x product), recall events "
         "and labelers.\n",
         "\n## Sample flow (4-quarter baseline)\n", md_table(flow),
         "\n## Sample flow (2-quarter baseline sensitivity)\n", md_table(flow2)]
    for name, (d, b, fc) in cohorts.items():
        c = ctrl2 if "2-quarter" in name else ctrl
        R.append(describe(d, c[c.pre_mean >= b], name, reb.lab_name, firm_contrast=fc))
    km = pd.concat([survival_km(d, n) for n, (d, _, _) in cohorts.items()], ignore_index=True)
    km.to_csv(os.path.join(OUT, "recovery_km.csv"), index=False)
    R += ["\n## Recovery among products that fell below 80% (discrete Kaplan-Meier)\n",
          md_table(km[["cohort", "group", "n_fell", "recall_events"] + [f"recovered_by_q{j}" for j in range(1, REC_MAX + 1)]])]
    R.append(qa_section(grid, reb, mol, market, rec, ev4, n_rec, rcheck))
    prim = list(cohorts.values())[0][0]
    figure(prim, ctrl[ctrl.pre_mean >= MIN_BASE], os.path.join(OUT, "event_study.png"))
    with open(os.path.join(OUT, "report_data.md"), "w") as f:
        f.write("\n".join(R))

    inputs = [os.path.join(RAW, "drug-enforcement.json"), os.path.join(RAW, "drug-ndc.json")] + \
             list(sdud_files().values()) + rebate_files()
    manifest = dict(script="pipeline_v3.py", generated=time.strftime("%Y-%m-%d %H:%M"),
                    runtime_seconds=round(time.time() - t_start, 1),
                    settings=dict(SDUD_YEARS=SDUD_YEARS, H=H, PRE_Q=PRE_Q, MIN_PRE=MIN_PRE, MIN_BASE=MIN_BASE,
                                  BASE_SENS=BASE_SENS, PRE_SENS=PRE_SENS, REC_THR=REC_THR, REC_MAX=REC_MAX,
                                  EXIT_H=EXIT_H, EXIT_SHARE=EXIT_SHARE, EXIT_MIN=EXIT_MIN, SUPP_UB=SUPP_UB,
                                  N_BOOT=N_BOOT, SEED=SEED),
                    inputs=[file_info(p) for p in inputs],
                    counts={k: dict(events=len(d), recall_events=int(d.event_id.nunique()),
                                    labelers=int(d.labeler_code.nunique())) for k, (d, _, _) in cohorts.items()},
                    controls=len(ctrl))
    json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
    log("written:", os.path.join(OUT, "report_data.md"))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "data", "causal", "models", "robustness"], default="all")
    ap.add_argument("--cache-year", type=int)
    ap.add_argument("--cache-rebate", action="store_true")
    ap.add_argument("--check-rebate", action="store_true")
    ap.add_argument("--cache-directory", action="store_true")
    ap.add_argument("--years", help="SDUD years, e.g. 2013-2025 (default 2022-2024, the development run)")
    ap.add_argument("--out", help="output folder name under runs/ (default development_2022_2024); the cache stays in cache/")
    a = ap.parse_args()
    global SDUD_YEARS, OUT
    if a.years:
        y0, y1 = (int(x) for x in a.years.split("-"))
        SDUD_YEARS = tuple(range(y0, y1 + 1))
    if a.out:
        OUT = os.path.join(WORK, a.out)
    os.makedirs(CACHE, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    if a.cache_year:
        cache_sdud_year(a.cache_year, sdud_files()[a.cache_year]); log("cached", a.cache_year); return
    if a.cache_rebate:
        cache_rebate(); return
    if a.check_rebate:
        log(json.dumps(check_rebate(), indent=1)); return
    if a.cache_directory:
        cache_directory(); log("directory cached"); return
    if a.stage == "causal":
        stage_causal(); return
    if a.stage == "models":
        stage_models(); return
    if a.stage == "robustness":
        stage_robustness(); return
    if a.stage == "data":
        stage_data(); return
    for y, p in sdud_files().items():
        cache_sdud_year(y, p)
    cache_rebate()
    check_rebate()
    cache_directory()
    stage_data()
    stage_causal()
    stage_models()
    stage_robustness()


if __name__ == "__main__":
    main()
