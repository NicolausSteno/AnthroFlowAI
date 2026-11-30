"""Random walk with drift benchmark for the Chapter 5 held-out window (tab:ch4_accuracy, Drift column).

Scored exactly like the chapter's persistence and AR rivals: relative RMSE in per cent, denominator mean |obs|.
  stocks: launched from the observed 2006 value, scored 2007-2019, drift = mean log growth 1980-2006
  flows : launched from the observed 2007 value, scored 2008-2019, drift = mean log growth 1980-2007
The persistence and AR-only columns are recomputed as checks (they must match the thesis table).
Run from final_model/:  python reproducibility/ch5_drift_benchmark.py [--out DIR]
"""
import argparse, os
import numpy as np, pandas as pd

STOCKS = {"Concentrate": "Concentrate Stock", "Refined": "Refined Stock",
          "In-Use": "In-Use Stock", "Scrap": "Scrap Stock"}
FLOWS = {"concentrate_consumption": "Concentrate consumption",
         "refined_consumption": "Refined zinc consumption (ILZSG)",
         "waelz_input": "Waelz process input", "direct_reuse_recycling": "Direct reuse recycling",
         "end_of_life": "End of life", "old_scrap_recovery": "Old scrap (i.e. separated EoL scrap)",
         "waelz_recycling": "Waelz process recycling", "waelz_losses": "Waelz losses",
         "primary_refining": "Primary Refining", "refinery_losses": "Refinery losses",
         "total_products_into_use": "Total products into use",
         "inuse_inflow": "Non-dissipative products into use", "dissipative_use": "Dissipative use",
         "first_use_new_scrap": "New scrap (first use)", "first_use_losses": "First use manufacturing losses",
         "end_use_new_scrap": "New scrap (end use)", "end_use_losses": "End use manufacturing losses"}


def rel_rmse(p, o):
    p, o = np.asarray(p, float), np.asarray(o, float)
    return 100.0 * np.sqrt(np.mean((p - o) ** 2)) / np.mean(np.abs(o))


def score(years, x, launch, first, last, d0):
    i0, ia = np.where(years == launch)[0][0], np.where(years == d0)[0][0]
    sel = (years >= first) & (years <= last); h = years[sel] - launch; o = x[sel]
    g_lin = (x[i0] - x[ia]) / (launch - d0); g_log = np.log(x[i0] / x[ia]) / (launch - d0)
    return {"persistence": rel_rmse(np.full(sel.sum(), x[i0]), o),
            "drift_linear": rel_rmse(x[i0] + g_lin * h, o),
            "drift_log": rel_rmse(x[i0] * np.exp(g_log * h), o)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--xlsx", default="zinc_dataset.xlsx")
    ap.add_argument("--ar", default="analysis/wp1f_ar_orders.csv"); ap.add_argument("--out", default="analysis")
    a = ap.parse_args()
    st = pd.read_excel(a.xlsx, "Stocks"); fl = pd.read_excel(a.xlsx, "Flows")
    rows = []
    for k, c in STOCKS.items():
        r = score(st.Year.values, st[c].values.astype(float), 2006, 2007, 2019, 1980)
        r["drift_log_2001_2006"] = score(st.Year.values, st[c].values.astype(float), 2006, 2007, 2019, 2001)["drift_log"]
        rows.append(dict(block="stock", series=k, **r))
    ar = pd.read_csv(a.ar); ar = ar[ar.spec == "AR-only"].set_index("flow").test_relRMSE
    for k, c in FLOWS.items():
        r = score(fl.Year.values, fl[c].values.astype(float), 2007, 2008, 2019, 1980)
        rows.append(dict(block="flow", series=k, ar_only=ar.get(k, np.nan), **r))
    t = pd.DataFrame(rows)
    fam = []
    for lab, m in (("all seventeen flows", t.block.eq("flow")),
                   ("excluding the Waelz route", t.block.eq("flow") & ~t.series.str.contains("waelz")),
                   ("Waelz route only", t.block.eq("flow") & t.series.str.contains("waelz")),
                   ("four-stock mean", t.block.eq("stock")),
                   ("four-stock mean excluding Scrap", t.block.eq("stock") & t.series.ne("Scrap"))):
        fam.append(dict(block="family", series=lab, **t.loc[m].mean(numeric_only=True).to_dict()))
    t = pd.concat([t, pd.DataFrame(fam)], ignore_index=True)
    os.makedirs(a.out, exist_ok=True); path = os.path.join(a.out, "ch5_drift_benchmark.csv")
    t.round(4).to_csv(path, index=False); print(t.round(2).to_string(index=False)); print("wrote", path)


if __name__ == "__main__":
    main()
