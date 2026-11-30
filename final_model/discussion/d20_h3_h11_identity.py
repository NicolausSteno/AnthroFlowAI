"""D20: how much of the H3 and H11 responses (Discussion, Section 6.1) is throughput accounting.

Throughput s = refined consumption + direct reuse, recovered metal R = Waelz recycling + direct reuse,
chi = R/s, P = s - R.  Exactly, d ln s = d ln P + d chi/(1 - chi).  H3 regresses the driver responses of
d ln s on d chi through the origin (13 level perturbations, per seed); H11 regresses d ln s on d rho over all
26 perturbations, with rho = R/G and G = end of life + new scrap, d ln s = dP/s + (G/s) d rho + (rho/s) dG.
Reads the published WP-9 Jacobians analysis/wp9/ch1_seed*.npz.  Run from final_model/:
    python discussion/d20_h3_h11_identity.py [--out discussion/outputs]
"""
import argparse, glob, os
import numpy as np, pandas as pd

FN = ["concentrate_production", "concentrate_consumption", "refined_consumption", "waelz_input",
      "direct_reuse_recycling", "end_of_life", "primary_refining", "refinery_losses", "waelz_recycling",
      "waelz_losses", "total_products_into_use", "dissipative_use", "inuse_inflow", "first_use_new_scrap",
      "first_use_losses", "end_use_new_scrap", "end_use_losses", "old_scrap_recovery", "end_of_life_losses"]
IX = {n: i for i, n in enumerate(FN)}   # zinc_colloc_v5.FLOW_NAMES order


def ols0(x, y):
    b = (x @ y) / (x @ x); return b, 1 - np.sum((y - b * x) ** 2) / np.sum(y ** 2)


ap = argparse.ArgumentParser(); ap.add_argument("--out", default="discussion/outputs"); OUT = ap.parse_args().out
rows = []
for f in sorted(glob.glob("analysis/wp9/ch1_seed*.npz")):
    z = np.load(f, allow_pickle=True); F, dF, nD = z["F"], z["dF"], int(z["n_drivers"])
    g = lambda n: F[:, IX[n]]; dg = lambda n: dF[:, IX[n], :]
    s = g("refined_consumption") + g("direct_reuse_recycling"); ds = dg("refined_consumption") + dg("direct_reuse_recycling")
    R = g("waelz_recycling") + g("direct_reuse_recycling"); dR = dg("waelz_recycling") + dg("direct_reuse_recycling")
    G = g("end_of_life") + g("first_use_new_scrap") + g("end_use_new_scrap")
    dG = dg("end_of_life") + dg("first_use_new_scrap") + dg("end_use_new_scrap")
    chi = R / s; dchi = (dR * s[:, None] - R[:, None] * ds) / s[:, None] ** 2
    P, dP = s - R, ds - dR
    rho = R / G; drho = (dR * G[:, None] - R[:, None] * dG) / G[:, None] ** 2
    J = range(nD)   # level perturbations
    x = np.array([dchi[:, j].mean() for j in J]); y = np.array([(ds[:, j] / s).mean() for j in J])
    yid = np.array([(dchi[:, j] / (1 - chi)).mean() for j in J]); yP = np.array([(dP[:, j] / P).mean() for j in J])
    b, r2 = ols0(x, y); bi, r2i = ols0(x, yid); bp, _ = ols0(x, yP)
    xr = drho.mean(0); yr = (ds / s[:, None]).mean(0)
    sl = lambda yy: np.polyfit(xr, yy, 1)[0]
    rows.append(dict(seed=int(f.split("seed")[-1][:-4]), h3_slope=b, h3_r2=r2, h3_identity_slope=bi,
                     h3_identity_r2=r2i, h3_primary_slope=bp, h3_primary_var_share=np.sum(yP ** 2) / np.sum(y ** 2),
                     h11_slope=sl(yr), h11_accounting_Gs=sl(((G / s)[:, None] * drho).mean(0)),
                     h11_scrap_generation=sl(((rho / s)[:, None] * dG).mean(0)), h11_primary=sl((dP / s[:, None]).mean(0))))
t = pd.DataFrame(rows).sort_values("seed")
os.makedirs(OUT, exist_ok=True); t.to_csv(os.path.join(OUT, "d20_h3_h11_identity.csv"), index=False)
print(t.median().round(4).to_string())
