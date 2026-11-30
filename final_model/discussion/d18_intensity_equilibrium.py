#!/usr/bin/env python3
"""
D18 -- what kind of equilibrium can zinc intensity of use reach?  Thesis Discussion,
subsec:thdisc_growth_tests, H7 paragraph (the passage after bleischwitz2018).  Analytic; no refits.

Inputs
  * the 35 anchor_v4 UDE trajectories cached by WP-9 (analysis/wp9/ch1_seed*.npz), mapped to
    the macro chapter's (s, u, ...) by zinc_ch1_lab.ch1_params_from_traj -- the WP-9 mapping;
  * world GDP and population, the UDE's own exogenous drivers (zinc_ch1_lab.driver_series);
  * D14's over-fullness of u/s against B_U (discussion/outputs/d14_feasibility.csv), so D14
    must have run first.

What is computed (per seed; median and IQR over seeds; trend = OLS slope of ln, 1981-2019 as D14/H8)
  A. Decomposition of the intensity-of-use drift, d ln(u/Y) = d ln(s/Y) + d ln(u/s): the
     throughput-intensity part (persistent on the vartheta<1 balanced path) and the
     stock-to-throughput part (zero on any balanced path, hence transitional).
  B. In-use stock level (Mt) and per head (kg/cap) in 1981 and 2019; growth of the stock per
     head and of throughput per head.
  C. Horizons by linear extrapolation of the median trends (lower bounds, not forecasts):
     years for the u/s trend to absorb the D14 over-fullness (u/s / B_U at g_s obs and at
     g_I obs), and years for the stock per head to reach 34 kg/cap (watari2020a, 2 C target
     for 2100) and 80, 100, 200 kg/cap (gerst2008, more-developed-country range 80-200).
  The stock level is a model state fixed by the 1980 initial condition, not an observation.

Run from AnthroFlowAI/final_model (needs analysis/wp9/ch1_seed*.npz from run_wp9.py and the
observed record for the GDP and population drivers):
    PYTHONDONTWRITEBYTECODE=1 python discussion/d18_intensity_equilibrium.py [--out discussion/outputs]
Writes d18_intensity_equilibrium.csv and d18_per_seed.csv.
"""
import argparse, math, os, sys

_FM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DEFAULT = os.path.join(_FM, 'discussion', 'outputs')
import numpy as np, pandas as pd

sys.path.insert(0, os.getcwd())
import zinc_ch1_lab as CH1                     # noqa: E402
from run_wp9 import trend_slope_weights        # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--out', default=OUT_DEFAULT)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

TARGETS_KG = (34.0, 80.0, 100.0, 200.0)       # watari2020a; gerst2008 MDC range

# ---------------------------------------------------------------- data
cfg = CH1.load_anchor_config()
_fit, ctx = CH1.build_context(cfg)
seeds = CH1.seed_list()
z0 = np.load(os.path.join('analysis', 'wp9', f'ch1_seed{seeds[0]}.npz'), allow_pickle=True)
years = z0['years'][1:]                                   # WP-9 H8 alignment, 1981-2019
tg, G = CH1.driver_series(ctx, CH1.GDP_DRIVER)
tp, L = CH1.driver_series(ctx, CH1.POPULATION_DRIVER)
Y = np.interp(years, tg, G); N = np.interp(years, tp, L)
w = trend_slope_weights(years)
slope = lambda v: float(np.sum(w * np.log(v)))           # OLS trend of ln v, per yr

# ---------------------------------------------------------------- per seed
rows = []
for s in seeds:
    z = np.load(os.path.join('analysis', 'wp9', f'ch1_seed{s}.npz'), allow_pickle=True)
    par = CH1.ch1_params_from_traj(z['S'], z['F'])
    u, th = par['inuse'], par['throughput']               # kt and kt/yr
    rows.append(dict(seed=s,
                     u_1981_Mt=u[0] / 1e3, u_2019_Mt=u[-1] / 1e3,
                     u_pc_1981_kg=u[0] / N[0] * 1e6, u_pc_2019_kg=u[-1] / N[-1] * 1e6,
                     g_Y=slope(Y), n=slope(N), g_u=slope(u), g_s=slope(th),
                     dln_uY=slope(u / Y), dln_sY=slope(th / Y), dln_us=slope(u / th),
                     g_u_pc=slope(u / N), g_s_pc=slope(th / N)))
P = pd.DataFrame(rows)
P.to_csv(os.path.join(args.out, 'd18_per_seed.csv'), index=False)
V = P.drop(columns='seed')
T = pd.DataFrame(dict(median=V.median(), q1=V.quantile(.25), q3=V.quantile(.75)))
T.index.name = 'quantity'
med = T['median']
assert abs(med['dln_uY'] - (med['dln_sY'] + med['dln_us'])) < 5e-4   # medians of an identity

# ---------------------------------------------------------------- horizons (linear extrapolation)
F = pd.read_csv(os.path.join(args.out, 'd14_feasibility.csv')).set_index('quantity')
for key, lab in [('saturation u/s / B_U(g_s obs), n obs', 'g_s obs'),
                 ('saturation u/s / B_U(g_I obs), n obs', 'g_I obs')]:
    r = float(F.loc[key, 'median'])
    T.loc[f'u/s over-full vs B_U({lab})', 'median'] = r
    T.loc[f'years for u/s trend to absorb over-fullness vs B_U({lab})', 'median'] = math.log(r) / -med['dln_us']
for tgt in TARGETS_KG:
    T.loc[f'years from 2019 to {tgt:g} kg/cap at observed per-capita stock growth', 'median'] = \
        math.log(tgt / med['u_pc_2019_kg']) / med['g_u_pc']

T.to_csv(os.path.join(args.out, 'd18_intensity_equilibrium.csv'))
pd.set_option('display.width', 200)
print(T.round(5).to_string())
