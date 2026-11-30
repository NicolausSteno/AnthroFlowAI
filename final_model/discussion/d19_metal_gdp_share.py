#!/usr/bin/env python3
"""
D19 -- is the expenditure share of metal services small and stable?  Thesis Discussion,
subsec:thdisc_bottleneck (the Baumol-signature sentence), and the order-of-magnitude
argument for nu in Chapter 2 (subsec:ext_sustainable_growth).  Descriptive; no model.

Inputs (in discussion/inputs/; downloaded on first run if absent)
  * USGS Data Series 140 (Kelly & Matos, comps.), copper statistics through 2020 and zinc
    statistics through 2021: 'Unit value ($/t)' (nominal US producer price) and
    'World production' (world mine production, t metal content), kept as usgs_ds140_cu.csv and
    usgs_ds140_zn.csv.  Public domain.
  * World Bank World Development Indicators, world GDP in current US$ (NY.GDP.MKTP.CD) and
    in constant 2015 US$ (NY.GDP.MKTP.KD); their ratio is the implicit US$ GDP deflator.  CC BY 4.0.

What is computed
  share_t = unit value_t x world mine production_t / world nominal GDP_t  (per cent), 1960-2021.
  For copper and zinc and the windows 1960-2020, 1975-2019 and 1981-2019 (the UDE sample):
  mean, min, max and max/min of the share; OLS (HAC, 3 lags) of ln share on a trend alone and on
  a trend plus ln real price (unit value / GDP deflator); trend of ln(mine output / real GDP).
  Under Cobb-Douglas final production with competitive pricing the share equals nu whatever the
  price, so the price coefficient tests the constant-share property at annual frequency (under CES
  it estimates 1 - sigma, a short-run figure that is not a demand estimate, since mine output is
  largely supply-determined).  The Baumol signature is a persistent rise of the share together
  with the relative price, so it is read from the unconditional trend over long windows; the
  trend net of price is the efficiency/intensity drift, not the signature.  Mine output stands in for
  refined metal use; for zinc, ILZSG refined consumption gives shares within 0.003 points.

Run from AnthroFlowAI/final_model:
    python discussion/d19_metal_gdp_share.py [--out discussion/outputs]
Writes d19_metal_gdp_share.csv (annual series) and d19_share_summary.csv.
"""
import argparse, json, os, urllib.request
import numpy as np, pandas as pd, statsmodels.api as sm

HERE = os.path.dirname(os.path.abspath(__file__))
INP = os.path.join(HERE, 'inputs')
USGS = 'https://d9-wret.s3.us-west-2.amazonaws.com/assets/palladium/production/s3fs-public/media/files/'
FILES = {'cu': 'ds140-copper-2020.xlsx', 'zn': 'ds140-zinc-2021.xlsx'}
WB = 'https://api.worldbank.org/v2/country/WLD/indicator/{}?format=json&per_page=200'


def fetch(url, path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as r, open(path, 'wb') as f:
            f.write(r.read())
    return path


def wb_series(ind):
    path = fetch(WB.format(ind), os.path.join(INP, f'wdi_{ind}.json'))
    rows = json.load(open(path))[1]
    return pd.Series({int(d['date']): d['value'] for d in rows}).sort_index().dropna()


def usgs(metal):
    """Unit value and world production from a CSV extract of the DS140 workbook.  The repository
    ignores every .xlsx (.gitignore section 9), so the extract is what is published; it is
    rebuilt from the downloaded workbook when absent."""
    csv = os.path.join(INP, f'usgs_ds140_{metal}.csv')
    if not os.path.exists(csv):
        path = fetch(USGS + FILES[metal], os.path.join(INP, FILES[metal]))
        d = pd.read_excel(path, header=4)
        d = d[pd.to_numeric(d['Year'], errors='coerce').notna()].copy()
        d['Year'] = d['Year'].astype(int)
        d[['Year', 'Unit value ($/t)', 'World production']].to_csv(csv, index=False)
    d = pd.read_csv(csv).set_index('Year')
    return (pd.to_numeric(d['Unit value ($/t)'], errors='coerce'),
            pd.to_numeric(d['World production'], errors='coerce'))


def hac(y, X):
    return sm.OLS(y, sm.add_constant(X)).fit(cov_type='HAC', cov_kwds={'maxlags': 3})


def main(out):
    gdp_cd, gdp_kd = wb_series('NY.GDP.MKTP.CD'), wb_series('NY.GDP.MKTP.KD')
    S = pd.DataFrame(index=range(1960, 2022))
    S['gdp_current_usd'] = gdp_cd.reindex(S.index)
    S['gdp_const2015_usd'] = gdp_kd.reindex(S.index)
    S['deflator_2015eq1'] = S.gdp_current_usd / S.gdp_const2015_usd
    rows = []
    for m in ('cu', 'zn'):
        p, q = usgs(m)
        S[f'{m}_unit_value_usd_t'] = p.reindex(S.index)
        S[f'{m}_world_mine_t'] = q.reindex(S.index)
        S[f'{m}_share_pct'] = S[f'{m}_unit_value_usd_t'] * S[f'{m}_world_mine_t'] / S.gdp_current_usd * 100
        D = S.dropna(subset=[f'{m}_share_pct', 'gdp_current_usd']).copy()
        D['ls'] = np.log(D[f'{m}_share_pct'])
        D['lp'] = np.log(D[f'{m}_unit_value_usd_t'] / D.deflator_2015eq1)
        D['lxy'] = np.log(D[f'{m}_world_mine_t'] / D.gdp_const2015_usd)
        D['t'] = D.index - 1990
        for a, b in ((1960, 2020), (1975, 2019), (1981, 2019)):
            d = D.loc[a:b]
            m1, m2, m3 = hac(d.ls, d[['t']]), hac(d.ls, d[['t', 'lp']]), hac(d.lxy, d[['t']])
            s = d[f'{m}_share_pct']
            rows.append(dict(metal=m, start=a, end=b, share_mean_pct=s.mean(), share_min_pct=s.min(),
                             year_min=s.idxmin(), share_max_pct=s.max(), year_max=s.idxmax(),
                             max_over_min=s.max() / s.min(),
                             trend_only=m1.params.t, trend_only_se=m1.bse.t,
                             trend_net_of_price=m2.params.t, trend_net_of_price_se=m2.bse.t,
                             price_coef=m2.params.lp, price_coef_se=m2.bse.lp, r2_with_price=m2.rsquared,
                             corr_ln_share_ln_price=np.corrcoef(d.ls, d.lp)[0, 1],
                             intensity_trend=m3.params.t, intensity_trend_se=m3.bse.t))
    os.makedirs(out, exist_ok=True)
    S.to_csv(os.path.join(out, 'd19_metal_gdp_share.csv'), index_label='year')
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(out, 'd19_share_summary.csv'), index=False, float_format='%.6g')
    with pd.option_context('display.width', 200, 'display.max_columns', 30):
        print(R.round(4).to_string(index=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(HERE, 'outputs'))
    main(ap.parse_args().out)
