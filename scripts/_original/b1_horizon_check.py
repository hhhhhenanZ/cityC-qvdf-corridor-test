"""B1 check: does 13:00-23:00 cover the whole PM episode?
For every congested corridor-day and TMC-day of B1, extend the run of hours below v_co
(the run that contains t2) over the full day 00-24 and report the true start and end.
Usage: python b1_horizon_check.py <Dataset dir> <B1 out dir>
"""
import sys, glob
import numpy as np, pandas as pd
DS, OUT = sys.argv[1], sys.argv[2]
tm = pd.read_csv(f"{DS}/07_qvdf_cbi/05_compare/corridors/C2_corridor_tmcs.csv")[["corridor_id", "tmc", "length_mi", "v_f"]]
sp = pd.concat(pd.read_parquet(f, columns=["tmc_code", "date", "hour", "speed"]).query("tmc_code in @s", local_dict={"s": set(tm.tmc)})
               for f in sorted(glob.glob(f"{DS}/03_speed/tmc_hourly/parts/*.parquet")))
sp["date"] = sp.date.astype(str)
piv = sp.pivot_table(index=["tmc_code", "date"], columns="hour", values="speed").reindex(columns=range(24))

def extend(v, vco, t2):
    v = np.round(np.asarray(v, float), 2); vco = round(vco, 2)   # same tie rule as b1_episodes.py
    a = b = t2
    while a - 1 >= 0 and v[a - 1] < vco: a -= 1
    while b + 1 < 24 and v[b + 1] < vco: b += 1
    return a, b + 1

def run(ep, speed_of, label):
    ep = ep[ep.congested].copy()
    r = [extend(speed_of(row), row.v_co, int(row.t2)) for row in ep.itertuples()]
    ep["t0_full"], ep["t3_full"] = [x[0] for x in r], [x[1] for x in r]
    ep["P_full"] = ep.t3_full - ep.t0_full
    key = "corridor_id"
    g = ep.groupby(key)
    s = pd.DataFrame({
        "episodes": g.size(),
        "pct_t0_full_before_13": 100 * g.apply(lambda x: (x.t0_full < 13).mean()),
        "t0_full_p10": g.t0_full.quantile(0.1), "t0_full_median_if_before_13": g.apply(lambda x: x.t0_full[x.t0_full < 13].median()),
        "pct_t0_full_before_10": 100 * g.apply(lambda x: (x.t0_full < 10).mean()),
        "pct_t3_full_after_23": 100 * g.apply(lambda x: (x.t3_full > 23).mean()),
        "P_median_13_23": g.P.median(), "P_median_full": g.P_full.median(),
        "pct_P_full_gt8": 100 * g.apply(lambda x: (x.P_full > 8).mean()),
    }).round(1)
    s.to_csv(f"{OUT}/b1_horizon_check_{label}.csv")
    ep.to_csv(f"{OUT}/b1_{label}_episodes_fullday.csv", index=False)
    return s

# corridor-day: space-mean speed over the full day
x = piv.reset_index().merge(tm, left_on="tmc_code", right_on="tmc")
cs = {}
for (c, d), g in x.groupby(["corridor_id", "date"]):
    L = g.length_mi.values; v = g[list(range(24))].values; ok = ~np.isnan(v)
    cs[(c, d)] = (L[:, None] * ok).sum(0) / np.nansum(L[:, None] / v, 0)
cd = pd.read_csv(f"{OUT}/b1_corridor_day_episodes.csv")
print(run(cd, lambda r: cs[(r.corridor_id, r.date)], "corridor_day").to_string())
td = pd.read_csv(f"{OUT}/b1_tmc_day_episodes.csv")
print(run(td, lambda r: piv.loc[(r.tmc, r.date)].values, "tmc_day").to_string())
