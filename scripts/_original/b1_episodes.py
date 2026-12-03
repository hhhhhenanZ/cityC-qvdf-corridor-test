"""B1: congestion episodes on 13:00-23:00, City C freeway corridors, 247 weekdays of 2023.

Rule (QVDF_METHOD_RULES M4 + B5 decision):
  v_co = 0.60 v_f (v_f = TMC value in C2_corridor_tmcs.csv).
  Congested day: lowest hourly speed in 13-23 below v_co.
  t2 = hour of lowest speed; episode = run of hours below v_co that contains t2,
  joining runs separated by a gap <= 0.5 h (B5 rule; on hourly data no gap is that short,
  so the rule equals the plain run).
  Hours are hour-beginning: t0 = first congested hour, t3 = last congested hour + 1, P = t3 - t0.
  Episodes with P > 8 h are flagged and dropped.
  Speeds and v_co are rounded to 0.01 mi/h before comparing (same tie rule in all B1 scripts).
Levels: TMC-day (each corridor TMC) and corridor-day (space-mean corridor speed,
v = sum L / sum(L / v_i), same for v_f).
Truncation flags use the full-day data: starts_at_13 with hour 12 also below v_co means the
episode began before 13:00; ends_at_23 with hour 23 below v_co means it continued past 23:00.

Usage: python b1_episodes.py <Dataset dir> <out dir> [v_co/v_f, default 0.60]
"""
import sys, glob, os
import numpy as np, pandas as pd

DS, OUT = sys.argv[1], sys.argv[2]
R_ARG = float(sys.argv[3]) if len(sys.argv) > 3 else 0.60
os.makedirs(OUT, exist_ok=True)
H0, H1, PMAX, GAP = 13, 23, 8, 0.5
R = R_ARG   # v_co / v_f: 0.60 main (M3.2); 0.70 sensitivity (Nov 22)

tm = pd.read_csv(f"{DS}/07_qvdf_cbi/05_compare/corridors/C2_corridor_tmcs.csv")
tm = tm[["corridor_id", "seq", "tmc", "length_mi", "link_type", "v_f"]]
days = pd.read_csv(f"{DS}/07_qvdf_cbi/01_input/day_lists/day_list.csv")
days = set(days.loc[days.kept, "date_iso"])
dc = pd.read_csv(f"{DS}/05_weather/date_class/date_class.csv")[["date", "pm_class"]]

parts = []
for f in sorted(glob.glob(f"{DS}/03_speed/tmc_hourly/parts/*.parquet")):
    d = pd.read_parquet(f, columns=["tmc_code", "date", "hour", "speed"])
    d = d[d.tmc_code.isin(tm.tmc) & d.hour.between(H0 - 1, H1)]
    parts.append(d)
sp = pd.concat(parts)
sp["date"] = sp.date.astype(str)
sp = sp[sp.date.isin(days)]
print("days", sp.date.nunique(), "tmcs", sp.tmc_code.nunique(), "rows", len(sp))


def episode(v, vco):
    """v: speeds for hours 12..23 (index 0 = hour 12). Returns dict or None."""
    v = np.round(v, 2); vco = round(vco, 2)   # same tie rule in b1_horizon_check.py
    w = v[1:]                      # hours 13..23 (11 hours, last is 23:00-24:00)
    w = w[: H1 - H0]               # 13..22 -> horizon 13:00-23:00
    if np.all(np.isnan(w)) or np.nanmin(w) >= vco:
        return None
    i2 = int(np.nanargmin(w))
    below = w < vco
    a = b = i2
    while True:                    # extend, bridging gaps <= GAP h (none at 1-h resolution)
        moved = False
        if a - 1 >= 0 and below[a - 1]:
            a -= 1; moved = True
        if b + 1 < len(w) and below[b + 1]:
            b += 1; moved = True
        if not moved:
            break
    t0, t3 = H0 + a, H0 + b + 1
    return dict(t0=t0, t2=H0 + i2, t3=t3, P=t3 - t0, v_t2=float(w[i2]),
                starts_at_13=a == 0, before_13=bool(a == 0 and v[0] < vco),
                ends_at_23=b == len(w) - 1, after_23=bool(b == len(w) - 1 and v[-1] < vco))


hours = list(range(H0 - 1, H1 + 1))
piv = sp.pivot_table(index=["tmc_code", "date"], columns="hour", values="speed").reindex(columns=hours)

# TMC-day
rows = []
vf = tm.drop_duplicates("tmc").set_index("tmc").v_f
for (t, d), v in piv.iterrows():
    vco = R * vf[t]
    e = episode(v.values.astype(float), vco)
    r = dict(tmc=t, date=d, v_f=vf[t], v_co=vco, congested=e is not None)
    if e: r.update(e)
    rows.append(r)
td = pd.DataFrame(rows).merge(tm[["corridor_id", "seq", "tmc", "length_mi"]], on="tmc")
td = td.merge(dc, on="date", how="left")
td["drop_gt8h"] = td.P > PMAX
td.to_csv(f"{OUT}/b1_tmc_day_episodes.csv", index=False)

# corridor-day (space-mean speed)
x = piv.reset_index().merge(tm[["corridor_id", "tmc", "length_mi", "v_f"]], left_on="tmc_code", right_on="tmc")
crow = []
for (c, d), g in x.groupby(["corridor_id", "date"]):
    L = g.length_mi.values
    tt = (L[:, None] / g[hours].values)               # hours per TMC
    ok = ~np.isnan(tt)
    cov = (L[:, None] * ok).sum(0) / L.sum()
    vc = np.where(cov >= 0.8, (L[:, None] * ok).sum(0) / np.nansum(tt, 0), np.nan)
    vfc = L.sum() / (L / g.v_f.values).sum()
    e = episode(vc, R * vfc)
    r = dict(corridor_id=c, date=d, v_f=vfc, v_co=R * vfc, min_coverage=float(cov.min()), congested=e is not None)
    if e: r.update(e)
    crow.append(r)
cd = pd.DataFrame(crow).merge(dc, on="date", how="left")
cd["drop_gt8h"] = cd.P > PMAX
cd.to_csv(f"{OUT}/b1_corridor_day_episodes.csv", index=False)


def summ(df, key):
    g = df.groupby(key)
    s = g.agg(days=("date", "size"), congested=("congested", "sum"))
    e = df[df.congested & ~df.drop_gt8h.fillna(False)]
    ge = e.groupby(key)
    s["dropped_gt8h"] = g.drop_gt8h.sum()
    for q, nm in [(0.1, "p10"), (0.5, "median"), (0.9, "p90")]:
        s[f"P_{nm}_h"] = ge.P.quantile(q)
    s["P_mean_h"] = ge.P.mean()
    s["t0_median"] = ge.t0.median(); s["t2_median"] = ge.t2.median(); s["t3_median"] = ge.t3.median()
    s["pct_starts_at_13"] = 100 * ge.starts_at_13.mean()
    s["pct_began_before_13"] = 100 * ge.before_13.mean()
    s["pct_ends_at_23"] = 100 * ge.ends_at_23.mean()
    s["pct_continued_after_23"] = 100 * ge.after_23.mean()
    s["pct_outside_14_20"] = 100 * ((e.t0 < 14) | (e.t3 > 20)).groupby(e[key]).mean()
    return s.round(2)

summ(cd, "corridor_id").to_csv(f"{OUT}/b1_corridor_summary.csv")
summ(td, "corridor_id").to_csv(f"{OUT}/b1_tmc_day_summary_by_corridor.csv")
print(summ(cd, "corridor_id").to_string())
