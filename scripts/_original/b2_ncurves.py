"""B2: D from the cumulative departure and arrival curves on the B1 fit days, City C, hourly probe 2023.

Inputs
  B1 fit days: b1_tmc_day_episodes_fullday.csv (fit_day & count_once) and b1_corridor_day_episodes_fullday.csv (fit_day),
  t0, t2, t3, P taken from B1 (hour-beginning, 13:00-23:00 horizon).
  Hourly TMC speeds: Dataset/03_speed/tmc_hourly/parts (hours 12-23 read; 12 and 23 only for the edge speeds).
  TMC inventory: 07_qvdf_cbi/05_compare/corridors/C2_corridor_tmcs.csv (length_mi, lanes, C = 0.78 C_MPOC per lane, v_f).

Scenarios
  vco060_r060  cutoff v_co = 0.60 v_f, S3 r = 0.60 (QVDF_METHOD_RULES M3.2, M4.1)           B1 outputs/
  vco070_r060  cutoff v_co = 0.70 v_f, S3 r = 0.60 kept (only the cutoff moves)               B1 outputs_vco070/
  vco070_r070  cutoff v_co = 0.70 v_f, S3 r = 0.70 (v_c = v_co, m = 2 ln2 / ln(1/r) = 3.89)   B1 outputs_vco070/

Method (per lane)
  q(h)  = S3 flow per lane from the hourly speed (M3.4: speed rounded to 0.01, clipped to [1, 0.99 v_f];
          v_c = r v_f, k_c = C / v_c, m = 2 ln2 / ln(1/r)); hour h covers [h, h+1).
  G(t)  = cumulative departures per lane at the hour edges, G(12:00) = 0.
  W(t)  = max(L / v - L / v_co, 0): extra travel time (h) over the TMC (corridor) above the travel time at the cutoff
          speed (the I-10 code, b5_episode_rule_qdf_period.py / ncurve_corridors.py). Hourly W belongs to the hour midpoint;
          at the edges t0 and t3, W uses the edge speed = mean of the two adjacent hourly speeds.
  A(t)  = G(t) + mu W(t) on the half-hour grid (edges and midpoints; G linear between edges).
  D     = G(t3) - G(t0) (whole episode); mu = D / P; D/C; mu/C; Q_max = mu x max hourly W in the episode.
  Corridor-day: q = length-weighted mean of the TMC flows per lane (TMCs with a speed that hour), C = length-weighted mean
          C per lane; W from the space-mean corridor speed (B1): L/v = (L / L_cov) sum L_i / v_i, L/v_co = sum L_i / v_co,i.
  QDF period 14:00-20:00 (H = 6): V = G(20) - G(14); V_ph = highest clock-hour flow in 14-20; PLF1 = (V/H) / V_ph;
  D_in = flow of the episode hours inside 14-20; QDF_whole = D / V (may exceed 1); QDF_in = D_in / V (<= 1).

Checks per episode
  identity  |D - mu P| <= 1e-9 D
  speeds    every episode hour below v_co, the hours t0-1 and t3 not below v_co (B1 tie rule, 0.01 mi/h)
  closure   A - G = mu W at t0 and at t3; pass if mu W(edge) <= 0.10 Q_max at both edges (closure ratio);
            D_A = A(t3) - A(t0) is also written, with (D_A - D) / D
  ranges    PLF1 in [1/6, 1]; QDF_in <= 1; mu/C <= 1

All-lane columns (Nov 24; as in the I-10 reference code ncurve_corridors.py: q = hourly volume per lane x lanes,
G = cumsum(q dt), D = G(t3) - G(t0), C = capacity per lane x lanes)
  The per-lane columns above are kept unchanged (downstream scripts read them). Added:
  lanes, D_veh, D_in_veh, V_veh (veh, all lanes), V_ph_vph, mu_vph, C_vph (veh/h, all lanes), Q_max_veh (veh, all lanes).
  TMC-day: per-lane value x lanes of the TMC (inventory column lanes in C2_corridor_tmcs.csv).
  Corridor-day: the corridor per-lane values are length-weighted means over the corridor TMCs; they are multiplied by the
          length-weighted mean number of lanes of the same TMCs, sum(L_i lanes_i) / sum(L_i), so D/C and mu/C stay identical.
  C_vph is an hourly capacity (0.78 x MPO C @emcap per lane x lanes), not a period capacity. Ratios are unchanged.
  0.78 is the capacity ratio measured on City C freeway detectors (2009 detector study); MPO C's own BPR-type functions use 0.75
  (period capacity ul2 = 0.75 x @emcap x lanes x hours), 4 % lower.

Usage: python b2_ncurves.py <Dataset dir> <B1 dir> <out dir>
"""
import os as _os_fitset
# Fit-day set (decision 27, Nov 25). NC_FITSET unset = old rule (whole episode in 13-23 h, P <= 8 h; outputs/);
# NC_FITSET=P6 = whole episode in 13-23 h and 1 <= P <= 6 h (outputs_P6/). Other values write outputs_<value>/.
SFX = ("_" + _os_fitset.environ["NC_FITSET"]) if _os_fitset.environ.get("NC_FITSET") else ""
import sys, glob, os
import numpy as np, pandas as pd

DS, B1, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
HRS = list(range(12, 24))          # index k = hour - 12
QA, QB, H = 14, 20, 6
CLIP, VMIN, TOL = 0.99, 1.0, 0.10
SCEN = [("vco060_r060", 0.60, 0.60, "outputs" + SFX), ("vco070_r060", 0.70, 0.60, "outputs_vco070" + SFX),
        ("vco070_r070", 0.70, 0.70, "outputs_vco070" + SFX)]

tm = pd.read_csv(f"{DS}/07_qvdf_cbi/05_compare/corridors/C2_corridor_tmcs.csv")
tm = tm[["corridor_id", "seq", "tmc", "length_mi", "lanes", "C", "v_f", "link_type", "count_once"]]
days = pd.read_csv(f"{DS}/07_qvdf_cbi/01_input/day_lists/day_list.csv")
days = set(days.loc[days.kept, "date_iso"])

parts = []
for f in sorted(glob.glob(f"{DS}/03_speed/tmc_hourly/parts/*.parquet")):
    d = pd.read_parquet(f, columns=["tmc_code", "date", "hour", "speed"])
    d = d[d.tmc_code.isin(tm.tmc) & d.hour.between(12, 23)]
    d["date"] = d.date.astype(str)
    parts.append(d[d.date.isin(days)])
sp = pd.concat(parts)
del parts
piv = sp.pivot_table(index=["tmc_code", "date"], columns="hour", values="speed").reindex(columns=HRS)
piv = piv.astype(float).round(2)        # float32 speeds -> float64 first, then the B1 tie rule (0.01 mi/h)
del sp
print("speed rows", len(piv), flush=True)


def s3_flow(v, vf, C, r):
    m = 2 * np.log(2) / np.log(1 / r)
    kc = C / (r * vf)
    v = np.clip(v, VMIN, CLIP * vf)
    return v * kc * np.power(np.maximum(np.power(vf / v, m / 2) - 1, 0), 1 / m)


def ncurve_rows(keys, V, Q, TT, TTco, C, t0, t2, t3):
    """V speeds, Q flows per lane, TT travel time L/v (h), TTco = L/v_co (h, per row); arrays [N, 12]."""
    N = len(t0); i0 = (t0 - 12).astype(int); i3 = (t3 - 12).astype(int); P = (t3 - t0).astype(float)
    W = np.maximum(TT - TTco[:, None], 0)
    k = np.arange(12)[None, :]
    inep = (k >= i0[:, None]) & (k < i3[:, None])
    inq = (k >= QA - 12) & (k < QB - 12)
    D = np.where(inep, Q, 0).sum(1)
    ep_nan = (np.isnan(Q) & inep).any(1)
    mu = D / P
    Wmax = np.where(inep, W, 0).max(1)
    Qmax = mu * Wmax
    r = np.arange(N)
    tt_e0 = 2 * TT[r, i0 - 1] * TT[r, i0] / (TT[r, i0 - 1] + TT[r, i0])   # L / mean(v) at the edge t0
    tt_e3 = 2 * TT[r, i3 - 1] * TT[r, i3] / (TT[r, i3 - 1] + TT[r, i3])
    W0 = np.maximum(tt_e0 - TTco, 0); W3 = np.maximum(tt_e3 - TTco, 0)
    cl0 = np.where(Qmax > 0, mu * W0 / Qmax, np.nan); cl3 = np.where(Qmax > 0, mu * W3 / Qmax, np.nan)
    D_A = D + mu * (W3 - W0)
    Vq = Q[:, QA - 12:QB - 12]
    V = Vq.sum(1); Vph = Vq.max(1)
    Din = np.where(inep & inq, Q, 0).sum(1)
    Pin = (inep & inq).sum(1)
    out = keys.copy()
    out = out.assign(t0=t0, t2=t2, t3=t3, P_h=P, P_in_14_20_h=Pin, outside_14_20=(t0 < QA) | (t3 > QB), C=C,
                     D=D, mu=mu, D_over_C=D / C, mu_over_C=mu / C, W_max_min=60 * Wmax, Q_max=Qmax,
                     D_minus_muP=D - mu * P, W_t0_min=60 * W0, W_t3_min=60 * W3, closure_t0=cl0, closure_t3=cl3,
                     D_A=D_A, D_A_rel_diff=(D_A - D) / D,
                     V_14_20=V, V_ph=Vph, PLF1=(V / H) / Vph, D_in_14_20=Din,
                     QDF_whole=D / V, QDF_in=Din / V, missing_flow_episode=ep_nan,
                     missing_flow_14_20=np.isnan(Vq).any(1))
    out["check_identity"] = np.abs(out.D_minus_muP) <= 1e-9 * out.D
    out["check_closure"] = (out.closure_t0 <= TOL) & (out.closure_t3 <= TOL)
    out["closure_nan"] = out.closure_t0.isna() | out.closure_t3.isna()
    out["check_PLF1_range"] = out.PLF1.between(1 / H - 1e-12, 1 + 1e-12) | out.missing_flow_14_20   # missing: counted apart
    out["check_QDF_in_le1"] = (out.QDF_in <= 1 + 1e-12) | out.missing_flow_14_20
    out["check_mu_le_C"] = out.mu_over_C <= 1 + 1e-12
    return out, inep


def add_all_lane(out):
    """All-lane columns = per-lane column x lanes (column 'lanes' must be set). Per-lane columns are not changed."""
    n = out["lanes"].values
    for new, old in [("D_veh", "D"), ("D_in_veh", "D_in_14_20"), ("V_veh", "V_14_20"), ("V_ph_vph", "V_ph"),
                     ("mu_vph", "mu"), ("C_vph", "C"), ("Q_max_veh", "Q_max")]:
        out[new] = out[old].values * n
    return out


def speed_check(Vs, vco, t0, t3, inep):
    vr = np.round(vco, 2)[:, None]
    k = np.arange(12)[None, :]
    i0 = (t0 - 12).astype(int)[:, None]; i3 = (t3 - 12).astype(int)[:, None]
    below_ok = np.where(inep, Vs < vr, True).all(1)
    edge = (k == i0 - 1) | (k == i3)
    edge_ok = np.where(edge, ~(Vs < vr), True).all(1)   # NaN counts as not below
    return below_ok & edge_ok


allchk = []
for name, R, r, b1d in SCEN:
    # ---------- TMC-day ----------
    e = pd.read_csv(f"{B1}/{b1d}/b1_tmc_day_episodes_fullday.csv")
    e = e[e.fit_day & e.count_once][["tmc", "date", "corridor_id", "seq", "length_mi", "v_f", "v_co", "t0", "t2", "t3",
                                       "v_t2", "pm_class"]].reset_index(drop=True)
    inv = tm.drop_duplicates("tmc").set_index("tmc")
    idx = pd.MultiIndex.from_arrays([e.tmc, e.date])
    Vs = piv.reindex(idx).values.astype(float)
    vf = inv.loc[e.tmc, "v_f"].values; C = inv.loc[e.tmc, "C"].values; L = e.length_mi.values
    vco = R * vf
    Q = s3_flow(Vs, vf[:, None], C[:, None], r)
    TT = L[:, None] / Vs
    out, inep = ncurve_rows(e[["corridor_id", "seq", "tmc", "date", "pm_class", "length_mi", "v_f", "v_co", "v_t2"]],
                            Vs, Q, TT, L / vco, C, e.t0.values, e.t2.values, e.t3.values)
    out.insert(0, "scenario", name); out["lanes"] = inv.loc[e.tmc, "lanes"].values
    out["check_speeds"] = speed_check(Vs, vco, e.t0.values, e.t3.values, inep)
    out = add_all_lane(out)
    out.round(6).to_csv(f"{OUT}/b2_tmc_day_ncurves_{name}.csv", index=False)
    tmc_out = out
    # ---------- corridor-day ----------
    c = pd.read_csv(f"{B1}/{b1d}/b1_corridor_day_episodes_fullday.csv")
    c = c[c.fit_day][["corridor_id", "date", "v_f", "v_co", "t0", "t2", "t3", "v_t2", "pm_class", "min_coverage"]]
    c = c.reset_index(drop=True)
    rows_V, rows_Q, rows_TT, TTco, Cc, Lc, Nc = [], [], [], [], [], [], []
    for cid, g in tm.groupby("corridor_id"):
        cd = c[c.corridor_id == cid]
        if cd.empty:
            continue
        idx = pd.MultiIndex.from_product([g.tmc, cd.date])
        S = piv.reindex(idx).values.astype(float).reshape(len(g), len(cd), 12)   # [tmc, day, hour]
        Lg = g.length_mi.values[:, None, None]; vfg = g.v_f.values[:, None, None]; Cg = g.C.values[:, None, None]
        q = s3_flow(S, vfg, Cg, r)
        ok = ~np.isnan(S)
        Lcov = (Lg * ok).sum(0)
        qbar = np.where(Lcov > 0, np.nansum(Lg * q, 0) / np.where(Lcov > 0, Lcov, 1), np.nan)
        tt = np.where(Lcov > 0, g.length_mi.sum() * np.nansum(Lg / S, 0) / np.where(Lcov > 0, Lcov, 1), np.nan)
        rows_Q.append(pd.DataFrame(qbar, index=cd.index)); rows_TT.append(pd.DataFrame(tt, index=cd.index))
        rows_V.append(pd.DataFrame(g.length_mi.sum() / tt, index=cd.index))
        n = len(cd)
        TTco.append(pd.Series([(g.length_mi / (R * g.v_f)).sum()] * n, index=cd.index))
        Cc.append(pd.Series([(g.length_mi * g.C).sum() / g.length_mi.sum()] * n, index=cd.index))
        Lc.append(pd.Series([g.length_mi.sum()] * n, index=cd.index))
        Nc.append(pd.Series([(g.length_mi * g.lanes).sum() / g.length_mi.sum()] * n, index=cd.index))   # same weights as C
    Qc = pd.concat(rows_Q).sort_index().values; TTc = pd.concat(rows_TT).sort_index().values
    Vc = pd.concat(rows_V).sort_index().values.round(2)
    TTco = pd.concat(TTco).sort_index().values; Cc = pd.concat(Cc).sort_index().values; Lc = pd.concat(Lc).sort_index().values
    Nc = pd.concat(Nc).sort_index().values
    cout, inep = ncurve_rows(c[["corridor_id", "date", "pm_class", "min_coverage", "v_f", "v_co", "v_t2"]],
                             Vc, Qc, TTc, TTco, Cc, c.t0.values, c.t2.values, c.t3.values)
    cout.insert(0, "scenario", name); cout.insert(3, "length_mi", Lc)
    cout["check_speeds"] = speed_check(Vc, c.v_co.values, c.t0.values, c.t3.values, inep)
    cout["lanes"] = Nc
    cout = add_all_lane(cout)
    cout.round(6).to_csv(f"{OUT}/b2_corridor_day_ncurves_{name}.csv", index=False)
    for lvl, o in [("tmc_day", tmc_out), ("corridor_day", cout)]:
        allchk.append(dict(scenario=name, level=lvl, episodes=len(o),
                           missing_flow_episode=int(o.missing_flow_episode.sum()),
                           missing_flow_14_20=int(o.missing_flow_14_20.sum()),
                           identity_fail=int((~o.check_identity).sum()), speeds_fail=int((~o.check_speeds).sum()),
                           closure_fail=int((~o.check_closure).sum()), closure_nan=int(o.closure_nan.sum()),
                           closure_t0_fail=int((o.closure_t0 > TOL).sum()), closure_t3_fail=int((o.closure_t3 > TOL).sum()),
                           closure_t0_median=o.closure_t0.median(), closure_t3_median=o.closure_t3.median(),
                           D_A_rel_diff_median=o.D_A_rel_diff.median(), D_A_rel_diff_absmax=o.D_A_rel_diff.abs().max(),
                           PLF1_range_fail=int((~o.check_PLF1_range).sum()), QDF_in_gt1=int((~o.check_QDF_in_le1).sum()),
                           mu_gt_C=int((~o.check_mu_le_C).sum()), QDF_whole_gt1=int((o.QDF_whole > 1).sum())))
    print(name, "tmc-day", len(tmc_out), "corridor-day", len(cout), flush=True)

pd.DataFrame(allchk).round(4).to_csv(f"{OUT}/b2_checks.csv", index=False)
print(pd.DataFrame(allchk).round(3).to_string())
