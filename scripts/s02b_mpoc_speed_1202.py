"""Step 2b (2026-12-02): QVDF time-dependent speed with the speed profile of the network engine, and MPO C's own period speeds.

QVDF speed profile = Link_QueueVDF of TAPLite_20261125b.cpp (Dataset/08_taplite_ftt/engine_20261125b), written in Python,
with ONE change: P = max(f_d (D/C)^n, D/C) (as in our fits), so mu = D/P <= C. Per day, with the observed D/C (DOC) of the day:
  reference speed  v_ref = v_co if DOC >= 1, else (1 - DOC) v_f + DOC v_co      (engine: congestion_ref_speed)
  lowest speed     v_t2 = v_co / (1 + f_p P^s);  w_max = L/v_t2 - L/v_ref
  window           f = (t2 - t0) / (t3 - t0) from the unit's observed medians (t2 = median lowest-hour midpoint), f in [0.05, 0.95];
                   t0 = max(14, t2 - f P), t3 = min(20, t2 + (1 - f) P)
  inside [t0, t3]  queue shape: asymmetric beta with its peak at t2 (the quartic when t2 is the midpoint);
                   speed = L / (w_max x shape + L/v_ref)
  outside          smoothstep s(x) = x^2 (3 - 2x): before t0 from v_f at 14:00 to v_ref at t0; after t3 from v_ref at t3 to v_f at 20:00
  No observed start/end speed anchors. Curve on a 1-min grid 14-20 h; hourly QVDF speed = L / (hourly mean travel time).
MPO C speed: MPO C's final link time timau of period 6 (14-16 h), 7 (16-18 h), 8 (18-20 h) from s00b, main-line MPO C links (VDF 2);
  a TMC (corridor) gets the harmonic mean over its city links weighted by city-link length. One speed per 2-hour period.
Observed: hourly probe speed (corridor: space-mean speed), clear fit days.
The C3 hourly speed of step 2 (td_speed_by_*.csv) is kept only for the check against the full City C run.
Usage: python s02b_mpoc_speed_1202.py
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
INP, OUT = os.path.join(ROOT, "inputs"), os.path.join(ROOT, "outputs")
CO, TO = os.path.join(OUT, "corridor_level"), os.path.join(OUT, "tmc_level")
RV, H0, H1 = 0.60, 14.0, 20.0
HOURS = np.arange(14, 20)
PER = {14: 6, 15: 6, 16: 7, 17: 7, 18: 8, 19: 8}
TG = np.round(np.arange(H0, H1 + 1e-9, 1 / 60), 6)


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def qvdf_engine_day(DOC, p, L, v_f, frac, t2):
    """Speed on TG for one day (engine profile, P with max(., D/C)). Returns speeds and day values."""
    v_co = RV * v_f
    P = max(p["f_d"] * DOC ** p["n"], DOC)
    v_ref = v_co if DOC >= 1 else (1 - DOC) * v_f + DOC * v_co
    v_t2 = v_co / max(0.001, 1 + p["f_p"] * P ** p["s"])
    rtt = L / v_ref
    w_max = L / v_t2 - rtt
    t0, t3 = max(H0, t2 - frac * P), min(H1, t2 + (1 - frac) * P)
    v = np.empty_like(TG)
    span = t3 - t0
    pf = min(1.0, max(0.0, (t2 - t0) / span)) if span > 1e-9 else 0.5
    for i, t in enumerate(TG):
        if t0 <= t <= t3:
            x = min(1.0, max(0.0, (t - t0) / span)) if span > 1e-9 else 0.5
            if pf <= 1e-9:
                sh = (1 - x) ** 4
            elif pf >= 1 - 1e-9:
                sh = x ** 4
            else:
                sh = (x / pf) ** (4 * pf) * ((1 - x) / (1 - pf)) ** (4 * (1 - pf))
            v[i] = L / (w_max * min(1.0, max(0.0, sh)) + rtt)
        elif t < t0:
            s = smoothstep((t - H0) / max(0.001, t0 - H0))
            v[i] = (1 - s) * v_f + s * v_ref
        else:
            s = smoothstep((t - t3) / max(0.001, H1 - t3))
            v[i] = (1 - s) * v_ref + s * v_f
    return v, dict(P_m=P, t0_m=t0, t3_m=t3, v_t2_m=v_t2, v_ref=v_ref, dur_q=t3 - t0)


def mpoc_unit_speed(cp, chain, tmcs=None):
    c = chain if tmcs is None else chain[chain.tmc.isin(tmcs)]
    out = {}
    for per in (6, 7, 8):
        x = c.merge(cp[(cp.timeperiod == per) & (cp.vdf == 2)][["mpoc_id", "speed_mph"]], on="mpoc_id")
        out[per] = x.link_length_m.sum() / (x.link_length_m / x.speed_mph).sum()
    return out


def run(unit, days, obs_h, p, L, v_f, ep, cms):
    """days: date, DC, P, P_in, v_t2, mean_obs; obs_h: date, hour, v_obs; ep: observed t0, t2, t3 of the fit days."""
    t0o, t2o, t3o = ep.t0.median(), (ep.t2 + 0.5).median(), ep.t3.median()
    frac = min(0.95, max(0.05, (t2o - t0o) / (t3o - t0o))) if t3o > t0o else 0.5
    v_co = RV * v_f
    fine, dayrows, hrows = [], [], []
    for r in days.itertuples():
        v, m = qvdf_engine_day(r.DC, p, L, v_f, frac, t2o)
        fine.append(pd.DataFrame({"unit": unit, "date": r.date, "t": TG, "v_qvdf": v}))
        vh = []
        for hh in HOURS:
            k = (TG >= hh) & (TG <= hh + 1)
            vh.append(L / np.trapezoid(L / v[k], TG[k]))          # hour = 1 h, so the integral is the mean travel time
        vh = np.array(vh)
        dayrows.append(dict(unit=unit, date=r.date, DC=r.DC, P=r.P, P_in=r.P_in, v_t2=r.v_t2, mean_obs=r.mean_obs,
                            mean_q=6 / np.sum(1 / vh), **m))
        for hh, x in zip(HOURS, vh):
            hrows.append(dict(unit=unit, date=r.date, hour=int(hh), v_qvdf=x, v_mpoc=cms[PER[hh]]))
    d = pd.DataFrame(dayrows)
    h = obs_h[obs_h.date.isin(d.date)][["date", "hour", "v_obs"]].merge(pd.DataFrame(hrows), on=["date", "hour"])
    cm_h = np.array([cms[PER[x]] for x in HOURS])
    dur_cm, mean_cm = float((cm_h < v_co).sum()), 6 / np.sum(1 / cm_h)
    dd = d.set_index("date")
    rows = []
    for meas, obs, q, c in (("duration_14_20_h", dd.P_in, dd.dur_q, dur_cm), ("v_t2_mph", dd.v_t2, dd.v_t2_m, cm_h.min()),
                            ("td_speed_mph", h.v_obs, h.v_qvdf, h.v_mpoc), ("mean_speed_mph", dd.mean_obs, dd.mean_q, mean_cm)):
        rows.append(dict(unit=unit, measure=meas, n=len(obs), obs_mean=obs.mean(), MAE_qvdf=(q - obs).abs().mean(),
                         bias_qvdf=(q - obs).mean(), MAE_mpoc=(c - obs).abs().mean(), bias_mpoc=(c - obs).mean()))
    info = dict(unit=unit, v_f=v_f, v_co=v_co, t0_obs_median=t0o, t2_obs_median=t2o, t3_obs_median=t3o, split_fraction=frac,
                mpoc_14_16=cms[6], mpoc_16_18=cms[7], mpoc_18_20=cms[8], mpoc_hours_below_v_co=dur_cm)
    return h, pd.concat(fine), d, pd.DataFrame(rows), info


def main():
    cp = pd.read_csv(os.path.join(INP, "05_network_mpoc_pm", "mpoc_p6_p7_p8_I55SB.csv"))
    chain = pd.read_csv(os.path.join(INP, "04_mapping", "chain_I55SB_tmc_city_mpoc.csv"))
    inv = pd.read_csv(os.path.join(INP, "02_corridor_tmcs", "C2_corridor_tmcs_I55SB.csv"))
    infos = []
    # corridor: TMC-day pool parameters (network parameters), corridor-day clear fit days, space-mean speed
    cf = pd.read_csv(os.path.join(CO, "qvdf_params_corridor_I55SB.csv"))
    f = cf[(cf.level == "tmc_day") & (cf.day_set == "clear")].iloc[0]
    L = inv.length_mi.sum(); v_f = L / (inv.length_mi / inv.v_f).sum()
    days = pd.read_csv(os.path.join(CO, "td_speed_by_day_corridor_I55SB.csv"))
    obs = pd.read_csv(os.path.join(CO, "td_speed_by_hour_corridor_I55SB.csv"))
    ep = pd.read_csv(os.path.join(CO, "fit_days_errors_corridor_I55SB.csv")).query("fit == 'corridor_day'")
    h, fine, d, s, info = run("I55SB", days, obs, dict(f_d=f.f_d, n=f.n, f_p=f.f_p, s=f.s), L, v_f, ep, mpoc_unit_speed(cp, chain))
    h.round(4).to_csv(os.path.join(CO, "td_speed_qvdf_mpoc_by_hour_I55SB.csv"), index=False)
    d.round(4).to_csv(os.path.join(CO, "td_speed_qvdf_by_day_I55SB.csv"), index=False)
    fine.round(4).to_csv(os.path.join(CO, "qvdf_speed_curve_1min_I55SB.csv"), index=False)
    s.round(4).to_csv(os.path.join(CO, "td_speed_summary_qvdf_mpoc_I55SB.csv"), index=False)
    infos.append(info); S = [s]
    # qualifying TMCs, own parameters
    tf = pd.read_csv(os.path.join(TO, "qvdf_params_all_tmcs_I55SB.csv"))
    td = pd.read_csv(os.path.join(TO, "td_speed_by_day_qualifying_tmcs.csv"))
    th = pd.read_csv(os.path.join(TO, "td_speed_by_hour_qualifying_tmcs.csv"))
    et = pd.read_csv(os.path.join(TO, "fit_days_errors_qualifying_tmcs.csv"))
    Hs, Fn, Ds, St = [], [], [], []
    for tmc in pd.read_csv(os.path.join(TO, "qualifying_tmcs.csv")).tmc:
        r = tf[tf.tmc == tmc].iloc[0]
        e = et[et.tmc == tmc]
        dd = td[td.tmc == tmc].merge(e[["date", "DC"]], on="date")
        h, fine, d, s, info = run(tmc, dd, th[th.tmc == tmc], dict(f_d=r.f_d, n=r.n, f_p=r.f_p, s=r.s), r.length_mi, r.v_f, e,
                                  mpoc_unit_speed(cp, chain, [tmc]))
        Hs.append(h); Fn.append(fine); Ds.append(d); St.append(s); infos.append(info)
    pd.concat(Hs).round(4).to_csv(os.path.join(TO, "td_speed_qvdf_mpoc_by_hour_qualifying_tmcs.csv"), index=False)
    pd.concat(Ds).round(4).to_csv(os.path.join(TO, "td_speed_qvdf_by_day_qualifying_tmcs.csv"), index=False)
    pd.concat(Fn).round(4).to_csv(os.path.join(TO, "qvdf_speed_curve_1min_qualifying_tmcs.csv"), index=False)
    pd.concat(St).round(4).to_csv(os.path.join(TO, "td_speed_summary_qvdf_mpoc_qualifying_tmcs.csv"), index=False)
    pd.DataFrame(infos).round(4).to_csv(os.path.join(OUT, "mpoc_period_speed_I55SB.csv"), index=False)
    print(pd.DataFrame(infos).round(3).to_string())
    print(pd.concat(S + St).round(2).to_string())


if __name__ == "__main__":
    main()
