"""C3: QVDF against BPR's single speed on every corridor, corridor-day level, both cutoff scenarios.

Days: B1 corridor-day fit days; main = clear days with the clear-day parameters, check = all fit days with the all-day parameters.
Parameters per corridor (decision 15): the corridor-day fit if fitted (status ok); else the corridor's TMC-day pool; else the
link_type fit of the corridor's main type. C2 (n, s >= 1) is the main QVDF, C1 (n = s = 1) the check.

QVDF day (paper Eqs. 25-28 and the hourly equation; observed whole-episode D, decision 4b):
  P_m = max[f_d (D/C)^n, D/C]; v_t2,m = v_co / (1 + f_p P_m^s); w_max = L/v_t2,m - L/v_co
  t2,m = corridor median of the observed lowest-speed hour midpoints (clear fit days); t0,m = t2,m - P_m/2; t3,m = t2,m + P_m/2
  queue delay w(t) = 16 w_max (t - t0,m)^2 (t3,m - t)^2 / P_m^4 inside the episode
  hourly time t_h = L/v_f + e_h (L/v_co - L/v_f) + mean of w(t) over the hour (e_h = share of hour h inside the episode)
BPR (single speed for 14:00-20:00, the QDF period of B3, H = 6 h, same C as the QVDF = 0.78 C_MPOC per lane):
  BPR:      t = (L/v_f) (1 + 0.15 x^4),  x = V / (C H), V = B3 period volume per lane
  MPO C fd2: t = (1 + 0.15 min(x, 1)) (L/v_f / 1.15) (1 + 0.15 (V lanes / (C H lanes + 300))^8)   (vdf_tod.in, ul1 = L/v_f, ul2 = C H lanes)
  duration = 6 h if the BPR speed is below v_co, else 0.
Observed: P_in = episode hours inside 14-20; v_t2 = lowest hourly speed; hourly speeds 14-19; mean speed 14-20 = 6 / sum(1/v_h).
Measures per corridor: MAE and bias (model - observed) of duration in 14-20, speed at t2, time-dependent speed (day-hours 14-19)
and mean speed. Pass: QVDF MAE below BPR MAE, and no same-direction failure: a same-direction failure is a QVDF bias of the same
sign as the BPR bias and larger than half the QVDF MAE (the QVDF error is mainly one-sided, on BPR's side).
Variants, reported beside the main result (decided later):
  rule with a data-precision floor: a same-direction failure also needs abs(QVDF bias) above 0.25 h (duration) or 2 mi/h (speeds);
    bias ratio abs(bias_QVDF) / abs(bias_BPR) and the same-sign share are written beside it.
  mode C2_s3off: off-episode hourly speed from the S3 curve (uncongested branch) at the period flow V/H instead of v_f:
    t_h = L/v_off + e_h (L/v_co - L/v_off) + queue delay (v_c = v_co in both scenarios, so v_off >= v_co).
  BPR with MPO C's assigned PM volume (I-90/94 WB only, MPO C links of A4): x_i = V_PM,i / (2 h lanes_i C_i), C_i = 0.78 @emcap (same C)
    and 0.75 @emcap (MPO C ul2); corridor BPR time = (L/v_f) sum L_i (1 + 0.15 x_i^4) / sum L_i.
Run: python c3_hourly_corridor.py, then python c3_vs_bpr.py
"""
import os as _os_fitset
# Fit-day set (decision 27, Nov 25). NC_FITSET unset = old rule (whole episode in 13-23 h, P <= 8 h; outputs/);
# NC_FITSET=P6 = whole episode in 13-23 h and 1 <= P <= 6 h (outputs_P6/). Other values write outputs_<value>/.
SFX = ("_" + _os_fitset.environ["NC_FITSET"]) if _os_fitset.environ.get("NC_FITSET") else ""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "C1_first_order", "scripts"))
import qvdf_fit_common as q  # noqa: E402

OUT = os.path.join(HERE, "..", "outputs" + SFX)
C1F = os.path.join(HERE, "..", "..", "C1_first_order", "outputs" + SFX, "c1_fits_all.csv")
C2F = os.path.join(HERE, "..", "..", "C2_n_and_s", "outputs" + SFX, "c2_fits_all.csv")
QA, QB, H = 14, 20, 6
HOURS = np.arange(QA, QB)
MEASURES = ["duration_h", "v_t2_mph", "td_speed_mph", "mean_speed_mph"]
FLOOR = {"duration_h": 0.25, "v_t2_mph": 2.0, "td_speed_mph": 2.0, "mean_speed_mph": 2.0}
A4 = os.path.join(HERE, "..", "..", "..", "A_mpoc_agency_check", "A4_truck_share", "outputs", "a4_link_table.csv")
NET = os.path.join(HERE, "..", "..", "..", "..", "..", "..", "Dataset", "07_qvdf_cbi", "01_input", "city_of_cityC_mpoc", "link.csv")


def pick_params(fits, sc, cid, day_set, link_type):
    f = fits[(fits.scenario == sc) & (fits.day_set == day_set) & (fits.period == "all") & (fits.status == "ok")]
    for level, kind, unit, src in (("corridor_day", "corridor", cid, "corridor-day fit"), ("tmc_day", "corridor", cid, "TMC-day pool"),
                                   ("tmc_day", "link_type", f"type{link_type}", f"link_type {link_type}")):
        r = f[(f.level == level) & (f.unit_kind == kind) & (f.unit == unit)]
        if len(r):
            r = r.iloc[0]
            return dict(f_d=r.f_d, n=r.n, f_p=r.f_p, s=r.s, source=src)
    raise ValueError((sc, cid))


def hour_mean_quartic(t0, t3, P, wmax, h):
    """Mean of w(t) = 16 wmax (t-t0)^2 (t3-t)^2 / P^4 over [h, h+1)."""
    poly = np.polynomial.Polynomial.fromroots([t0, t0, t3, t3]) * (16 * wmax / P ** 4)
    I = poly.integ()
    lo, hi = np.clip(h, t0, t3), np.clip(h + 1, t0, t3)
    return I(hi) - I(lo)


def s3_speed_at_flow(q, vf, C, r):
    """Speed on the uncongested branch of the S3 curve at flow q (veh/h/lane); v_c = r v_f when q >= C."""
    if q >= C:
        return r * vf
    m = 2 * np.log(2) / np.log(1 / r)
    kc = C / (r * vf)
    flow = lambda v: v * kc * np.power(max(np.power(vf / v, m / 2) - 1, 0), 1 / m)
    lo, hi = r * vf, 0.999999 * vf
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if flow(mid) > q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def model_day(r, p, L, tt_free, tt_co, v_co, t2m, lanes, v_off=None):
    DC = r.DC
    P = max(p["f_d"] * DC ** p["n"], DC)
    v_t2 = v_co / (1 + p["f_p"] * P ** p["s"])
    wmax = L / v_t2 - tt_co
    t0, t3 = t2m - P / 2, t2m + P / 2
    e = np.clip(np.minimum(HOURS + 1, t3) - np.maximum(HOURS, t0), 0, 1)
    tb = tt_free if v_off is None else L / v_off
    th = tb + e * (tt_co - tb) + np.array([hour_mean_quartic(t0, t3, P, wmax, h) for h in HOURS])
    vq = L / th
    x = r.V / (r.C * H)
    v_bpr = L / (tt_free * (1 + 0.15 * x ** 4))
    t_fd2 = (1 + 0.15 * min(x, 1)) * (tt_free / 1.15) * (1 + 0.15 * (r.V * lanes / (r.C * H * lanes + 300)) ** 8)
    v_fd2 = L / t_fd2
    dur_q = max(0.0, min(t3, QB) - max(t0, QA))
    return dict(P_m=P, t0_m=t0, t3_m=t3, v_t2_m=v_t2, dur_q=dur_q, vq=vq, mean_q=H / np.sum(1 / vq), x=x, v_off=L / tb,
                v_bpr=v_bpr, dur_bpr=H if v_bpr < v_co else 0.0, v_fd2=v_fd2, dur_fd2=H if v_fd2 < v_co else 0.0)


def summarize(rows_day, rows_hr):
    out = []
    keys = ["scenario", "mode", "day_set", "corridor_id"]
    for k, g in rows_day.groupby(keys):
        gh = rows_hr[(rows_hr.scenario == k[0]) & (rows_hr["mode"] == k[1]) & (rows_hr.day_set == k[2]) & (rows_hr.corridor_id == k[3])]
        base = dict(zip(keys, k), days=len(g), param_source=g.param_source.iloc[0], P_obs_mean_h=g.P.mean(),
                    P_MAE_whole_min=60 * (g.P_m - g.P).abs().mean())
        for m, obs, cols in (("duration_h", g.P_in, ("dur_q", "dur_bpr", "dur_fd2")), ("v_t2_mph", g.v_t2, ("v_t2_m", "v_bpr", "v_fd2")),
                             ("td_speed_mph", gh.v_obs, ("v_q", "v_bpr", "v_fd2")), ("mean_speed_mph", g.mean_obs, ("mean_q", "v_bpr", "v_fd2"))):
            src = gh if m == "td_speed_mph" else g
            e = {nm: src[c] - obs for nm, c in zip(("qvdf", "bpr", "fd2"), cols)}
            r = dict(base, measure=m, obs_mean=obs.mean(), n_obs=len(obs))
            for nm, ev in e.items():
                r[f"MAE_{nm}"], r[f"bias_{nm}"] = ev.abs().mean(), ev.mean()
            r["same_sign_share_vs_bpr"] = float((np.sign(e["qvdf"]) == np.sign(e["bpr"])).mean())
            r["bias_ratio_vs_bpr"] = abs(r["bias_qvdf"]) / abs(r["bias_bpr"]) if r["bias_bpr"] != 0 else np.nan
            for b in ("bpr", "fd2"):
                better = r["MAE_qvdf"] < r[f"MAE_{b}"]
                same_dir = (np.sign(r["bias_qvdf"]) == np.sign(r[f"bias_{b}"])) and abs(r["bias_qvdf"]) > 0.5 * r["MAE_qvdf"]
                r[f"qvdf_better_than_{b}"] = bool(better)
                r[f"same_direction_vs_{b}"] = bool(same_dir)
                r[f"pass_vs_{b}"] = bool(better and not same_dir)
                r[f"pass_vs_{b}_floor"] = bool(better and not (same_dir and abs(r["bias_qvdf"]) > FLOOR[m]))
            out.append(r)
    return pd.DataFrame(out)


def main():
    os.makedirs(OUT, exist_ok=True)
    cons = pd.read_csv(os.path.join(OUT, "c3_corridor_constants.csv")).set_index("corridor_id")
    fits = {"C2": pd.read_csv(C2F), "C1": pd.read_csv(C1F)}
    days_out, hrs_out, checks = [], [], []
    for sc, R in (("vco060_r060", 0.60), ("vco070_r070", 0.70)):
        d = q.load(sc, "corridor_day")
        hr = pd.read_csv(os.path.join(OUT, f"c3_corridor_day_hourly_{sc}.csv"))
        hv = hr.pivot_table(index=["corridor_id", "date"], columns="hour", values="speed")
        hq = hr.pivot_table(index=["corridor_id", "date"], columns="hour", values="flow_per_lane")
        # check the hourly rebuild against B2/B3: D over [t0, t3), V over 14-20, lowest speed
        for r in d.itertuples():
            s = hv.loc[(r.corridor_id, r.date)]
            f = hq.loc[(r.corridor_id, r.date)]
            checks.append(dict(scenario=sc, corridor_id=r.corridor_id, date=r.date,
                               D_rel_diff=f.loc[int(r.t0):int(r.t3) - 1].sum() / r.D_whole - 1, V_rel_diff=f.loc[QA:QB - 1].sum() / r.V - 1,
                               v_t2_diff=s.loc[int(r.t0):int(r.t3) - 1].min() - r.v_t2))
        t2med = d[d.clear].assign(t2mid=lambda x: x.t2 + 0.5).groupby("corridor_id").t2mid.median()
        for mode in ("C2", "C1", "C2_s3off"):
            for day_set in ("clear", "all"):
                sub = d[d.clear] if day_set == "clear" else d
                for cid, g in sub.groupby("corridor_id"):
                    c = cons.loc[cid]
                    p = pick_params(fits[mode[:2]], sc, cid, day_set, int(c.link_type_main))
                    L, tt_free = c.length_mi, c.tt_free_h
                    tt_co, v_co = tt_free / R, R * c.v_f
                    for r in g.itertuples():
                        v_off = s3_speed_at_flow(r.V / H, c.v_f, r.C, R) if mode == "C2_s3off" else None
                        m = model_day(r, p, L, tt_free, tt_co, v_co, t2med[cid], c.lanes, v_off)
                        vobs = hv.loc[(cid, r.date)].loc[HOURS].values
                        P_in = max(0.0, min(r.t3, QB) - max(r.t0, QA))
                        days_out.append(dict(scenario=sc, mode=mode, day_set=day_set, corridor_id=cid, date=r.date, period=r.period,
                                             param_source=p["source"], f_d=p["f_d"], n=p["n"], f_p=p["f_p"], s=p["s"],
                                             t0=r.t0, t2=r.t2, t3=r.t3, P=r.P, P_in=P_in, DC=r.DC, v_co=v_co, v_t2=r.v_t2,
                                             mean_obs=H / np.sum(1 / vobs), t2m=t2med[cid], v_f=c.v_f,
                                             **{k: v for k, v in m.items() if k != "vq"}))
                        for h, vo, vm in zip(HOURS, vobs, m["vq"]):
                            hrs_out.append((sc, mode, day_set, cid, r.date, int(h), vo, vm, m["v_bpr"], m["v_fd2"]))
    dd = pd.DataFrame(days_out)
    hh = pd.DataFrame(hrs_out, columns=["scenario", "mode", "day_set", "corridor_id", "date", "hour", "v_obs", "v_q", "v_bpr", "v_fd2"])
    dd.to_csv(os.path.join(OUT, "c3_by_day.csv"), index=False)
    hh.to_csv(os.path.join(OUT, "c3_by_day_hour.csv"), index=False)
    ck = pd.DataFrame(checks)
    ck.to_csv(os.path.join(OUT, "c3_check_hourly_rebuild.csv"), index=False)
    print("rebuild check: max |D rel| %.2e, max |V rel| %.2e, max |v_t2 diff| %.3f" % (ck.D_rel_diff.abs().max(), ck.V_rel_diff.abs().max(), ck.v_t2_diff.abs().max()))
    sm = summarize(dd, hh)
    sm.to_csv(os.path.join(OUT, "c3_corridor_summary.csv"), index=False)
    # all corridors pooled (each corridor-day equally weighted)
    allr = summarize(dd.assign(corridor_id="ALL", param_source="per corridor"), hh.assign(corridor_id="ALL"))
    allr.to_csv(os.path.join(OUT, "c3_all_corridors_summary.csv"), index=False)
    tab = sm.groupby(["scenario", "mode", "day_set", "measure"]).agg(corridors=("corridor_id", "size"), qvdf_better_bpr=("qvdf_better_than_bpr", "sum"),
                                                                     same_dir_bpr=("same_direction_vs_bpr", "sum"), pass_bpr=("pass_vs_bpr", "sum"),
                                                                     pass_fd2=("pass_vs_fd2", "sum"),
                                                                     pass_bpr_floor=("pass_vs_bpr_floor", "sum")).reset_index()
    tab.to_csv(os.path.join(OUT, "c3_pass_counts.csv"), index=False)
    # time-dependent speed error split by whether the hour lies in the observed and in the model episode
    x = hh.merge(dd[["scenario", "mode", "day_set", "corridor_id", "date", "t0", "t3", "t0_m", "t3_m"]],
                 on=["scenario", "mode", "day_set", "corridor_id", "date"])
    x["hour_in_obs_episode"] = (x.hour >= x.t0) & (x.hour < x.t3)
    x["hour_in_model_episode"] = (x.hour + 1 > x.t0_m) & (x.hour < x.t3_m)
    x["err_qvdf"], x["err_bpr"] = x.v_q - x.v_obs, x.v_bpr - x.v_obs
    cons_vf = cons.v_f
    x["v_obs_over_vf"] = x.v_obs / x.corridor_id.map(cons_vf)
    sp = x.groupby(["scenario", "mode", "day_set", "hour_in_obs_episode", "hour_in_model_episode"]).agg(
        day_hours=("err_qvdf", "size"), v_obs_mean=("v_obs", "mean"), v_qvdf_mean=("v_q", "mean"), v_obs_over_vf=("v_obs_over_vf", "mean"),
        bias_qvdf=("err_qvdf", "mean"), MAE_qvdf=("err_qvdf", lambda e: e.abs().mean()), bias_bpr=("err_bpr", "mean")).reset_index()
    sp.to_csv(os.path.join(OUT, "c3_td_speed_split.csv"), index=False)
    tm = dd.assign(dt0=dd.t0_m - dd.t0, dt3=dd.t3_m - dd.t3, dt2=dd.t2m - (dd.t2 + 0.5),
                   t2_rel=(dd.t2 + 0.5 - dd.t0) / dd.P)
    tm.groupby(["scenario", "mode", "day_set"])[["dt0", "dt3", "dt2", "t2_rel"]].median().reset_index().to_csv(
        os.path.join(OUT, "c3_timing_median.csv"), index=False)
    # share of the pooled time-dependent bias by group (sum of errors in the group / sum of all errors)
    tot = sp.assign(err_sum=sp.bias_qvdf * sp.day_hours)
    tot["share_of_bias"] = tot.err_sum / tot.groupby(["scenario", "mode", "day_set"]).err_sum.transform("sum")
    tot.to_csv(os.path.join(OUT, "c3_td_speed_split.csv"), index=False)
    off = dd.groupby(["scenario", "mode", "day_set"]).apply(lambda g: pd.Series(dict(v_off_over_vf=(g.v_off / g.v_f).mean()))).reset_index()
    off.to_csv(os.path.join(OUT, "c3_offepisode_speed.csv"), index=False)
    bpr_mpoc(dd, hh, cons)
    pd.set_option("display.width", 250)
    print(tab.to_string(index=False))
    print(tot[(tot["mode"] == "C2") & (tot.day_set == "clear")].round(3).to_string(index=False))
    print(off.round(3).to_string(index=False))


def bpr_mpoc(dd, hh, cons):
    """BPR with MPO C's assigned PM volume on the I-90/94 WB MPO C links (A4 table), one speed, clear days, both scenarios."""
    a = pd.read_csv(A4)
    net = pd.read_csv(NET, usecols=["link_id", "capacity", "lanes", "vdf_length_mi", "cap_source"]).set_index("link_id")
    rows = []
    for r in a.itertuples():
        ids = [int(float(x)) for x in str(r.city_link_ids).replace(",", ";").split(";") if x.strip()]
        n = net.reindex(ids).dropna(subset=["vdf_length_mi"])
        L = n.vdf_length_mi.sum()
        cap = float(np.average(n.capacity, weights=n.vdf_length_mi)) if L > 0 else np.nan
        rows.append(dict(mpoc_id=r.mpoc_id, section=r.section, length_mi=L, emcap=cap, lanes=r.lanes_mpoc_matched, V_pm_2h=r.mpoc_pm_matched))
    t = pd.DataFrame(rows)
    t["x_same_C"] = t.V_pm_2h / (2 * t.lanes * 0.78 * t.emcap)
    t["x_ul2"] = t.V_pm_2h / (2 * t.lanes * 0.75 * t.emcap)
    t.to_csv(os.path.join(OUT, "c3_I90I94WB_mpoc_links_vc.csv"), index=False)
    c = cons.loc["I90I94WB"]
    out = []
    for xcol in ("x_same_C", "x_ul2"):
        mult = float(np.average(1 + 0.15 * t[xcol] ** 4, weights=t.length_mi))
        v = c.length_mi / (c.tt_free_h * mult)
        for sc, R in (("vco060_r060", 0.60), ("vco070_r070", 0.70)):
            g = dd[(dd.scenario == sc) & (dd["mode"] == "C2") & (dd.day_set == "clear") & (dd.corridor_id == "I90I94WB")]
            gh = hh[(hh.scenario == sc) & (hh["mode"] == "C2") & (hh.day_set == "clear") & (hh.corridor_id == "I90I94WB")]
            dur = H if v < R * c.v_f else 0.0
            for m, obs, mod in (("duration_h", g.P_in, dur), ("v_t2_mph", g.v_t2, v), ("td_speed_mph", gh.v_obs, v), ("mean_speed_mph", g.mean_obs, v)):
                e = mod - obs
                out.append(dict(capacity=xcol, scenario=sc, links=len(t), length_mi=t.length_mi.sum(),
                                x_median=t[xcol].median(), x_max=t[xcol].max(), share_links_x_gt_1=float((t[xcol] > 1).mean()),
                                bpr_speed=v, v_co=R * c.v_f, measure=m, MAE=e.abs().mean(), bias=e.mean()))
    pd.DataFrame(out).to_csv(os.path.join(OUT, "c3_I90I94WB_bpr_mpoc_assigned.csv"), index=False)
    print(pd.DataFrame(out).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
