"""Step 2 (2026-12-02): QVDF fits, error tables, time-dependent speed and the MPO C capacity ratios for I-55 SB.

Needs step 1 (work_1202/B2, work_1202/B3). Uses the ORIGINAL fit code (_original/qvdf_fit_common.py, C2 mode: n, s >= 1)
and the ORIGINAL time-dependent speed model (_original/c3_vs_bpr.py: model_day, hourly QVDF speed only). Cutoff v_co = 0.60 v_f,
S3 r = 0.60, clear weekdays, fit set P6 (whole episode in 13-23 h and 1 <= P <= 6 h).

Two outputs:
  outputs/tmc_level/       one fit per TMC (its own TMC-days); the TMCs that pass the rule are the qualifying TMCs
  outputs/corridor_level/  (a) TMC-day pool: all TMC-days of the corridor together (this is the parameter set of Table 2 of
                               qvdf_params_report_1201 and of the network run wAcorr);
                           (b) corridor-day fit: the space-mean corridor speed, one point per day (check).
Rule for a qualifying fit: status ok, n in [1.0, 1.3], beta <= 2, no high-value flag; s = 1 allowed.
Capacity: C = 0.78 x MPO C @emcap per lane per hour (0.78 = 2009 City C detector capacity / MPO C capacity).
Ratios:
  D / (2 x C), and the inequality V_speed(16-18) <= V_MPOC(16-18) <= D_speed (each / (2 x 0.78 C_MPOC)); MPO C speeds are step 2b.
  ratio_obs_V16_18 = V(16-18) / (2 x C)                               V(16-18) = S3 flow recovered from probe speed, per lane
  ratio_mpoc      = MPO C V_veq / (2 x 0.75 x @emcap x lanes)        V_veq = MPO C PM (16-18 h) volume in vehicle equivalents = sum of the
                                                                      8 class columns (medium truck 2, heavy truck 3, bus 3 veq), all lanes;
                                                                      0.75 = MPO C period-capacity factor (ul2 = 0.75 @emcap lanes h)
Usage: python s02_fit_and_tables_1202.py
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
INP = os.path.join(ROOT, "inputs")
W = os.path.join(ROOT, "work_1202")
OUT = os.path.join(ROOT, "outputs")
sys.path.insert(0, os.path.join(HERE, "_original"))
import qvdf_fit_common as q  # noqa: E402
import c3_vs_bpr as c3       # noqa: E402

q.B2, q.B3 = os.path.join(W, "B2", "outputs_P6"), os.path.join(W, "B3", "outputs_P6")
q.INV = os.path.join(INP, "02_corridor_tmcs", "C2_corridor_tmcs_I55SB.csv")
q.SCENARIOS = ["vco060_r060"]
SC, RV, CID = "vco060_r060", 0.60, "I55SB"
HIGH = {"n": 1.5, "s": 2.0, "beta": 2.0}
CAP_OBS, CAP_MPOC = 0.78, 0.75


def s3_flow(v, vf, C, r=RV):
    """Same as b2_ncurves.s3_flow (S3, speeds clipped to [1, 0.99 v_f])."""
    m = 2 * np.log(2) / np.log(1 / r)
    kc = C / (r * vf)
    v = np.clip(v, 1.0, 0.99 * vf)
    return v * kc * np.power(np.maximum(np.power(vf / v, m / 2) - 1, 0), 1 / m)


def rule(r):
    if r.status != "ok":
        return False, r.status
    why = []
    if r.n > 1.3:
        why.append("n > 1.3")
    if r.beta > 2:
        why.append("beta > 2")
    if r.high_flags:
        why.append(r.high_flags)
    return (not why), ("pass" if not why else "; ".join(why))


def main():
    for d in ("tmc_level", "corridor_level"):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    inv = pd.read_csv(q.INV)
    thr = pd.read_csv(os.path.join(INP, "07_reference_cityC_fit_P6", "c2_high_value_thresholds.csv"))
    thr = thr[thr.scenario == SC].set_index("coef").threshold

    # ---------- fits (original code) ----------
    fits, pts = q.run_fits("C2", include_tmc=True)
    fits = fits[fits.period == "all"].copy()
    fits["high_flags"] = ["" if r.status == "not fitted" else
                          "; ".join(f"high {k} = {r[k]:.2f} (threshold {thr[k]:.2f})" for k in HIGH if r[k] > thr[k])
                          for _, r in fits.iterrows()]
    rr = [rule(r) for r in fits.itertuples()]
    fits["passes_rule"], fits["rule_note"] = [a for a, _ in rr], [b for _, b in rr]
    pts = pts[pts.scenario == SC].copy()

    # ---------- hourly speed and S3 flow, all kept weekdays ----------
    sp = pd.read_csv(os.path.join(INP, "01_probe_speed", "tmc_hourly_I55SB_2023.csv"), dtype={"date": str})
    days = pd.read_csv(os.path.join(INP, "03_days_weather", "day_list.csv"))
    dc = pd.read_csv(os.path.join(INP, "03_days_weather", "date_class.csv"))[["date", "pm_class"]]
    sp = sp[sp.date.isin(set(days.loc[days.kept, "date_iso"]))]
    sp["speed"] = sp.speed.astype("float32").astype(float).round(2)
    sp = sp.merge(inv[["tmc", "length_mi", "lanes", "C", "C_mpoc", "v_f", "seq"]], left_on="tmc_code", right_on="tmc")
    sp["flow_per_lane"] = s3_flow(sp.speed.values, sp.v_f.values, sp.C.values)
    sp = sp.merge(dc, on="date", how="left")
    th = sp[["tmc", "seq", "date", "pm_class", "hour", "speed", "flow_per_lane", "lanes", "C", "v_f"]].sort_values(["seq", "date", "hour"])
    # corridor hourly: space-mean speed, length-weighted flow per lane (same as c3_hourly_corridor.py / b2_ncurves.py)
    Ltot = inv.length_mi.sum()
    g = sp.assign(Lq=sp.length_mi * sp.flow_per_lane, Lv=sp.length_mi / sp.speed).groupby(["date", "hour"])
    ch = pd.DataFrame({"Lcov": g.length_mi.sum(), "Lq": g.Lq.sum(), "Lv": g.Lv.sum()}).reset_index()
    ch["speed"] = (Ltot / (Ltot * ch.Lv / ch.Lcov)).round(2)
    ch["flow_per_lane"] = ch.Lq / ch.Lcov
    ch["coverage"] = ch.Lcov / Ltot
    ch = ch.merge(dc, on="date", how="left")[["date", "pm_class", "hour", "speed", "flow_per_lane", "coverage"]]
    lanes_c = (inv.length_mi * inv.lanes).sum() / Ltot
    C_c = (inv.length_mi * inv.C).sum() / Ltot

    # ---------- MPO C ratio per MPO C link and per TMC ----------
    chain = pd.read_csv(os.path.join(INP, "04_mapping", "chain_I55SB_tmc_city_mpoc.csv"))
    cl = pd.read_csv(os.path.join(INP, "05_network_mpoc_pm", "link.csv"), encoding="utf-8-sig")
    cm = chain.drop_duplicates("mpoc_id")[["mpoc_id", "mpoc_vdf"]].merge(
        cl[["org_link_id", "lanes", "capacity", "ref_volume", "vdf_length_mi"]], left_on="mpoc_id", right_on="org_link_id")
    cm = cm.drop(columns="org_link_id").rename(columns={"capacity": "emcap_vphpl", "ref_volume": "mpoc_vehicles_16_18"})
    # MPO C PM (period 7, 16-18 h) volume in vehicle equivalents (veq) = sum of the 8 class columns (A7): the unit of MPO C's
    # capacity ul2 and of our C (S3 flow). ref_volume of the GMNS link file is vehicles (@vadt: medium/2, heavy/3, no bus).
    vt = pd.read_csv(os.path.join(INP, "05_network_mpoc_pm", "scen100_link_volume_by_vehtype.csv"))
    vt = vt[vt.timeperiod == 7].copy()
    vt["mpoc_id"] = vt.i_node.astype(str) + "-" + vt.j_node.astype(str)
    CLS = ["avauv", "avh2v", "avh3v", "avbqv", "avlqv", "avmqv", "avhqv", "busveq"]
    vt["mpoc_veq_16_18"] = vt[CLS].sum(1)
    vt["veh_check"] = vt.avauv + vt.avh2v + vt.avh3v + vt.avbqv + vt.avlqv + vt.avmqv / 2 + vt.avhqv / 3
    cm = cm.merge(vt[["mpoc_id"] + CLS + ["mpoc_veq_16_18", "veh_check"]], on="mpoc_id", how="left")
    assert (cm.mpoc_vehicles_16_18 - cm.veh_check).abs().max() < 0.01      # ref_volume = vehicles (@vadt)
    cm = cm.drop(columns="veh_check")
    cm["ratio_mpoc_veh_0p75"] = cm.mpoc_vehicles_16_18 / (2 * CAP_MPOC * cm.emcap_vphpl * cm.lanes)   # old, vehicles (reference only)
    cm["cap_0p75_2h_veh"] = 2 * CAP_MPOC * cm.emcap_vphpl * cm.lanes
    cm["cap_0p78_2h_veh"] = 2 * CAP_OBS * cm.emcap_vphpl * cm.lanes
    cm["ratio_mpoc_0p75"] = cm.mpoc_veq_16_18 / cm.cap_0p75_2h_veh
    cm["ratio_mpoc_0p78"] = cm.mpoc_veq_16_18 / cm.cap_0p78_2h_veh
    cm["mainline"] = cm.mpoc_vdf.eq(2)      # VDF 2 = freeway main line; the VDF 5 ramp link is left out of the ratios
    ct = chain.merge(cm[["mpoc_id", "ratio_mpoc_0p75", "ratio_mpoc_0p78", "mpoc_veq_16_18", "lanes", "mainline"]], on="mpoc_id")
    ct = ct[ct.mainline]
    cm.round(4).to_csv(os.path.join(OUT, "corridor_level", "mpoc_links_ratio_I55SB.csv"), index=False)
    ct["w"] = ct.link_length_m
    tmc_mpoc = ct.groupby("tmc").apply(lambda x: pd.Series({
        "mpoc_links": x.mpoc_id.nunique(), "mpoc_ids": " ".join(dict.fromkeys(x.mpoc_id)),
        "ratio_mpoc_0p75": np.average(x.ratio_mpoc_0p75, weights=x.w), "ratio_mpoc_0p78": np.average(x.ratio_mpoc_0p78, weights=x.w),
        "mpoc_veq_16_18": np.average(x.mpoc_veq_16_18, weights=x.w),
        "mpoc_lanes": np.average(x.lanes, weights=x.w)}))
    corr_mpoc = dict(ratio_mpoc_0p75=np.average(ct.ratio_mpoc_0p75, weights=ct.w), ratio_mpoc_0p78=np.average(ct.ratio_mpoc_0p78, weights=ct.w),
                     mpoc_veq_16_18=np.average(ct.mpoc_veq_16_18, weights=ct.w))

    def arrivals(hourly, eps, L, tt_co):
        """Per day: demand that arrives in 16-18 h, A(18) - A(16) per lane, A(t) = G(t) + mu W(t) inside the episode (as b2_ncurves.py:
        W at an hour edge from the mean of the two hourly speeds, W = 0 outside [t0, t3]). Also G(18) - G(16) (served flow)."""
        hv = hourly.pivot_table(index="date", columns="hour", values="speed")
        hq = hourly.pivot_table(index="date", columns="hour", values="flow_per_lane")
        out = []
        for r in eps.itertuples():
            tt = L / hv.loc[r.date]
            def W(h):
                if not (r.t0 <= h <= r.t3):
                    return 0.0
                e = 2 * tt[h - 1] * tt[h] / (tt[h - 1] + tt[h])
                return max(e - tt_co, 0.0)
            G = hq.loc[r.date, [16, 17]].sum()
            out.append(dict(date=r.date, G16_18=G, A16_18=G + r.mu * (W(18) - W(16))))
        return pd.DataFrame(out)

    def obs_ratio(hourly, C_pl, keycols):
        """V(16-18) per lane and V(16-18) / (2 C) on clear kept weekdays, per unit."""
        x = hourly[hourly.hour.isin([16, 17]) & hourly.pm_class.eq("clear")].groupby(keycols + ["date"]).flow_per_lane.agg(["sum", "count"])
        x = x[x["count"] == 2]["sum"].rename("V16_18_per_lane").reset_index()
        return x

    # ================= corridor level =================
    co = os.path.join(OUT, "corridor_level")
    cf = fits[(fits.unit == CID) & (fits.unit_kind == "corridor")].copy()
    cf.insert(0, "fit_name", np.where(cf.level == "tmc_day", "TMC-day pool (used in network)", "corridor-day (check)"))
    cf.round(6).to_csv(os.path.join(co, "qvdf_params_corridor_I55SB.csv"), index=False)
    gp = []
    for lvl in ("tmc_day", "corridor_day"):
        p = pts[(pts.level == lvl) & (pts.corridor_id == CID) & pts.clear]
        x = q.points(p).rename(columns={"DC": "DC_mean", "y": "speed_drop_mean"})
        x.insert(0, "level", lvl)
        gp.append(x)
    pd.concat(gp).round(6).to_csv(os.path.join(co, "fit_points_grouped_corridor_I55SB.csv"), index=False)
    # per-day errors of each corridor fit on its own clear days
    rows = []
    for lvl in ("tmc_day", "corridor_day"):
        f = cf[(cf.level == lvl) & (cf.day_set == "clear")].iloc[0]
        d = pts[(pts.level == lvl) & pts.clear].copy()
        d["P_hat"], d["v_t2_hat"], _ = q.predict(d, f.f_d, f.n, f.f_p, f.s)
        d["P_err_min"] = 60 * (d.P_hat - d.P)
        d["v_t2_err_mph"] = d.v_t2_hat - d.v_t2
        d.insert(0, "fit", lvl)
        rows.append(d)
    ed = pd.concat(rows)
    keep = ["fit", "corridor_id", "tmc", "date", "pm_class", "t0", "t2", "t3", "P", "v_f", "v_co", "v_t2", "C", "lanes", "D_whole", "mu",
            "V", "V_ph", "DC", "mu_over_C", "QDF_in", "PLF1", "D_veh", "mu_vph", "V_veh", "C_vph", "P_hat", "v_t2_hat", "P_err_min", "v_t2_err_mph"]
    ed[[c for c in keep if c in ed]].round(4).to_csv(os.path.join(co, "fit_days_errors_corridor_I55SB.csv"), index=False)

    # QVDF time-dependent speed (c3_vs_bpr.model_day: hourly QVDF speed; its BPR outputs are not used), corridor-day clear
    # fit days, TMC-day pool parameters (the network parameters). The comparison with MPO C is step 2b.
    d = q.load(SC, "corridor_day")
    d = d[d.clear]
    hv = ch.pivot_table(index="date", columns="hour", values="speed")
    tt_free = (inv.length_mi / inv.v_f).sum()
    v_f_c = Ltot / tt_free
    t2m = (d.t2 + 0.5).median()
    r0 = cf[(cf.level == "tmc_day") & (cf.day_set == "clear")].iloc[0]
    p = dict(f_d=r0.f_d, n=r0.n, f_p=r0.f_p, s=r0.s, source="TMC-day pool")
    td_rows, td_days = [], []
    for r in d.itertuples():
        m = c3.model_day(r, p, Ltot, tt_free, tt_free / RV, RV * v_f_c, t2m, lanes_c)
        vobs = hv.loc[r.date].loc[c3.HOURS].values
        td_days.append(dict(date=r.date, P=r.P, P_in=max(0.0, min(r.t3, 20) - max(r.t0, 14)), DC=r.DC, v_t2=r.v_t2,
                            P_m=m["P_m"], t0_m=m["t0_m"], t3_m=m["t3_m"], v_t2_m=m["v_t2_m"], dur_q=m["dur_q"],
                            mean_obs=6 / np.sum(1 / vobs), mean_q=m["mean_q"]))
        for h, vo, vm in zip(c3.HOURS, vobs, m["vq"]):
            td_rows.append(dict(date=r.date, hour=int(h), v_obs=vo, v_qvdf=vm))
    pd.DataFrame(td_days).round(4).to_csv(os.path.join(co, "td_speed_by_day_corridor_I55SB.csv"), index=False)
    pd.DataFrame(td_rows).round(4).to_csv(os.path.join(co, "td_speed_by_hour_corridor_I55SB.csv"), index=False)

    # V, D, C and ratios, corridor
    tt_free = (inv.length_mi / inv.v_f).sum()
    b3all = pd.read_csv(os.path.join(q.B3, f"b3_corridor_day_V_D_{SC}.csv"))
    vr = obs_ratio(ch.assign(unit=CID), C_c, ["unit"])
    vr["ratio_obs_V16_18_over_2C"] = vr.V16_18_per_lane / (2 * C_c)
    vds = []
    for day_set, b3c in (("clear fit days (used in the fit)", b3all[b3all.pm_class.eq("clear")]), ("all fit days (Table 3 of the report)", b3all)):
      fitv = vr[vr.date.isin(b3c.date)] if day_set.startswith("clear") else vr.iloc[0:0]   # V(16-18) only on clear days
      ar = arrivals(ch, b3c, Ltot, tt_free / RV)
      Dr = b3c.D_veh / (2 * b3c.C_vph)
      vds.append(dict(unit=CID, level="corridor", day_set=day_set, D_over_2C_median=Dr.median(),
              A16_18_veh_median=ar.A16_18.median() * lanes_c, ratio_A16_18_over_2C_median=(ar.A16_18 / (2 * C_c)).median(),
              pct_days_A_ratio_gt1=100 * (ar.A16_18 / (2 * C_c) > 1).mean(), length_mi=Ltot, lanes_lenw=lanes_c, lanes_min=inv.lanes.min(), lanes_max=inv.lanes.max(),
              C_per_lane_vph=C_c, C_all_lanes_vph=C_c * lanes_c, C_mpoc_per_lane_lenw=(inv.length_mi * inv.C_mpoc).sum() / Ltot,
              fit_days=len(b3c), P_median_h=b3c.P_h.median(), V_14_20_veh_median=b3c.V_veh.median(), D_veh_median=b3c.D_veh.median(),
              mu_vph_median=b3c.mu_vph.median(), V_ph_vph_median=b3c.V_ph_vph.median(), QDF_in_median=b3c.QDF_in.median(),
              PLF1_median=b3c.PLF1.median(), DC_median=b3c.D_whole_over_C.median(),
              V16_18_veh_median_clear_fitdays=fitv.V16_18_per_lane.median() * lanes_c if len(fitv) else np.nan,
              ratio_obs_V16_18_over_2C_median_clear_fitdays=fitv.ratio_obs_V16_18_over_2C.median(),
              ratio_obs_V16_18_over_2C_median_all_clear_weekdays=vr.ratio_obs_V16_18_over_2C.median(),
              all_clear_weekdays=len(vr), **corr_mpoc))
    pd.DataFrame(vds).round(4).to_csv(os.path.join(co, "V_D_C_ratios_corridor_I55SB.csv"), index=False)
    ch.round(4).to_csv(os.path.join(co, "hourly_speed_flow_corridor_I55SB.csv"), index=False)

    # ================= TMC level =================
    to = os.path.join(OUT, "tmc_level")
    tf = fits[(fits.unit_kind == "tmc") & (fits.day_set == "clear")].copy()
    tf = inv[["seq", "tmc", "name", "length_mi", "lanes", "C_mpoc", "C", "v_f", "count_once", "same_speed_as"]].merge(
        tf.rename(columns={"unit": "tmc"}), on="tmc", how="left")
    tf["status"] = tf.status.fillna("no fit (shares speeds with a paired TMC, counted once)")
    tf["passes_rule"] = tf.passes_rule.fillna(False)
    tf.round(6).to_csv(os.path.join(to, "qvdf_params_all_tmcs_I55SB.csv"), index=False)
    qual = tf[tf.passes_rule].tmc.tolist()
    pd.Series(qual, name="tmc").to_csv(os.path.join(to, "qualifying_tmcs.csv"), index=False)
    p = pts[(pts.level == "tmc_day") & pts.clear]
    gp, ed, tdr, tds, vdr = [], [], [], [], []
    hvt = th.pivot_table(index=["tmc", "date"], columns="hour", values="speed")
    for tmc in qual:
        f = tf[tf.tmc == tmc].iloc[0]
        d = p[p.tmc == tmc].copy()
        x = q.points(d).rename(columns={"DC": "DC_mean", "y": "speed_drop_mean"})
        x.insert(0, "tmc", tmc)
        gp.append(x)
        d["P_hat"], d["v_t2_hat"], _ = q.predict(d, f.f_d, f.n, f.f_p, f.s)
        d["P_err_min"], d["v_t2_err_mph"] = 60 * (d.P_hat - d.P), d.v_t2_hat - d.v_t2
        ed.append(d)
        par = dict(f_d=f.f_d, n=f.n, f_p=f.f_p, s=f.s, source="TMC fit")
        t2m = (d.t2 + 0.5).median()
        L = f.length_mi
        for r in d.itertuples():
            m = c3.model_day(r, par, L, L / f.v_f, L / (RV * f.v_f), RV * f.v_f, t2m, f.lanes)
            vobs = hvt.loc[(tmc, r.date)].loc[c3.HOURS].values
            tdr.append(dict(tmc=tmc, date=r.date, P=r.P, P_in=max(0.0, min(r.t3, 20) - max(r.t0, 14)), v_t2=r.v_t2, P_m=m["P_m"],
                            v_t2_m=m["v_t2_m"], dur_q=m["dur_q"],
                            mean_obs=6 / np.sum(1 / vobs), mean_q=m["mean_q"]))
            for h, vo, vm in zip(c3.HOURS, vobs, m["vq"]):
                tds.append(dict(tmc=tmc, date=r.date, hour=int(h), v_obs=vo, v_qvdf=vm))
        vr = obs_ratio(th[th.tmc == tmc].rename(columns={"tmc": "unit"}), f.C, ["unit"])
        vr["ratio"] = vr.V16_18_per_lane / (2 * f.C)
        b3t = pd.read_csv(os.path.join(q.B3, f"b3_tmc_day_V_D_{SC}.csv"))
        b3t = b3t[(b3t.tmc == tmc) & b3t.pm_class.eq("clear")]
        fv = vr[vr.date.isin(b3t.date)]
        cmr = tmc_mpoc.loc[tmc] if tmc in tmc_mpoc.index else {}
        ar = arrivals(th[th.tmc == tmc], b3t, L, L / (RV * f.v_f))
        vdr.append(dict(tmc=tmc, D_over_2C_median=(b3t.D_veh / (2 * b3t.C_vph)).median(),
                        A16_18_veh_median=ar.A16_18.median() * f.lanes, ratio_A16_18_over_2C_median=(ar.A16_18 / (2 * f.C)).median(),
                        pct_days_A_ratio_gt1=100 * (ar.A16_18 / (2 * f.C) > 1).mean(), seq=f.seq, name=f["name"], length_mi=L, lanes=f.lanes, C_mpoc_per_lane=f.C_mpoc, C_per_lane_vph=f.C,
                        C_all_lanes_vph=f.C * f.lanes, fit_days_clear=len(b3t), P_median_h=b3t.P_h.median(),
                        V_14_20_veh_median=b3t.V_veh.median(), D_veh_median=b3t.D_veh.median(), mu_vph_median=b3t.mu_vph.median(),
                        V_ph_vph_median=b3t.V_ph_vph.median(), QDF_in_median=b3t.QDF_in.median(), PLF1_median=b3t.PLF1.median(),
                        DC_median=b3t.D_whole_over_C.median(), V16_18_veh_median_fitdays=fv.V16_18_per_lane.median() * f.lanes,
                        ratio_obs_V16_18_over_2C_median_fitdays=fv.ratio.median(),
                        ratio_obs_V16_18_over_2C_median_all_clear_weekdays=vr.ratio.median(), all_clear_weekdays=len(vr),
                        **{k: cmr[k] for k in ("mpoc_ids", "mpoc_lanes", "mpoc_veq_16_18", "ratio_mpoc_0p75", "ratio_mpoc_0p78")
                           if len(cmr)}))
    pd.concat(gp).round(6).to_csv(os.path.join(to, "fit_points_grouped_qualifying_tmcs.csv"), index=False)
    e = pd.concat(ed)
    e[[c for c in keep if c in e and c != "fit"]].round(4).to_csv(os.path.join(to, "fit_days_errors_qualifying_tmcs.csv"), index=False)
    tdr, tds = pd.DataFrame(tdr), pd.DataFrame(tds)
    tdr.round(4).to_csv(os.path.join(to, "td_speed_by_day_qualifying_tmcs.csv"), index=False)
    tds.round(4).to_csv(os.path.join(to, "td_speed_by_hour_qualifying_tmcs.csv"), index=False)
    pd.DataFrame(vdr).round(4).to_csv(os.path.join(to, "V_D_C_ratios_qualifying_tmcs.csv"), index=False)
    th.round(4).to_csv(os.path.join(to, "hourly_speed_flow_all_tmcs.csv"), index=False)

    # ---------- inequality: observed V(16-18) <= MPO C V <= D, all as x / (2 x 0.78 C), clear fit days ----------
    rows = []
    def ineq(name, b3x, hourly, C_pl, mpoc_r):
        v = hourly[hourly.hour.isin([16, 17])].groupby("date").flow_per_lane.sum()
        d = b3x.set_index("date")
        o = v.reindex(d.index) / (2 * C_pl)
        D = d.D_whole / (2 * C_pl)
        lo, hi = o <= mpoc_r, mpoc_r <= D
        rows.append(dict(unit=name, days=len(d), P_median_h=d.P_h.median(), obs_V16_18_over_2C_median=o.median(), mpoc_veq_over_2C=mpoc_r,
                         D_over_2C_median=D.median(), pct_obs_le_mpoc=100 * lo.mean(), pct_mpoc_le_D=100 * hi.mean(),
                         pct_both=100 * (lo & hi).mean(), pct_D_lt_obs=100 * (D < o).mean(),
                         median_holds=bool(o.median() <= mpoc_r <= D.median())))
    b3c_clear = b3all[b3all.pm_class.eq("clear")]
    ineq(CID, b3c_clear, ch, C_c, corr_mpoc["ratio_mpoc_0p78"])
    b3tt = pd.read_csv(os.path.join(q.B3, f"b3_tmc_day_V_D_{SC}.csv"))
    for tmc in qual:
        fq = tf[tf.tmc == tmc].iloc[0]
        ineq(tmc, b3tt[(b3tt.tmc == tmc) & b3tt.pm_class.eq("clear")], th[th.tmc == tmc], fq.C, tmc_mpoc.loc[tmc, "ratio_mpoc_0p78"])
    pd.DataFrame(rows).round(4).to_csv(os.path.join(OUT, "inequality_check_I55SB.csv"), index=False)

    # ---------- check against the full City C run ----------
    ref = pd.read_csv(os.path.join(INP, "07_reference_cityC_fit_P6", "c2_fits_I55SB_reference.csv"))
    ref = ref[(ref.scenario == SC) & (ref.period == "all")]
    chk = fits.merge(ref, on=["scenario", "level", "unit_kind", "unit", "day_set", "period"], suffixes=("", "_ref"))
    chk = chk[chk.unit_kind != "link_type"]
    cols = ["f_d", "n", "f_p", "s", "beta", "P_MAE_min", "v_t2_MAE_mph", "n_days"]
    out = chk[["level", "unit_kind", "unit", "day_set", "status", "status_ref"] + cols + [c + "_ref" for c in cols]].copy()
    out["max_abs_diff"] = np.nanmax(np.abs(chk[cols].values - chk[[c + "_ref" for c in cols]].values), axis=1)
    out.round(6).to_csv(os.path.join(OUT, "check_vs_cityC_run_1202.csv"), index=False)
    print("fits compared:", len(out), "max abs diff:", out.max_abs_diff.max())
    print("qualifying TMCs:", qual)


if __name__ == "__main__":
    main()
