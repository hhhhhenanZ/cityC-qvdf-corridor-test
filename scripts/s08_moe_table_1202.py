"""Step 8 (2026-12-02): MOE table for I-55 SB, CBI-QVDF model and MPO C model, both against the observed data.

Observed (probe speed + CBI): hourly probe speed; D, P, D/C from the N-curves of the S3 flow (CBI step). Clear fit days.
CBI-QVDF model: the fitted QVDF of the unit (corridor: TMC-day pool, the network parameters; TMC: its own fit), driven by the
  observed D/C of each day: P = max(f_d (D/C)^n, D/C), hourly speed 14-20 h from the network engine's QVDF speed profile
  (step 2b: TAPLite Link_QueueVDF, smooth shoulders outside the congestion window).
  D is the model input (D/C), so it has no error of its own.
MPO C model: MPO C's own PM result. Hourly speed 14-20 h = MPO C timau speed of period 6, 7, 8 (one constant per 2 hours);
  V/C = MPO C volume (veq) / (2 h x 0.75 @emcap) of period 7 (16-18 h). MPO C has no D and no P.
Statistics over the clear fit days (per day, then over days):
  mean of the observed and of the model; % error = mean absolute error / observed mean x 100 (bias in % in brackets);
  average speed = travel-time mean speed over 14-20 h (6 / sum(1/v_h)) and over 16-18 h; RMSE of the hourly speeds.
  Volume 16-18 h: observed = S3 flow from probe speed (V_speed), MPO C = period 7 volume in veq; per lane.
Writes outputs/moe_table_I55SB_1202.csv (long: one row per unit and MOE).  Usage: python s08_moe_table_1202.py
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
INP, OUT = os.path.join(ROOT, "inputs"), os.path.join(ROOT, "outputs")
CO, TO = os.path.join(OUT, "corridor_level"), os.path.join(OUT, "tmc_level")
B3 = os.path.join(ROOT, "work_1202", "B3", "outputs_P6")
COLS = ["unit", "MOE", "observed (probe speed + CBI)", "CBI-QVDF model", "MPO C model", "note"]


def pe(m, o):
    e = m - o
    return f"{100 * e.abs().mean() / o.mean():.1f}% (bias {100 * e.mean() / o.mean():+.1f}%)"


def rows_for(unit, b3, day, hr, mpoc_vc, flow, mpoc_v):
    b3 = b3.set_index("date").loc[day.date]
    hr = hr[hr.date.isin(day.date)]
    avg_cm = hr.groupby("date").v_mpoc.apply(lambda v: len(v) / (1 / v).sum())
    avg_cm = avg_cm.reindex(day.date).values
    rm = lambda m: np.sqrt(((m - hr.v_obs) ** 2).mean())
    h2 = hr[hr.hour.isin([16, 17])]
    rm2 = lambda m: np.sqrt(((m - h2.v_obs) ** 2).mean())
    tt = lambda col: h2.groupby("date")[col].apply(lambda v: len(v) / (1 / v).sum()).reindex(day.date)
    a_obs, a_q, a_c = tt("v_obs"), tt("v_qvdf"), tt("v_mpoc")
    f2 = flow[flow.hour.isin([16, 17]) & flow.date.isin(day.date)].groupby("date").flow_per_lane.agg(["sum", "count"])
    v_obs = f2.loc[f2["count"] == 2, "sum"]
    R = [("days (clear fit days)", len(day), len(day), len(day), "same days in all columns"),
         ("D (veh/lane)", f"{b3.D_whole.mean():,.0f}", "input (observed D)", "n/a", "D = G(t3) - G(t0), per lane, mean over days"),
         ("D/C (h)", f"{b3.D_whole_over_C.mean():.2f}", "input (observed D/C)", f"V/C only: {mpoc_vc:.2f}",
          "C = 0.78 @emcap per hour; MPO C V/C = V (veq) / (2 h x 0.75 @emcap), period 7"),
         ("congestion duration P (h)", f"{day.P.mean():.2f}", f"{day.P_m.mean():.2f}", "n/a", "QVDF: P = max(f_d (D/C)^n, D/C)"),
         ("average speed 14-20 h (mph)", f"{day.mean_obs.mean():.1f}", f"{day.mean_q.mean():.1f}", f"{np.mean(avg_cm):.1f}",
          "travel-time mean, 6 / sum(1/v_h)"),
         ("time-dependent speed, hour by hour 14-20 h (mph)", "hourly profile", "hourly profile", "one constant per 2-h period",
          "MPO C periods 6, 7, 8 = 14-16, 16-18, 18-20 h"),
         ("% error of D against observed", "-", "n/a (D is the input)", "n/a", ""),
         ("% error of P against observed", "-", pe(day.P_m, day.P), "n/a", "MAE / observed mean (bias)"),
         ("% error of average speed against observed", "-", pe(day.mean_q, day.mean_obs), pe(pd.Series(avg_cm, index=day.index), day.mean_obs),
          "MAE / observed mean (bias)"),
         ("RMSE of time-dependent speed against observed (mph)", "-", f"{rm(hr.v_qvdf):.2f}", f"{rm(hr.v_mpoc):.2f}", f"{len(hr)} day-hours"),
         ("average speed 16-18 h (mph)", f"{a_obs.mean():.1f}", f"{a_q.mean():.1f}", f"{a_c.mean():.1f}", "travel-time mean of hours 16 and 17; MPO C period 7"),
         ("% error of average speed 16-18 h against observed", "-", pe(a_q, a_obs), pe(a_c, a_obs), "MAE / observed mean (bias)"),
         ("RMSE of hourly speed 16-18 h against observed (mph)", "-", f"{rm2(h2.v_qvdf):.2f}", f"{rm2(h2.v_mpoc):.2f}", f"{len(h2)} day-hours"),
         ("volume 16-18 h (veq/lane)", f"{v_obs.mean():,.0f}", "n/a (QVDF uses the observed D)", f"{mpoc_v:,.0f}",
          "observed: S3 flow from probe speed (V_speed); MPO C: period 7 volume in veq, per lane"),
         ("% error of volume 16-18 h against observed", "-", "n/a", pe(pd.Series(mpoc_v, index=v_obs.index), v_obs), "MAE / observed mean (bias)")]
    return [dict(zip(COLS, (unit,) + r)) for r in R]


def main():
    cp = pd.read_csv(os.path.join(INP, "05_network_mpoc_pm", "mpoc_p6_p7_p8_I55SB.csv"))
    cp = cp[(cp.timeperiod == 7) & (cp.vdf == 2)]
    chain = pd.read_csv(os.path.join(INP, "04_mapping", "chain_I55SB_tmc_city_mpoc.csv")).merge(cp[["mpoc_id", "V_veq", "ul2"]], on="mpoc_id")
    vc = lambda c: np.average(c.V_veq / c.ul2, weights=c.link_length_m)
    chain = chain.merge(cp[["mpoc_id", "lanes"]], on="mpoc_id")
    vl = lambda c: np.average(c.V_veq / c.lanes, weights=c.link_length_m)
    out = []
    b3c = pd.read_csv(os.path.join(B3, "b3_corridor_day_V_D_vco060_r060.csv"))
    out += rows_for("I-55 SB corridor (TMC-day pool parameters)", b3c, pd.read_csv(os.path.join(CO, "td_speed_qvdf_by_day_I55SB.csv")),
                    pd.read_csv(os.path.join(CO, "td_speed_qvdf_mpoc_by_hour_I55SB.csv")), vc(chain),
                    pd.read_csv(os.path.join(CO, "hourly_speed_flow_corridor_I55SB.csv")), vl(chain))
    b3t = pd.read_csv(os.path.join(B3, "b3_tmc_day_V_D_vco060_r060.csv"))
    td = pd.read_csv(os.path.join(TO, "td_speed_qvdf_by_day_qualifying_tmcs.csv"))
    th = pd.read_csv(os.path.join(TO, "td_speed_qvdf_mpoc_by_hour_qualifying_tmcs.csv"))
    fl = pd.read_csv(os.path.join(TO, "hourly_speed_flow_all_tmcs.csv"))
    for tmc in pd.read_csv(os.path.join(TO, "qualifying_tmcs.csv")).tmc:
        out += rows_for(f"TMC {tmc}", b3t[b3t.tmc == tmc], td[td.unit == tmc], th[th.unit == tmc], vc(chain[chain.tmc == tmc]),
                        fl[fl.tmc == tmc], vl(chain[chain.tmc == tmc]))
    d = pd.DataFrame(out, columns=COLS)
    d.to_csv(os.path.join(OUT, "moe_table_I55SB_1202.csv"), index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 45)
    print(d[d.unit.str.startswith("I-55")].drop(columns="note").to_string(index=False))


if __name__ == "__main__":
    main()
