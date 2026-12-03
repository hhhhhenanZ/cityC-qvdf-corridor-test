"""Step 6 (2026-12-02): fill the MPO C link table template (inputs/mpoc_link_table_template.csv) for the 6 qualifying I-55 SB TMCs.
The template is not changed; the filled table is written to mpoc_link_table_I55SB_1202.csv in the test folder (cityC_i55SB_test/) (template columns kept,
one new column per TMC, inserted before mpoc_link_value).
Observed side (per day, then mean over the clear fit days of the TMC; v_co = 0.60 v_f, 1 <= P <= 6 h):
  hourly speed (probe), S3 flow per lane (Cap = 0.78 x MPO C @emcap), t0, t3, P, D = G(t3) - G(t0) per lane (B2/B3 files).
  Observed mean speed 16-18 h: travel-time mean 2 / (1/v_16 + 1/v_17) (arithmetic mean in brackets).
Model side: MPO C's own PM result (period 7, 16-18 h), main-line MPO C links (VDF 2) under the TMC's city links, weighted by
  city-link length: speed = MPO C timau speed (harmonic mean), V = MPO C volume in vehicle equivalents (sum of the 8 class columns)
  per lane, V/C = V / ul2 with MPO C's ul2 = 0.75 @emcap lanes 2 h.
Usage: python s06_mpoc_link_table_1202.py
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
INP, OUT = os.path.join(ROOT, "inputs"), os.path.join(ROOT, "outputs")
TO = os.path.join(OUT, "tmc_level")
RV = 0.60


def clock(h):
    m = int(round(h * 60))
    return f"{m // 60:02d}:{m % 60:02d}"


def main():
    tpl = pd.read_csv(os.path.join(INP, "mpoc_link_table_template.csv"), encoding="utf-8-sig", dtype=str, keep_default_na=False)
    inv = pd.read_csv(os.path.join(INP, "02_corridor_tmcs", "C2_corridor_tmcs_I55SB.csv")).set_index("tmc")
    chain = pd.read_csv(os.path.join(INP, "04_mapping", "chain_I55SB_tmc_city_mpoc.csv"))
    cp = pd.read_csv(os.path.join(INP, "05_network_mpoc_pm", "mpoc_p6_p7_p8_I55SB.csv"))
    cp = cp[(cp.timeperiod == 7) & (cp.vdf == 2)]
    b3 = pd.read_csv(os.path.join(ROOT, "work_1202", "B3", "outputs_P6", "b3_tmc_day_V_D_vco060_r060.csv"))
    hr = pd.read_csv(os.path.join(TO, "hourly_speed_flow_all_tmcs.csv"))
    par = pd.read_csv(os.path.join(TO, "qvdf_params_all_tmcs_I55SB.csv")).set_index("tmc")
    qual = pd.read_csv(os.path.join(TO, "qualifying_tmcs.csv")).tmc.tolist()
    cols = {}
    for tmc in qual:
        iv, pr = inv.loc[tmc], par.loc[tmc]
        lanes, cap, vf = int(iv.lanes), float(iv.C), float(iv.v_f)
        vco = RV * vf
        e = b3[(b3.tmc == tmc) & (b3.pm_class == "clear")].copy()
        h = hr[(hr.tmc == tmc) & hr.date.isin(e.date)]
        sp = h.pivot_table(index="date", columns="hour", values="speed")
        fl = h.pivot_table(index="date", columns="hour", values="flow_per_lane")
        e = e.set_index("date")
        V1, V2 = fl[16].reindex(e.index), fl[17].reindex(e.index)
        V12 = V1 + V2
        v_tt = 2 / (1 / sp[16] + 1 / sp[17])
        v_ar = (sp[16] + sp[17]) / 2
        D = e.D_whole
        band = "F" + np.ceil(e.P_h).astype(int).astype(str)
        bshare = band.value_counts(normalize=True).sort_index()
        # MPO C, period 7, main line, weights = city-link length
        c = chain[chain.tmc == tmc].merge(cp, on="mpoc_id")
        w = c.link_length_m
        cm_speed = w.sum() / (w / c.speed_mph).sum()
        cm_V = np.average(c.V_veq / c.lanes, weights=w)
        cm_VC = np.average(c.V_veq / c.ul2, weights=w)
        cm_ids = " ".join(dict.fromkeys(c.mpoc_id))
        cm_emcap = np.average(c.emcap_vphpl, weights=w)
        obs_tt = v_tt.mean()
        lo = V12.mean() <= cm_V; hi = cm_V <= D.mean()
        day_lo, day_hi = (V12 <= cm_V).mean(), (cm_V <= D).mean()
        med_band = "F" + str(int(np.ceil(e.P_h.median())))
        vals = {
            "link id and name": f"I-55 SB TMC {tmc} ({iv['name']}), probe 2023, S3 flow from speed",
            "link location (id, position, length)": f"TMC {tmc}; seq {int(iv.seq)} of 16 (from Lake Shore Dr); length {iv.length_mi:.2f} mi; "
                                                    f"{chain[chain.tmc == tmc].link_id.nunique()} city links; MPO C links {cm_ids}",
            "data and why this link": "probe hourly speed 2023, clear weekdays; QVDF fit of this TMC passes the rule (status ok, n 1.0-1.3, beta <= 2)",
            "free-flow speed v_f": f"{vf:.0f} mi/h (probe reference speed), used for v_co and the S3 curve",
            "Cap, all lanes": f"{cap * lanes:,.0f} veh/h ({cap:,.0f} x {lanes}; 0.78 x MPO C @emcap {iv.C_mpoc:,.0f})",
            "lanes": f"{lanes}",
            "Cap": f"{cap:.1f} (= 0.78 x @emcap, used for V and D)",
            "cutoff speed v_co": f"{vco:.1f}",
            "model period": "16:00-18:00",
            "t0": clock(e.t0.mean()), "t3": clock(e.t3.mean()), "P = t3 - t0": f"{e.P_h.mean():.2f}",
            "observed mean speed in the model period": f"{obs_tt:.1f} travel-time mean ({v_ar.mean():.1f} arithmetic)",
            "model speed in the model period (1 value)": f"{cm_speed:.1f} (MPO C PM timau, period 7)",
            "percentage error of model speed": f"{100 * (cm_speed - obs_tt) / obs_tt:+.0f}%",
            "recovered V hour 1 of the period": f"{V1.mean():.0f} (V/Cap {V1.mean() / cap:.2f})",
            "recovered V hour 2 of the period": f"{V2.mean():.0f} (V/Cap {V2.mean() / cap:.2f})",
            "observed V 2 hours (16-18)": f"{V12.mean():.0f}",
            "recovered V 2 hours / (2 Cap)": f"{(V12 / (2 * cap)).mean():.2f} (max {(V12 / (2 * cap)).max():.2f})",
            "D": f"{D.mean():.0f}",
            "D / Cap": f"{(D / cap).mean():.2f}",
            "D / (2 Cap)": f"{(D / (2 * cap)).mean():.2f}",
            "model V 2 hours (car equivalent)": f"{cm_V:.0f} (MPO C period 7, sum of the 8 class columns, per lane)",
            "MPO C @emcap (nominal)": f"{cm_emcap:,.0f} veq/h/lane (MPO C link capacity field; nominal maximum)",
            "MPO C capacity in VDF = 0.75 @emcap": f"{0.75 * cm_emcap:,.0f} veq/h/lane (ul2 / (lanes x 2 h); MPO C's own V/C uses it)",
            "model V / C": f"{cm_VC:.2f} (V / (2 h x 0.75 @emcap), per lane)",
            "is recovered V <= model V <= D": f"{'yes' if lo else 'no'} / {'yes' if hi else 'no'} ({V12.mean():.0f} vs {cm_V:.0f} vs {D.mean():.0f}); "
                                              f"days: left {100 * day_lo:.0f}%, right {100 * day_hi:.0f}%",
            "F band = P rounded up to the hour": f"median P {e.P_h.median():.2f} h -> {med_band}; days by band: "
                                                 + ", ".join(f"{k} {100 * v:.0f}%" for k, v in bshare.items()),
            "share of days with V(16-18) <= D": f"{100 * (V12 <= D).mean():.0f}% of days",
            "days used (mean over days)": f"{len(e)}",
            "source file of my tests": "cityC_i55SB_test/outputs/tmc_level/hourly_speed_flow_all_tmcs.csv (hourly speed, S3 flow); "
                                       "work_1202/B3/outputs_P6/b3_tmc_day_V_D_vco060_r060.csv (t0, t3, P, D); "
                                       "inputs/05_network_mpoc_pm/mpoc_p6_p7_p8_I55SB.csv (MPO C period 7)",
            "rule of my tests": "per day, then mean over the clear fit days (episode in 13-23 h, 1 <= P <= 6 h); v_co = 0.60 v_f; "
                                "Cap = 0.78 x MPO C @emcap; hourly data, no gap bridging",
        }
        miss = set(tpl.quantity) - set(vals)
        assert not miss, miss
        cols[f"I55SB_{tmc}_S3"] = vals
    out = tpl.copy()
    # two rows added after "Cap": MPO C's nominal @emcap and MPO C's own capacity 0.75 @emcap (template has no such rows)
    k = out.index[out.quantity == "Cap"][0] + 1
    add = pd.DataFrame({"quantity": ["MPO C @emcap (nominal)", "MPO C capacity in VDF = 0.75 @emcap"], "unit": ["veq/h/lane", "veq/h/lane"]})
    out = pd.concat([out.iloc[:k], add, out.iloc[k:]], ignore_index=True).fillna("")
    pos = list(out.columns).index("mpoc_link_value")
    for i, (kc, v) in enumerate(cols.items()):
        out.insert(pos + i, kc, out.quantity.map(v).fillna(""))
    # label only (the template file is not changed): Test A columns hold counted volumes, Test B / I-55 SB columns recovered ones
    out["quantity"] = out.quantity.replace({"observed V 2 hours (16-18)": "observed / recovered V 2 hours (16-18)"})
    out.to_csv(os.path.join(ROOT, "mpoc_link_table_I55SB_1202.csv"), index=False, encoding="utf-8-sig")
    print(out[["quantity"] + list(cols)].to_string())


if __name__ == "__main__":
    main()
