"""B3: peak-hour volume, period volume and both D definitions side by side, with both QDFs and PLF1.

Input: B2 per-episode files (fit days of B1), scenarios vco060_r060 (v_co = 0.60 v_f, S3 r = 0.60) and
vco070_r070 (v_co = 0.70 v_f, S3 r = 0.70; decision of Nov 22). Units of the names below: per lane (veh/lane,
veh/h/lane); the all-lane versions (veh, veh/h) are listed after them. One name per object:
  V_ph      peak-hour volume in 14:00-20:00 (largest hourly flow), veh/h/lane
  V         period volume 14:00-20:00 (H = 6 h), veh/lane
  D_whole   demand of the whole congestion episode = G(t3) - G(t0), veh/lane (used by the QVDF, decision 4b)
  D_in      the part of D_whole inside 14:00-20:00, veh/lane
  QDF_whole = D_whole / V   (may exceed 1 when the episode runs outside 14-20 h; labelled)
  QDF_in    = D_in / V      (<= 1; rule 4 of the Nov 12 mapping)
  PLF1      = (V / H) / V_ph (decision 4, B4), range [1/H, 1]
All-lane columns (Nov 24; as in the I-10 reference code: q = hourly volume per lane x lanes, C = capacity per lane x lanes),
taken from B2 and kept next to the per-lane columns (per-lane columns unchanged, downstream scripts read them):
  lanes     TMC-day: lanes of the TMC; corridor-day: length-weighted mean lanes of the corridor TMCs (same weights as C)
  D_veh, D_in_veh, V_veh                      veh, all lanes (D_veh = D_whole x lanes)
  V_ph_vph, mu_vph, C_vph                     veh/h, all lanes; C_vph is the hourly capacity 0.78 x MPO C @emcap x lanes,
                                              not a period capacity. Ratios (D/C, mu/C, QDF, PLF1) are unchanged.
                                              0.78 is the detector-measured ratio (2009 detector study); MPO C's BPR-type
                                              functions use 0.75 (ul2 = 0.75 x @emcap x lanes x hours), 4 % lower.
Range checks per episode: PLF1 in [1/6, 1]; QDF_in <= 1; D_in <= D_whole; |D - mu P| / D < 1e-6 (rounding in the B2 files).
Usage: python b3_v_d_table.py <B2 outputs dir> <B3 outputs dir>
"""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
B2, OUT = sys.argv[1], sys.argv[2]
SCEN = {"vco060_r060": "v_co = 0.60 v_f", "vco070_r070": "v_co = 0.70 v_f (S3 r = 0.70)"}
H = 6.0
KEEP = ["corridor_id", "date", "pm_class", "t0", "t2", "t3", "P_h", "outside_14_20", "C", "V_ph", "V_14_20", "D", "D_in_14_20",
        "mu", "D_over_C", "mu_over_C", "QDF_whole", "QDF_in", "PLF1",
        "lanes", "D_veh", "D_in_veh", "V_veh", "V_ph_vph", "mu_vph", "C_vph"]   # all lanes (veh, veh/h)
REN = {"V_14_20": "V", "D": "D_whole", "D_in_14_20": "D_in", "D_over_C": "D_whole_over_C"}
summ = []
for lvl in ["corridor_day", "tmc_day"]:
    for sc, lab in SCEN.items():
        d = pd.read_csv(f"{B2}/b2_{lvl}_ncurves_{sc}.csv")
        keep = (["seq", "tmc"] if lvl == "tmc_day" else []) + KEEP
        t = d[keep].rename(columns=REN).copy()
        t.insert(0, "scenario", sc)
        t["QDF_whole_gt1"] = t.QDF_whole > 1
        t["chk_PLF1_range"] = t.PLF1.between(1 / H - 1e-9, 1 + 1e-9)
        t["chk_QDF_in_le1"] = t.QDF_in <= 1 + 1e-9
        t["chk_Din_le_D"] = t.D_in <= t.D_whole + 1e-9
        t["chk_D_eq_muP"] = (t.D_whole - t.mu * t.P_h).abs() <= 1e-6 * t.D_whole.abs().clip(lower=1)   # B2 files carry ~10 digits
        t.to_csv(f"{OUT}/b3_{lvl}_V_D_{sc}.csv", index=False)
        ok = t.dropna(subset=["V", "V_ph"])
        g = ok.groupby("corridor_id")
        s = pd.DataFrame({
            "episodes": g.size(), "episodes_outside_14_20": g.outside_14_20.sum(),
            "V_ph_median": g.V_ph.median(), "V_median": g.V.median(),
            "D_whole_median": g.D_whole.median(), "D_in_median": g.D_in.median(),
            "D_whole_over_C_median": g.D_whole_over_C.median(),
            "lanes_median": g.lanes.median(), "V_ph_vph_median": g.V_ph_vph.median(), "V_veh_median": g.V_veh.median(),
            "D_veh_median": g.D_veh.median(), "D_in_veh_median": g.D_in_veh.median(), "mu_vph_median": g.mu_vph.median(),
            "C_vph_median": g.C_vph.median(),
            "QDF_whole_median": g.QDF_whole.median(), "QDF_whole_p10": g.QDF_whole.quantile(.1), "QDF_whole_p90": g.QDF_whole.quantile(.9),
            "share_QDF_whole_gt1": g.QDF_whole_gt1.mean(),
            "QDF_in_median": g.QDF_in.median(), "QDF_in_p10": g.QDF_in.quantile(.1), "QDF_in_p90": g.QDF_in.quantile(.9),
            "PLF1_median": g.PLF1.median(), "PLF1_min": g.PLF1.min(), "PLF1_max": g.PLF1.max(),
            "fail_PLF1_range": g.chk_PLF1_range.apply(lambda x: (~x).sum()),
            "fail_QDF_in_le1": g.chk_QDF_in_le1.apply(lambda x: (~x).sum()),
            "fail_Din_le_D": g.chk_Din_le_D.apply(lambda x: (~x).sum()),
            "fail_D_eq_muP": g.chk_D_eq_muP.apply(lambda x: (~x).sum())}).round(4)
        s.insert(0, "scenario", sc); s.insert(0, "level", lvl)
        s["episodes_missing_V"] = t.groupby("corridor_id").V.apply(lambda x: x.isna().sum()).reindex(s.index).fillna(0).astype(int)
        summ.append(s.reset_index())
S = pd.concat(summ)
S.to_csv(f"{OUT}/b3_summary_by_corridor.csv", index=False)
pd.set_option("display.width", 250)
print(S[(S.level == "corridor_day") & (S.corridor_id == "I90I94WB")].T.to_string())
print("checks failing (all levels):", S[["fail_PLF1_range", "fail_QDF_in_le1", "fail_Din_le_D", "fail_D_eq_muP"]].sum().to_dict(), "missing V:", S.episodes_missing_V.sum())

# I-90/94 WB side-by-side figure
fig, axs = plt.subplots(2, 1, figsize=(11, 6.5), sharey=True)
for ax, (sc, lab) in zip(axs, SCEN.items()):
    t = pd.read_csv(f"{OUT}/b3_corridor_day_V_D_{sc}.csv", parse_dates=["date"])
    t = t[t.corridor_id == "I90I94WB"].sort_values("date").reset_index(drop=True)
    x = np.arange(len(t)); w = 0.27
    ax.bar(x - w, t.V_ph_vph, w, label="V_ph, peak-hour volume (veh/h, all lanes)", color="#868e96")
    ax.bar(x, t.D_in_veh, w, label="D_in, episode demand inside 14-20 h (veh, all lanes)", color="#2a6fdb")
    ax.bar(x + w, t.D_veh, w, label="D_whole, whole-episode demand (veh, all lanes)", color="#e8590c")
    ax.plot(x, t.V_veh, color="black", lw=1, label="V, period volume 14-20 h (veh, all lanes)")
    ax.set_title(f"I-90/94 WB, {lab}: {len(t)} fit days; QDF_whole > 1 on {int((t.QDF_whole > 1).sum())} days", fontsize=9)
    step = max(1, len(t) // 12); ax.set_xticks(x[::step]); ax.set_xticklabels(t.date.dt.strftime("%m-%d")[::step], fontsize=7)
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
axs[0].legend(fontsize=7, ncol=2, frameon=False, loc="upper left")
fig.text(0.01, 0.003, "All lanes: per-lane values x length-weighted mean lanes of the corridor TMCs (as in the I-10 reference code).",
         fontsize=7, color="#777777")
fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig(f"{OUT}/b3_I90I94WB_V_D.png", dpi=160)
