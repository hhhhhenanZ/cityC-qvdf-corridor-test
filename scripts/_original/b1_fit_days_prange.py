"""B1 fit days with a P range as one parameter (decision 27, Nov 25).

A corridor-day or TMC-day is a fit day if its whole episode lies in 13:00-23:00 (t0_full >= 13 and t3_full <= 23)
and P_MIN <= P <= P_MAX. Decision 27: P_MIN = 1, P_MAX = 6 h, the rule of the PeMS I-405 and AZ I-10 runs and of the
reference code (reproducible_I10_internal_1124/reference_code/ncurve_corridors.py l.141: complete episode and 1 <= P <= 6 h).
The old rule (decision 1) is P_MIN = 0, P_MAX = 8 (b1_fit_days.py, outputs/ and outputs_vco070/).

The script does not touch the source folder. It copies the B1 episode files of <src dir> into <dst dir> and writes the
fit_day flag and the fit-day summaries there.
Usage: python b1_fit_days_prange.py <src B1 out dir> <dst dir> <Dataset dir> <P_MIN> <P_MAX>
"""
import os
import shutil
import sys

import pandas as pd

SRC, DST, DS = sys.argv[1], sys.argv[2], sys.argv[3]
P_MIN, P_MAX = float(sys.argv[4]), float(sys.argv[5])
os.makedirs(DST, exist_ok=True)
for f in os.listdir(SRC):            # episode files and horizon checks do not depend on the P range; copied unchanged
    if f.endswith(".csv") and not f.startswith("b1_fit_days_") and not f.startswith("b1_vco_"):
        shutil.copy2(os.path.join(SRC, f), os.path.join(DST, f))
once = pd.read_csv(f"{DS}/07_qvdf_cbi/05_compare/corridors/C2_corridor_tmcs.csv")[["tmc", "count_once"]].drop_duplicates("tmc")
for lab in ["corridor_day", "tmc_day"]:
    e = pd.read_csv(f"{DST}/b1_{lab}_episodes_fullday.csv")
    e = e.drop(columns=[c for c in ["fit_day", "gt8h", "began_before_13", "continued_after_23", "P_out_of_range"] if c in e])
    if lab == "tmc_day":   # TMCs that share speeds with a paired TMC are counted once (QVDF_METHOD_RULES M2.6)
        e = e.drop(columns=[c for c in ["count_once"] if c in e]).merge(once, on="tmc", how="left")
    e["began_before_13"] = e.t0_full < 13
    e["continued_after_23"] = e.t3_full > 23
    e["P_out_of_range"] = (e.P < P_MIN) | (e.P > P_MAX)
    e["fit_day"] = ~e.began_before_13 & ~e.continued_after_23 & ~e.P_out_of_range
    e.to_csv(f"{DST}/b1_{lab}_episodes_fullday.csv", index=False)
    if lab == "tmc_day":
        e = e[e.count_once == True]
    inside = e[~e.began_before_13 & ~e.continued_after_23]
    g = e.groupby("corridor_id")
    f = e[e.fit_day].groupby("corridor_id")
    s = pd.DataFrame({"congested": g.size(), "began_before_13": g.began_before_13.sum(),
                      "continued_after_23": g.continued_after_23.sum(),
                      "inside_13_23": inside.groupby("corridor_id").size().reindex(g.size().index, fill_value=0),
                      f"inside_but_P_gt_{P_MAX:g}h": (inside.P > P_MAX).groupby(inside.corridor_id).sum().reindex(g.size().index, fill_value=0),
                      f"inside_but_P_lt_{P_MIN:g}h": (inside.P < P_MIN).groupby(inside.corridor_id).sum().reindex(g.size().index, fill_value=0),
                      "fit_days": g.fit_day.sum(), "fit_pct": (100 * g.fit_day.mean()).round(1),
                      "fit_P_median_h": f.P.median(), "fit_P_max_h": f.P.max(),
                      "fit_t0_median": f.t0.median(), "fit_t3_median": f.t3.median(),
                      "fit_pct_outside_14_20": (100 * e[e.fit_day].assign(o=lambda x: (x.t0 < 14) | (x.t3 > 20)).groupby("corridor_id").o.mean()).round(1)})
    s.insert(0, "P_range", f"{P_MIN:g}-{P_MAX:g} h")
    s.to_csv(f"{DST}/b1_fit_days_{lab}.csv")
    print(lab); print(s.to_string())
