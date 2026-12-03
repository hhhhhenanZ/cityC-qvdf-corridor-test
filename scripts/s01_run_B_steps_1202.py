"""Step 1 (2026-12-02): episodes, fit days, N-curves and V/D table for I-55 SB, with the ORIGINAL scripts in _original/.

The original scripts read a Dataset folder with a fixed layout. This script builds a small copy of that layout
(work_1202/DS) from inputs/ (I-55 SB only), then runs, unchanged:
  b1_episodes.py (v_co = 0.60 v_f and 0.70 v_f), b1_horizon_check.py, b1_fit_days_prange.py (1 <= P <= 6 h),
  b2_ncurves.py (NC_FITSET=P6), b3_v_d_table.py.
The 0.70 run is only needed because b2/b3 process both cutoffs; the results we report use v_co = 0.60 v_f.
Usage: python s01_run_B_steps_1202.py      (run from any folder)
"""
import os
import shutil
import subprocess
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
INP = os.path.join(ROOT, "inputs")
ORIG = os.path.join(HERE, "_original")
W = os.path.join(ROOT, "work_1202")
DS = os.path.join(W, "DS")


def build_ds():
    for sub in ["07_qvdf_cbi/05_compare/corridors", "07_qvdf_cbi/01_input/day_lists", "05_weather/date_class", "03_speed/tmc_hourly/parts"]:
        os.makedirs(os.path.join(DS, sub), exist_ok=True)
    shutil.copy2(f"{INP}/02_corridor_tmcs/C2_corridor_tmcs_I55SB.csv", f"{DS}/07_qvdf_cbi/05_compare/corridors/C2_corridor_tmcs.csv")
    shutil.copy2(f"{INP}/03_days_weather/day_list.csv", f"{DS}/07_qvdf_cbi/01_input/day_lists/day_list.csv")
    shutil.copy2(f"{INP}/03_days_weather/date_class.csv", f"{DS}/05_weather/date_class/date_class.csv")
    sp = pd.read_csv(f"{INP}/01_probe_speed/tmc_hourly_I55SB_2023.csv", dtype={"tmc_code": str, "date": str})
    sp["speed"] = sp.speed.astype("float32")          # same dtype as the original parquet parts
    sp["hour"] = sp.hour.astype("int64")
    sp[["tmc_code", "date", "hour", "speed"]].to_parquet(f"{DS}/03_speed/tmc_hourly/parts/part_I55SB.parquet", index=False)
    print("DS built:", len(sp), "speed rows")


def run(args, env=None):
    e = dict(os.environ, **(env or {}))
    print(">>", " ".join(os.path.basename(a) for a in args), flush=True)
    subprocess.run([sys.executable] + args, check=True, env=e, stdout=subprocess.DEVNULL)


def main():
    build_ds()
    B1 = os.path.join(W, "B1")
    for r, d in (("0.60", "outputs"), ("0.70", "outputs_vco070")):
        run([f"{ORIG}/b1_episodes.py", DS, f"{B1}/{d}", r])
        run([f"{ORIG}/b1_horizon_check.py", DS, f"{B1}/{d}"])
        run([f"{ORIG}/b1_fit_days_prange.py", f"{B1}/{d}", f"{B1}/{d}_P6", DS, "1", "6"])
    os.makedirs(f"{W}/B2/outputs_P6", exist_ok=True)
    os.makedirs(f"{W}/B3/outputs_P6", exist_ok=True)
    run([f"{ORIG}/b2_ncurves.py", DS, B1, f"{W}/B2/outputs_P6"], env={"NC_FITSET": "P6"})
    run([f"{ORIG}/b3_v_d_table.py", f"{W}/B2/outputs_P6", f"{W}/B3/outputs_P6"])
    print("done")


if __name__ == "__main__":
    main()
