"""Step 5 (2026-12-02): one Excel file with the result tables of the dashboard (values copied from the step-2 csv files).
Writes outputs/results_I55SB_1202.xlsx.  Usage: python s05_excel_1202.py
"""
import os

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
OUT = os.path.join(ROOT, "outputs")
CO, TO = os.path.join(OUT, "corridor_level"), os.path.join(OUT, "tmc_level")
PCOL = ["f_d", "n", "f_p", "s", "alpha", "beta", "n_days", "n_points", "P_MAE_min", "P_bias_min", "v_t2_MAE_mph", "v_t2_bias_mph", "status", "flags", "rule_note"]


def main():
    cf = pd.read_csv(os.path.join(CO, "qvdf_params_corridor_I55SB.csv"))
    tf = pd.read_csv(os.path.join(TO, "qvdf_params_all_tmcs_I55SB.csv"))
    inv_cols = ["seq", "tmc", "name", "length_mi", "lanes", "C_mpoc", "C", "v_f"]
    sheets = {
        "corridor_params": cf[["fit_name", "level", "day_set"] + PCOL],
        "qualifying_tmc_params": tf[tf.passes_rule][inv_cols + PCOL],
        "all_16_tmcs": tf[inv_cols + ["count_once", "same_speed_as", "passes_rule"] + PCOL],
        "V_D_C_corridor": pd.read_csv(os.path.join(CO, "V_D_C_ratios_corridor_I55SB.csv")),
        "V_D_C_tmcs": pd.read_csv(os.path.join(TO, "V_D_C_ratios_qualifying_tmcs.csv")),
        "speed_errors_corridor": pd.read_csv(os.path.join(CO, "td_speed_summary_qvdf_mpoc_I55SB.csv")),
        "speed_errors_tmcs": pd.read_csv(os.path.join(TO, "td_speed_summary_qvdf_mpoc_qualifying_tmcs.csv")),
        "mpoc_period_speed": pd.read_csv(os.path.join(OUT, "mpoc_period_speed_I55SB.csv")),
        "fit_points_corridor": pd.read_csv(os.path.join(CO, "fit_points_grouped_corridor_I55SB.csv")),
        "fit_points_tmcs": pd.read_csv(os.path.join(TO, "fit_points_grouped_qualifying_tmcs.csv")),
        "inequality_check": pd.read_csv(os.path.join(OUT, "inequality_check_I55SB.csv")),
        "mpoc_links": pd.read_csv(os.path.join(CO, "mpoc_links_ratio_I55SB.csv")),
        "network_links_wAcorr": pd.read_csv(os.path.join(ROOT, "inputs", "08_network_run_wAcorr", "network_links_wAcorr_I55SB.csv")),
    }
    notes = pd.DataFrame({"item": [
        "Corridor", "Data", "Fit", "Qualifying TMC", "C", "v_f", "Ratios", "MPO C speed", "QVDF speed", "Source"], "note": [
        "I-55 SB (Stevenson Expressway southbound), 16 probe TMCs, 7.79 mi",
        "probe hourly speed 2023, clear weekdays; v_co = 0.60 v_f; whole episode in 13-23 h and 1 <= P <= 6 h",
        "P = f_d (D/C)^n, v_co/v_t2 - 1 = f_p P^s; points grouped by P, weighted by days; n, s >= 1; alpha = 8/15 f_p f_d^s, beta = n s",
        "status ok, n 1.0-1.3, beta <= 2, no high-value flag (s = 1 allowed)",
        "0.78 x MPO C @emcap per lane per hour (0.78 from the 2009 City C detector data); MPO C's own period capacity uses 0.75",
        "TMC: probe reference speed (constant all year); corridor: L / sum(L_i / v_f,i) = 67.3 mph",
        "V_speed(16-18)/(2 x 0.78 C) and D_speed/(2 x 0.78 C), both from probe speed through the S3 curve; MPO C V/(2 x 0.75 C), V = PM volume in car equivalents (sum of the 8 class columns), main-line MPO C links (VDF 2) only",
        "MPO C's own final link time timau of periods 6, 7, 8 (14-16, 16-18, 18-20 h): own volume in veq, VDF 2, own free-flow time and ul2 = 0.75 emcap lanes 2 h; one speed per 2-hour period",
        "fitted QVDF with the observed D of each day, speed profile of the network engine (TAPLite Link_QueueVDF, smooth shoulders), P = max(f_d (D/C)^n, D/C); hourly speeds and a 1-min curve",
        "csv files in outputs/corridor_level and outputs/tmc_level; scripts s01-s05 in scripts/"]})
    path = os.path.join(OUT, "results_I55SB_1202.xlsx")
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        notes.to_excel(w, sheet_name="README", index=False)
        for k, v in sheets.items():
            v.round(4).to_excel(w, sheet_name=k, index=False)
    wb = load_workbook(path)
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for c in row:
                c.font = Font(name="Arial", size=10, bold=(c.row == 1))
                if c.row == 1:
                    c.fill = PatternFill("solid", fgColor="F3F2EF")
        for col in ws.columns:
            n = max(len(str(c.value)) if c.value is not None else 0 for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(max(10, n + 2), 60 if ws.title != "README" else 120)
        ws.freeze_panes = "A2"
    wb.save(path)
    print(path)


if __name__ == "__main__":
    main()
