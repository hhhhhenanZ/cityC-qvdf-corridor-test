#!/bin/bash
# I-55 SB QVDF test, 2026-12-02. Run from the scripts folder. About 1 minute.
set -e
python s01_run_B_steps_1202.py      # episodes, fit days, N-curves, V/D table (original B1-B3 code)
python s02_fit_and_tables_1202.py   # QVDF fits (original C2 code), errors, time-dependent speed, ratios
python s02b_mpoc_speed_1202.py      # MPO C own period speeds (needs inputs from s00b) and the continuous QVDF speed
python s03_figures_1202.py          # figures
python s04_dashboard_1202.py        # outputs/dashboard_I55SB_1202.html
python s05_excel_1202.py            # outputs/results_I55SB_1202.xlsx
python s06_mpoc_link_table_1202.py      # mpoc_link_table_I55SB_1202.csv (test folder) (link table template, 6 qualifying TMCs)
python s07_slides_1202.py && cd .. && pdflatex -interaction=nonstopmode slides_mpoc_link_table_I55SB_1202.tex && pdflatex -interaction=nonstopmode slides_mpoc_link_table_I55SB_1202.tex; cd scripts   # slides_mpoc_link_table_I55SB_1202.pdf (test folder)
python s08_moe_table_1202.py            # outputs/moe_table_I55SB_1202.csv
