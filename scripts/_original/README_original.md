# Original scripts (copied 2026-12-02; logic unchanged; place names and personal or internal references in comments replaced)

Source: `Ncurve_tasks_1122/` (City C QVDF / N-curve pipeline, all 22 corridors, fit set P6).
These files are not edited except for place names in comments and paths (replaced on 2026-12-02 for publication; the results are identical before and after). The I-55 SB scripts one level up (`s01_...`, `s02_...`) call them
on a small copy of the data, so the I-55 SB numbers come from the same code.

| File | Original folder | Step |
|---|---|---|
| b1_episodes.py | B_episodes_D_QDF/B1_episodes_13_23/scripts | episodes t0, t2, t3, P (13-23 h) |
| b1_horizon_check.py | same | whole-day start and end of each episode |
| b1_fit_days_prange.py | same | fit days: whole episode in 13-23 h and 1 <= P <= 6 h |
| b2_ncurves.py | B_episodes_D_QDF/B2_D_from_ncurves/scripts | S3 flow, N-curves, D, mu, V, PLF, QDF |
| b3_v_d_table.py | B_episodes_D_QDF/B3_V_and_D_table/scripts | V and D table per episode |
| qvdf_fit_common.py | C_strict_qvdf/C1_first_order/scripts | QVDF fit (grouped points, weights, flags) |
| c3_vs_bpr.py | same | time-dependent speed model (QVDF vs BPR) |

Not used by this test and moved out on 2026-12-02: c1_first_order.py, c2_n_and_s.py, c3_hourly_corridor.py, c4_ncurves.py
(s02 does the C2 fit through qvdf_fit_common.py; s02 rebuilds the hourly corridor speed itself).
