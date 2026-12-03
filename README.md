# I-55 SB QVDF and N-curve test (2026-12-02)

Reproduces the QVDF results of one corridor, I-55 SB (Stevenson Expressway southbound, 16 probe TMCs, 7.79 mi), with the
original City C code and only this corridor's data. Open **`outputs/dashboard_I55SB_1202.html`** in a browser to see every result.

## Folders

| Folder | What |
|---|---|
| `inputs/` | Data of this corridor only (see `inputs/README_inputs.md`). `07_reference_cityC_fit_P6/` holds the I-55 SB rows of the full City C run, used only as a check, and the high-value thresholds. |
| `scripts/_original/` | Original scripts, logic unchanged (only names in comments replaced; see its README). |
| `scripts/` | `s00` built `inputs/` and `s00b` added MPO C's own period 6-8 link results (`inputs/05_network_mpoc_pm/mpoc_p6_p7_p8_I55SB.csv`); `s01`-`s06` run the test; `run_all_1202.sh` runs them all. |
| `inputs/08_network_run_wAcorr/` | The 54 I-55 SB city links of the network run wAcorr (link-type values and corridor values). |
| `work_1202/` | Intermediate files written by the original B1-B3 scripts (episodes, N-curves, V/D tables). |
| `outputs/tmc_level/` | One fit per TMC, on its own TMC-days. Qualifying TMCs (6 of 16) get tables and figures. |
| `mpoc_link_table_I55SB_1202.csv` | The MPO C link table (`inputs/mpoc_link_table_template.csv`) with one column per qualifying TMC (written by `s06_mpoc_link_table_1202.py`). |
| `outputs/results_I55SB_1202.xlsx` | All result tables in one Excel file (written by `s05_excel_1202.py`). |
| `outputs/corridor_level/` | All TMC-days of the corridor fitted together (TMC-day pool, the values used in the network run), the corridor-day check fit, MPO C links, and the network links of the corridor run. |
| `reference_2009_S3_capacity/` | Copy of the 2009 detector S3 replication: where C = 0.78 x MPO C capacity and v_c = 0.60 v_f come from. |

## Settings

- Clear weekdays of 2023. Cutoff v_co = 0.60 v_f; v_f = median probe reference speed of the TMC.
- Episode: run of hours below v_co that contains the lowest hour t2, within 13-23 h; fit days have the whole episode inside 13-23 h and 1 <= P <= 6 h.
- Flow from speed: S3 model with v_c = 0.60 v_f and C = 0.78 x MPO C @emcap per lane per hour.
- D = G(t3) - G(t0) from the cumulative departure curve; A(t) = G(t) + mu W(t).
- Fit: P = f_d (D/C)^n and v_co/v_t2 - 1 = f_p P^s on points grouped by P, weighted by days; n, s >= 1.
- Qualifying fit: status ok, n 1.0-1.3, beta <= 2, no high-value flag.
- Capacity factors: 0.78 = 2009 City C detector capacity / MPO C capacity; 0.75 = MPO C's own period-capacity factor (ul2 = 0.75 x @emcap x lanes x hours).
- Ratios: V_speed(16-18) / (2 x 0.78 C_MPOC) from the S3 flows (subscript speed = derived from probe speed through the S3 fundamental diagram); MPO C V / (2 x 0.75 C_MPOC), where V is MPO C's PM (16-18 h) volume in car equivalents (sum of the 8 class columns of the MPO C class-volume file; same unit as MPO C's capacity and as our S3 flow). ref_volume of the GMNS link file is vehicles and is kept only for reference.
  S3 flow cannot exceed C, so the first ratio cannot pass 1; the MPO C ratio can.
  The MPO C ratio uses only the 17 main-line MPO C links (VDF 2); the ramp link 21294-21289 (VDF 5) is left out.
- Demand-side ratio, not capped: D_speed / (2 x 0.78 C_MPOC), D_speed = whole-episode demand from the N-curves of the S3 flow. Also A(18) - A(16) / (2 x 0.78 C_MPOC), the arrivals in 16-18 h.

## Speed comparison

QVDF time-dependent speed (speed profile of the network engine TAPLite Link_QueueVDF, smooth shoulders, P = max(f_d (D/C)^n, D/C); step s02b) against MPO C's own speed: MPO C's final link time of periods 6, 7, 8 (14-16, 16-18, 18-20 h) with its own volume in vehicle equivalents and VDF 2 (one speed per 2-hour period).

## Check

`outputs/check_vs_cityC_run_1202.csv`: all 26 fits (corridor and TMC, clear and all days) equal the full City C run
(differences only from rounding in the stored files). The per-day V, D, mu, C, PLF and QDF of step 1 are identical to the full run, and the
QVDF time-dependent speed errors equal the QVDF columns of `c3_corridor_summary` of the full run.

## Use in the network

The network assignment uses these parameters. Main run: highway links take the link-type values. Corridor run (wAcorr):
the 54 city links of I-55 SB take the corridor values (f_d 0.923, n 1.205, f_p 0.306, s 1.222, beta 1.473)
instead of the link-type values (f_d 0.987, n 1.133, f_p 0.320, s 1.162, beta 1.317); see
`inputs/08_network_run_wAcorr/network_links_wAcorr_I55SB.csv` and Table 2 of the QVDF parameter report (not included here).

## Names and data in this folder

- Place names are replaced: the city is "City C", its regional planning agency (MPO) is "MPO C", the probe-speed vendor is "probe",
  the state DOT is "state DOT". Corridor, street and TMC names are kept.
- Not published (see `.gitignore`): the per-day and per-hour tables in `outputs/` that hold probe speeds or values derived
  from them (`hourly_speed_flow_*`, `td_speed_by_hour_*`, `td_speed_by_day_*`, `td_speed_qvdf_by_day_*`,
  `td_speed_qvdf_mpoc_by_hour_*`, `fit_days_errors_*`, `qvdf_speed_curve_1min_*`; `run_all_1202.sh` writes them again);
  `inputs/` (speed and network data), `work_1202/`, `docs/`, `reference_2009_S3_capacity/`,
  and `_private/` (real source paths and the name rules, read by `s00` and `s00b` only).
- To rebuild `inputs/` you need `_private/local_sources.json`; all other steps (`run_all_1202.sh`) need only `inputs/`.
