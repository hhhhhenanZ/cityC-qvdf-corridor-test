"""Step 4 (2026-12-02): one self-contained HTML dashboard (figures embedded).
Pages: the corridor (TMC-day pool = parameters used in the network run) and each qualifying TMC.
Every number is read from the step-2 tables. Writes outputs/dashboard_I55SB_1202.html.
Usage: python s04_dashboard_1202.py
"""
import base64
import html
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
OUT = os.path.join(ROOT, "outputs")
CO, TO = os.path.join(OUT, "corridor_level"), os.path.join(OUT, "tmc_level")


def img(p):
    return "data:image/png;base64," + base64.b64encode(open(p, "rb").read()).decode()


def f(x, d=3):
    try:
        if pd.isna(x):
            return "-"
        return f"{x:,.{d}f}"
    except (TypeError, ValueError):
        return html.escape(str(x))


def table(rows, head):
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"


def param_cards(p):
    items = [("f_d", f(p.f_d)), ("n", f(p.n)), ("f_p", f(p.f_p)), ("s", f(p.s)), ("&alpha; = 8/15 f_p f_d<sup>s</sup>", f(p.alpha)),
             ("&beta; = n s", f(p.beta)), ("fit days", f(p.n_days, 0)), ("grouped points", f(p.n_points, 0)),
             ("P MAE (min)", f(p.P_MAE_min, 1)), ("v<sub>t2</sub> MAE (mph)", f(p.v_t2_MAE_mph, 2))]
    return "<div class='cards'>" + "".join(f"<div class='card'><div class='k'>{k}</div><div class='v'>{v}</div></div>" for k, v in items) + "</div>"


def vdc_table(v):
    rows = [("Lanes", f(v.get("lanes", v.get("lanes_lenw")), 2), "network lanes (corridor: length-weighted mean of the TMCs)"),
            ("C, each hour (veh/h, all lanes)", f(v.C_all_lanes_vph, 0), f"0.78 x MPO C @emcap = {f(v.C_per_lane_vph, 0)} veh/h/lane"),
            ("V<sub>speed</sub>, 14-20 h (veh)", f(v.V_14_20_veh_median, 0), "S3 flow from probe speed, median of the fit days"),
            ("D<sub>speed</sub> (veh)", f(v.D_veh_median, 0), "G(t3) - G(t0) of the N-curves from S3 flow, whole episode"),
            ("&mu; = D/P (veh/h)", f(v.mu_vph_median, 0), "discharge rate"),
            ("P (h)", f(v.P_median_h, 1), "median duration"),
            ("D/C (h)", f(v.DC_median, 2), ""),
            ("QDF = D in 14-20 / V", f(v.QDF_in_median, 2), ""),
            ("PLF = (V/6) / peak hour", f(v.PLF1_median, 2), ""),
            ("V<sub>speed</sub>, 16-18 h (veh)", f(v.get("V16_18_veh_median_clear_fitdays", v.get("V16_18_veh_median_fitdays")), 0), "clear fit days"),
            ("<b>V<sub>speed</sub>(16-18) / (2 x 0.78 C<sub>MPO C</sub>)</b>", "<b>" + f(v.get("ratio_obs_V16_18_over_2C_median_clear_fitdays", v.get("ratio_obs_V16_18_over_2C_median_fitdays")), 2) + "</b>",
             f"clear fit days; all {f(v.all_clear_weekdays, 0)} clear weekdays: {f(v.ratio_obs_V16_18_over_2C_median_all_clear_weekdays, 2)}"),
            ("<b>D<sub>speed</sub> / (2 x 0.78 C<sub>MPO C</sub>)</b>", "<b>" + f(v.D_over_2C_median, 2) + "</b>", "whole-episode demand over a 2-hour capacity; not capped at 1"),
            ("Arrivals in 16-18 h, A(18) - A(16) (veh)", f(v.A16_18_veh_median, 0), "arrival curve A = G + mu W"),
            ("A(16-18) / (2 x 0.78 C<sub>MPO C</sub>)", f(v.ratio_A16_18_over_2C_median, 2), f"days above 1: {f(v.pct_days_A_ratio_gt1, 0)} %"),
            ("MPO C volume, 16-18 h (veq)", f(v.mpoc_veq_16_18, 0), "MPO C PM volume in car equivalents (sum of the 8 class columns; medium truck 2, heavy truck 3, bus 3), length-weighted over the main-line links (VDF 2)"),
            ("<b>MPO C volume (veq) / (2 x 0.75 C<sub>MPO C</sub>)</b>", "<b>" + f(v.ratio_mpoc_0p75, 2) + "</b>", f"with 0.78 instead of 0.75: {f(v.ratio_mpoc_0p78, 2)}")]
    return table(rows, ["Item", "Value", "Note"])


def td_table(rows):
    return table(rows, ["Measure (clear fit days)", "observed mean", "QVDF MAE", "MPO C MAE"])


MPOC_NOTE = ("<p class='note'>MPO C: MPO C's own result for periods 6, 7, 8 (14-16, 16-18, 18-20 h): its final link time timau, "
             "from its own volume (vehicle equivalents) and VDF 2 with its own free-flow time (posted speed) and capacity "
             "ul2 = 0.75 @emcap lanes 2 h. One speed per 2-hour period, over the same city links (main-line MPO C links). "
             "QVDF: hourly speed of the fitted model with the observed D of each day, using the speed profile of the network engine "
             "(TAPLite Link_QueueVDF): queue curve inside the congestion window, smooth transition to v<sub>f</sub> at 14:00 and 20:00; "
             "P = max(f<sub>d</sub> (D/C)<sup>n</sup>, D/C). v<sub>f</sub> = probe reference speed.</p>")


def main():
    cf = pd.read_csv(os.path.join(CO, "qvdf_params_corridor_I55SB.csv"))
    pool = cf[(cf.level == "tmc_day") & (cf.day_set == "clear")].iloc[0]
    cday = cf[(cf.level == "corridor_day") & (cf.day_set == "all")].iloc[0]
    cv = pd.read_csv(os.path.join(CO, "V_D_C_ratios_corridor_I55SB.csv")).iloc[0]
    ctd = pd.read_csv(os.path.join(CO, "td_speed_summary_qvdf_mpoc_I55SB.csv"))
    tsum = pd.read_csv(os.path.join(TO, "td_speed_summary_qvdf_mpoc_qualifying_tmcs.csv"))
    tf = pd.read_csv(os.path.join(TO, "qvdf_params_all_tmcs_I55SB.csv"))
    tv = pd.read_csv(os.path.join(TO, "V_D_C_ratios_qualifying_tmcs.csv")).set_index("tmc")
    tdd = pd.read_csv(os.path.join(TO, "td_speed_by_day_qualifying_tmcs.csv"))
    qual = pd.read_csv(os.path.join(TO, "qualifying_tmcs.csv")).tmc.tolist()
    cm = pd.read_csv(os.path.join(CO, "mpoc_links_ratio_I55SB.csv"))
    nl = pd.read_csv(os.path.join(ROOT, "inputs", "08_network_run_wAcorr", "network_links_wAcorr_I55SB.csv"))
    o, n = nl.iloc[0], nl.iloc[0]
    names = {"duration_14_20_h": "Duration in 14-20 h (h)", "v_t2_mph": "Lowest speed v_t2 (mph)", "td_speed_mph": "Hourly speed 14-20 h (mph)",
             "mean_speed_mph": "Mean speed 14-20 h (mph)"}

    pages, opts = [], []
    # corridor page
    fig = lambda n: os.path.join(CO, "figures", n)
    rows = [(names[r.measure], f(r.obs_mean, 2), f(r.MAE_qvdf, 2), f(r.MAE_mpoc, 2)) for r in ctd.itertuples()]
    pages.append(("corr", "I-55 SB corridor (parameters used in the network)", f"""
<p class='lead'>All TMC-days of the corridor fitted together ({f(pool.n_days, 0)} TMC-days of 11 TMCs, 6 grouped points).
These are the I-55 SB values of Table 2 in the QVDF parameter report (not included here)
and the values put on the corridor's 54 city links in the network run. Check fit on the space-mean corridor speed
(one point per corridor-day, all fit days): f_d {f(cday.f_d)}, n {f(cday.n)}, f_p {f(cday.f_p)}, s {f(cday.s)}, &beta; {f(cday.beta)}
({f(cday.n_days, 0)} days; with clear days only it has 3 points and is not fitted). Corridor v<sub>f</sub> = L / &Sigma;(L<sub>i</sub> / v<sub>f,i</sub>) = 67.3 mph, from the probe reference speeds of the 16 TMCs.</p>
{param_cards(pool)}
<div class='two'><div><h3>Volumes, demand and capacity (median of the corridor-day fit days)</h3>{vdc_table(cv)}</div>
<div><h3>Time-dependent speed, QVDF vs MPO C</h3>{td_table(rows)}{MPOC_NOTE}</div></div>
<h3>QVDF fit</h3><img src='{img(fig("fig_fit_I55SB_pool.png"))}'>
<h3>N-curves on a typical day</h3><img src='{img(fig("fig_ncurve_I55SB.png"))}'>
<h3>Time-dependent speed</h3><img src='{img(fig("fig_tdspeed_I55SB.png"))}'>
<h3>Errors</h3><img src='{img(fig("fig_errors_I55SB_pool.png"))}'>"""))
    opts.append(("corr", "Corridor: I-55 SB (all TMCs together)"))
    for tmc in qual:
        p = tf[tf.tmc == tmc].iloc[0]
        v = tv.loc[tmc].copy()
        g = tdd[tdd.tmc == tmc]
        rows = [(names[r.measure], f(r.obs_mean, 2), f(r.MAE_qvdf, 2), f(r.MAE_mpoc, 2)) for r in tsum[tsum.unit == tmc].itertuples()]
        fig = lambda n: os.path.join(TO, "figures", n)
        pages.append((tmc, f"TMC {tmc}: {p['name']}", f"""
<p class='lead'>Seq {int(p.seq)} of 16, {f(p.length_mi, 2)} mi, {int(p.lanes)} lanes, v_f {f(p.v_f, 0)} mph. Own TMC-days only.
v_f = probe reference speed of the TMC (constant all year). Rule: {html.escape(p.rule_note)}. MPO C links: {html.escape(str(v.get('mpoc_ids', '-')))}.</p>
{param_cards(p)}
<div class='two'><div><h3>Volumes, demand and capacity (median of the fit days)</h3>{vdc_table(v)}</div>
<div><h3>Time-dependent speed, QVDF vs MPO C</h3>{td_table(rows)}{MPOC_NOTE}</div></div>
<h3>QVDF fit</h3><img src='{img(fig(f"fig_fit_{tmc}.png"))}'>
<h3>N-curves on a typical day</h3><img src='{img(fig(f"fig_ncurve_{tmc}.png"))}'>
<h3>Time-dependent speed</h3><img src='{img(fig(f"fig_tdspeed_{tmc}.png"))}'>
<h3>Errors</h3><img src='{img(fig(f"fig_errors_{tmc}.png"))}'>"""))
        opts.append((tmc, f"TMC {tmc} - {p['name']}"))

    # overview of the qualifying TMCs (the full list of 16 is in the Excel file)
    ov = [(int(r.seq), r.tmc, html.escape(str(r["name"])), f(r.length_mi, 2), int(r.lanes), f(r.v_f, 0), f(r.n_days, 0), f(r.n_points, 0),
           f(r.f_d), f(r.n), f(r.f_p), f(r.s), f(r.alpha), f(r.beta), f(r.P_MAE_min, 1), f(r.v_t2_MAE_mph, 2))
          for _, r in tf[tf.passes_rule].iterrows()]
    cmr = [(r.mpoc_id + ("" if r.mainline else " (ramp, not used)"), int(r.mpoc_vdf), int(r.lanes), f(r.emcap_vphpl, 0), f(r.mpoc_vehicles_16_18, 0), f(r.mpoc_veq_16_18, 0),
            f(r.ratio_mpoc_0p75, 2), f(r.ratio_mpoc_0p78, 2)) for r in cm.itertuples()]
    iqd = pd.read_csv(os.path.join(OUT, "inequality_check_I55SB.csv"))
    iq = [(r.unit, f(r.days, 0), f(r.P_median_h, 1), f(r.obs_V16_18_over_2C_median, 2), f(r.mpoc_veq_over_2C, 2), f(r.D_over_2C_median, 2),
           f(r.pct_obs_le_mpoc, 0), f(r.pct_mpoc_le_D, 0), f(r.pct_both, 0), "yes" if r.median_holds else "no") for r in iqd.itertuples()]
    over = f"""
<h3>The 6 qualifying TMCs (clear weekdays)</h3>
{table(ov, ["seq", "TMC", "name", "mi", "lanes", "v_f (mph)", "fit days", "points", "f_d", "n", "f_p", "s", "&alpha;", "&beta;", "P MAE (min)", "v<sub>t2</sub> MAE (mph)"])}
<p class='note'>Qualifying = status ok, n 1.0-1.3, &beta; &le; 2, no high-value flag (s = 1 allowed). All 16 TMCs, with the reason a TMC is not used,
are in <a href='results_I55SB_1202.xlsx'>results_I55SB_1202.xlsx</a> (sheet "all_16_tmcs").</p>
<h3>Inequality check (clear fit days)</h3>
<p class='lead'>V<sub>speed</sub>(16-18) / (2 x 0.78 C<sub>MPO C</sub>) &nbsp;&le;&nbsp; V<sub>MPO C</sub>(16-18) / (2 x 0.78 C<sub>MPO C</sub>) &nbsp;&le;&nbsp; D<sub>speed</sub> / (2 x 0.78 C<sub>MPO C</sub>)</p>
<p class='note'>All three terms are ratios to the same 2-hour capacity, 2 h x 0.78 C<sub>MPO C</sub> (C<sub>MPO C</sub> = MPO C @emcap, veq/h/lane), so the
inequality is the same as V<sub>speed</sub>(16-18) &le; V<sub>MPO C</sub>(16-18) &le; D<sub>speed</sub>, all per lane in the unit of C (vehicle equivalents).
V<sub>speed</sub>(16-18): flow 16:00-18:00 recovered from probe speed with the S3 curve (per lane, capped at C).
V<sub>MPO C</sub>(16-18): MPO C's assigned PM volume, period 7, in vehicle equivalents (sum of the 8 class columns), per lane, length-weighted over the main-line MPO C links.
D<sub>speed</sub>: whole-episode demand G(t3) - G(t0) from the N-curves built with the same S3 flow (per lane). The subscript <i>speed</i> marks quantities derived from probe speed through the S3 fundamental diagram. The table gives medians over the days and the share of days on which each side holds.</p>
{table(iq, ["unit", "days", "P median (h)", "V<sub>speed</sub>(16-18) / (2 x 0.78 C)", "V<sub>MPO C</sub>(16-18) / (2 x 0.78 C)", "D<sub>speed</sub> / (2 x 0.78 C)",
            "left side holds (% days)", "right side holds (% days)", "both hold (% days)", "holds at the medians"])}
<p class='note'>On days with a short episode D<sub>speed</sub> can be below a 2-hour volume, so the right side is meaningful only when the episode covers 16-18 h.</p>
<h3>MPO C links on the corridor (PM, 16-18 h)</h3>
{table(cmr, ["MPO C link (i-j)", "VDF", "lanes", "@emcap (veq/h/lane)", "vehicles", "veq", "veq/(2 x 0.75 C)", "veq/(2 x 0.78 C)"])}"""

    sel = "".join(f"<option value='{k}'>{html.escape(t)}</option>" for k, t in opts)
    body = "".join(f"<section id='p_{k}' class='page'><h2>{html.escape(t)}</h2>{c}</section>" for k, t, c in pages)
    doc = f"""<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>I-55 SB QVDF test (Dec 2, 2026)</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;margin:0;color:#0b0b0b;background:#fafaf8}}
header{{background:#fff;border-bottom:1px solid #e4e3df;padding:14px 28px;position:sticky;top:0;z-index:2}}
h1{{font-size:20px;margin:0 0 6px}} h2{{font-size:17px;margin:18px 0 6px}} h3{{font-size:14px;margin:18px 0 6px}}
main{{padding:6px 28px 40px;max-width:1500px}}
select{{font-size:14px;padding:5px 8px;min-width:420px}}
.lead{{max-width:1100px;line-height:1.45}} .note{{color:#5d5c58;font-size:12.5px;max-width:1100px}}
.cards{{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0}}
.card{{background:#fff;border:1px solid #e4e3df;border-radius:6px;padding:8px 12px;min-width:105px}}
.card .k{{font-size:11.5px;color:#5d5c58}} .card .v{{font-size:18px;font-weight:600}}
table{{border-collapse:collapse;background:#fff;font-size:12.5px;margin:4px 0}}
th,td{{border:1px solid #e4e3df;padding:4px 8px;text-align:left}} th{{background:#f3f2ef}}
.two{{display:flex;gap:28px;flex-wrap:wrap}} img{{max-width:100%;border:1px solid #e4e3df;background:#fff}}
.page{{display:none}} .page.on{{display:block}}
</style></head><body>
<header><h1>I-55 SB (Stevenson Expressway southbound): QVDF and N-curve test</h1>
<label>Show: <select id='sel'>{sel}</select></label></header>
<main>
<p class='lead'>Data: probe hourly speed of 2023, 16 TMCs, 7.79 mi; clear weekdays. Episode: hours below v_co = 0.60 v_f within 13-23 h,
1 &le; P &le; 6 h. Flow from speed with the S3 model (v_c = 0.60 v_f, C = 0.78 x MPO C capacity per lane per hour; 0.78 comes from the
2009 City C detector data, see <a href='../reference_2009_S3_capacity/README.md'>reference_2009_S3_capacity</a>). D = G(t3) - G(t0)
from the N-curves. Fit: P = f_d (D/C)<sup>n</sup>, v_co/v_t2 - 1 = f_p P<sup>s</sup>, weighted by days, n, s &ge; 1. MPO C's own period
capacity uses 0.75 x @emcap. The same code and data give the same numbers as the full City C run
(<code>outputs/check_vs_cityC_run_1202.csv</code>; differences only from rounding in the stored files).</p>
<p class='note'>Note on the two ratios: V<sub>speed</sub>(16-18) comes from S3 flow, which cannot exceed C, so its ratio cannot pass 1; the MPO C ratio can. The MPO C ratio uses only the 17 main-line MPO C links (VDF 2); the ramp link 21294-21289 (VDF 5) is left out. D<sub>speed</sub> is not capped by C, so D<sub>speed</sub> / (2 x 0.78 C) is the demand-side number to set beside the MPO C ratio.</p>
{body}
{over}
<h3>How these parameters are used next</h3>
<p class='lead'>The network assignment uses these QVDF parameters. In the main run, every highway link takes the link-type values
(Table 1 of the QVDF parameter report (not included here)). In the corridor run, the 54 city links of
I-55 SB take the corridor values above (Table 2 of the report), because the fit passes the rule; corridors whose fit does not pass
keep the link-type values. Network link file of the corridor run, I-55 SB ({len(nl)} links,
<code>inputs/08_network_run_wAcorr/network_links_wAcorr_I55SB.csv</code>):</p>
{table([("link-type values (main run)", f(o.vdf_cd_old), f(o.vdf_n_old), f(o.vdf_cp_old), f(o.vdf_s_old), f(o.vdf_alpha_old), f(o.vdf_beta_old)),
        ("I-55 SB corridor values (corridor run)", f(n.vdf_cd), f(n.vdf_n), f(n.vdf_cp), f(n.vdf_s), f(n.vdf_alpha), f(n.vdf_beta))],
       ["", "f_d", "n", "f_p", "s", "&alpha;", "&beta;"])}
</main>
<script>
const s=document.getElementById('sel');
function show(){{document.querySelectorAll('.page').forEach(p=>p.classList.toggle('on',p.id==='p_'+s.value));}}
s.addEventListener('change',show); show();
</script></body></html>"""
    path = os.path.join(OUT, "dashboard_I55SB_1202.html")
    open(path, "w", encoding="utf-8").write(doc)
    print(path, round(os.path.getsize(path) / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
