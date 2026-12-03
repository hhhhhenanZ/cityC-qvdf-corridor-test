"""Step 3 (2026-12-02): figures for each qualifying TMC and for the corridor (I-55 SB, v_co = 0.60 v_f, clear fit days).

Per unit, four figures (all from the step-2 tables and the step-1 N-curve files; nothing is refitted here):
  fig_fit_<unit>.png      P vs D/C and speed drop (v_co / v_t2 - 1) vs P: day points, grouped points, fitted QVDF curves
  fig_ncurve_<unit>.png   cumulative departures G(t) and arrivals A(t) = G(t) + mu W(t) (all lanes) on a typical day,
                          with t0, t2, t3, D, P, mu and C; plus hourly flow against the hourly capacity C
  fig_tdspeed_<unit>.png  time-dependent speed: observed hourly speed vs QVDF (continuous and hourly) and MPO C (own period speeds)
  fig_errors_<unit>.png   fitted P vs observed P, fitted v_t2 vs observed v_t2, hourly speed error of QVDF and BPR
Typical day: P equal to the median P, then D/C closest to the median D/C.
Usage: python s03_figures_1202.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
OUT = os.path.join(ROOT, "outputs")
W = os.path.join(ROOT, "work_1202")
INV = pd.read_csv(os.path.join(ROOT, "inputs", "02_corridor_tmcs", "C2_corridor_tmcs_I55SB.csv"))
BLUE, ORANGE, AQUA, INK, GREY, LIGHT = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#8a8984", "#d9d8d4"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#ececea", "grid.linewidth": 0.6, "axes.edgecolor": GREY, "axes.titlesize": 10})
RV = 0.60


def typical(d):
    x = d[d.P == d.P.median()] if (d.P == d.P.median()).any() else d
    return x.iloc[(x.DC - d.DC.median()).abs().argsort().iloc[0]]


def fig_fit(unit, label, f, days, grp, path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].scatter(days.DC, days.P, s=10, c=GREY, alpha=0.35, lw=0, label=f"days (n = {len(days)})")
    ax[0].scatter(grp.DC_mean, grp.P, s=20 + 1.2 * grp.days, c=BLUE, edgecolor="white", lw=1.5, zorder=3, label="grouped points (size = days)")
    x = np.linspace(0.01, max(days.DC.max(), grp.DC_mean.max()) * 1.05, 200)
    ax[0].plot(x, f.f_d * x ** f.n, c=ORANGE, lw=2, label=f"P = {f.f_d:.3f} (D/C)^{f.n:.3f}")
    ax[0].set(xlabel="D/C (whole-episode D, C = 0.78 C_MPOC)", ylabel="P (h)", title="Duration vs D/C", xlim=(0, None), ylim=(0, 7))
    ax[0].legend(fontsize=7.5, loc="lower right")
    y = (days.v_co / days.v_t2 - 1).clip(lower=0)
    ax[1].scatter(days.P, y, s=10, c=GREY, alpha=0.35, lw=0, label="days")
    ax[1].scatter(grp.P, grp.speed_drop_mean, s=20 + 1.2 * grp.days, c=BLUE, edgecolor="white", lw=1.5, zorder=3, label="grouped points")
    p = np.linspace(0.01, 6.5, 200)
    ax[1].plot(p, f.f_p * p ** f.s, c=ORANGE, lw=2, label=f"v_co/v_t2 - 1 = {f.f_p:.3f} P^{f.s:.3f}")
    ax[1].set(xlabel="P (h)", ylabel="v_co / v_t2 - 1", title="Speed drop vs duration", xlim=(0, 6.8), ylim=(0, None))
    ax[1].legend(fontsize=7.5, loc="upper left")
    fig.suptitle(f"{label}: QVDF fit, clear weekdays, 1 <= P <= 6 h\nalpha = {f.alpha:.3f}, beta = {f.beta:.3f}, "
                 f"P MAE {f.P_MAE_min:.1f} min, v_t2 MAE {f.v_t2_MAE_mph:.2f} mph", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_ncurve(label, day, hourly, L, lanes, C_pl, v_co, path):
    """Top: hourly speed with v_co, t0, t2, t3. Bottom left: N-curves, cumulative departures G(t) and arrivals A(t) = G + mu W
    (mu = D/P of this day). Bottom right: hourly flow against C. All lanes."""
    h = hourly.set_index("hour").reindex(range(12, 24))
    q = h.flow_per_lane.values * lanes
    v = h.speed.values
    G = np.concatenate([[0], np.cumsum(np.nan_to_num(q))])                    # at hour edges 12..24
    t0, t2, t3 = int(day.t0), int(day.t2), int(day.t3)
    P, D = t3 - t0, G[t3 - 12] - G[t0 - 12]
    mu = D / P
    tt = L / v
    Wh = np.maximum(tt - L / v_co, 0)
    e0 = 2 * tt[t0 - 13] * tt[t0 - 12] / (tt[t0 - 13] + tt[t0 - 12])
    e3 = 2 * tt[t3 - 13] * tt[t3 - 12] / (tt[t3 - 13] + tt[t3 - 12])
    ta = np.array([t0] + [k + 0.5 for k in range(t0, t3)] + [t3], float)
    Ga = np.array([G[t0 - 12]] + [G[k - 12] + 0.5 * q[k - 12] for k in range(t0, t3)] + [G[t3 - 12]])
    Q = mu * np.array([max(e0 - L / v_co, 0)] + [Wh[k - 12] for k in range(t0, t3)] + [max(e3 - L / v_co, 0)])
    A = Ga + Q
    fig = plt.figure(figsize=(12, 7.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.8, 1], width_ratios=[1.3, 1])
    ax0 = fig.add_subplot(gs[0, :]); ax1 = fig.add_subplot(gs[1, 0]); ax2 = fig.add_subplot(gs[1, 1])
    hr = np.arange(12, 24)
    ax0.step(np.append(hr, 24), np.append(v, v[-1]), where="post", c=BLUE, lw=2)
    ax0.axhline(v_co, c=INK, ls=":", lw=1.1)
    ax0.text(12.05, v_co + 1, f"v_co = 0.60 v_f = {v_co:.1f} mph", fontsize=8)
    ax0.axvspan(t0, t3, color=ORANGE, alpha=0.10, lw=0)
    ax0.set(ylabel="hourly speed v (mph)", xlim=(12, 24), ylim=(0, max(np.nanmax(v), v_co) * 1.15), title=f"Speed, {day.date}")
    te = np.arange(12, 25)
    a, b = max(12, t0 - 1), min(24, t3 + 1)
    k = (te >= a) & (te <= b)
    ax1.plot(te[k], G[k], c=BLUE, lw=2.2, marker="o", ms=4, label="G(t): cumulative departures", zorder=2)
    ax1.plot(ta, A, c=ORANGE, lw=1.6, ls="--", marker="s", ms=4, label="A(t) = G(t) + mu W(t): cumulative arrivals", zorder=3)
    ax1.set(xlabel=f"hour of day\nD = G(t3) - G(t0) = {D:,.0f} veh;  P = {P} h;  mu = D/P = {mu:,.0f} veh/h;  largest A - G = {Q.max():,.0f} veh",
            ylabel="cumulative vehicles since 12:00 (all lanes)", xlim=(a - 0.1, b + 0.1), title="N-curves (all lanes)")
    ax1.legend(fontsize=7.5, loc="upper left")
    ax2.bar(hr + 0.5, q, width=0.85, color=[ORANGE if t0 <= kk < t3 else LIGHT for kk in hr], edgecolor="white")
    ax2.axhline(C_pl * lanes, c=INK, ls="--", lw=1.2)
    ax2.text(12.1, C_pl * lanes * 1.02, f"C = 0.78 x C_MPOC = {C_pl * lanes:,.0f} veh/h", fontsize=7.5)
    ax2.set(xlabel="hour of day", ylabel="hourly flow, all lanes (veh/h)", xlim=(12, 24), ylim=(0, C_pl * lanes * 1.25),
            title="Hourly flow (orange = episode hours)")
    for x in (ax0, ax1, ax2):
        for t, nm in ((t0, "t0"), (t2 + 0.5, "t2"), (t3, "t3")):
            x.axvline(t, c=GREY, lw=0.9, ls="-.", zorder=0)
            x.text(t, 0.03, nm, ha="center", va="bottom", fontsize=8.5, color=INK, transform=x.get_xaxis_transform(),
                   bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"), zorder=6)
    fig.suptitle(f"{label}  |  t0 = {t0}:00, t2 = {t2}:00 (lowest hour), t3 = {t3}:00, D/C = {D / (C_pl * lanes):.2f} h", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def mpoc_steps(ax, c, label=True):
    for (a, b), v in zip(((14, 16), (16, 18), (18, 20)), (c.mpoc_14_16, c.mpoc_16_18, c.mpoc_18_20)):
        ax.plot([a, b], [v, v], c=AQUA, lw=2.2, label="MPO C, own volume and VDF 2 (one speed per 2 h)" if (label and a == 14) else None)


def fig_td(label, hourly_obs, fine, tdh, tday, c, path):
    v_f, v_co = c.v_f, c.v_co
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    o = hourly_obs.groupby("hour").speed
    hrs = np.arange(12, 24)
    ax[0].fill_between(hrs + 0.5, o.quantile(.25).reindex(hrs), o.quantile(.75).reindex(hrs), color=BLUE, alpha=0.12, lw=0, label="observed, 25-75 %")
    ax[0].plot(hrs + 0.5, o.mean().reindex(hrs), c=BLUE, lw=2, marker="o", ms=3, label="observed mean (hourly)")
    fm = fine.groupby("t").v_qvdf.mean()
    ax[0].plot(fm.index, fm.values, c=ORANGE, lw=2, label="QVDF, engine profile (14-20 h)")
    mh = tdh.groupby("hour").v_qvdf.mean()
    ax[0].plot(mh.index + 0.5, mh.values, "s", c=ORANGE, ms=4, label="QVDF, hourly mean")
    mpoc_steps(ax[0], c)
    ho = hourly_obs[hourly_obs.date == tday].set_index("hour").speed.reindex(hrs)
    ax[1].plot(hrs + 0.5, ho, c=BLUE, lw=2, marker="o", ms=3, label="observed (hourly)")
    fd = fine[fine.date == tday]
    ax[1].plot(fd.t, fd.v_qvdf, c=ORANGE, lw=2, label="QVDF, engine profile")
    x = tdh[tdh.date == tday]
    ax[1].plot(x.hour + 0.5, x.v_qvdf, "s", c=ORANGE, ms=4, label="QVDF, hourly mean")
    mpoc_steps(ax[1], c)
    for a in ax:
        a.axhline(v_co, c=INK, lw=0.8, ls=":"); a.text(12.1, v_co + 0.8, f"v_co = {v_co:.1f}", fontsize=7.5)
        a.axhline(v_f, c=INK, lw=0.8, ls=":"); a.text(12.1, v_f + 0.8, f"v_f = {v_f:.1f} (probe reference speed)", fontsize=7.5)
        a.axvspan(14, 20, color="#f3f2ef", zorder=0)
        a.set(xlabel="hour of day", xlim=(12, 24), ylim=(0, v_f * 1.15))
    ax[0].set(ylabel="speed (mph)", title=f"Mean of {tdh.date.nunique()} clear fit days")
    ax[1].set(title=f"Typical day {tday}")
    ax[0].legend(fontsize=6.8, loc="lower right"); ax[1].legend(fontsize=6.8, loc="lower right")
    fig.suptitle(f"{label}: time-dependent speed. Observed hourly speeds at the hour midpoint.", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_err(label, days, tdh, path):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    ax[0].scatter(days.P, days.P_hat, s=10, c=BLUE, alpha=0.4, lw=0)
    ax[0].plot([0, 7], [0, 7], c=INK, lw=0.8)
    ax[0].set(xlabel="observed P (h)", ylabel="QVDF P (h)", xlim=(0, 7), ylim=(0, 9),
              title=f"P: MAE {days.P_err_min.abs().mean():.1f} min, bias {days.P_err_min.mean():+.1f} min")
    lim = max(days.v_t2.max(), days.v_t2_hat.max()) * 1.05
    ax[1].scatter(days.v_t2, days.v_t2_hat, s=10, c=BLUE, alpha=0.4, lw=0)
    ax[1].plot([0, lim], [0, lim], c=INK, lw=0.8)
    ax[1].set(xlabel="observed v_t2 (mph)", ylabel="QVDF v_t2 (mph)", xlim=(0, lim), ylim=(0, lim),
              title=f"v_t2: MAE {days.v_t2_err_mph.abs().mean():.2f} mph, bias {days.v_t2_err_mph.mean():+.2f}")
    e = tdh.assign(err_q=tdh.v_qvdf - tdh.v_obs, err_c=tdh.v_mpoc - tdh.v_obs).groupby("hour")[["err_q", "err_c"]]
    mae = e.apply(lambda x: x.abs().mean())
    w = 0.38
    ax[2].bar(mae.index + 0.5 - w / 2, mae.err_q, width=w, color=ORANGE, label=f"QVDF (all hours {(tdh.v_qvdf - tdh.v_obs).abs().mean():.1f})")
    ax[2].bar(mae.index + 0.5 + w / 2, mae.err_c, width=w, color=AQUA, label=f"MPO C (all hours {(tdh.v_mpoc - tdh.v_obs).abs().mean():.1f})")
    ax[2].set(xlabel="hour of day", ylabel="MAE of hourly speed (mph)", title="Time-dependent speed error, 14-20 h")
    ax[2].legend(fontsize=7.5)
    fig.suptitle(f"{label}: errors on the clear fit days", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    co, to = os.path.join(OUT, "corridor_level"), os.path.join(OUT, "tmc_level")
    fd = os.path.join(co, "figures"); ft = os.path.join(to, "figures")
    os.makedirs(fd, exist_ok=True); os.makedirs(ft, exist_ok=True)
    b2t = pd.read_csv(os.path.join(W, "B2", "outputs_P6", "b2_tmc_day_ncurves_vco060_r060.csv"))
    b2c = pd.read_csv(os.path.join(W, "B2", "outputs_P6", "b2_corridor_day_ncurves_vco060_r060.csv"))
    cps = pd.read_csv(os.path.join(OUT, "mpoc_period_speed_I55SB.csv")).set_index("unit")
    # ---------- corridor (TMC-day pool parameters = network parameters) ----------
    cf = pd.read_csv(os.path.join(co, "qvdf_params_corridor_I55SB.csv"))
    f = cf[(cf.level == "tmc_day") & (cf.day_set == "clear")].iloc[0]
    ed = pd.read_csv(os.path.join(co, "fit_days_errors_corridor_I55SB.csv"))
    grp = pd.read_csv(os.path.join(co, "fit_points_grouped_corridor_I55SB.csv"))
    tdh = pd.read_csv(os.path.join(co, "td_speed_qvdf_mpoc_by_hour_I55SB.csv"))
    fine = pd.read_csv(os.path.join(co, "qvdf_speed_curve_1min_I55SB.csv"))
    lab = "I-55 SB corridor, TMC-day pool (883 TMC-days of 11 TMCs)"
    fig_fit("I55SB", lab, f, ed[ed.fit == "tmc_day"], grp[grp.level == "tmc_day"], os.path.join(fd, "fig_fit_I55SB_pool.png"))
    fig_err(lab, ed[ed.fit == "tmc_day"], tdh, os.path.join(fd, "fig_errors_I55SB_pool.png"))
    cdays = ed[ed.fit == "corridor_day"]
    tday = typical(cdays)
    ch = pd.read_csv(os.path.join(co, "hourly_speed_flow_corridor_I55SB.csv"))
    L = INV.length_mi.sum(); lanes = (INV.length_mi * INV.lanes).sum() / L; C = (INV.length_mi * INV.C).sum() / L
    v_f = L / (INV.length_mi / INV.v_f).sum()
    row = b2c[b2c.date == tday.date].iloc[0]
    fig_ncurve(f"I-55 SB corridor (7.79 mi, space-mean speed, length-weighted lanes {lanes:.2f}), typical clear day",
               row, ch[ch.date == tday.date], L, lanes, C, RV * v_f, os.path.join(fd, "fig_ncurve_I55SB.png"))
    fig_td("I-55 SB corridor, TMC-day pool parameters", ch[ch.date.isin(cdays.date)], fine, tdh, tday.date, cps.loc["I55SB"],
           os.path.join(fd, "fig_tdspeed_I55SB.png"))
    # ---------- qualifying TMCs ----------
    tf = pd.read_csv(os.path.join(to, "qvdf_params_all_tmcs_I55SB.csv"))
    ed = pd.read_csv(os.path.join(to, "fit_days_errors_qualifying_tmcs.csv"))
    grp = pd.read_csv(os.path.join(to, "fit_points_grouped_qualifying_tmcs.csv"))
    th = pd.read_csv(os.path.join(to, "hourly_speed_flow_all_tmcs.csv"))
    tdh = pd.read_csv(os.path.join(to, "td_speed_qvdf_mpoc_by_hour_qualifying_tmcs.csv"))
    fine = pd.read_csv(os.path.join(to, "qvdf_speed_curve_1min_qualifying_tmcs.csv"))
    for tmc in pd.read_csv(os.path.join(to, "qualifying_tmcs.csv")).tmc:
        f = tf[tf.tmc == tmc].iloc[0]
        d = ed[ed.tmc == tmc]
        lab = f"TMC {tmc} ({f['name']}, {f.length_mi:.2f} mi, {int(f.lanes)} lanes)"
        fig_fit(tmc, lab, f, d, grp[grp.tmc == tmc], os.path.join(ft, f"fig_fit_{tmc}.png"))
        fig_err(lab, d, tdh[tdh.unit == tmc], os.path.join(ft, f"fig_errors_{tmc}.png"))
        tday = typical(d)
        row = b2t[(b2t.tmc == tmc) & (b2t.date == tday.date)].iloc[0]
        h = th[th.tmc == tmc]
        fig_ncurve(lab + ", typical clear day", row, h[h.date == tday.date], f.length_mi, f.lanes, f.C, RV * f.v_f,
                   os.path.join(ft, f"fig_ncurve_{tmc}.png"))
        fig_td(lab, h[h.date.isin(d.date)], fine[fine.unit == tmc], tdh[tdh.unit == tmc], tday.date, cps.loc[tmc],
               os.path.join(ft, f"fig_tdspeed_{tmc}.png"))
        assert abs(row.D_veh - row.D * f.lanes) < 1e-6 * row.D_veh
    print("figures done")


if __name__ == "__main__":
    main()
