"""Shared data loading and QVDF fitting for C1 (n = s = 1) and C2 (n, s >= 1), City C, B1 fit days.

QVDF (QVDF_METHOD_RULES M5.1): P = f_d (D/C)^n ; v_co / v_t2 - 1 = f_p P^s ; alpha = theta f_p f_d^s, theta = 8/15 ; beta = n s.
D = whole-episode D (decision 4b), taken from B3 (D_whole_over_C); v_co, v_t2 from B2.
Fit filter and weights as M5.2-M5.3 (qvdf_rules.stepwise):
  R1  fit days: days of the sample with P <= mean P + 2 SD
  R2  one point per P value (mean D/C; mean of v_co/v_t2 - 1, floored at 0), weighted by its number of days (sigma = 1/sqrt(days))
Bounds as M5.6: f_d, f_p in [0, 10]; n, s in [lb, 10].
Reliability as M6.1, M6.2, M6.5: not fitted (< 20 days or < 4 points); unreliable (f_d or f_p at 0, any at 10, n > 2.0, f_d < 0.5,
or s fitted without bounds < 0.05); a value at the lower bound 1 is accepted but flagged.
Errors in sample as evaluate.errs (M8): on every day of the sample, P_hat = f_d (D/C)^n, v_hat = v_co / (1 + f_p P_hat^s).
"""
import os as _os_fitset
# Fit-day set (decision 27, Nov 25). NC_FITSET unset = old rule (whole episode in 13-23 h, P <= 8 h; outputs/);
# NC_FITSET=P6 = whole episode in 13-23 h and 1 <= P <= 6 h (outputs_P6/). Other values write outputs_<value>/.
SFX = ("_" + _os_fitset.environ["NC_FITSET"]) if _os_fitset.environ.get("NC_FITSET") else ""
import os

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

THETA = 8 / 15
FIT_SD = 2.0
BOUND_EPS = 1e-3
MIN_DAYS, MIN_POINTS = 20, 4
N_MAX_PLAUSIBLE, FD_MIN, S_MIN = 2.0, 0.5, 0.05
SCENARIOS = ["vco060_r060", "vco070_r070"]
SCEN_LABEL = {"vco060_r060": "v_co = 0.60 v_f (S3 r = 0.60)", "vco070_r070": "v_co = 0.70 v_f (S3 r = 0.70)"}
# Kennedy rehabilitation, state DOT stage I (decision 10): work from 2023-03-20, reversible
# lanes inbound only, stage I ended 2023-12-10. Periods: before (to 03-17), construction (03-20 to 12-08), after (from 12-11).
CONSTRUCTION = ("2023-03-20", "2023-12-08")
PERIODS = ["before", "construction", "after"]
SPLIT_CORRIDORS = ["I90I94WB", "I90I94EB"]

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.abspath(os.path.join(HERE, "..", "..", ".."))          # Ncurve_tasks_1122
ROOT = os.path.abspath(os.path.join(TASK, "..", "..", ".."))          # materails_tensor_city_1005
B2 = os.path.join(TASK, "B_episodes_D_QDF", "B2_D_from_ncurves", "outputs" + SFX)
B3 = os.path.join(TASK, "B_episodes_D_QDF", "B3_V_and_D_table", "outputs" + SFX)
INV = os.path.join(ROOT, "Dataset", "07_qvdf_cbi", "05_compare", "corridors", "C2_corridor_tmcs.csv")


def load(scenario, level):
    """One row per fit episode (B1 fit days; TMC-day rows are count-once TMCs). level: 'tmc_day' or 'corridor_day'."""
    keys = ["corridor_id", "date"] + (["tmc"] if level == "tmc_day" else [])
    b3 = pd.read_csv(os.path.join(B3, f"b3_{level}_V_D_{scenario}.csv"))
    b2 = pd.read_csv(os.path.join(B2, f"b2_{level}_ncurves_{scenario}.csv"), usecols=keys + ["v_f", "v_co", "v_t2"])
    d = b3.merge(b2, on=keys, how="left", validate="one_to_one")
    assert d.v_t2.notna().all()
    if level == "tmc_day":
        inv = pd.read_csv(INV, usecols=["corridor_id", "tmc", "link_type"])
        d = d.merge(inv, on=["corridor_id", "tmc"], how="left", validate="many_to_one")
        assert d.link_type.notna().all()
    d["P"] = d.P_h.astype(float)
    d["DC"] = d.D_whole_over_C.astype(float)
    d["y"] = d.v_co / d.v_t2 - 1
    d["clear"] = d.pm_class.eq("clear")
    d["period"] = np.where(d.date < CONSTRUCTION[0], "before", np.where(d.date <= CONSTRUCTION[1], "construction", "after"))
    return d


def power(x, a, b):
    return a * np.power(x, b)


def _fit(x, y, w, b_lb, b_fixed=None):
    """y = a x^b, a in [0, 10]; b in [b_lb, 10], or b fixed. Weighted by w (sigma = 1/sqrt(w)). Returns (a, b)."""
    sig = 1 / np.sqrt(w)
    if b_fixed is not None:
        popt, _ = curve_fit(lambda xx, a: a * np.power(xx, b_fixed), x, y, p0=[1.0], bounds=([0], [10]), sigma=sig)
        return float(popt[0]), float(b_fixed)
    p0 = [1.0, max(b_lb, 1.0) + 0.1]
    popt, _ = curve_fit(power, x, y, p0=p0, bounds=([0, b_lb], [10, 10]), sigma=sig, maxfev=20000)
    return float(popt[0]), float(popt[1])


def fit_days(d):
    """R1 (M5.2): P <= mean P + 2 SD over the sample."""
    if len(d) < 2:
        return d
    return d[d.P <= d.P.mean() + FIT_SD * d.P.std()]


def points(d):
    """R2 (M5.3): one point per P value, weighted by days."""
    t = fit_days(d)
    g = t.groupby("P").agg(DC=("DC", "mean"), y=("y", "mean"), days=("y", "size")).reset_index()
    g["y"] = g.y.clip(lower=0)
    return g


def fit(d, mode):
    """mode 'C1': n = s = 1 fixed. mode 'C2': n >= 1 (hard bound), s >= 1 (bound, with free-fit flag)."""
    g = points(d)
    out = dict(n_days=len(d), n_days_fit=int(g.days.sum()), n_points=len(g),
               P_mean_h=d.P.mean(), DC_mean=d.DC.mean(), mu_over_C_mean=d.mu_over_C.mean(), v_t2_mean=d.v_t2.mean())
    if len(g) < 2:
        return out
    x, P, y, w = g.DC.values, g.P.values, g.y.values, g.days.values.astype(float)
    if mode == "C1":
        f_d, n = _fit(x, P, w, 1.0, b_fixed=1.0)
        f_p, s = _fit(P, y, w, 1.0, b_fixed=1.0)
    else:
        f_d, n = _fit(x, P, w, 1.0)
        f_p, s = _fit(P, y, w, 1.0)
    # free fits on the same points (exponent lower bound 0): for the bound flags and M6.5
    try:
        out["n_free"] = _fit(x, P, w, 0.0)[1]
    except RuntimeError:
        out["n_free"] = np.nan
    try:
        out["s_free"] = _fit(P, y, w, 0.0)[1]
    except RuntimeError:
        out["s_free"] = np.nan
    out.update(f_d=f_d, n=n, f_p=f_p, s=s, alpha=THETA * f_p * f_d ** s, beta=n * s, inv_f_d=1 / f_d if f_d > 0 else np.nan)
    out.update(errors(d, f_d, n, f_p, s))
    return out


def predict(d, f_d, n, f_p, s):
    P_hat = f_d * np.power(d.DC, n)
    v_hat = d.v_co / (1 + f_p * np.power(P_hat, s))
    v_hat_obsP = d.v_co / (1 + f_p * np.power(d.P, s))
    return P_hat, v_hat, v_hat_obsP


def errors(d, f_d, n, f_p, s):
    P_hat, v_hat, v_obs = predict(d, f_d, n, f_p, s)
    return dict(P_MAE_min=float((P_hat - d.P).abs().mean() * 60),
                P_bias_min=float((P_hat - d.P).mean() * 60),
                v_t2_MAE_mph=float((v_hat - d.v_t2).abs().mean()),
                v_t2_bias_mph=float((v_hat - d.v_t2).mean()),
                v_t2_MAE_obsP_mph=float((v_obs - d.v_t2).abs().mean()))


def flags(r, mode):
    """Status and flags of one fit row (M6.1, M6.2, M6.5, bounds)."""
    if r.get("n_days", 0) < MIN_DAYS or r.get("n_points", 0) < MIN_POINTS or pd.isna(r.get("f_d")):
        return "not fitted", f"M6.1: {int(r.get('n_days', 0))} days, {int(r.get('n_points', 0))} points (need >= {MIN_DAYS}, >= {MIN_POINTS})"
    f, bad = [], []
    for k in ("f_d", "f_p"):
        if r[k] <= BOUND_EPS:
            bad.append(f"{k} at 0")
        if r[k] >= 10 - BOUND_EPS:
            bad.append(f"{k} at 10")
    for k in ("n", "s"):
        if r[k] >= 10 - BOUND_EPS:
            bad.append(f"{k} at 10")
    if mode == "C2":
        if r["n"] <= 1 + BOUND_EPS:
            f.append(f"n at lower bound 1 (free n {r['n_free']:.2f})")
        if r["s"] <= 1 + BOUND_EPS:
            f.append(f"s at lower bound 1 (free s {r['s_free']:.2f})")
    if r["n"] > N_MAX_PLAUSIBLE:
        bad.append(f"n > {N_MAX_PLAUSIBLE}")
    if r["f_d"] < FD_MIN:
        bad.append(f"f_d < {FD_MIN}")
    if not pd.isna(r.get("s_free")) and r["s_free"] < S_MIN:
        bad.append(f"no trend of lowest speed with P (free s {r['s_free']:.2f} < {S_MIN}, M6.5)")
    status = "unreliable" if bad else "ok"
    return status, "; ".join(bad + f)


def run_fits(mode, include_tmc=False):
    """All fits of one sub-task, both scenarios. Returns (fits table, day-level points table)."""
    rows, pts = [], []

    def add(d, scenario, level, unit_kind, unit, day_set, period="all"):
        r = dict(scenario=scenario, level=level, unit_kind=unit_kind, unit=unit, day_set=day_set, period=period)
        r.update(fit(d, mode))
        r["status"], r["flags"] = flags(r, mode)
        rows.append(r)
        return r

    for sc in SCENARIOS:
        for level in ("tmc_day", "corridor_day"):
            d = load(sc, level)
            d["scenario"], d["level"] = sc, level
            pts.append(d)
            for day_set, sub in (("clear", d[d.clear]), ("all", d)):
                if level == "tmc_day":
                    for lt, g in sub.groupby("link_type"):
                        add(g, sc, level, "link_type", f"type{int(lt)}", day_set)
                for cid, g in sub.groupby("corridor_id"):
                    add(g, sc, level, "corridor", cid, day_set)
                    if cid in SPLIT_CORRIDORS:
                        for per, gp in g.groupby("period"):
                            add(gp, sc, level, "corridor", cid, day_set, per)
                if include_tmc and level == "tmc_day":
                    for tmc, g in sub.groupby("tmc"):
                        add(g, sc, level, "tmc", tmc, day_set)
    t = pd.DataFrame(rows)
    p = pd.concat(pts, ignore_index=True)
    return t, p


def common_day_errors(fits, pts, mode_name):
    """Errors of the link-type and corridor fits on the unit-days that are fit episodes in both scenarios (clear, all periods)."""
    out = []
    for level, kind, ucol in (("tmc_day", "link_type", "link_type"), ("corridor_day", "corridor", "corridor_id")):
        p = pts[(pts.level == level) & pts.clear].copy()
        if kind == "link_type":
            p["unit"] = "type" + p.link_type.astype(int).astype(str)
        else:
            p["unit"] = p.corridor_id
        key = ["unit", "corridor_id", "date"] + (["tmc"] if level == "tmc_day" else [])
        fitted = fits[(fits.level == level) & (fits.unit_kind == kind) & (fits.day_set == "clear") & (fits.period == "all")
                      & (fits.status != "not fitted")]
        both_fit = set(fitted.groupby("unit").scenario.nunique().loc[lambda x: x == 2].index)
        p = p[p.unit.isin(both_fit)]
        k60 = set(map(tuple, p[p.scenario == SCENARIOS[0]][key].values))
        k70 = set(map(tuple, p[p.scenario == SCENARIOS[1]][key].values))
        both = k60 & k70
        p = p[[tuple(v) in both for v in p[key].values]]
        for (unit, sc), g in p.groupby(["unit", "scenario"]):
            f = fits[(fits.scenario == sc) & (fits.level == level) & (fits.unit_kind == kind) & (fits.unit == unit)
                     & (fits.day_set == "clear") & (fits.period == "all")]
            if not len(f) or pd.isna(f.f_d.iloc[0]):
                continue
            f = f.iloc[0]
            e = errors(g, f.f_d, f.n, f.f_p, f.s)
            out.append(dict(mode=mode_name, level=level, unit=unit, scenario=sc, common_days=len(g), P_mean_h=g.P.mean(),
                            v_t2_mean=g.v_t2.mean(), status=f.status, **e,
                            P_rel_MAE_pct=100 * e["P_MAE_min"] / 60 / g.P.mean(), v_t2_rel_MAE_pct=100 * e["v_t2_MAE_mph"] / g.v_t2.mean()))
    return pd.DataFrame(out)


def grouped_points(fits, pts):
    """Grouped fit points (R1, R2) of every link-type and corridor fit."""
    out = []
    for r in fits[fits.unit_kind.isin(["link_type", "corridor"])].itertuples():
        p = pts[(pts.scenario == r.scenario) & (pts.level == r.level)]
        p = p[p.link_type == int(r.unit[4:])] if r.unit_kind == "link_type" else p[p.corridor_id == r.unit]
        if r.day_set == "clear":
            p = p[p.clear]
        if r.period != "all":
            p = p[p.period == r.period]
        g = points(p)
        g.insert(0, "period", r.period)
        g.insert(0, "day_set", r.day_set)
        g.insert(0, "unit", r.unit)
        g.insert(0, "level", r.level)
        g.insert(0, "scenario", r.scenario)
        out.append(g)
    return pd.concat(out, ignore_index=True).rename(columns={"DC": "DC_mean", "y": "speed_drop_mean"})


BLUE, ORANGE, INK, GREY, AQUA = "#2a78d6", "#eb6834", "#0b0b0b", "#8a8984", "#1baf7a"
PERIOD_STYLE = (("before", BLUE, "before 03-20"), ("construction", ORANGE, "construction 03-20 to 12-08"), ("after", AQUA, "after, from 12-11"))


def fig_corridor(fits, pts, corridor, path, mode, ref_fits=None, level="corridor_day"):
    """Fitted P vs D/C and speed drop vs P, both scenarios, clear fit days, points by Kennedy period."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))
    for i, sc in enumerate(SCENARIOS):
        p = pts[(pts.scenario == sc) & (pts.level == level) & (pts.corridor_id == corridor) & pts.clear]
        sel = (fits.scenario == sc) & (fits.level == level) & (fits.unit_kind == "corridor") & (fits.unit == corridor) & (fits.day_set == "clear")
        fa = fits[sel & (fits.period == "all")].iloc[0]
        g = points(p)
        for per, col, lab in PERIOD_STYLE:
            q = p[p.period == per]
            ax[i, 0].scatter(q.DC, q.P + np.random.default_rng(1).uniform(-0.12, 0.12, len(q)), s=14, c=col, alpha=0.55, lw=0, label=f"{lab} (n = {len(q)})")
            ax[i, 1].scatter(q.P + np.random.default_rng(2).uniform(-0.12, 0.12, len(q)), q.y, s=14, c=col, alpha=0.55, lw=0)
        ax[i, 0].scatter(g.DC, g.P, s=15 + 150 * g.days / g.days.max(), facecolors="none", edgecolors=INK, lw=1.2, label="mean at each P (size = days)", zorder=5)
        ax[i, 1].scatter(g.P, g.y, s=15 + 150 * g.days / g.days.max(), facecolors="none", edgecolors=INK, lw=1.2, zorder=5)
        xd = np.linspace(0.01, max(p.DC.max(), 1) * 1.05, 100)
        xp = np.linspace(0.01, 8.5, 100)
        ax[i, 0].plot(xd, power(xd, fa.f_d, fa.n), c=INK, lw=2,
                      label=f"fit, all clear days: f_d = {fa.f_d:.2f}, n = {fa.n:.2f}")
        ax[i, 1].plot(xp, power(xp, fa.f_p, fa.s), c=INK, lw=2, label=f"fit, all clear days: f_p = {fa.f_p:.3f}, s = {fa.s:.2f}")
        for per, col, _ in PERIOD_STYLE:
            fp = fits[sel & (fits.period == per)]
            if len(fp) and fp.iloc[0].status != "not fitted":
                fp = fp.iloc[0]
                ax[i, 0].plot(xd, power(xd, fp.f_d, fp.n), c=col, lw=2, ls="--", label=f"fit, {per}: f_d = {fp.f_d:.2f}, n = {fp.n:.2f}")
                ax[i, 1].plot(xp, power(xp, fp.f_p, fp.s), c=col, lw=2, ls="--", label=f"fit, {per}: f_p = {fp.f_p:.3f}, s = {fp.s:.2f}")
            elif len(fp):
                ax[i, 0].plot([], [], c=col, ls="--", label=f"{per}: not fitted ({int(fp.iloc[0].n_days)} days)")
        if ref_fits is not None:
            fr = ref_fits[(ref_fits.scenario == sc) & (ref_fits.level == level) & (ref_fits.unit_kind == "corridor") & (ref_fits.unit == corridor)
                          & (ref_fits.day_set == "clear") & (ref_fits.period == "all")].iloc[0]
            ax[i, 0].plot(xd, power(xd, fr.f_d, fr.n), c=GREY, lw=1.5, ls=":", label=f"C1 (n = s = 1): f_d = {fr.f_d:.2f}")
            ax[i, 1].plot(xp, power(xp, fr.f_p, fr.s), c=GREY, lw=1.5, ls=":", label=f"C1 (n = s = 1): f_p = {fr.f_p:.3f}")
        ax[i, 0].set(xlabel="D/C (whole-episode D)", ylabel="P (h)", title=f"{SCEN_LABEL[sc]}: P vs D/C", ylim=(0, 9), xlim=(0, None))
        ax[i, 1].set(xlabel="P (h)", ylabel="v_co / v_t2 - 1", title=f"{SCEN_LABEL[sc]}: speed drop vs P", xlim=(0, 8.8), ylim=(0, None))
        ax[i, 0].text(0.98, 0.04, f"P MAE {fa.P_MAE_min:.1f} min", transform=ax[i, 0].transAxes, ha="right", fontsize=8)
        ax[i, 1].text(0.98, 0.04, f"v_t2 MAE {fa.v_t2_MAE_mph:.2f} mi/h", transform=ax[i, 1].transAxes, ha="right", fontsize=8)
        for a in ax[i]:
            a.grid(True, c="#e6e5e1", lw=0.6)
            a.spines[["top", "right"]].set_visible(False)
            a.legend(fontsize=7, loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.85)
    name = {"I90I94WB": "I-90/94 WB"}.get(corridor, corridor)
    fig.suptitle(f"{mode}: {name}, {level.replace('_', '-')}, clear B1 fit days (points jittered in P by +/-0.12 h)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
