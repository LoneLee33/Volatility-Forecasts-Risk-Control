#!/usr/bin/env python3
# =============================================================================
#  vol_extensions.py  -  NEW analyses added AFTER the frozen test run
#  "Does a better volatility forecast make a better portfolio?"
# =============================================================================
"""
WHAT WAS DONE BEFORE (vol_project.py - frozen, do not edit)
------------------------------------------------------------
    selftest   unit + no-look-ahead tests                                 DONE
    data       frozen Yahoo snapshot, 5 ETFs, 2005-01 .. 2026-10          DONE
    audit      data-quality audit, common calendar, returns               DONE
    validate   2015-2019 walk-forward, tuned HAR lambda + LSTM            DONE
    test       ONE frozen run on 2020-01 .. 2026-10 (logged)              DONE  <- primary results
  Editing vol_project.py would change its config hash and break the link between the
  validated settings and the test run, so everything new lives in THIS file.

WHAT IS NEW (this file) - secondary analyses, specified before running them on test data
------------------------------------------------------------------------------------------
    selftest     checks for the new code (simulator, oracle, regime timing)
    regimes      NEW 1: regime-conditional forecast accuracy. READ-ONLY: re-scores the
                 frozen forecasts; refits nothing.
    montecarlo   NEW 2: Monte Carlo "oracle and power" backtest. Uses ONLY 2005-2014 data
                 to build a simulator, so the test period is not used again.

    Run order:
        python vol_extensions.py selftest
        python vol_extensions.py regimes --split val     # look at this first (development)
        python vol_extensions.py regimes --split test    # then the secondary test analysis
        python vol_extensions.py montecarlo              # about 5-15 min for 500 paths x 5 assets

    Every run is appended to results/EXTENSIONS_LOG.json (time, stage, split, both config
    hashes), so the paper can disclose exactly which secondary analyses were run.

NEW 1 - REGIME-CONDITIONAL EVALUATION (pre-specified rule)
    Regime of target day t comes from the trailing 63-day volatility KNOWN AT THE CLOSE OF t-1:
        tv[t] = sqrt(mean(r[t-63 .. t-1]^2))
    Per asset, thresholds are the 1/3 and 2/3 quantiles of tv over the TRAINING period
    (2005-2014) only:   calm: tv <= q1/3   normal: q1/3 < tv <= q2/3   stressed: tv > q2/3.
    For each regime we report each model's mean Gaussian NLL relative to EWMA, a
    Diebold-Mariano test within the regime, and the 1% VaR (FHS) exceedance rate.
    Caveat (stated in the paper): days within a regime are not contiguous, so the HAC
    standard errors of the within-regime DM test are approximate.

NEW 2 - MONTE CARLO ORACLE & POWER BACKTEST
    Question: could ANY forecast, even a perfect one, produce a Sharpe gain over EWMA that a
    6.8-year backtest could detect? If not, the real null result reflects low power.
    For each asset:
      1. Fit GJR-GARCH(1,1,1) to 2005-2014 returns (r - mu), mu = training mean return.
      2. Innovations are bootstrapped from the fitted model's training standardised
         residuals (keeps fat tails and skew; i.i.d. by assumption).
      3. Simulate n_paths histories. Each has a pre-sample as long as the real 2005-2019
         history (models are estimated on it) and a 'test' block as long as the real test
         period (1717 days). The true conditional variance is known in every path.
      4. On each path's test block, score these forecasts with the SAME NLL and the SAME
         volatility-targeting backtest as the main study:
             Oracle (true variance), GJR (re-estimated on the path's pre-sample),
             HAR (re-estimated, lambda from results/tuned.json), EWMA, HV20, HV60.
         The LSTM is excluded (retraining 500 x 5 networks is not feasible); state this.
      5. Per path: Sharpe difference vs EWMA, with a paired stationary-bootstrap 95% CI
         (boot_reps resamples). Power = share of paths in which the CI lies above 0.
    Assumption to state: constant expected return mu, so any Sharpe gain comes purely from
    timing volatility; mu is the 2005-2014 mean.
    Outputs include the fan chart of simulated wealth paths with the REAL test path overlaid.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import vol_project as vp     # the frozen pipeline: same models, losses, backtest and tests

CFG = vp.CFG                 # main configuration (unchanged; its hash identifies the test run)


@dataclass(frozen=True)
class ExtConfig:
    # ---- NEW 1: regimes ----
    regime_window: int = 63                     # trailing window for the regime variable
    regime_quantiles: tuple = (1 / 3, 2 / 3)    # thresholds, from the training period only
    regime_names: tuple = ("calm", "normal", "stressed")
    # ---- NEW 2: Monte Carlo ----
    n_paths: int = 500
    boot_reps: int = 199                        # per-path bootstrap resamples (power study)
    burn_in: int = 500                          # simulated days discarded before each path
    seed: int = 2026
    mc_models: tuple = ("Oracle", "GJR", "HAR", "EWMA", "HV20", "HV60")
    fan_paths_shown: int = 60                   # thin lines drawn in the fan chart

    def hash(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True, default=str)
                              .encode()).hexdigest()[:12]


EXT = ExtConfig()
COLORS = dict(vp.MODEL_COLORS, Oracle="#191919")
REGIME_COLORS = {"calm": "#84b9f3", "normal": "#257de0", "stressed": "#0e3d7e"}   # one-hue ramp


def log_run(stage: str, **info) -> None:
    """Append this run to results/EXTENSIONS_LOG.json (disclosed in the paper)."""
    p = Path(CFG.results_dir) / "EXTENSIONS_LOG.json"
    runs = json.loads(p.read_text()) if p.exists() else []
    runs.append({"time": datetime.now().isoformat(timespec="seconds"), "stage": stage,
                 "main_config_hash": CFG.hash(), "ext_config_hash": EXT.hash(),
                 "synthetic": vp.is_synthetic(CFG), **info})
    p.write_text(json.dumps(runs, indent=2))


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "font.size": 8,
                         "legend.frameon": False})
    return plt


# =============================================================================
# NEW 1. REGIME-CONDITIONAL EVALUATION  (read-only on frozen forecasts)
# =============================================================================


def regime_labels(r: pd.Series, ext: ExtConfig = EXT, train_end: str = CFG.train_end):
    """Label each TARGET day with the regime known at the close of the previous day.
    Returns (labels Series, trailing-vol Series in annualised %, thresholds)."""
    tv = np.sqrt((r ** 2).rolling(ext.regime_window).mean().shift(1))   # .shift(1): info up to t-1
    tv_train = tv[(tv.index <= pd.Timestamp(train_end)) & tv.notna()]
    q = np.quantile(tv_train, ext.regime_quantiles)                       # TRAINING period only
    lab = pd.Series(pd.NA, index=r.index, dtype="object")
    ok = tv.notna()
    lab[ok & (tv <= q[0])] = ext.regime_names[0]
    lab[ok & (tv > q[0]) & (tv <= q[1])] = ext.regime_names[1]
    lab[ok & (tv > q[1])] = ext.regime_names[2]
    return lab, tv * np.sqrt(CFG.trading_days), q * np.sqrt(CFG.trading_days)


def stage_regimes(split: str) -> None:
    fdir = Path(CFG.results_dir) / split / "forecasts"
    if not any(fdir.glob("*.csv")):
        sys.exit(f"no frozen forecasts in {fdir}; run vol_project.py first")
    out = Path(CFG.results_dir) / split / "extensions" / "regimes"
    out.mkdir(parents=True, exist_ok=True)
    rets_all = vp.load_returns(CFG)
    ref = CFG.reference_model
    a1 = CFG.var_levels[0]
    rows, share_rows, thr_rows = [], [], []

    for p in sorted(fdir.glob("*.csv")):
        asset = p.stem
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        models = [c[2:] for c in df.columns if c.startswith("f_")]
        fcols = [f"f_{m}" for m in models]
        ok = np.isfinite(df[fcols]).all(axis=1) & (df[fcols] > 0).all(axis=1)   # same common sample
        df = df[ok]
        lab, tv, q = regime_labels(rets_all[asset])
        df["regime"] = lab.reindex(df.index)
        thr_rows.append({"asset": asset, "calm_max_ann_vol_pct": q[0], "normal_max_ann_vol_pct": q[1]})
        r = df["r"].values
        L = {m: vp.gaussian_nll(r, df[f"f_{m}"].values) for m in models}
        for reg in EXT.regime_names:
            mask = (df["regime"] == reg).values
            share_rows.append({"asset": asset, "regime": reg, "n_days": int(mask.sum()),
                               "share": float(mask.mean())})
            if mask.sum() < 30:
                continue
            for m in models:
                d = L[m][mask] - L[ref][mask]
                stat, pv = vp.dm_test(d) if m != ref else (np.nan, np.nan)
                var_ = -np.sqrt(df[f"f_{m}"].values[mask]) * df[f"zq{a1}_{m}"].values[mask]
                hits = (-r[mask] > var_)
                rows.append({"asset": asset, "regime": reg, "model": m, "n": int(mask.sum()),
                             "mean_nll": L[m][mask].mean(), "nll_minus_ref": d.mean(),
                             "dm_stat": stat, "dm_p_approx": pv,
                             f"var{int(a1*100)}_rate": hits.mean(), f"var{int(a1*100)}_exceed": int(hits.sum())})

    t = pd.DataFrame(rows)
    t.to_csv(out / "regime_accuracy.csv", index=False)
    pd.DataFrame(share_rows).to_csv(out / "regime_shares.csv", index=False)
    pd.DataFrame(thr_rows).to_csv(out / "regime_thresholds.csv", index=False)
    # Which model is best in each asset x regime (lowest mean NLL)?
    best = t.loc[t.groupby(["asset", "regime"])["mean_nll"].idxmin(), ["asset", "regime", "model", "nll_minus_ref"]]
    best.to_csv(out / "regime_winners.csv", index=False)
    # Pooled over assets (equal weight per asset): NLL relative to EWMA
    pooled = (t[t.model != ref].groupby(["regime", "model"])["nll_minus_ref"].mean()
              .unstack("regime")[list(EXT.regime_names)])
    pooled.to_csv(out / "regime_pooled_nll_minus_ref.csv")
    _regime_figure(t, pooled, split, out)

    print(f"\nRegime shares ({split}):")
    print(pd.DataFrame(share_rows).pivot(index="asset", columns="regime", values="share")
          [list(EXT.regime_names)].round(3).to_string())
    print(f"\nMean NLL minus {ref}, pooled over assets (negative = better than {ref}):")
    print(pooled.round(4).to_string())
    print("\nBest model per asset and regime:")
    print(best.pivot(index="asset", columns="regime", values="model")[list(EXT.regime_names)].to_string())
    log_run("regimes", split=split)
    vp.log(f"regime tables and figure -> {out}")


def _regime_figure(t, pooled, split, out):
    """Small multiples, one panel per regime: bars = pooled NLL minus EWMA per model,
    dots = individual assets. Shared y-axis so regimes are comparable."""
    plt = _plt()
    regs = list(EXT.regime_names)
    models = list(pooled.index)
    fig, axes = plt.subplots(1, len(regs), figsize=(2.6 * len(regs) + 0.6, 3.0), sharey=True)
    for ax, reg in zip(axes, regs):
        x = np.arange(len(models))
        ax.bar(x, pooled[reg].values, width=0.6, color=[COLORS.get(m, "#777") for m in models])
        sub = t[(t.regime == reg) & (t.model != CFG.reference_model)]
        for j, m in enumerate(models):
            v = sub[sub.model == m]["nll_minus_ref"].values
            ax.plot(np.full(len(v), j), v, "o", ms=3, mfc="white", mec="#191919", mew=0.6)
        ax.axhline(0, color="#191919", lw=0.8)
        ax.set_xticks(x, models, rotation=45)
        ax.set_title(reg)
    axes[0].set_ylabel(f"mean NLL minus {CFG.reference_model}\n(negative = better)")
    fig.suptitle(f"Forecast accuracy by volatility regime ({split}); bars = mean over assets, dots = assets",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "regime_accuracy.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# NEW 2. MONTE CARLO ORACLE & POWER BACKTEST  (uses training data only)
# =============================================================================


def fit_simulator(r_train: pd.Series):
    """Fit GJR-GARCH to demeaned training returns; return params, mu and the pool of
    standardised residuals (re-standardised to mean 0, variance 1)."""
    mu = float(r_train.mean())
    e = r_train.values - mu
    g = vp.GJRGarch(True, CFG.n_init)
    info = g.fit(e)
    f = g.predict_var(e)
    z = e / np.sqrt(f)
    z = z[np.isfinite(z)]
    z = (z - z.mean()) / z.std()
    return g.params, mu, z, info


def simulate_path(params, mu, z_pool, n, rng, burn):
    """r_t = mu + sigma_t z_t with GJR variance; z_t drawn i.i.d. from z_pool.
    Returns returns and the TRUE conditional variance of each day (known before the day)."""
    om, a, g, b = params
    z = rng.choice(z_pool, n + burn, replace=True)
    s2 = om / max(1e-6, 1 - a - g / 2 - b)
    r = np.empty(n + burn)
    v = np.empty(n + burn)
    for t in range(n + burn):
        v[t] = s2
        eps = np.sqrt(s2) * z[t]
        r[t] = mu + eps
        s2 = om + (a + g * (eps < 0)) * eps ** 2 + b * s2
    return r[burn:], v[burn:]


def _mc_one_path(r, v, n_pre, n_train, har_lam, rng):
    """Score every MC model on one simulated path's test block. Mirrors the real study:
    same loss, same backtest, same target-vol rule, models estimated on the pre-sample."""
    idx = pd.bdate_range("2000-01-03", periods=len(r))          # placeholder calendar
    rs = pd.Series(r, index=idx)
    fc = {"Oracle": v}                                             # true variance (E[r^2] - mu^2)
    fc["EWMA"] = vp.EWMA(CFG.ewma_lambda, CFG.n_init).predict_var(r)
    for n in (20, 60):
        fc[f"HV{n}"] = vp.RollingHV(n).predict_var(r)
    g = vp.GJRGarch(True, CFG.n_init)
    g.fit(r[:n_pre])
    fc["GJR"] = g.predict_var(r)
    h = vp.HARNLL(har_lam, CFG.eps_rv)
    h.fit(r[:n_pre])
    fc["HAR"] = h.predict_var(r)

    test = slice(n_pre, len(r))
    rt = rs.iloc[test]
    target = vp.target_daily_vol(rs.iloc[:n_train], CFG)          # simulated 'training' only
    out, nets, wealth = {}, {}, {}
    for m in EXT.mc_models:
        f = pd.Series(fc[m][test], index=rt.index)
        net, w, to = vp.vol_target_backtest(rt, f, target, CFG)
        st = vp.strategy_stats(net, w, to, target * np.sqrt(CFG.trading_days), CFG)
        out[m] = {"nll": float(np.mean(vp.gaussian_nll(rt.values, f.values))),
                  "sharpe": st["sharpe_rf0"], "track": st["track_rmse_log"],
                  "turnover": st["ann_turnover"], "maxdd": st["max_drawdown_pct"]}
        nets[m] = net.values
        wealth[m] = (1 + net).cumprod().values
    # paired stationary bootstrap of Sharpe(model) - Sharpe(EWMA)
    bidx = vp.stationary_bootstrap_idx(len(rt), CFG.bootstrap_mean_block, EXT.boot_reps, rng)
    s_ref = vp.sharpe(nets["EWMA"][bidx])
    for m in EXT.mc_models:
        if m == "EWMA":
            continue
        diff = vp.sharpe(nets[m][bidx]) - s_ref
        out[m]["ci_lo"], out[m]["ci_hi"] = np.quantile(diff, [0.025, 0.975])
    return out, wealth


def stage_montecarlo(n_paths: int, assets=None) -> None:
    rets = vp.load_returns(CFG, assets)
    tuned_p = Path(CFG.results_dir) / "tuned.json"
    har_lam = json.loads(tuned_p.read_text())["har_lambda"] if tuned_p.exists() else 0.01
    out = Path(CFG.results_dir) / "montecarlo"
    out.mkdir(parents=True, exist_ok=True)
    n_train = int((rets.index <= pd.Timestamp(CFG.train_end)).sum())            # 2005-2014
    n_pre = int((rets.index < pd.Timestamp(f"{CFG.test_years[0]}-01-01")).sum())  # 2005-2019
    n_test = int((rets.index.year.isin(CFG.test_years)
                  & (rets.index <= pd.Timestamp(CFG.test_end))).sum())
    rng = np.random.default_rng(EXT.seed)
    rows, sim_rows, fan = [], [], {}
    for asset in rets.columns:
        r_train = rets[asset][rets.index <= pd.Timestamp(CFG.train_end)]
        params, mu, zpool, info = fit_simulator(r_train)
        sim_rows.append({"asset": asset, "mu_pct_per_day": mu, "omega": params[0], "alpha": params[1],
                         "gamma": params[2], "beta": params[3], "persistence": info["persistence"],
                         "z_skew": float(pd.Series(zpool).skew()), "z_kurt": float(pd.Series(zpool).kurt())})
        vp.log(f"[MC] {asset}: GJR fitted on 2005-2014 (persistence {info['persistence']:.3f}); "
               f"simulating {n_paths} paths of {n_pre}+{n_test} days")
        W = {m: [] for m in ("Oracle", "EWMA")}     # wealth paths kept for the fan chart
        for i in range(n_paths):
            r, v = simulate_path(params, mu, zpool, n_pre + n_test, rng, EXT.burn_in)
            res, wealth = _mc_one_path(r, v, n_pre, n_train, har_lam, rng)
            for m, d in res.items():
                rows.append({"asset": asset, "path": i, "model": m, **d})
            for m in W:
                W[m].append(wealth[m])
            if (i + 1) % 100 == 0:
                vp.log(f"[MC] {asset}: {i + 1}/{n_paths}")
        fan[asset] = {m: np.array(x) for m, x in W.items()}
        for m, x in fan[asset].items():        # saved for the paper's fan chart
            np.save(out / f"mc_fan_{asset}_{m}.npy", x.astype(np.float32))
    res = pd.DataFrame(rows)
    res.to_csv(out / "mc_paths.csv", index=False)
    pd.DataFrame(sim_rows).to_csv(out / "mc_simulator_params.csv", index=False)
    summary = _mc_summarise(res)
    summary.to_csv(out / "mc_summary.csv", index=False)
    _mc_figures(res, fan, out)
    print("\nMonte Carlo summary (gains are vs EWMA; Sharpe gain > 0 is better; "
          "tracking gain < 0 is better):")
    print(summary.round(3).to_string(index=False))
    log_run("montecarlo", n_paths=n_paths, assets=list(rets.columns))
    vp.log(f"Monte Carlo tables and figures -> {out}")


def _mc_summarise(res: pd.DataFrame) -> pd.DataFrame:
    """Per asset x model: distribution of gains vs EWMA across paths, power, and where the
    REAL test result falls in the simulated distribution (if the test tables exist)."""
    ref = res[res.model == "EWMA"].set_index(["asset", "path"])
    real = None
    p = Path(CFG.results_dir) / "test" / "tables" / "strategy.csv"
    if p.exists():
        s = pd.read_csv(p)
        e = s[s.strategy == "EWMA"].set_index("asset")["sharpe_rf0"]
        s["real_sharpe_gain"] = s["sharpe_rf0"] - s["asset"].map(e)
        real = s.set_index(["asset", "strategy"])["real_sharpe_gain"]
    rows = []
    for (asset, m), g in res[res.model != "EWMA"].groupby(["asset", "model"]):
        g = g.set_index(["asset", "path"])
        sg = g["sharpe"] - ref.loc[g.index, "sharpe"]
        tg = g["track"] - ref.loc[g.index, "track"]
        ng = g["nll"] - ref.loc[g.index, "nll"]
        row = {"asset": asset, "model": m, "n_paths": len(g),
               "nll_gain_median": ng.median(),
               "track_gain_median": tg.median(),
               "sharpe_gain_median": sg.median(), "sharpe_gain_p05": sg.quantile(0.05),
               "sharpe_gain_p95": sg.quantile(0.95), "share_sharpe_gain_pos": float((sg > 0).mean()),
               "power_ci_above_0": float((g["ci_lo"] > 0).mean()),
               # accuracy gain = -(NLL gain); positive correlation = more accurate paths also
               # have larger Sharpe gains (same sign convention as the real-data 0.09 / 0.79)
               "rank_corr_acc_gain_vs_sharpe_gain": float((-ng).rank().corr(sg.rank())),
               "rank_corr_acc_gain_vs_track_improvement": float((-ng).rank().corr((-tg).rank()))}
        if real is not None and (asset, m) in real.index:
            rv = real.loc[(asset, m)]
            row["real_sharpe_gain"] = rv
            row["real_percentile_in_sim"] = float((sg < rv).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def _mc_figures(res, fan, out):
    plt = _plt()
    order = [m for m in EXT.mc_models if m != "EWMA"]
    assets = list(fan.keys())

    # (a) FAN CHART: simulated wealth of the EWMA strategy (the same strategy as the real
    #     red line), median of the Oracle strategy for comparison, REAL test path overlaid.
    real_dir = Path(CFG.results_dir) / "test" / "net_returns"
    n = len(assets)
    fig, axes = plt.subplots(1, n, figsize=(2.9 * n, 2.8), squeeze=False)
    for ax, a in zip(axes[0], assets):
        W = fan[a]["EWMA"]
        x = np.arange(W.shape[1])
        for w in W[: EXT.fan_paths_shown]:
            ax.plot(x, w, color="#9dc8f7", lw=0.4, alpha=0.6)
        lo, med, hi = np.quantile(W, [0.05, 0.5, 0.95], axis=0)
        ax.fill_between(x, lo, hi, color="#257de0", alpha=0.15, lw=0, label="simulated EWMA: 5-95%")
        ax.plot(x, med, color="#1757ac", lw=1.4, label="simulated EWMA: median")
        ax.plot(x, np.median(fan[a]["Oracle"], axis=0), color="#191919", lw=1.0, ls="--",
                label="simulated Oracle: median")
        rp = real_dir / f"{a}.csv"
        if rp.exists():
            nr = pd.read_csv(rp, index_col=0, parse_dates=True)
            ax.plot(np.arange(len(nr)), (1 + nr["EWMA"]).cumprod().values, color="#ec4647",
                    lw=1.4, label="REAL 2020-26 (EWMA strategy)")
        ax.set_title(a)
        ax.set_xlabel("trading days in test block")
    axes[0][0].set_ylabel("wealth (start = 1)")
    axes[0][-1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle("Monte Carlo: wealth of the volatility-targeting strategy across simulated histories "
                 "(simulator fitted on 2005-2014)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "mc_fan_chart.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # (b) Distribution of Sharpe gain vs EWMA across paths, per model, per asset
    ref = res[res.model == "EWMA"].set_index(["asset", "path"])["sharpe"]
    real = None
    p = Path(CFG.results_dir) / "test" / "tables" / "strategy.csv"
    if p.exists():
        s = pd.read_csv(p)
        e = s[s.strategy == "EWMA"].set_index("asset")["sharpe_rf0"]
        real = {(r.asset, r.strategy): r.sharpe_rf0 - e[r.asset] for r in s.itertuples()}
    fig, axes = plt.subplots(1, n, figsize=(2.9 * n, 2.8), sharey=True, squeeze=False)
    for ax, a in zip(axes[0], assets):
        data = []
        for m in order:
            g = res[(res.asset == a) & (res.model == m)].set_index(["asset", "path"])["sharpe"]
            data.append((g - ref.loc[g.index]).values)
        bp = ax.boxplot(data, widths=0.55, showfliers=False, patch_artist=True)
        for patch, m in zip(bp["boxes"], order):
            patch.set_facecolor(COLORS.get(m, "#777"))
            patch.set_alpha(0.7)
        for med in bp["medians"]:
            med.set_color("#191919")
        if real:
            for j, m in enumerate(order, start=1):
                if (a, m) in real:
                    ax.plot(j, real[(a, m)], "D", color="#ec4647", ms=5, mec="white", mew=0.6)
        ax.axhline(0, color="#191919", lw=0.8)
        ax.set_xticks(range(1, len(order) + 1), order, rotation=45)
        ax.set_title(a)
    axes[0][0].set_ylabel("after-cost Sharpe minus EWMA\n(across simulated paths)")
    fig.suptitle("Monte Carlo: Sharpe gain over EWMA across simulated paths (boxes = 25-75%, whiskers = 1.5 IQR; "
                 "red diamonds = real 2020-26 result)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "mc_sharpe_gain.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# SELFTEST for the new code
# =============================================================================


def stage_selftest() -> None:
    rng = np.random.default_rng(1)
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")

    print("1) Simulator reproduces the unconditional variance (normal innovations, T=200k)")
    params = (0.02, 0.04, 0.10, 0.88)
    r, v = simulate_path(params, 0.0, rng.standard_normal(100000), 200000, rng, 500)
    target = 0.02 / (1 - 0.04 - 0.05 - 0.88)
    check("variance", abs(r.var() / target - 1) < 0.1, f"sample {r.var():.3f} vs theory {target:.3f}")

    print("2) True variance is the best forecast (Oracle NLL < EWMA NLL on a long path)")
    r, v = simulate_path(params, 0.0, rng.standard_normal(100000), 20000, rng, 500)
    fe = vp.EWMA(0.94, 22).predict_var(r)
    m = np.isfinite(fe)
    check("oracle wins", vp.gaussian_nll(r[m], v[m]).mean() < vp.gaussian_nll(r[m], fe[m]).mean())

    print("3) The simulator's 'true variance' for day t uses only shocks up to t-1")
    r1, v1 = simulate_path(params, 0.0, np.array([1.0, -1.0]), 50, np.random.default_rng(5), 0)
    check("timing", np.isclose(v1[1], 0.02 + (0.04 + 0.10 * (r1[0] < 0)) * r1[0] ** 2 + 0.88 * v1[0]))

    print("4) Regime label for day t does not depend on r[t] or later")
    idx = pd.bdate_range("2005-01-03", periods=3000)
    rr = pd.Series(rng.standard_normal(3000), index=idx)
    l0, _, _ = regime_labels(rr, train_end=str(idx[1500].date()))
    rr2 = rr.copy()
    rr2.iloc[2000:] *= 5
    l1, _, _ = regime_labels(rr2, train_end=str(idx[1500].date()))
    check("labels up to day 2000 unchanged", l0.iloc[:2001].equals(l1.iloc[:2001]))
    check("labels after day 2000 respond", not l0.iloc[2002:].equals(l1.iloc[2002:]))

    print("5) Volatility targeting with the true variance raises Sharpe when mu is constant")
    r, v = simulate_path(params, 0.05, rng.standard_normal(100000), 30000, rng, 500)
    s = pd.Series(r, index=pd.bdate_range("2000-01-03", periods=len(r)))
    net, _, _ = vp.vol_target_backtest(s, pd.Series(v, index=s.index), 1.0,
                                       vp.Config(cost_bps=0.0, leverage_cap=10))
    bh = np.expm1(s / 100)
    check("oracle Sharpe > buy-and-hold Sharpe", vp.sharpe(net.values) > vp.sharpe(bh.values),
          f"({vp.sharpe(net.values):.3f} vs {vp.sharpe(bh.values):.3f})")

    print("\nALL EXTENSION TESTS PASSED" if ok else "\nSOME TESTS FAILED - do not proceed")
    if not ok:
        sys.exit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["selftest", "regimes", "montecarlo"])
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--paths", type=int, default=EXT.n_paths)
    p.add_argument("--assets", nargs="+", default=None)
    a = p.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    if a.stage == "selftest":
        stage_selftest()
    elif a.stage == "regimes":
        stage_regimes(a.split)
    elif a.stage == "montecarlo":
        stage_montecarlo(a.paths, a.assets)


if __name__ == "__main__":
    main()
