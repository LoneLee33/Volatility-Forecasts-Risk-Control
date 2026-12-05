#!/usr/bin/env python3
"""Build every figure, table and quoted number of the paper from the result files.

Run from the code/ folder:   python ../paper/make_paper_assets.py
Reads   results/ and data/processed/   (written by vol_project.py and vol_extensions.py)
Writes  ../paper/figures/*.pdf, ../paper/tables/*.tex, ../paper/numbers.tex
Nothing here re-runs a model: it only reads and formats frozen outputs.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CODE = Path.cwd()
PAPER = Path(sys.argv[1]) if len(sys.argv) > 1 else CODE.parent / "paper"
RES = CODE / "results"
FIG, TAB = PAPER / "figures", PAPER / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

MODELS = ["HV20", "HV60", "EWMA", "GARCH", "GJR", "HAR", "LSTM"]
ASSETS = ["SPY", "QQQ", "TLT", "GLD", "EFA"]
REF = "EWMA"
C = {"HV20": "#257de0", "HV60": "#f47230", "EWMA": "#00b894", "GARCH": "#f2a600",
     "GJR": "#ee7fac", "HAR": "#008a17", "LSTM": "#6a4ce2", "BuyHold": "#ec4647", "Oracle": "#191919"}
MK = dict(zip(ASSETS, "osD^v"))
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
                     "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "legend.frameon": False, "pdf.fonttype": 42,
                     "font.family": "serif"})
W = 5.5                                     # NeurIPS text width in inches

N = {}                                      # numbers quoted in the text -> numbers.tex


def rd(x, k=3):
    return f"{x:.{k}f}"


# ------------------------------------------------------------------ load
fa = pd.read_csv(RES / "test/tables/forecast_accuracy.csv")
st = pd.read_csv(RES / "test/tables/strategy.csv")
bs = pd.read_csv(RES / "test/tables/sharpe_bootstrap.csv")
vb = pd.read_csv(RES / "test/tables/var_backtests.csv")
ctl = pd.read_csv(RES / "test/tables/return_predictability_control.csv")
fa_val = pd.read_csv(RES / "val/tables/forecast_accuracy.csv")
grid = pd.read_csv(RES / "val/tuning_grid.csv")
tuned = json.loads((RES / "tuned.json").read_text())
fit = pd.read_csv(RES / "test/fit_log.csv")
reg = pd.read_csv(RES / "test/extensions/regimes/regime_accuracy.csv")
reg_val = pd.read_csv(RES / "val/extensions/regimes/regime_accuracy.csv")
reg_sh = pd.read_csv(RES / "test/extensions/regimes/regime_shares.csv")
reg_thr = pd.read_csv(RES / "test/extensions/regimes/regime_thresholds.csv")
mc = pd.read_csv(RES / "montecarlo/mc_summary.csv")
mcp = pd.read_csv(RES / "montecarlo/mc_paths.csv")
split = json.loads((CODE / "data/processed/split_counts.json").read_text())
audit = pd.read_csv(CODE / "data/processed/data_audit.csv", index_col=0)
testlog = json.loads((RES / "TEST_RUN_LOG.json").read_text())
extlog = json.loads((RES / "EXTENSIONS_LOG.json").read_text())

N["NTrain"], N["NVal"], N["NTest"] = split["train"], split["val"], split["test"]
N["NTestRuns"] = len([r for r in testlog if not r.get("synthetic")])
N["HarLambda"] = tuned["har_lambda"]
N["LstmHidden"], N["LstmSeq"] = tuned["rnn"]["hidden"], tuned["rnn"]["seq_len"]
ep = fit[fit.model == "LSTM"].filter(regex="epochs")
N["LstmMaxEpochUsed"] = int(ep.max().max())
N["LstmMedianEpoch"] = int(np.median(ep.values))

# ------------------------------------------------------------------ Table 1: accuracy
piv = fa.pivot(index="model", columns="asset", values="mean_nll").loc[MODELS, ASSETS]
dmp = fa.pivot(index="model", columns="asset", values="dm_p").loc[MODELS, ASSETS]
dif = fa.pivot(index="model", columns="asset", values="nll_minus_ref").loc[MODELS, ASSETS]
rank = piv.rank(axis=0).mean(axis=1)
lines = [r"\begin{tabular}{l" + "r" * len(ASSETS) + "r}", r"\toprule",
         "Model & " + " & ".join(ASSETS) + r" & Mean rank \\", r"\midrule"]
for m in MODELS:
    cells = []
    for a in ASSETS:
        v = f"{piv.loc[m, a]:.3f}"
        if piv.loc[m, a] == piv[a].min():
            v = r"\textbf{" + v + "}"
        if m != REF and dmp.loc[m, a] < 0.05:
            v += r"$^{*}$" if dif.loc[m, a] < 0 else r"$^{\dagger}$"
        cells.append(v)
    lines.append(m + " & " + " & ".join(cells) + f" & {rank[m]:.1f}" + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(TAB / "tab_accuracy.tex").write_text("\n".join(lines))
N["BestRankModel"] = rank.idxmin()
N["BestRank"] = rd(rank.min(), 1)

# ------------------------------------------------------------------ Table 2: economics
strat = MODELS + ["BuyHold"]
bsx = bs.set_index(["asset", "strategy"])
rows = []
for m in strat:
    s = st[st.strategy == m]
    if m == REF:
        npos = nneg = "--"
    else:
        b = bsx.xs(m, level="strategy")
        npos, nneg = int((b.ci_lo > 0).sum()), int((b.ci_hi < 0).sum())
    rows.append((m, s.sharpe_rf0.mean(), s.track_rmse_log.mean(), s.ann_turnover.mean(),
                 s.max_drawdown_pct.mean(), npos, nneg))
lines = [r"\begin{tabular}{lrrrrc}", r"\toprule",
         r"Strategy & Sharpe & Track.\ RMSE & Turnover & Max DD (\%) & CI $>0$ / $<0$ \\", r"\midrule"]
for m, sh, tr, to, dd, p, n in rows:
    lab = "Buy \\& hold" if m == "BuyHold" else m
    ci = "--" if p == "--" else f"{p} / {n}"
    lines.append(f"{lab} & {sh:.3f} & {tr:.3f} & {to:.1f} & {dd:.1f} & {ci}" + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(TAB / "tab_strategy.tex").write_text("\n".join(lines))
N["NSharpeCmp"] = len(bs)
N["NSharpeSig"] = int(((bs.ci_lo > 0) | (bs.ci_hi < 0)).sum())
model_bs = bs[bs.strategy.isin(MODELS)]
N["NSharpeCmpModels"] = len(model_bs)
N["NSharpeSigModels"] = int(((model_bs.ci_lo > 0) | (model_bs.ci_hi < 0)).sum())
sig = model_bs[(model_bs.ci_lo > 0) | (model_bs.ci_hi < 0)]
N["SigList"] = "; ".join(f"{r.asset} {r.strategy} ({r.sharpe_diff_vs_ref:+.3f})" for r in sig.itertuples())
bh, ew = st[st.strategy == "BuyHold"].set_index("asset"), st[st.strategy == REF].set_index("asset")
N["SpyDdEwma"], N["SpyDdBh"] = rd(ew.loc["SPY", "max_drawdown_pct"], 1), rd(bh.loc["SPY", "max_drawdown_pct"], 1)
N["SpyVolEwma"], N["SpyVolBh"] = rd(ew.loc["SPY", "ann_vol_pct"], 1), rd(bh.loc["SPY", "ann_vol_pct"], 1)
N["CapShareMax"] = rd(100 * st[st.strategy.isin(MODELS)].share_days_at_cap.max(), 1)

# ------------------------------------------------------------------ accuracy vs economics (key figure data)
m = fa.merge(st.rename(columns={"strategy": "model"}), on=["asset", "model"])
refv = m[m.model == REF].set_index("asset")
m["acc_gain"] = -m.nll_minus_ref
m["track_impr"] = -(m.track_rmse_log - m.asset.map(refv.track_rmse_log))
m["sharpe_gain"] = m.sharpe_rf0 - m.asset.map(refv.sharpe_rf0)
x = m[m.model != REF].merge(bs.rename(columns={"strategy": "model"}), on=["asset", "model"])
rho_t = x.acc_gain.rank().corr(x.track_impr.rank())
rho_s = x.acc_gain.rank().corr(x.sharpe_gain.rank())
N["RhoTrack"], N["RhoSharpe"], N["NPairs"] = rd(rho_t, 2), rd(rho_s, 2), len(x)

fig, axes = plt.subplots(1, 2, figsize=(W, 2.35))
for ax, (col, lab, rho) in zip(axes, [("track_impr", "Tracking improvement vs EWMA", rho_t),
                                      ("sharpe_gain", "Sharpe minus EWMA (95% CI)", rho_s)]):
    for r in x.itertuples():
        kw = dict(marker=MK[r.asset], color=C[r.model], ms=4.2, mec="white", mew=0.4, ls="none")
        if col == "sharpe_gain":
            ax.errorbar(r.acc_gain, r.sharpe_gain, yerr=[[r.sharpe_gain - r.ci_lo], [r.ci_hi - r.sharpe_gain]],
                        elinewidth=0.6, capsize=1.2, ecolor=C[r.model], alpha=0.9, **kw)
        else:
            ax.plot(r.acc_gain, getattr(r, col), **kw)
    ax.axhline(0, color="#191919", lw=0.7)
    ax.axvline(0, color="#191919", lw=0.7)
    ax.set_xlabel("Accuracy gain vs EWMA (NLL reduction)")
    ax.set_ylabel(lab)
    ax.set_title(f"({'a' if col == 'track_impr' else 'b'}) Spearman $\\rho$ = {rho:.2f}, n = {len(x)}")
handles = [plt.Line2D([], [], color=C[mm], marker="s", ls="none", ms=4, label=mm) for mm in MODELS if mm != REF]
handles += [plt.Line2D([], [], color="#555", marker=MK[a], ls="none", ms=4, mfc="white", label=a) for a in ASSETS]
fig.legend(handles=handles, loc="lower center", ncol=11, bbox_to_anchor=(0.5, -0.06), handletextpad=0.2,
           columnspacing=0.8)
fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=2.0)
fig.savefig(FIG / "fig_key.pdf", bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ Table 3: VaR 1% FHS
v = vb[(vb.alpha == 0.01) & (vb.method == "FHS")]
lines = [r"\begin{tabular}{l" + "r" * len(ASSETS) + "}", r"\toprule", "Model & " + " & ".join(ASSETS) + r" \\", r"\midrule"]
for mm in MODELS:
    cells = []
    for a in ASSETS:
        r = v[(v.model == mm) & (v.asset == a)].iloc[0]
        c = f"{100 * r.rate:.2f}"
        if r.kupiec_p < 0.05:
            c += r"$^{*}$"
        if r.christoffersen_ind_p < 0.05:
            c += r"$^{\ddagger}$"
        cells.append(c)
    lines.append(mm + " & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(TAB / "tab_var.tex").write_text("\n".join(lines))
vn = vb[(vb.alpha == 0.01) & (vb.method == "Normal")]
N["VarNormalMean"] = rd(100 * vn.rate.mean(), 2)
N["VarFhsMean"] = rd(100 * v.rate.mean(), 2)
N["VarFhsKupiecRej"] = int((v.kupiec_p < 0.05).sum())
N["VarFhsKupiecRejTlt"] = int(((v.kupiec_p < 0.05) & (v.asset == "TLT")).sum())
N["VarCells"] = len(v)
v5 = vb[(vb.alpha == 0.05) & (vb.method == "FHS")]
N["VarFiveKupiecRej"] = int((v5.kupiec_p < 0.05).sum())

# ------------------------------------------------------------------ return-predictability control
N["CtlRtwoMin"], N["CtlRtwoMax"] = rd(ctl.oos_r2_vs_zero_pct.min(), 2), rd(ctl.oos_r2_vs_zero_pct.max(), 2)
N["CtlHitMin"], N["CtlHitMax"] = rd(100 * ctl.hit_rate.min(), 1), rd(100 * ctl.hit_rate.max(), 1)
N["CtlBinomMin"] = rd(ctl.binom_p_greater.min(), 2)

# ------------------------------------------------------------------ Figure: regimes (test)
regs = ["calm", "normal", "stressed"]
pooled = reg[reg.model != REF].groupby(["regime", "model"])["nll_minus_ref"].mean().unstack("regime")[regs]
mods = [mm for mm in MODELS if mm != REF]
fig, axes = plt.subplots(1, 3, figsize=(W, 1.95), sharey=True)
for ax, rg in zip(axes, regs):
    xs = np.arange(len(mods))
    ax.bar(xs, pooled.loc[mods, rg].values, width=0.62, color=[C[mm] for mm in mods])
    sub = reg[(reg.regime == rg)]
    for j, mm in enumerate(mods):
        vv = sub[sub.model == mm]["nll_minus_ref"].values
        ax.plot(np.full(len(vv), j), vv, "o", ms=2.4, mfc="white", mec="#191919", mew=0.5)
    ax.axhline(0, color="#191919", lw=0.7)
    ax.set_xticks(xs, mods, rotation=40)
    share = reg_sh[reg_sh.regime == rg].share.mean()
    ax.set_title(f"{rg} ({100 * share:.0f}% of test days)")
axes[0].set_ylabel("Mean NLL minus EWMA\n(negative = better)")
fig.tight_layout()
fig.savefig(FIG / "fig_regimes.pdf", bbox_inches="tight")
plt.close(fig)
for rg in regs:
    for mm in ["LSTM", "GJR", "GARCH", "HAR"]:
        N[f"Reg{rg.capitalize()}{mm}"] = f"{pooled.loc[mm, rg]:+.3f}"
pv = reg_val[reg_val.model != REF].groupby(["regime", "model"])["nll_minus_ref"].mean().unstack("regime")
N["RegValStressedLSTM"] = f"{pv.loc['LSTM', 'stressed']:+.3f}"
N["RegValStressedGJR"] = f"{pv.loc['GJR', 'stressed']:+.3f}"
q = reg_sh.pivot(index="asset", columns="regime", values="share")
N["QqqStressShare"] = rd(100 * q.loc["QQQ", "stressed"], 0)
rspy = reg[(reg.asset == "SPY")].set_index(["regime", "model"])
for rg in ["calm", "stressed"]:
    for mm in ["LSTM", "GJR", "GARCH", "HAR"]:
        N[f"Spy{rg.capitalize()}{mm}P"] = rd(rspy.loc[(rg, mm), "dm_p_approx"], 3)

# ------------------------------------------------------------------ Monte Carlo table + figure
o = mc[mc.model == "Oracle"].set_index("asset").loc[ASSETS]
g = mc[mc.model == "GJR"].set_index("asset").loc[ASSETS]
lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"Asset & $\Delta$NLL & $\Delta$Track & $\Delta$Sharpe, median [5\%, 95\%] & Power & Real GJR pct. \\",
         r"\midrule"]
for a in ASSETS:
    r = o.loc[a]
    lines.append(f"{a} & {r.nll_gain_median:+.3f} & {r.track_gain_median:+.3f} & "
                 f"{r.sharpe_gain_median:+.3f} [{r.sharpe_gain_p05:+.3f}, {r.sharpe_gain_p95:+.3f}] & "
                 f"{100 * r.power_ci_above_0:.1f}\\% & {100 * g.loc[a, 'real_percentile_in_sim']:.0f}" + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(TAB / "tab_mc.tex").write_text("\n".join(lines))
N["McPaths"] = int(mc.n_paths.iloc[0])
N["McPowerMin"], N["McPowerMax"] = rd(100 * o.power_ci_above_0.min(), 1), rd(100 * o.power_ci_above_0.max(), 1)
N["McSharpeMedMin"], N["McSharpeMedMax"] = f"{o.sharpe_gain_median.min():+.3f}", f"{o.sharpe_gain_median.max():+.3f}"
nm = mc[mc.model != "Oracle"]
N["McRhoTrackMin"], N["McRhoTrackMax"] = rd(mc.rank_corr_acc_gain_vs_track_improvement.min(), 2), rd(mc.rank_corr_acc_gain_vs_track_improvement.max(), 2)
N["McRhoSharpeMin"], N["McRhoSharpeMax"] = rd(mc.rank_corr_acc_gain_vs_sharpe_gain.min(), 2), rd(mc.rank_corr_acc_gain_vs_sharpe_gain.max(), 2)
to = mcp.groupby(["asset", "model"]).turnover.median().unstack()
N["McTurnOracleSpy"], N["McTurnEwmaSpy"] = rd(to.loc["SPY", "Oracle"], 1), rd(to.loc["SPY", "EWMA"], 1)
rp = mc.dropna(subset=["real_percentile_in_sim"])
N["McRealPctMin"], N["McRealPctMax"] = rd(100 * rp.real_percentile_in_sim.min(), 0), rd(100 * rp.real_percentile_in_sim.max(), 0)
N["McRealPctOutliers"] = int(((rp.real_percentile_in_sim > 0.975) | (rp.real_percentile_in_sim < 0.025)).sum())
N["McRealCells"] = len(rp)

# Figure: (a) SPY fan chart of simulated EWMA-strategy wealth + real path; (b) Oracle/GJR Sharpe gain boxes
fig, axes = plt.subplots(1, 2, figsize=(W, 2.2), gridspec_kw={"width_ratios": [1, 1.35]})
ref_s = mcp[mcp.model == REF].set_index(["asset", "path"])["sharpe"]
ax = axes[1]
pos, data, cols = [], [], []
for i, a in enumerate(ASSETS):
    for j, mm in enumerate(["Oracle", "GJR"]):
        s = mcp[(mcp.asset == a) & (mcp.model == mm)].set_index(["asset", "path"])["sharpe"]
        data.append((s - ref_s.loc[s.index]).values)
        pos.append(i * 3 + j)
        cols.append(C[mm])
bp = ax.boxplot(data, positions=pos, widths=0.8, showfliers=False, patch_artist=True)
for p_, c_ in zip(bp["boxes"], cols):
    p_.set_facecolor(c_)
    p_.set_alpha(0.55)
for med in bp["medians"]:
    med.set_color("#191919")
real = st.set_index(["asset", "strategy"])["sharpe_rf0"]
for i, a in enumerate(ASSETS):
    ax.plot(i * 3 + 1, real[(a, "GJR")] - real[(a, REF)], "D", color="#ec4647", ms=4, mec="white", mew=0.5)
ax.axhline(0, color="#191919", lw=0.7)
ax.set_xticks([i * 3 + 0.5 for i in range(len(ASSETS))], ASSETS)
ax.set_ylabel("Sharpe minus EWMA across\nsimulated 1,717-day histories")
ax.set_title("(b) Oracle (dark) and GJR (pink); red = real GJR")
ax = axes[0]
wp = []
# rebuild SPY simulated EWMA wealth from stored per-path stats is not possible; use the fan data
fan = RES / "montecarlo" / "mc_fan_SPY_EWMA.npy"
if fan.exists():
    Wsim = np.load(fan)
    xs = np.arange(Wsim.shape[1])
    for w in Wsim[:40]:
        ax.plot(xs, w, color="#9dc8f7", lw=0.3, alpha=0.7)
    lo, med, hi = np.quantile(Wsim, [0.05, 0.5, 0.95], axis=0)
    ax.fill_between(xs, lo, hi, color="#257de0", alpha=0.15, lw=0, label="simulated 5–95%")
    ax.plot(xs, med, color="#1757ac", lw=1.0, label="simulated median")
nr = pd.read_csv(RES / "test/net_returns/SPY.csv", index_col=0, parse_dates=True)
ax.plot(np.arange(len(nr)), (1 + nr[REF]).cumprod().values, color="#ec4647", lw=1.1, label="real 2020–26")
ax.set_xlabel("Trading days in test block")
ax.set_ylabel("Wealth (start = 1)")
ax.set_title("(a) SPY, EWMA-targeted strategy")
ax.legend(loc="upper left")
fig.tight_layout()
fig.savefig(FIG / "fig_mc.pdf", bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ Appendix figures
r = pd.read_csv(CODE / "data/processed/returns_pct_log.csv", index_col=0, parse_dates=True)
tr = r[r.index <= "2014-12-31"]["SPY"]


def acf(z, k):
    z = z - z.mean()
    d = z @ z
    return np.array([z[i:] @ z[:-i] / d for i in range(1, k + 1)])


fig, axes = plt.subplots(1, 2, figsize=(W, 1.7), sharey=True)
band = 1.96 / np.sqrt(len(tr))
for ax, (lab, s) in zip(axes, [("returns $r_t$", tr.values), ("squared returns $r_t^2$", tr.values ** 2)]):
    ax.bar(np.arange(1, 41), acf(s, 40), width=0.6, color="#257de0")
    ax.axhline(band, ls="--", lw=0.6, color="grey")
    ax.axhline(-band, ls="--", lw=0.6, color="grey")
    ax.axhline(0, lw=0.6, color="#191919")
    ax.set_title(f"SPY, 2005–2014: ACF of {lab}")
    ax.set_xlabel("Lag (trading days)")
axes[0].set_ylabel("Autocorrelation")
fig.tight_layout()
fig.savefig(FIG / "fig_acf.pdf", bbox_inches="tight")
plt.close(fig)
N["AcfRetLagOne"] = rd(tr.autocorr(1), 3)
N["AcfSqLagOne"] = rd((tr ** 2).autocorr(1), 3)

df = pd.read_csv(RES / "test/forecasts/SPY.csv", index_col=0, parse_dates=True)
d = df[(df.index >= "2020-01-01") & (df.index <= "2020-12-31")]
fig, ax = plt.subplots(figsize=(W, 1.9))
ax.plot(d.index, d["r"].abs() * np.sqrt(252), color="#c8c8c8", lw=0.6, label=r"$|r_t|\sqrt{252}$ (noisy proxy)")
for mm in ["EWMA", "GJR", "HAR", "LSTM"]:
    ax.plot(d.index, np.sqrt(d[f"f_{mm}"] * 252), lw=0.9, color=C[mm], label=mm)
ax.set_ylabel("Annualised vol (%)")
ax.set_title("SPY, 2020: one-day-ahead volatility forecasts (test period)")
ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.18))
fig.tight_layout()
fig.savefig(FIG / "fig_paths.pdf", bbox_inches="tight")
plt.close(fig)

# Appendix tables: validation accuracy, tuning grid, per-asset Sharpe, regime by asset, GJR params
pv = fa_val.pivot(index="model", columns="asset", values="mean_nll").loc[MODELS, ASSETS]
lines = [r"\begin{tabular}{l" + "r" * len(ASSETS) + "}", r"\toprule", "Model & " + " & ".join(ASSETS) + r" \\", r"\midrule"]
for mm in MODELS:
    lines.append(mm + " & " + " & ".join(
        (r"\textbf{%.3f}" if pv.loc[mm, a] == pv[a].min() else "%.3f") % pv.loc[mm, a] for a in ASSETS) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(TAB / "tab_val_accuracy.tex").write_text("\n".join(lines))

lines = [r"\begin{tabular}{llr}", r"\toprule", r"Model & Setting & Pooled validation NLL \\", r"\midrule"]
for rr in grid.itertuples():
    sel = (rr.model == "HAR" and rr.setting == f"lambda={tuned['har_lambda']}") or \
          (rr.model == "RNN" and rr.setting == f"hidden={tuned['rnn']['hidden']},seq_len={tuned['rnn']['seq_len']}")
    sset = rr.setting.replace("lambda", r"$\lambda$").replace("seq_len", "$L$").replace("_", r"\_")
    lines.append(f"{'HAR' if rr.model == 'HAR' else 'LSTM'} & {sset}{' (selected)' if sel else ''} & {rr.val_nll:.5f}" + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(TAB / "tab_tuning.tex").write_text("\n".join(lines))

sp = st.pivot(index="strategy", columns="asset", values="sharpe_rf0").loc[strat, ASSETS]
tk = st.pivot(index="strategy", columns="asset", values="track_rmse_log").loc[strat, ASSETS]
lines = [r"\begin{tabular}{l" + "r" * len(ASSETS) * 2 + "}", r"\toprule",
         r" & \multicolumn{5}{c}{Sharpe (after costs)} & \multicolumn{5}{c}{Tracking RMSE} \\",
         r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}",
         "Strategy & " + " & ".join(ASSETS) + " & " + " & ".join(ASSETS) + r" \\", r"\midrule"]
for mm in strat:
    lab = "Buy \\& hold" if mm == "BuyHold" else mm
    lines.append(lab + " & " + " & ".join(f"{sp.loc[mm, a]:.2f}" for a in ASSETS) + " & " +
                 " & ".join(f"{tk.loc[mm, a]:.3f}" for a in ASSETS) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(TAB / "tab_strategy_full.tex").write_text("\n".join(lines))

gj = fit[fit.model == "GJR"].groupby("asset")[["alpha", "gamma", "beta", "persistence"]].agg(["min", "max"]).loc[ASSETS]
lines = [r"\begin{tabular}{lcccc}", r"\toprule", r"Asset & $\alpha$ & $\gamma$ & $\beta$ & $\alpha+\gamma/2+\beta$ \\", r"\midrule"]
for a in ASSETS:
    lines.append(a + " & " + " & ".join(f"{gj.loc[a, (c, 'min')]:.3f}--{gj.loc[a, (c, 'max')]:.3f}"
                                        for c in ["alpha", "gamma", "beta", "persistence"]) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(TAB / "tab_gjr.tex").write_text("\n".join(lines))
N["GammaSpyMin"] = rd(gj.loc["SPY", ("gamma", "min")], 2)
N["GammaSpyMax"] = rd(gj.loc["SPY", ("gamma", "max")], 2)

N["ThrSpyCalm"], N["ThrSpyNormal"] = rd(reg_thr.set_index("asset").loc["SPY", "calm_max_ann_vol_pct"], 1), \
    rd(reg_thr.set_index("asset").loc["SPY", "normal_max_ann_vol_pct"], 1)
for a in ASSETS:
    N["Div" + a] = int(audit.loc[a, "dividend_events"])
N["NTradingDays"] = int(audit.loc["SPY", "n_returns"])

# ------------------------------------------------------------------ numbers.tex
out = ["% AUTO-GENERATED by make_paper_assets.py from results/ - do not edit by hand"]
def tex(v):
    """Signed numbers get a proper minus sign; works inside and outside math mode."""
    v = str(v)
    if re.fullmatch(r"[+-]\d+(\.\d+)?", v):
        return "\\ensuremath{" + v + "}"
    return re.sub(r"\(([+-]\d+\.\d+)\)", r"(\\ensuremath{\1})", v)


for k, val in N.items():
    out.append(f"\\newcommand{{\\{k}}}{{{tex(val)}}}")
(PAPER / "numbers.tex").write_text("\n".join(out) + "\n")
print(f"wrote {len(N)} numbers, tables and figures to {PAPER}")
for k, val in N.items():
    print(f"  {k} = {val}")
