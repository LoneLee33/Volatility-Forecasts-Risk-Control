#!/usr/bin/env python3
# =============================================================================
#  vol_project.py
#  "Does a better volatility forecast make a better portfolio?"
#  ML4TS final project pipeline: data -> audit -> validation -> test -> report
# =============================================================================
"""
OVERVIEW
--------
Research question
    Do daily volatility models that score better on a proper forecast loss
    (Gaussian NLL / QLIKE) also give better volatility-targeted portfolios after
    transaction costs, and do their Value-at-Risk forecasts stay calibrated in
    stress periods?

Models (all forecast sigma^2_{t | t-1}: the variance of day t's return using
information up to the close of day t-1)
    HV20, HV60   rolling historical variance (zero mean)        baseline
    EWMA         RiskMetrics, lambda = 0.94 (nothing estimated)   baseline + DM reference
    GARCH        GARCH(1,1), Gaussian MLE                         course model (Ch. 7.8)
    GJR          GJR-GARCH(1,1,1): bad news raises variance more  course model extension
    HAR          log-linear HAR on 1/5/22-day realized variance,
                 fitted by the SAME Gaussian NLL, ridge penalty    supervised-learning framing (Ch. 8)
    LSTM         gated RNN on the same feature sequence, NLL loss  deep sequence model (slides 8A-8C)

STAGES (run in order)
    python vol_project.py selftest              # unit + no-look-ahead tests on simulated data
    python vol_project.py data                  # download & FREEZE a raw price snapshot (yfinance)
    python vol_project.py audit                 # data-quality audit, calendar alignment, returns
    python vol_project.py validate              # walk-forward on 2015-2019, tune HAR lambda + LSTM config
    python vol_project.py test --confirm-test   # ONE frozen run on 2020-01 .. 2026-10
    python vol_project.py report --split val    # (re)build tables + figures for a split

    Options:  --assets SPY QQQ   restrict assets (fast iteration)
              --no-rnn           skip the LSTM (e.g. no PyTorch installed)
              --synthetic        (data stage) write SIMULATED prices instead of downloading,
                                 to test the whole pipeline offline. Results are meaningless.

Requirements
    python >= 3.10, numpy, pandas, scipy, scikit-learn, matplotlib, yfinance;
    torch (only for the LSTM).   pip install numpy pandas scipy scikit-learn matplotlib yfinance torch

TIME AND INDEXING CONVENTIONS (the most important part for leakage)
    * r[t]   = 100 * log(P[t] / P[t-1])  -> percent log return EARNED ON day t
               (close t-1 to close t). Indexed by day t.
    * f[t]   = variance forecast FOR day t, built only from r[0..t-1].
               Forecasts are indexed by their TARGET day, not by the day they were made.
               Every model's predict_var(r) returns f with f[i] depending on r[:i] only;
               the selftest stage verifies this by perturbing future returns.
    * w[t]   = portfolio weight HELD during day t, decided at close t-1 from f[t].
               Strategy return on day t = w[t] * R[t] - costs, R = simple return.
    * Re-estimation: once per calendar year Y, every model is fitted on all returns dated
      strictly before Jan 1 of Y (expanding window), then produces daily forecasts for year Y
      with frozen parameters (the recursions keep updating with observed returns).
    * Every preprocessing statistic (feature means/std, VaR residual quantiles, target vol)
      is computed on the fitting window only.
    * Hyperparameters are chosen on 2015-2019 only. The test stage refuses to run without
      --confirm-test and logs every run, so final test results are produced once.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.signal import lfilter

# =============================================================================
# 0. CONFIGURATION  (every number used in the paper is set here)
# =============================================================================


@dataclass(frozen=True)
class Config:
    # ---- universe & dates ----------------------------------------------------
    # Five liquid US-listed ETFs: US large cap, US tech, long Treasuries, gold, developed ex-US.
    # GLD starts 2004-11-18, so a 2005 start gives every asset the same history.
    tickers: tuple = ("SPY", "QQQ", "TLT", "GLD", "EFA")
    download_start: str = "2004-11-01"
    download_end: str = "2026-11-01"      # yfinance 'end' is EXCLUSIVE -> last day 2026-10-30
    sample_start: str = "2005-01-01"      # first RETURN date kept
    train_end: str = "2014-12-31"         # initial training period: 2005-2014 (includes 2008 crisis)
    val_years: tuple = (2015, 2016, 2017, 2018, 2019)
    test_years: tuple = (2020, 2021, 2022, 2023, 2024, 2025, 2026)
    test_end: str = "2026-10-31"          # last target date scored

    # ---- data handling -------------------------------------------------------
    eps_rv: float = 1e-2       # added to squared % returns before log (a 0.1% move squared);
                               # prevents log(0) on zero-return days
    max_abs_return_flag: float = 10.0   # |r| > 10% is FLAGGED in the audit (not removed)
    max_calendar_gap_days: int = 4      # gaps longer than this (e.g. 2012 Hurricane Sandy) are listed

    # ---- models ------------------------------------------------------------------
    n_init: int = 22                    # first 22 returns only initialise recursions
    hv_windows: tuple = (20, 60)
    ewma_lambda: float = 0.94
    har_lambda_grid: tuple = (0.0, 1e-4, 1e-3, 1e-2, 1e-1)
    # LSTM settings. The grid is searched on VALIDATION only.
    rnn_cell: str = "lstm"              # "lstm" or "gru"
    rnn_grid: tuple = ((16, 22), (32, 22), (16, 63), (32, 63))   # (hidden units, sequence length)
    rnn_seeds: tuple = (0, 1, 2)        # fixed BEFORE any results; forecasts are averaged (no best seed)
    rnn_dropout: float = 0.1
    rnn_lr: float = 1e-3
    rnn_weight_decay: float = 1e-4
    rnn_batch: int = 256
    rnn_max_epochs: int = 100
    rnn_patience: int = 6
    rnn_grad_clip: float = 1.0          # exploding-gradient guard (slides 8B)
    rnn_holdout_frac: float = 0.15      # last 15% of each fit window -> early stopping
    torch_threads: int = 4

    # ---- risk & strategy -----------------------------------------------------
    var_levels: tuple = (0.01, 0.05)
    leverage_cap: float = 2.0
    # Volatility target, computed from the TRAINING period only:
    #   "train_median_63d": median of rolling 63-day realised vol in 2005-2014 (robust: a typical
    #                       quarter, not dominated by the 2008 crisis) - default
    #   "train_rms":        full-sample training vol (inflated by 2008 -> leverage cap binds often)
    target_vol_rule: str = "train_median_63d"
    cost_bps: float = 5.0               # per unit of traded notional (one way)
    trading_days: int = 252
    tracking_window: int = 63           # rolling window for realised-vol tracking error
    reference_model: str = "EWMA"       # Diebold-Mariano and bootstrap comparisons are vs this

    # ---- inference -------------------------------------------------------------
    bootstrap_reps: int = 2000
    bootstrap_mean_block: int = 21      # stationary bootstrap, mean block of about 1 month
    bootstrap_seed: int = 12345

    # ---- paths -------------------------------------------------------------------
    data_dir: str = "data"
    results_dir: str = "results"

    def hash(self) -> str:
        """Short fingerprint of the configuration, stored with every result."""
        blob = json.dumps(asdict(self), sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:12]


CFG = Config()

# Fixed colour per model (colour follows the model in every figure; validated
# colour-blind-safe categorical order: blue, orange, aqua, yellow, magenta, green, violet, red).
MODEL_COLORS = {"HV20": "#257de0", "HV60": "#f47230", "EWMA": "#00b894", "GARCH": "#f2a600",
                "GJR": "#ee7fac", "HAR": "#008a17", "LSTM": "#6a4ce2", "GRU": "#6a4ce2",
                "BuyHold": "#ec4647"}


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def is_synthetic(cfg: Config) -> bool:
    meta = Path(cfg.data_dir) / "raw" / "metadata.json"
    return meta.exists() and json.loads(meta.read_text()).get("synthetic", False)


# =============================================================================
# 1. DATA: download once, freeze a snapshot
# =============================================================================
# Why freeze: Yahoo back-adjusts history every time a new dividend is paid, so a later
# download gives slightly different adjusted prices. The project always reads the frozen
# CSVs in data/raw/; re-downloading requires --refresh and overwrites metadata.json.
#
# Why adjusted closes: auto_adjust=True scales past prices for splits AND dividends, so
# log(P_t/P_{t-1}) is a TOTAL return (an ex-dividend day is not a fake loss). Back-adjustment
# multiplies all earlier prices by a constant, so returns before the event do not change.
# This uses no future information about returns.


def stage_data(cfg: Config, refresh: bool = False, synthetic: bool = False) -> None:
    raw = Path(cfg.data_dir) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    if synthetic:
        _write_synthetic_snapshot(cfg, raw)
        return
    try:
        import yfinance as yf
    except ImportError:
        sys.exit("yfinance is not installed: pip install yfinance")

    if is_synthetic(cfg):
        log("existing snapshot is SYNTHETIC -> replacing it with real data")
        refresh = True
    for t in cfg.tickers:
        path = raw / f"{t}.csv"
        if path.exists() and not refresh:
            log(f"{t}: snapshot exists, not re-downloading (use --refresh to overwrite)")
            continue
        log(f"{t}: downloading {cfg.download_start} .. {cfg.download_end} (end exclusive)")
        df = yf.Ticker(t).history(start=cfg.download_start, end=cfg.download_end,
                                  interval="1d", auto_adjust=True, actions=True)
        if df is None or df.empty:
            raise RuntimeError(f"{t}: empty download")
        # yfinance returns a tz-aware index (exchange time, America/New_York, 00:00).
        # Convert to the exchange's local calendar date and drop the time, so dates mean
        # "trading session date" and are never shifted by UTC conversion.
        idx = df.index
        if idx.tz is not None:
            idx = idx.tz_convert("America/New_York").tz_localize(None)
        df.index = idx.normalize()
        df.index.name = "Date"
        keep = [c for c in ("Close", "Dividends", "Stock Splits") if c in df.columns]
        df[keep].to_csv(path)
        log(f"{t}: saved {len(df)} rows -> {path}")

    meta = {
        "synthetic": False,
        "source": "Yahoo Finance via yfinance, Ticker.history(auto_adjust=True, actions=True)",
        "yfinance_version": getattr(yf, "__version__", "unknown"),
        "downloaded_utc": datetime.now(timezone.utc).isoformat(),
        "tickers": list(cfg.tickers),
        "start": cfg.download_start, "end_exclusive": cfg.download_end,
        "note": "Close is split- and dividend-adjusted as of the download date.",
    }
    (raw / "metadata.json").write_text(json.dumps(meta, indent=2))
    log("snapshot frozen. Next: python vol_project.py audit")


def _write_synthetic_snapshot(cfg: Config, raw: Path) -> None:
    """Simulated GJR-GARCH prices on a business-day calendar with random 'holidays'.
    ONLY for testing the pipeline end to end without internet. Results are meaningless."""
    rng = np.random.default_rng(7)
    days = pd.bdate_range(cfg.download_start, pd.Timestamp(cfg.download_end) - pd.Timedelta(days=1))
    holidays = rng.choice(len(days), size=9 * 22, replace=False)        # ~9 holidays / year
    days = days.delete(np.sort(holidays))
    params = {"SPY": (0.02, 0.02, 0.12, 0.88), "QQQ": (0.03, 0.03, 0.10, 0.88),
              "TLT": (0.01, 0.04, 0.00, 0.94), "GLD": (0.02, 0.04, -0.01, 0.94),
              "EFA": (0.02, 0.03, 0.10, 0.88)}
    for t in cfg.tickers:
        om, a, g, b = params.get(t, (0.02, 0.05, 0.05, 0.9))
        r = simulate_gjr(len(days), om, a, g, b, rng, df_t=6)
        price = 100 * np.exp(np.cumsum(r / 100))
        df = pd.DataFrame({"Close": price, "Dividends": 0.0, "Stock Splits": 0.0},
                          index=pd.Index(days, name="Date"))
        df.to_csv(raw / f"{t}.csv")
    (raw / "metadata.json").write_text(json.dumps(
        {"synthetic": True, "note": "SIMULATED DATA - for pipeline testing only",
         "created_utc": datetime.now(timezone.utc).isoformat()}, indent=2))
    log("SYNTHETIC snapshot written (pipeline testing only).")


def simulate_gjr(T, omega, alpha, gamma, beta, rng, df_t=None) -> np.ndarray:
    """Simulate percent returns from a zero-mean GJR-GARCH(1,1,1) process.
    Innovations are N(0,1), or unit-variance Student-t when df_t is given."""
    if df_t is None:
        z = rng.standard_normal(T)
    else:
        z = rng.standard_t(df_t, T) * np.sqrt((df_t - 2) / df_t)
    persistence = alpha + gamma / 2 + beta
    s2 = omega / (1 - persistence)
    r = np.empty(T)
    for t in range(T):
        r[t] = np.sqrt(s2) * z[t]
        s2 = omega + (alpha + gamma * (r[t] < 0)) * r[t] ** 2 + beta * s2
    return r


# =============================================================================
# 2. AUDIT: data quality, calendar alignment, returns
# =============================================================================


def load_raw(cfg: Config) -> dict[str, pd.DataFrame]:
    raw = Path(cfg.data_dir) / "raw"
    out = {}
    for t in cfg.tickers:
        p = raw / f"{t}.csv"
        if not p.exists():
            sys.exit(f"missing {p}; run the data stage first")
        df = pd.read_csv(p)
        df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None).dt.normalize()
        out[t] = df
    return out


def stage_audit(cfg: Config) -> pd.DataFrame:
    """Clean each price series, align to a common calendar, build returns, write an audit.
    Rule: anything that could be a data error is reported; nothing is silently changed."""
    raw = load_raw(cfg)
    proc = Path(cfg.data_dir) / "processed"
    proc.mkdir(parents=True, exist_ok=True)
    audit_rows, closes = [], {}

    for t, df in raw.items():
        a = {"ticker": t, "rows_raw": len(df)}
        # (a) ordering
        a["was_unsorted"] = bool(not df["Date"].is_monotonic_increasing)
        df = df.sort_values("Date")
        # (b) duplicates: identical copies are dropped; conflicting copies stop the pipeline
        dup = df[df.duplicated("Date", keep=False)]
        a["duplicate_dates"] = int(dup["Date"].nunique())
        if len(dup) and dup.groupby("Date")["Close"].nunique().max() > 1:
            raise ValueError(f"{t}: duplicate dates with CONFLICTING prices:\n{dup}")
        df = df.drop_duplicates("Date", keep="first")
        # (c) missing / non-positive prices
        a["nan_close"] = int(df["Close"].isna().sum())
        df = df.dropna(subset=["Close"])
        a["nonpositive_close"] = int((df["Close"] <= 0).sum())
        if a["nonpositive_close"]:
            raise ValueError(f"{t}: non-positive prices; log returns undefined")
        # (d) weekend dates would mean a timezone shift
        a["weekend_dates"] = int((df["Date"].dt.dayofweek >= 5).sum())
        if a["weekend_dates"]:
            raise ValueError(f"{t}: weekend dates found - probable timezone shift")
        # (e) corporate actions (already inside adjusted Close; counted for the paper)
        a["dividend_events"] = int((df.get("Dividends", pd.Series(0)) != 0).sum())
        a["split_events"] = int((df.get("Stock Splits", pd.Series(0)) != 0).sum())
        a["first_date"], a["last_date"] = df["Date"].min().date(), df["Date"].max().date()
        closes[t] = df.set_index("Date")["Close"]
        audit_rows.append(a)

    # (f) common calendar: keep dates on which EVERY asset has a price. All are US-listed ETFs
    #     on the same exchange calendar, so mismatches should be ~0. Any mismatch is reported.
    #     Returns are computed AFTER alignment, so a dropped day merges into a 2-day return;
    #     no return is lost or double counted.
    panel = pd.concat(closes, axis=1, join="outer").sort_index()
    complete = panel.dropna()
    for a in audit_rows:
        own = closes[a["ticker"]].index
        # dates this asset traded but that are missing for some other asset (after the common
        # start). Expected to be 0 for ETFs on one exchange; anything else is investigated.
        own = own[own >= complete.index.min()]
        a["dates_dropped_by_alignment"] = int(len(own.difference(complete.index)))
    panel = complete

    # (g) returns: 100 * log(P_t / P_{t-1}), percent, indexed by the day they are earned
    rets = 100 * np.log(panel / panel.shift(1))
    rets = rets.iloc[1:]
    rets = rets[rets.index >= pd.Timestamp(cfg.sample_start)]
    if not np.isfinite(rets.values).all():
        raise ValueError("non-finite returns after alignment")

    # (h) calendar gaps and suspicious values (reported, kept)
    gaps = rets.index.to_series().diff().dt.days
    long_gaps = gaps[gaps > cfg.max_calendar_gap_days]
    for a in audit_rows:
        t = a["ticker"]
        r = rets[t]
        a["n_returns"] = int(r.size)
        a["return_start"], a["return_end"] = r.index.min().date(), r.index.max().date()
        a["zero_returns"] = int((r == 0).sum())
        a["longest_zero_run"] = int(_longest_run(r.values == 0))   # stale-price check
        a["abs_ret_gt_flag"] = int((r.abs() > cfg.max_abs_return_flag).sum())
        a["min_ret_pct"], a["min_ret_date"] = round(r.min(), 3), r.idxmin().date()
        a["max_ret_pct"], a["max_ret_date"] = round(r.max(), 3), r.idxmax().date()
        tr = r[r.index <= pd.Timestamp(cfg.train_end)]
        a["train_ann_vol_pct"] = round(np.sqrt((tr ** 2).mean() * cfg.trading_days), 2)
        a["lag1_acf_r"] = round(r.autocorr(1), 3)                  # returns: near 0
        a["lag1_acf_r2"] = round((r ** 2).autocorr(1), 3)          # squared returns: clustering

    audit = pd.DataFrame(audit_rows).set_index("ticker")
    rets.to_csv(proc / "returns_pct_log.csv")
    audit.to_csv(proc / "data_audit.csv")
    long_gaps.rename("calendar_days_since_previous").to_csv(proc / "calendar_gaps.csv")
    split_counts = {
        "train": int((rets.index <= pd.Timestamp(cfg.train_end)).sum()),
        "val": int(rets.index.year.isin(cfg.val_years).sum()),
        "test": int((rets.index.year.isin(cfg.test_years)
                     & (rets.index <= pd.Timestamp(cfg.test_end))).sum()),
    }
    (proc / "split_counts.json").write_text(json.dumps(split_counts, indent=2))

    pd.set_option("display.width", 200)
    log(f"common calendar: {rets.index.min().date()} .. {rets.index.max().date()}, "
        f"{len(rets)} trading days; split sizes {split_counts}")
    log(f"calendar gaps > {cfg.max_calendar_gap_days} days: {len(long_gaps)} "
        f"(listed in calendar_gaps.csv)")
    print(audit.T.to_string())
    _timing_example(cfg, rets)
    if is_synthetic(cfg):
        log("WARNING: SYNTHETIC DATA")
    return audit


def _longest_run(mask: np.ndarray) -> int:
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def _timing_example(cfg: Config, rets: pd.DataFrame) -> None:
    """Hand-checkable example of input/target timing (asked for in the course checkpoints).
    Recompute one EWMA forecast by hand and show which return it is scored against."""
    t0 = cfg.tickers[0]
    r = rets[t0]
    f = EWMA(cfg.ewma_lambda, cfg.n_init).predict_var(r.values)
    i = int(np.searchsorted(r.index, pd.Timestamp(f"{cfg.val_years[0]}-01-01")))
    lam = cfg.ewma_lambda
    by_hand = lam * f[i - 1] + (1 - lam) * r.iloc[i - 1] ** 2
    print("\n--- Hand-checked timing example (EWMA, %s) ---" % t0)
    print(f"forecast made at close of {r.index[i-1].date()} for target day {r.index[i].date()}")
    print(f"  uses r[{r.index[i-1].date()}] = {r.iloc[i-1]:+.4f}% and f[{r.index[i-1].date()}] = {f[i-1]:.4f}")
    print(f"  by hand: {lam}*{f[i-1]:.4f} + {1-lam:.2f}*({r.iloc[i-1]:+.4f})^2 = {by_hand:.4f}")
    print(f"  code:    f[{r.index[i].date()}] = {f[i]:.4f}   (match: {np.isclose(by_hand, f[i])})")
    print(f"  scored against r[{r.index[i].date()}] = {r.iloc[i]:+.4f}%, which is NOT an input.")
    print(f"  the strategy weight w[{r.index[i].date()}] is set at close {r.index[i-1].date()} "
          f"and earns day {r.index[i].date()}'s return.\n")


def load_returns(cfg: Config, assets=None) -> pd.DataFrame:
    p = Path(cfg.data_dir) / "processed" / "returns_pct_log.csv"
    if not p.exists():
        sys.exit("run the audit stage first")
    rets = pd.read_csv(p, index_col=0, parse_dates=True)
    return rets[list(assets)] if assets else rets


# =============================================================================
# 3. MODELS
# =============================================================================
# Contract shared by every model:
#   fit(r_fit)       r_fit = all returns strictly BEFORE the first target of the forecast year
#   predict_var(r)   returns f, len(r), where f[i] = variance forecast for r[i] using r[:i] only.
#                    NaN where there is not enough history. Parameters stay frozen.
# All models assume a zero conditional mean (Ch. 7.8), so no mean is estimated from the
# data and there is nothing to leak through demeaning.


def gaussian_nll(r: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Per-day loss  log f + r^2 / f.  Equals the Gaussian negative log-likelihood up to a
    constant, and differs from Patton's QLIKE only by a term that depends on r alone, so it
    RANKS forecasts the same way and stays robust to the noisy r^2 volatility proxy."""
    return np.log(f) + r ** 2 / f


def lagged_har_features(r: np.ndarray, eps: float) -> np.ndarray:
    """Row i holds features known at the CLOSE of day i-1 (so it predicts day i):
        log(r_{i-1}^2 + eps), log(mean r^2 over i-5..i-1 + eps),
        log(mean r^2 over i-22..i-1 + eps), min(r_{i-1}, 0)  (leverage / bad-news term)."""
    F = close_features(r, eps)
    X = np.full_like(F, np.nan)
    X[1:] = F[:-1]                   # THE one-day shift: info at close i-1 -> target i
    return X


def close_features(r: np.ndarray, eps: float) -> np.ndarray:
    """Row s holds features computed from r[0..s] (information at the close of day s)."""
    s = pd.Series(r)
    r2 = s ** 2
    return np.column_stack([
        np.log(r2 + eps),
        np.log(r2.rolling(5).mean() + eps),
        np.log(r2.rolling(22).mean() + eps),
        np.minimum(s, 0.0),
    ])


class VolModel:
    name = "base"

    def fit(self, r: np.ndarray) -> dict:
        return {}

    def predict_var(self, r: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class RollingHV(VolModel):
    """f[i] = mean(r[i-n..i-1]^2). Nothing estimated."""

    def __init__(self, n: int):
        self.n, self.name = n, f"HV{n}"

    def predict_var(self, r):
        return pd.Series(r ** 2).rolling(self.n).mean().shift(1).values


class EWMA(VolModel):
    """f[i] = lam f[i-1] + (1-lam) r[i-1]^2, initialised with f[n0] = mean(r[0..n0-1]^2)."""

    name = "EWMA"

    def __init__(self, lam: float, n0: int):
        self.lam, self.n0 = lam, n0

    def predict_var(self, r):
        f = np.full(len(r), np.nan)
        s0 = np.mean(r[: self.n0] ** 2)
        f[self.n0] = s0
        u = (1 - self.lam) * r[self.n0: -1] ** 2          # drives targets n0+1 .. T-1
        if len(u):
            f[self.n0 + 1:] = lfilter([1.0], [1.0, -self.lam], u, zi=[self.lam * s0])[0]
        return f


def gjr_filter(r, omega, alpha, gamma, beta, n0):
    """Variance recursion  f[i] = omega + (alpha + gamma*1[r_{i-1}<0]) r_{i-1}^2 + beta f[i-1].
    Implemented as a linear filter (fast, exact). f[n0] = mean(r[:n0]^2) (past data only)."""
    f = np.full(len(r), np.nan)
    s0 = np.mean(r[:n0] ** 2)
    f[n0] = s0
    rp = r[n0:-1]
    u = omega + (alpha + gamma * (rp < 0)) * rp ** 2
    if len(u):
        f[n0 + 1:] = lfilter([1.0], [1.0, -beta], u, zi=[beta * s0])[0]
    return f


class GJRGarch(VolModel):
    """GARCH(1,1) (asym=False) or GJR-GARCH(1,1,1) (asym=True), zero mean, Gaussian
    quasi-MLE: minimise mean(log f + r^2/f) on the fit window with SLSQP under
        omega > 0, alpha >= 0, alpha + gamma >= 0, beta >= 0,
        alpha + gamma/2 + beta < 1   (covariance stationarity, symmetric innovations)."""

    def __init__(self, asym: bool, n0: int):
        self.asym, self.n0 = asym, n0
        self.name = "GJR" if asym else "GARCH"
        self.params = None

    def _unpack(self, th):
        if self.asym:
            return th[0], th[1], th[2], th[3]
        return th[0], th[1], 0.0, th[2]

    def fit(self, r):
        var = np.mean(r ** 2)

        def obj(th):
            om, a, g, b = self._unpack(th)
            f = gjr_filter(r, om, a, g, b, self.n0)[self.n0:]
            if not np.all(f > 0) or not np.all(np.isfinite(f)):
                return 1e10
            return float(np.mean(gaussian_nll(r[self.n0:], f)))

        if self.asym:
            starts = [(var * 0.05, 0.03, 0.08, 0.90), (var * 0.02, 0.05, 0.02, 0.93)]
            bounds = [(1e-8, 10 * var), (0.0, 1.0), (-1.0, 1.0), (0.0, 0.9999)]
            cons = [{"type": "ineq", "fun": lambda th: 0.9999 - th[1] - th[2] / 2 - th[3]},
                    {"type": "ineq", "fun": lambda th: th[1] + th[2]}]
        else:
            starts = [(var * 0.05, 0.08, 0.90), (var * 0.02, 0.05, 0.93)]
            bounds = [(1e-8, 10 * var), (0.0, 1.0), (0.0, 0.9999)]
            cons = [{"type": "ineq", "fun": lambda th: 0.9999 - th[1] - th[2]}]
        best = None
        for s in starts:          # two starts guard against a poor local optimum
            res = minimize(obj, np.array(s), method="SLSQP", bounds=bounds, constraints=cons,
                           options={"maxiter": 500, "ftol": 1e-10})
            if best is None or res.fun < best.fun:
                best = res
        self.params = self._unpack(best.x)
        om, a, g, b = self.params
        return {"omega": om, "alpha": a, "gamma": g, "beta": b,
                "persistence": a + g / 2 + b, "nll": best.fun, "converged": bool(best.success)}

    def predict_var(self, r):
        return gjr_filter(r, *self.params, self.n0)


class HARNLL(VolModel):
    """Log-linear HAR:  log f[i] = b + w' z[i],  z = standardised lagged_har_features.
    Fitted by minimising  mean(log f + r^2/f) + lam*||w||^2, the same loss as GARCH and
    the LSTM. The objective is convex in (b, w), so the optimum is unique.
    Standardisation uses fit-window statistics only."""

    name = "HAR"

    def __init__(self, lam: float, eps: float):
        self.lam, self.eps = lam, eps

    def fit(self, r):
        X = lagged_har_features(r, self.eps)
        ok = np.isfinite(X).all(axis=1)
        self.mu, self.sd = X[ok].mean(0), X[ok].std(0)
        Z, y2 = (X[ok] - self.mu) / self.sd, r[ok] ** 2
        n, k = Z.shape

        def obj(th):
            h = th[0] + Z @ th[1:]
            e = y2 * np.exp(np.clip(-h, -50, 50))
            val = np.mean(h + e) + self.lam * th[1:] @ th[1:]
            gh = (1.0 - e) / n
            grad = np.concatenate([[gh.sum()], Z.T @ gh + 2 * self.lam * th[1:]])
            return val, grad

        th0 = np.r_[np.log(y2.mean()), np.zeros(k)]
        res = minimize(obj, th0, jac=True, method="L-BFGS-B")
        self.theta = res.x
        return {"lam": self.lam, "b": res.x[0], **{f"w{j}": v for j, v in enumerate(res.x[1:])},
                "nll": res.fun, "converged": bool(res.success)}

    def predict_var(self, r):
        X = lagged_har_features(r, self.eps)
        h = self.theta[0] + ((X - self.mu) / self.sd) @ self.theta[1:]
        return np.exp(np.clip(h, -20, 20))     # NaN rows stay NaN


# ---- gated RNN (LSTM / GRU) ------------------------------------------------------
try:
    import torch
    import torch.nn as nn
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

if HAVE_TORCH:
    class _RNNNet(nn.Module):
        """Sequence of daily feature vectors -> gated recurrent layer -> last hidden state
        -> linear head -> log-variance for the next day."""

        def __init__(self, n_in, hidden, cell, dropout):
            super().__init__()
            rnn = nn.LSTM if cell == "lstm" else nn.GRU
            self.rnn = rnn(n_in, hidden, num_layers=1, batch_first=True)
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(hidden, 1)

        def forward(self, x):
            out, _ = self.rnn(x)
            return self.head(self.drop(out[:, -1, :])).squeeze(-1)

    def _torch_nll(h, y2):
        h = h.clamp(-15.0, 15.0)
        return (h + y2 * torch.exp(-h)).mean()


class RNNVol(VolModel):
    """Gated RNN volatility model (slides 8A-8C).
    Input for target day i: the close_features rows of days i-L .. i-1 (L = sequence length),
    standardised with fit-window statistics. Output: log f[i]. Loss: Gaussian NLL.
    One network per seed; the forecast is exp(mean log-variance over seeds).
    Early stopping uses the LAST rnn_holdout_frac of the fit window (chronological)."""

    def __init__(self, cfg: Config, hidden: int, seq_len: int):
        if not HAVE_TORCH:
            raise ImportError("PyTorch not installed")
        self.cfg, self.hidden, self.L = cfg, hidden, seq_len
        self.name = "LSTM" if cfg.rnn_cell == "lstm" else "GRU"
        torch.set_num_threads(cfg.torch_threads)

    def _windows(self, r, standardise_from_fit=False):
        F = close_features(r, self.cfg.eps_rv)
        ok = np.isfinite(F).all(axis=1)
        first = int(np.argmax(ok))                 # first row with complete features (=21)
        if standardise_from_fit:
            self.mu, self.sd = F[ok].mean(0), F[ok].std(0)
        Fz = np.nan_to_num((F - self.mu) / self.sd)    # rows before 'first' are never used
        targets = np.arange(first + self.L, len(r))    # window rows i-L .. i-1 all valid
        W = np.lib.stride_tricks.sliding_window_view(Fz, (self.L, Fz.shape[1]))[:, 0]
        X = W[targets - self.L]                        # window j covers rows j .. j+L-1
        return X.astype(np.float32), targets

    def fit(self, r):
        cfg = self.cfg
        X, tg = self._windows(r, standardise_from_fit=True)
        y2 = (r[tg] ** 2).astype(np.float32)
        n_ho = max(1, int(round(cfg.rnn_holdout_frac * len(tg))))
        Xtr, ytr, Xho, yho = X[:-n_ho], y2[:-n_ho], X[-n_ho:], y2[-n_ho:]
        init_bias = float(np.log(ytr.mean()))
        self.nets, info = [], {}
        for seed in cfg.rnn_seeds:
            net, best, ep = self._train_one(Xtr, ytr, Xho, yho, init_bias, seed)
            self.nets.append(net)
            info[f"seed{seed}_holdout_nll"], info[f"seed{seed}_epochs"] = best, ep
        info.update(hidden=self.hidden, seq_len=self.L, n_train=len(ytr), n_holdout=n_ho)
        return info

    def _train_one(self, Xtr, ytr, Xho, yho, init_bias, seed):
        cfg = self.cfg
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = _RNNNet(Xtr.shape[2], self.hidden, cfg.rnn_cell, cfg.rnn_dropout)
        with torch.no_grad():
            net.head.bias.fill_(init_bias)     # start at the unconditional training variance
        opt = torch.optim.AdamW(net.parameters(), lr=cfg.rnn_lr, weight_decay=cfg.rnn_weight_decay)
        gen = torch.Generator().manual_seed(seed)
        Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)
        Xh, yh = torch.from_numpy(Xho), torch.from_numpy(yho)
        best, best_state, bad, ep = np.inf, copy.deepcopy(net.state_dict()), 0, 0
        for ep in range(1, cfg.rnn_max_epochs + 1):
            net.train()
            # Shuffling WINDOWS is fine: each sample holds its own past and target.
            # The time order matters only for the train/holdout split, which is chronological.
            perm = torch.randperm(len(yt), generator=gen)
            for b in range(0, len(yt), cfg.rnn_batch):
                idx = perm[b: b + cfg.rnn_batch]
                loss = _torch_nll(net(Xt[idx]), yt[idx])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), cfg.rnn_grad_clip)
                opt.step()
            net.eval()
            with torch.no_grad():
                ho = _torch_nll(net(Xh), yh).item()
            if ho < best - 1e-5:
                best, best_state, bad = ho, copy.deepcopy(net.state_dict()), 0
            else:
                bad += 1
                if bad >= cfg.rnn_patience:
                    break
        net.load_state_dict(best_state)
        net.eval()
        return net, best, ep

    def predict_var(self, r):
        X, tg = self._windows(r)
        f = np.full(len(r), np.nan)
        if len(tg) == 0:
            return f
        Xt = torch.from_numpy(X)
        with torch.no_grad():
            H = np.mean([net(Xt).clamp(-15, 15).numpy() for net in self.nets], axis=0)
        f[tg] = np.exp(H)
        return f


def build_models(cfg: Config, tuned: dict | None, use_rnn: bool,
                 har_lambda=None, rnn_cfg=None) -> dict:
    """Name -> zero-argument factory. A fresh model object is built for every refit."""
    m = {f"HV{n}": (lambda n=n: RollingHV(n)) for n in cfg.hv_windows}
    m["EWMA"] = lambda: EWMA(cfg.ewma_lambda, cfg.n_init)
    m["GARCH"] = lambda: GJRGarch(False, cfg.n_init)
    m["GJR"] = lambda: GJRGarch(True, cfg.n_init)
    lam = har_lambda if har_lambda is not None else (tuned or {}).get("har_lambda")
    if lam is not None:
        m["HAR"] = lambda: HARNLL(lam, cfg.eps_rv)
    rc = rnn_cfg if rnn_cfg is not None else (tuned or {}).get("rnn")
    if use_rnn and HAVE_TORCH and rc is not None:
        name = "LSTM" if cfg.rnn_cell == "lstm" else "GRU"
        m[name] = lambda: RNNVol(cfg, rc["hidden"], rc["seq_len"])
    return m


# =============================================================================
# 4. WALK-FORWARD ENGINE
# =============================================================================


def walk_forward(factory, r: pd.Series, years, cfg: Config):
    """Expanding-window walk-forward with yearly re-estimation.
    For each year Y:  fit on r[date < Y-01-01];  forecast every target day in Y with
    predict_var(r[: end of Y]). Only data up to the end of the target year is passed in,
    so the recursion has nothing later to read even if a model were buggy (the selftest
    checks the stronger property f[i] = function of r[:i]).
    Also returns the fit-window standardised-residual quantiles used for
    filtered-historical-simulation VaR."""
    dates, x = r.index, r.values
    fc = pd.Series(np.nan, index=dates)
    zq = pd.DataFrame(np.nan, index=dates, columns=[f"zq{a}" for a in cfg.var_levels])
    fit_log = []
    last = pd.Timestamp(cfg.test_end)
    for Y in years:
        k = int(np.searchsorted(dates, pd.Timestamp(f"{Y}-01-01")))
        e = int(np.searchsorted(dates, min(pd.Timestamp(f"{Y + 1}-01-01"), last + pd.Timedelta(days=1))))
        if e <= k:
            continue
        model = factory()
        info = model.fit(x[:k])
        f = model.predict_var(x[:e])
        fc.iloc[k:e] = f[k:e]
        # VaR: empirical quantiles of z = r / sqrt(f) over the fit window (in-sample filter)
        zin = x[:k] / np.sqrt(f[:k])
        zin = zin[np.isfinite(zin)]
        for a in cfg.var_levels:
            zq.iloc[k:e, zq.columns.get_loc(f"zq{a}")] = np.quantile(zin, a)
        fit_log.append({"year": Y, "fit_end": str(dates[k - 1].date()), "n_fit": k, **info})
    return fc, zq, fit_log


def run_split(cfg: Config, split: str, models: dict, rets: pd.DataFrame) -> dict:
    """Run every model on every asset over the split's years; save forecasts and fit logs."""
    years = cfg.val_years if split == "val" else cfg.test_years
    out_dir = Path(cfg.results_dir) / split
    (out_dir / "forecasts").mkdir(parents=True, exist_ok=True)
    all_fc, logs = {}, []
    for asset in rets.columns:
        r = rets[asset]
        cols = {"r": r}
        for name, fac in models.items():
            log(f"[{split}] {asset}: {name}")
            fc, zq, fl = walk_forward(fac, r, years, cfg)
            cols[f"f_{name}"] = fc
            for c in zq.columns:
                cols[f"{c}_{name}"] = zq[c]
            logs += [{"asset": asset, "model": name, **d} for d in fl]
        df = pd.DataFrame(cols)
        df = df[df.index.year.isin(years) & (df.index <= pd.Timestamp(cfg.test_end))]
        df.to_csv(out_dir / "forecasts" / f"{asset}.csv")
        all_fc[asset] = df
    pd.DataFrame(logs).to_csv(out_dir / "fit_log.csv", index=False)
    return all_fc


# =============================================================================
# 5. EVALUATION: forecast loss, Diebold-Mariano, VaR backtests, strategy, bootstrap
# =============================================================================


def dm_test(d: np.ndarray):
    """Diebold-Mariano test of mean loss differential d = L_model - L_ref = 0.
    Newey-West long-run variance, Bartlett kernel, lag = floor(4 (T/100)^(2/9))."""
    d = d[np.isfinite(d)]
    T = len(d)
    u = d - d.mean()
    lag = int(np.floor(4 * (T / 100) ** (2 / 9)))
    s = u @ u / T
    for l in range(1, lag + 1):
        s += 2 * (1 - l / (lag + 1)) * (u[l:] @ u[:-l]) / T
    if s <= 0:
        return np.nan, np.nan
    stat = d.mean() / np.sqrt(s / T)
    return stat, 2 * (1 - stats.norm.cdf(abs(stat)))


def _xlogy(x, y):
    return 0.0 if x == 0 else x * np.log(y)


def kupiec_pof(hits: np.ndarray, a: float):
    """Unconditional coverage (Kupiec 1995): is the exceedance rate equal to a?"""
    T, n1 = len(hits), int(hits.sum())
    ph = n1 / T
    ll0 = _xlogy(T - n1, 1 - a) + _xlogy(n1, a)
    ll1 = _xlogy(T - n1, 1 - ph) + _xlogy(n1, ph)
    lr = -2 * (ll0 - ll1)
    return lr, 1 - stats.chi2.cdf(lr, 1)


def christoffersen_ind(hits: np.ndarray):
    """Independence (Christoffersen 1998): does an exceedance today raise tomorrow's
    probability? Detects clustered failures in turbulent periods."""
    h = hits.astype(int)
    a, b = h[:-1], h[1:]
    n00, n01 = int(((a == 0) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n10, n11 = int(((a == 1) & (b == 0)).sum()), int(((a == 1) & (b == 1)).sum())
    p01 = n01 / max(n00 + n01, 1)
    p11 = n11 / max(n10 + n11, 1)
    p = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    ll0 = _xlogy(n00 + n10, 1 - p) + _xlogy(n01 + n11, p)
    ll1 = _xlogy(n00, 1 - p01) + _xlogy(n01, p01) + _xlogy(n10, 1 - p11) + _xlogy(n11, p11)
    lr = max(-2 * (ll0 - ll1), 0.0)
    return lr, 1 - stats.chi2.cdf(lr, 1)


def vol_target_backtest(r_pct: pd.Series, f: pd.Series, target_daily_pct: float, cfg: Config):
    """Volatility-targeted position in one asset plus cash (cash and financing rates = 0).
    w[t] = min(cap, target / sqrt(f[t]))   decided at close t-1 (f[t] is made then)
    pre-trade weight at close t-1 = w[t-1] after drifting through day t-1's return
    turnover[t] = |w[t] - drifted w[t-1]|;  net[t] = w[t] * R[t] - cost * turnover[t]."""
    R = np.expm1(r_pct / 100.0)                       # simple returns for P&L
    w = np.minimum(cfg.leverage_cap, target_daily_pct / np.sqrt(f))
    wp, Rp = w.shift(1), R.shift(1)
    drifted = wp * (1 + Rp) / (1 + wp * Rp)
    turnover = (w - drifted).abs()
    turnover.iloc[0] = abs(w.iloc[0])                 # initial purchase from cash
    net = w * R - cfg.cost_bps / 1e4 * turnover
    return net, w, turnover


def target_daily_vol(r_train: pd.Series, cfg: Config) -> float:
    """Daily volatility target (in %) from training-period returns only."""
    if cfg.target_vol_rule == "train_median_63d":
        return float(np.sqrt((r_train ** 2).rolling(63).mean().median()))
    if cfg.target_vol_rule == "train_rms":
        return float(np.sqrt((r_train ** 2).mean()))
    raise ValueError(cfg.target_vol_rule)


def strategy_stats(net: pd.Series, w: pd.Series, to: pd.Series, target_ann: float, cfg: Config):
    A = cfg.trading_days
    wealth = (1 + net).cumprod()
    dd = wealth / wealth.cummax() - 1
    ann_vol = net.std() * np.sqrt(A) * 100
    roll = net.rolling(cfg.tracking_window).std() * np.sqrt(A) * 100
    return {
        "ann_return_pct": ((wealth.iloc[-1]) ** (A / len(net)) - 1) * 100,
        "ann_vol_pct": ann_vol,
        "target_vol_pct": target_ann,
        "sharpe_rf0": net.mean() / net.std() * np.sqrt(A),
        "max_drawdown_pct": dd.min() * 100,
        "avg_weight": w.mean(),
        "share_days_at_cap": float((w >= cfg.leverage_cap - 1e-12).mean()),
        "ann_turnover": to.mean() * A,
        "track_rmse_log": float(np.sqrt(np.nanmean(np.log(roll / target_ann) ** 2))),
    }


def stationary_bootstrap_idx(T: int, mean_block: int, reps: int, rng) -> np.ndarray:
    """Politis-Romano stationary bootstrap index matrix (reps x T). The same indices are
    used for every model, so differences are paired and keep the time dependence."""
    p = 1.0 / mean_block
    idx = np.empty((reps, T), dtype=np.int64)
    idx[:, 0] = rng.integers(0, T, reps)
    jump = rng.random((reps, T)) < p
    fresh = rng.integers(0, T, (reps, T))
    for t in range(1, T):
        idx[:, t] = np.where(jump[:, t], fresh[:, t], (idx[:, t - 1] + 1) % T)
    return idx


def sharpe(x, axis=-1):
    return x.mean(axis) / x.std(axis, ddof=1) * np.sqrt(252)


def evaluate_split(cfg: Config, split: str, rets_all: pd.DataFrame) -> None:
    out = Path(cfg.results_dir) / split
    fdir = out / "forecasts"
    tdir, gdir = out / "tables", out / "figures"
    tdir.mkdir(parents=True, exist_ok=True)
    gdir.mkdir(parents=True, exist_ok=True)
    label = "VALIDATION (development, not final)" if split == "val" else "TEST (final, frozen)"
    if is_synthetic(cfg):
        label += "  -- SYNTHETIC DATA"
    ref = cfg.reference_model
    rng = np.random.default_rng(cfg.bootstrap_seed)

    fc_rows, yr_rows, var_rows, st_rows, bs_rows, sample_rows = [], [], [], [], [], []
    for p in sorted(fdir.glob("*.csv")):
        asset = p.stem
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        models = [c[2:] for c in df.columns if c.startswith("f_")]
        # COMMON SAMPLE: score only days on which every model has a valid forecast
        fcols = [f"f_{m}" for m in models]
        ok = np.isfinite(df[fcols]).all(axis=1) & (df[fcols] > 0).all(axis=1)
        sample_rows.append({"asset": asset, "n_days": int(len(df)), "n_scored": int(ok.sum()),
                            "first": str(df.index[ok][0].date()), "last": str(df.index[ok][-1].date())})
        df = df[ok]
        r = df["r"].values

        # ---- (a) forecast accuracy ---------------------------------------------
        L = {m: gaussian_nll(r, df[f"f_{m}"].values) for m in models}
        for m in models:
            f = df[f"f_{m}"].values
            stat, pv = dm_test(L[m] - L[ref]) if m != ref else (np.nan, np.nan)
            mz = np.polyfit(f, r ** 2, 1)        # Mincer-Zarnowitz: r^2 = a + b f (ideal a=0, b=1)
            fc_rows.append({"asset": asset, "model": m, "n": len(r), "mean_nll": L[m].mean(),
                            "nll_minus_ref": L[m].mean() - L[ref].mean(),
                            f"dm_stat_vs_{ref}": stat, "dm_p": pv,
                            "mse_var_pct2": np.mean((r ** 2 - f) ** 2),
                            "mz_intercept": mz[1], "mz_slope": mz[0]})
            for y, g in pd.Series(L[m], index=df.index).groupby(df.index.year):
                yr_rows.append({"asset": asset, "model": m, "year": y, "mean_nll": g.mean()})

        # ---- (b) VaR backtests (loss = -r; VaR is a positive loss threshold) -------
        for m in models:
            sig = np.sqrt(df[f"f_{m}"].values)
            for a in cfg.var_levels:
                for meth, q in (("FHS", df[f"zq{a}_{m}"].values),
                                ("Normal", np.full(len(r), stats.norm.ppf(a)))):
                    var_ = -sig * q
                    hits = (-r > var_).astype(int)
                    lr_uc, p_uc = kupiec_pof(hits, a)
                    lr_ind, p_ind = christoffersen_ind(hits)
                    var_rows.append({"asset": asset, "model": m, "alpha": a, "method": meth,
                                     "n": len(hits), "exceed": int(hits.sum()),
                                     "rate": hits.mean(), "kupiec_p": p_uc,
                                     "christoffersen_ind_p": p_ind,
                                     "cc_p": 1 - stats.chi2.cdf(lr_uc + lr_ind, 2)})

        # ---- (c) volatility-targeting backtest -----------------------------------
        tr = rets_all[asset][rets_all.index <= pd.Timestamp(cfg.train_end)]
        target_daily = target_daily_vol(tr, cfg)            # TRAINING-period data only
        target_ann = target_daily * np.sqrt(cfg.trading_days)
        nets = {}
        for m in models:
            net, w, to = vol_target_backtest(df["r"], df[f"f_{m}"], target_daily, cfg)
            nets[m] = net.values
            st_rows.append({"asset": asset, "strategy": m, **strategy_stats(net, w, to, target_ann, cfg)})
        bh = np.expm1(df["r"] / 100)
        nets["BuyHold"] = bh.values
        st_rows.append({"asset": asset, "strategy": "BuyHold",
                        **strategy_stats(bh, pd.Series(1.0, index=df.index),
                                         pd.Series(0.0, index=df.index), target_ann, cfg)})
        (out / "net_returns").mkdir(exist_ok=True)
        pd.DataFrame(nets, index=df.index).to_csv(out / "net_returns" / f"{asset}.csv")

        # ---- (d) paired stationary bootstrap: Sharpe(model) - Sharpe(ref) ---------
        idx = stationary_bootstrap_idx(len(r), cfg.bootstrap_mean_block, cfg.bootstrap_reps, rng)
        s_ref = sharpe(nets[ref][idx])
        for m, x in nets.items():
            if m == ref:
                continue
            diff = sharpe(x[idx]) - s_ref
            point = sharpe(x) - sharpe(nets[ref])
            bs_rows.append({"asset": asset, "strategy": m, "sharpe_diff_vs_ref": point,
                            "ci_lo": np.quantile(diff, 0.025), "ci_hi": np.quantile(diff, 0.975),
                            "share_boot_le_0": float((diff <= 0).mean())})

    fc_t, var_t = pd.DataFrame(fc_rows), pd.DataFrame(var_rows)
    st_t, bs_t, yr_t = pd.DataFrame(st_rows), pd.DataFrame(bs_rows), pd.DataFrame(yr_rows)
    fc_t.to_csv(tdir / "forecast_accuracy.csv", index=False)
    yr_t.pivot_table(index=["asset", "year"], columns="model", values="mean_nll").to_csv(tdir / "nll_by_year.csv")
    var_t.to_csv(tdir / "var_backtests.csv", index=False)
    st_t.to_csv(tdir / "strategy.csv", index=False)
    bs_t.to_csv(tdir / "sharpe_bootstrap.csv", index=False)
    pd.DataFrame(sample_rows).to_csv(tdir / "scored_sample.csv", index=False)
    _figures(cfg, split, label, fc_t, st_t, bs_t, gdir, fdir)
    _summary(cfg, split, label, fc_t, var_t, st_t, bs_t, pd.DataFrame(sample_rows), out)
    log(f"[{split}] tables -> {tdir}   figures -> {gdir}")


def _figures(cfg, split, label, fc_t, st_t, bs_t, gdir, fdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ref = cfg.reference_model

    # KEY FIGURE: forecast accuracy (x) vs decision quality (y), relative to the reference
    m_all = [m for m in fc_t["model"].unique() if m != ref]
    assets = fc_t["asset"].unique()
    markers = dict(zip(assets, "osD^v<>p"))
    colors = {m: MODEL_COLORS.get(m, "#777777") for m in m_all}
    fig, ax = plt.subplots(figsize=(7, 5))
    for _, row in fc_t[fc_t.model != ref].iterrows():
        b = bs_t[(bs_t.asset == row.asset) & (bs_t.strategy == row.model)].iloc[0]
        ax.errorbar(row.nll_minus_ref, b.sharpe_diff_vs_ref,
                    yerr=[[max(b.sharpe_diff_vs_ref - b.ci_lo, 0)], [max(b.ci_hi - b.sharpe_diff_vs_ref, 0)]],
                    fmt=markers[row.asset], color=colors[row.model], alpha=0.85, capsize=2)
    ax.axhline(0, color="grey", lw=0.8)
    ax.axvline(0, color="grey", lw=0.8)
    for m in m_all:
        ax.plot([], [], "s", color=colors[m], label=m)
    for a in assets:
        ax.plot([], [], markers[a], color="k", label=a, mfc="none")
    ax.set_xlabel(f"Mean Gaussian NLL minus {ref}  (lower = more accurate)")
    ax.set_ylabel(f"After-cost Sharpe minus {ref} strategy  (95% bootstrap CI)")
    ax.set_title(f"Does a better forecast give a better portfolio?\n{label}", fontsize=10)
    ax.legend(fontsize=7, ncol=2, loc="best")
    fig.tight_layout()
    fig.savefig(gdir / "key_accuracy_vs_sharpe.png", dpi=200)
    plt.close(fig)

    # Forecast volatility vs |return| for the first asset (annualised %)
    a0 = cfg.tickers[0] if (fdir / f"{cfg.tickers[0]}.csv").exists() else assets[0]
    df = pd.read_csv(fdir / f"{a0}.csv", index_col=0, parse_dates=True)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(df.index, df["r"].abs() * np.sqrt(252), color="lightgrey", lw=0.6,
            label="|r| x sqrt(252)  (noisy proxy)")
    for m in [c[2:] for c in df.columns if c.startswith("f_")]:
        ax.plot(df.index, np.sqrt(df[f"f_{m}"] * 252), lw=0.9, label=m,
                color=MODEL_COLORS.get(m, "#777777"))
    ax.set_ylabel("annualised volatility, %")
    ax.set_title(f"{a0}: one-day-ahead volatility forecasts - {label}", fontsize=10)
    ax.legend(fontsize=7, ncol=4)
    fig.tight_layout()
    fig.savefig(gdir / f"forecast_paths_{a0}.png", dpi=200)
    plt.close(fig)

    # VaR 1% exceedance timeline for the first asset (FHS)
    a = cfg.var_levels[0]
    ms = [c[2:] for c in df.columns if c.startswith("f_")]
    ok = np.isfinite(df[[f"f_{m}" for m in ms]]).all(axis=1)
    d = df[ok]
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(ms) + 1))
    for j, m in enumerate(ms):
        var_ = -np.sqrt(d[f"f_{m}"]) * d[f"zq{a}_{m}"]
        hit = d.index[(-d["r"]) > var_]
        ax.plot(hit, np.full(len(hit), j), "|", ms=12, color=MODEL_COLORS.get(m, "#777777"))
    ax.set_yticks(range(len(ms)))
    ax.set_yticklabels(ms)
    ax.set_title(f"{a0}: days on which loss exceeded the {int(a*100)}% VaR (FHS) - {label}", fontsize=10)
    fig.tight_layout()
    fig.savefig(gdir / f"var_exceedances_{a0}.png", dpi=200)
    plt.close(fig)


def _md(df: pd.DataFrame, index=True) -> str:
    """Markdown table if 'tabulate' is installed, otherwise plain text."""
    try:
        return df.to_markdown(index=index)
    except ImportError:
        return "```\n" + df.to_string(index=index) + "\n```"


def _summary(cfg, split, label, fc_t, var_t, st_t, bs_t, samp, out):
    """Plain-text overview to read quickly (the CSV tables hold the full detail)."""
    lines = [f"# Results summary - {label}", f"config hash: {cfg.hash()}",
             f"generated: {datetime.now().isoformat(timespec='seconds')}", "",
             "## Scored sample (common to all models)", _md(samp, index=False), "",
             f"## Mean Gaussian NLL (lower is better); DM p-value vs {cfg.reference_model}",
             fc_t.pivot(index="model", columns="asset", values="mean_nll").round(4).pipe(_md), "",
             fc_t.pivot(index="model", columns="asset", values="dm_p").round(3).pipe(_md), "",
             f"## VaR {int(cfg.var_levels[0]*100)}% (FHS): exceedance rate / Kupiec p / independence p"]
    v = var_t[(var_t.alpha == cfg.var_levels[0]) & (var_t.method == "FHS")]
    v = v[["asset", "model", "exceed", "rate", "kupiec_p", "christoffersen_ind_p"]].round(4)
    lines += [_md(v, index=False), "",
              "## Volatility-targeted strategy (after costs, rf = 0)",
              _md(st_t.round(3), index=False), "",
              f"## Sharpe difference vs {cfg.reference_model} strategy (paired stationary bootstrap)",
              _md(bs_t.round(3), index=False)]
    (out / "SUMMARY.md").write_text("\n".join(lines))


# =============================================================================
# 6. NEGATIVE CONTROL: is the MEAN of tomorrow's return predictable?
# =============================================================================
# Same walk-forward, same information set. Ridge forecasts r[t] (vs a zero forecast);
# logistic regression forecasts 1[r[t] > 0] (vs the training up-day frequency).
# Settings fixed a priori (alpha = 1, C = 1): nothing is tuned, so there is nothing to overfit.


def return_control(cfg: Config, split: str, rets: pd.DataFrame) -> pd.DataFrame:
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    years = cfg.val_years if split == "val" else cfg.test_years
    rows = []
    for asset in rets.columns:
        r = rets[asset]
        x = r.values
        # features known at close t-1 for target t: last 5 returns + log RV5 + log RV22
        lagged = np.column_stack([np.r_[np.full(k, np.nan), x[:-k]] for k in range(1, 6)])
        X = np.column_stack([lagged, lagged_har_features(x, cfg.eps_rv)[:, 1:3]])
        pred_m = pd.Series(np.nan, index=r.index)
        pred_p = pd.Series(np.nan, index=r.index)
        base_p = pd.Series(np.nan, index=r.index)
        for Y in years:
            k = int(np.searchsorted(r.index, pd.Timestamp(f"{Y}-01-01")))
            e = int(np.searchsorted(r.index, min(pd.Timestamp(f"{Y+1}-01-01"),
                                                 pd.Timestamp(cfg.test_end) + pd.Timedelta(days=1))))
            ok = np.isfinite(X[:k]).all(axis=1)
            Xf, yf = X[:k][ok], x[:k][ok]
            reg = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(Xf, yf)
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)).fit(Xf, yf > 0)
            pred_m.iloc[k:e] = reg.predict(X[k:e])
            pred_p.iloc[k:e] = clf.predict_proba(X[k:e])[:, 1]
            base_p.iloc[k:e] = (yf > 0).mean()
        m = pred_m.notna() & r.index.year.isin(years) & (r.index <= pd.Timestamp(cfg.test_end))
        y, pm, pp, bp = r[m].values, pred_m[m].values, pred_p[m].values, base_p[m].values
        up = y > 0
        hit = ((pp > 0.5) == up).mean()
        majority = np.where(bp > 0.5, up, ~up).mean()
        bt = stats.binomtest(int(((pp > 0.5) == up).sum()), len(y), majority, alternative="greater")
        eps = 1e-12
        rows.append({"asset": asset, "n": len(y),
                     "oos_r2_vs_zero_pct": 100 * (1 - np.sum((y - pm) ** 2) / np.sum(y ** 2)),
                     "hit_rate": hit, "majority_baseline_hit": majority, "binom_p_greater": bt.pvalue,
                     "logloss_model": -np.mean(up * np.log(pp + eps) + (~up) * np.log(1 - pp + eps)),
                     "logloss_const": -np.mean(up * np.log(bp) + (~up) * np.log(1 - bp))})
    t = pd.DataFrame(rows)
    d = Path(cfg.results_dir) / split / "tables"
    d.mkdir(parents=True, exist_ok=True)
    t.to_csv(d / "return_predictability_control.csv", index=False)
    print(t.round(4).to_string(index=False))
    return t


# =============================================================================
# 7. STAGES: validate (tune) and test (frozen)
# =============================================================================


def stage_validate(cfg: Config, assets=None, use_rnn=True) -> None:
    rets = load_returns(cfg, assets)
    out = Path(cfg.results_dir) / "val"
    out.mkdir(parents=True, exist_ok=True)
    years = cfg.val_years

    def mean_val_nll(factory):
        """Pooled mean NLL over all validation days and assets (one number per setting)."""
        tot, n = 0.0, 0
        for a in rets.columns:
            fc, _, _ = walk_forward(factory, rets[a], years, cfg)
            m = rets[a].index.year.isin(years) & np.isfinite(fc.values)
            tot += gaussian_nll(rets[a].values[m], fc.values[m]).sum()
            n += int(m.sum())
        return tot / n

    # (1) HAR ridge penalty: ONE value for all assets (fewer choices = less overfitting)
    grid = []
    for lam in cfg.har_lambda_grid:
        v = mean_val_nll(lambda lam=lam: HARNLL(lam, cfg.eps_rv))
        grid.append({"model": "HAR", "setting": f"lambda={lam}", "val_nll": v})
        log(f"HAR lambda={lam}: val NLL {v:.5f}")
    har_lam = min(cfg.har_lambda_grid,
                  key=lambda l: next(g["val_nll"] for g in grid if g["setting"] == f"lambda={l}"))

    # (2) RNN configuration (hidden units, sequence length)
    rnn_choice = None
    if use_rnn and HAVE_TORCH:
        best = np.inf
        for hidden, L in cfg.rnn_grid:
            v = mean_val_nll(lambda h=hidden, L=L: RNNVol(cfg, h, L))
            grid.append({"model": "RNN", "setting": f"hidden={hidden},seq_len={L}", "val_nll": v})
            log(f"RNN hidden={hidden} L={L}: val NLL {v:.5f}")
            if v < best:
                best, rnn_choice = v, {"hidden": hidden, "seq_len": L}
    elif use_rnn:
        log("PyTorch not installed - LSTM skipped (pip install torch)")
    pd.DataFrame(grid).to_csv(out / "tuning_grid.csv", index=False)

    tuned = {"har_lambda": har_lam, "rnn": rnn_choice, "rnn_cell": cfg.rnn_cell,
             "selected_on": f"validation years {years[0]}-{years[-1]}",
             "assets": list(rets.columns), "config_hash": cfg.hash(),
             "created": datetime.now().isoformat(timespec="seconds")}
    (Path(cfg.results_dir) / "tuned.json").write_text(json.dumps(tuned, indent=2))
    log(f"selected: HAR lambda={har_lam}, RNN={rnn_choice} -> results/tuned.json")

    # (3) full validation run with the selected settings, evaluated like the test
    models = build_models(cfg, tuned, use_rnn)
    run_split(cfg, "val", models, rets)
    evaluate_split(cfg, "val", load_returns(cfg))
    return_control(cfg, "val", rets)


def stage_test(cfg: Config, assets=None, use_rnn=True, confirm=False, force=False) -> None:
    if not confirm:
        sys.exit("The test period is reserved. Re-run with --confirm-test once validation "
                 "is finished and every setting is frozen.")
    tp = Path(cfg.results_dir) / "tuned.json"
    if not tp.exists():
        sys.exit("results/tuned.json missing - run the validate stage first")
    tuned = json.loads(tp.read_text())
    if tuned["config_hash"] != cfg.hash() and not force:
        sys.exit("Config changed since validation (hash mismatch). Re-validate, or use --force "
                 "and report this in the paper.")
    log_path = Path(cfg.results_dir) / "TEST_RUN_LOG.json"
    runs = json.loads(log_path.read_text()) if log_path.exists() else []
    real_runs = [x for x in runs if not x.get("synthetic")]
    if real_runs and not is_synthetic(cfg):
        log(f"WARNING: the test stage has already run {len(real_runs)} time(s) on real data. "
            f"Report every run; a re-run after looking at test results is exploratory.")
    runs.append({"time": datetime.now().isoformat(timespec="seconds"), "config_hash": cfg.hash(),
                 "tuned": tuned, "assets": assets or list(cfg.tickers), "use_rnn": use_rnn,
                 "synthetic": is_synthetic(cfg)})
    log_path.write_text(json.dumps(runs, indent=2))

    rets = load_returns(cfg, assets)
    models = build_models(cfg, tuned, use_rnn)
    run_split(cfg, "test", models, rets)
    evaluate_split(cfg, "test", load_returns(cfg))
    return_control(cfg, "test", rets)


# =============================================================================
# 8. SELFTEST: verify the machinery on simulated data BEFORE touching real data
# =============================================================================


def stage_selftest(cfg: Config, with_rnn: bool = False) -> None:
    rng = np.random.default_rng(0)
    ok_all = True

    def check(name, cond, detail=""):
        nonlocal ok_all
        ok_all &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")

    print("1) GJR filter (lfilter) equals the explicit loop")
    r = simulate_gjr(500, 0.02, 0.05, 0.1, 0.85, rng)
    f = gjr_filter(r, 0.02, 0.05, 0.1, 0.85, 22)
    g = np.full(500, np.nan)
    g[22] = np.mean(r[:22] ** 2)
    for i in range(23, 500):
        g[i] = 0.02 + (0.05 + 0.1 * (r[i - 1] < 0)) * r[i - 1] ** 2 + 0.85 * g[i - 1]
    check("filter", np.allclose(f[22:], g[22:]))

    print("2) GJR-GARCH parameter recovery (T=8000, true w=.02 a=.04 g=.10 b=.88)")
    r = simulate_gjr(8000, 0.02, 0.04, 0.10, 0.88, rng)
    m = GJRGarch(True, 22)
    info = m.fit(r)
    est = (info["omega"], info["alpha"], info["gamma"], info["beta"])
    check("recovery", abs(est[1] - .04) < .03 and abs(est[2] - .10) < .05 and abs(est[3] - .88) < .04,
          "est=" + ", ".join(f"{v:.3f}" for v in est))

    print("3) HAR fit on GJR data beats a constant variance in sample")
    h = HARNLL(0.0, cfg.eps_rv)
    h.fit(r)
    fh = h.predict_var(r)
    okm = np.isfinite(fh)
    check("HAR < const", gaussian_nll(r[okm], fh[okm]).mean()
          < gaussian_nll(r[okm], np.full(okm.sum(), r.var())).mean())

    print("4) NO LOOK-AHEAD: perturb returns after a cutoff; forecasts up to the cutoff must not change")
    dates = pd.bdate_range("2005-01-03", periods=3000)
    r0 = pd.Series(simulate_gjr(3000, 0.02, 0.05, 0.1, 0.85, rng, df_t=6), index=dates)
    years = (2012, 2013, 2014, 2015, 2016)
    cut = int(np.searchsorted(dates, pd.Timestamp("2014-06-16")))
    r1 = r0.copy()
    r1.iloc[cut:] = rng.permutation(r1.iloc[cut:].values) * 3.0     # change ALL future data
    tcfg = Config(test_end=str(dates[-1].date()))
    facs = build_models(tcfg, {"har_lambda": 1e-3}, use_rnn=False)
    if with_rnn and HAVE_TORCH:
        small = Config(test_end=str(dates[-1].date()), rnn_seeds=(0,), rnn_max_epochs=3)
        facs["LSTM"] = lambda: RNNVol(small, 8, 22)
    for name, fac in facs.items():
        a, _, _ = walk_forward(fac, r0, years, tcfg)
        b, _, _ = walk_forward(fac, r1, years, tcfg)
        same = np.allclose(a.values[:cut], b.values[:cut], equal_nan=True, rtol=1e-12, atol=1e-12)
        changed = not np.allclose(a.values[cut + 1:], b.values[cut + 1:], equal_nan=True)
        check(f"{name}: past unchanged & future responds", same and changed)
        # target day 'cut' itself is forecast at close cut-1 -> must also be unchanged
        check(f"{name}: forecast for the cutoff day uses only earlier returns",
              np.isclose(a.values[cut], b.values[cut]) or np.isnan(a.values[cut]))

    print("5) Backtest timing: weight for day t comes from f[t]; P&L uses R[t]")
    rr = pd.Series([1.0, -2.0, 0.5, 3.0], index=dates[:4])
    ff = pd.Series([1.0, 4.0, 1.0, 0.25], index=dates[:4])
    net, w, to = vol_target_backtest(rr, ff, 1.0, Config(cost_bps=0.0, leverage_cap=10))
    check("weights", np.allclose(w.values, [1, 0.5, 1, 2]))
    check("pnl", np.allclose(net.values, w.values * np.expm1(rr.values / 100)))

    print("6) Statistical tests on known cases")
    hits = np.zeros(1000)
    hits[::100] = 1                                   # exactly 1% exceedances, evenly spread
    check("Kupiec LR = 0 at the nominal rate", kupiec_pof(hits, 0.01)[0] < 1e-9)
    clustered = np.zeros(1000)
    clustered[500:510] = 1
    check("Christoffersen rejects clustered exceedances", christoffersen_ind(clustered)[1] < 0.01)
    d = rng.standard_normal(2000)
    check("DM: no rejection for zero-mean noise (usually)", dm_test(d)[1] > 0.01)

    print("\nALL TESTS PASSED" if ok_all else "\nSOME TESTS FAILED - do not proceed")
    if not ok_all:
        sys.exit(1)


# =============================================================================
# CLI
# =============================================================================


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["selftest", "data", "audit", "validate", "test", "report"])
    p.add_argument("--assets", nargs="+", default=None)
    p.add_argument("--no-rnn", action="store_true")
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--confirm-test", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--with-rnn", action="store_true", help="selftest: include a tiny LSTM leak test")
    a = p.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    cfg = CFG
    if a.stage == "selftest":
        stage_selftest(cfg, a.with_rnn)
    elif a.stage == "data":
        stage_data(cfg, a.refresh, a.synthetic)
    elif a.stage == "audit":
        stage_audit(cfg)
    elif a.stage == "validate":
        stage_validate(cfg, a.assets, not a.no_rnn)
    elif a.stage == "test":
        stage_test(cfg, a.assets, not a.no_rnn, a.confirm_test, a.force)
    elif a.stage == "report":
        evaluate_split(cfg, a.split, load_returns(cfg))


if __name__ == "__main__":
    main()
