# Better Volatility Forecasts Improve Risk Targeting but Show No Clear After-Cost Sharpe Gain

ML4TS final project by **Lun Li** (University of Pennsylvania, December 2026).

Do daily volatility models that forecast more accurately also produce better volatility-targeted
portfolios after transaction costs? Seven one-day-ahead variance models (HV20, HV60, EWMA, GARCH,
GJR-GARCH, log-HAR, LSTM) are compared on five ETFs (SPY, QQQ, TLT, GLD, EFA) with an expanding-window
walk-forward design: training 2005–2014, validation 2015–2019, and one frozen test run on
January 2020 – October 2026.

**Main finding:** across 30 model–asset pairs (not independent, so the correlations are descriptive),
accuracy gains are strongly rank-correlated with better tracking of a volatility target (ρ = 0.79), but
not with after-cost Sharpe gains (ρ = −0.09). In this sample and in a Monte Carlo study there is no clear
after-cost Sharpe improvement, even for a perfect forecast. Power to detect a Sharpe gain is low (2–9%),
so small gains cannot be ruled out. The regime and Monte Carlo analyses were designed after the main test
and reuse its period, so they are exploratory, not an independent confirmation.

- Paper: [`paper/main.pdf`](paper/main.pdf)
- Video script: [`paper/video_script.md`](paper/video_script.md)

## Repository layout

| Path | Contents |
|---|---|
| `vol_project.py` | Main pipeline (frozen, config hash `3cf68243889f`): self-test, data, audit, validation, test |
| `vol_extensions.py` | Exploratory analyses run after the test: regime-conditional accuracy, Monte Carlo oracle/power study |
| `companion.ipynb` | Read-only notebook for viewing results and making figures |
| `paper/` | LaTeX source, figures, tables and PDF of the paper; `make_paper_assets.py` regenerates every table, figure and quoted number from `results/` |
| `results/` | Snapshot of the summary tables and run logs behind the paper (no price or return series), including `tuned.json` (the settings chosen on validation) |

## Frozen data snapshot

Prices are daily split- and dividend-adjusted closes from Yahoo Finance, downloaded once with
`yfinance` `Ticker.history(auto_adjust=True, actions=True)` and then frozen. They are **not
redistributed** here (Yahoo's terms); the `data` stage downloads them into `data/raw/`.

- Downloaded: 2026-11-26 04:49 UTC, `yfinance` 1.8.0
- Requested range: 2004-11-01 to 2026-11-01 (end exclusive); last trading day 2026-10-30
- Each file has columns `Date, Close, Dividends, Stock Splits`

| File | Rows | First date | Last date | SHA-256 |
|---|---:|---|---|---|
| `data/raw/SPY.csv` | 5,535 | 2004-11-01 | 2026-10-30 | `e57ad811f0b708456649b6bf216b2b0489a079b793c2ede204c656c07b8a2b7b` |
| `data/raw/QQQ.csv` | 5,535 | 2004-11-01 | 2026-10-30 | `ed6f627c16d420a2728ef4367df28f5a80e0535f443df1c015965a2704cd25ac` |
| `data/raw/TLT.csv` | 5,535 | 2004-11-01 | 2026-10-30 | `a8039c2135c06f90cc1092c200e7f44cdaeeff9002b37fa83a74dd74852ba77e` |
| `data/raw/GLD.csv` | 5,522 | 2004-11-18 | 2026-10-30 | `ce1f2472d237ce4f34f212b44286682f917156354274da3b61020dd1ba0b446c` |
| `data/raw/EFA.csv` | 5,535 | 2004-11-01 | 2026-10-30 | `ed3ba478ebf2aa75748d7b1d69bbe01fcc84b2146ae260bf48219063917db92a` |

After the analysis start of 2005 and calendar alignment, this gives 2,517 training, 1,258 validation and
1,717 test days per asset. Check a download against the snapshot with:

```
shasum -a 256 data/raw/*.csv        # Linux: sha256sum data/raw/*.csv
```

Yahoo revises adjusted prices when dividends are paid, so a new download will usually **not** match these
checksums exactly, and results can differ slightly in the later decimals.

## Reproduce the main table (Table 1: test-period forecast accuracy)

Run from the repository root:

```
pip install numpy pandas scipy scikit-learn matplotlib yfinance torch tabulate

python vol_project.py selftest --with-rnn   # unit + no-look-ahead tests on simulated data
python vol_project.py data                  # download and freeze the snapshot into data/raw/
shasum -a 256 data/raw/*.csv                # compare with the table above
python vol_project.py audit                 # data-quality audit, common calendar, returns
python vol_project.py test --confirm-test   # frozen 2020-01 .. 2026-10 run, using results/tuned.json
```

Table 1 is then in `results/test/tables/forecast_accuracy.csv` (columns `mean_nll` and `dm_p`) and in
`results/test/SUMMARY.md`. Compare with the paper's values in `results/test_forecast_accuracy.csv`.

- `results/tuned.json` already holds the validated settings (HAR λ = 0.01; LSTM with 32 hidden units and
  22-day input), so the `validate` stage is optional. To redo tuning, run
  `python vol_project.py validate` (30–60 min on CPU) before `test`.
- The test stage checks that the code's config hash matches `tuned.json` (`3cf68243889f`) and appends each
  run to `results/TEST_RUN_LOG.json`. It warns that the paper's single test run is already logged; a
  re-run reproduces, it does not re-test.
- The LSTM uses three fixed seeds, but PyTorch results can vary slightly across versions and hardware.

## Reproduce everything else

```
python vol_extensions.py selftest
python vol_extensions.py regimes --split val
python vol_extensions.py regimes --split test
python vol_extensions.py montecarlo          # 500 simulated paths per asset, about 5 min

python paper/make_paper_assets.py paper      # rebuild every paper figure, table and numbers.tex
```

Safeguards: every forecast for day *t* uses returns up to *t−1* only (checked by perturbing future data
in the self-test), and the test stage refuses to run unless the configuration matches the validated one.

## AI assistance

Claude (Anthropic) proposed the initial project design and assisted with coding, testing, debugging,
visualizations and drafting the paper; ChatGPT (OpenAI) was used to brainstorm extensions. See the
AI-use disclosure in the paper.
