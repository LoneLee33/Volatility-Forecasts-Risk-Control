# Better Volatility Forecasts Buy Risk Control, Not Returns

ML4TS final project by **Lun Li** (University of Pennsylvania, December 2026).

Do daily volatility models that forecast more accurately also produce better volatility-targeted
portfolios after transaction costs? Seven one-day-ahead variance models (HV20, HV60, EWMA, GARCH,
GJR-GARCH, log-HAR, LSTM) are compared on five ETFs (SPY, QQQ, TLT, GLD, EFA) with an expanding-window
walk-forward design: training 2005–2014, validation 2015–2019, and one frozen test run on
January 2020 – October 2026.

**Main finding:** accuracy gains are strongly rank-correlated with better tracking of a volatility
target (ρ = 0.79), but not with after-cost Sharpe gains (ρ = −0.09). A Monte Carlo study shows that even
a perfect volatility forecast gains essentially no Sharpe over EWMA.

- Paper draft: [`paper/main.pdf`](paper/main.pdf)
- Video script: [`paper/video_script.md`](paper/video_script.md)

## Repository layout

| Path | Contents |
|---|---|
| `vol_project.py` | Main pipeline (frozen): self-test, data, audit, validation, test |
| `vol_extensions.py` | Secondary analyses run after the test: regime-conditional accuracy, Monte Carlo oracle/power study |
| `companion.ipynb` | Read-only notebook for viewing results and making figures |
| `paper/` | LaTeX source, figures, tables and PDF of the paper; `make_paper_assets.py` regenerates every table, figure and quoted number from `results/` |
| `results/` | Snapshot of the summary tables and run logs behind the paper (no price or return series) |

## Reproduce

```
pip install numpy pandas scipy scikit-learn matplotlib yfinance torch tabulate

python vol_project.py selftest --with-rnn   # unit + no-look-ahead tests on simulated data
python vol_project.py data                  # download and freeze the Yahoo Finance snapshot
python vol_project.py audit                 # data-quality audit, common calendar, returns
python vol_project.py validate              # 2015-2019 walk-forward; tunes HAR and LSTM (30-60 min on CPU)
python vol_project.py test --confirm-test   # one frozen run on 2020-01 .. 2026-10

python vol_extensions.py selftest
python vol_extensions.py regimes --split val
python vol_extensions.py regimes --split test
python vol_extensions.py montecarlo          # 500 simulated paths per asset

python paper/make_paper_assets.py paper      # rebuild paper figures, tables and numbers.tex
```

The pipeline writes full outputs to `results/` and `data/`. Safeguards: every forecast for day *t* uses
returns up to *t−1* only (checked by perturbing future data in the self-test); the test stage refuses
to run unless the configuration matches the validated one, and every test run is logged to
`results/TEST_RUN_LOG.json`.

## Data

Prices come from Yahoo Finance via `yfinance` and are **not redistributed** here. The `data` stage
downloads them. Yahoo revises adjusted prices over time, so a new download can differ slightly from the
snapshot used in the paper (downloaded 2026-11-26 UTC).

## AI assistance

Claude (Anthropic) proposed the initial project design and assisted with coding, testing, debugging,
visualizations and drafting the paper; ChatGPT (OpenAI) was used to brainstorm extensions. See the
AI-use disclosure in the paper.
