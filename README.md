# Optimal Portfolio Selection under Dynamic Learning

**Chris Barton** · Princeton University · ORFE Junior Independent Work (ORF 375) · Fall 2026

**[Read the paper (PDF)](ORF375_final_paper.pdf)** · [Backtest](src/backtest.py) · [Results by window](results/by_window.csv) · [LaTeX source](main.tex)

**Does learning about expected returns improve portfolio performance?** I tested three portfolio strategies on a U.S. stock index over seven non-overlapping five-year periods from 1990 to 2024. The choice of period mattered more than the choice of model.

Consider an investor with relative risk aversion of 2. In 2000–04, Merton’s strategy borrowed 63¢ per dollar of wealth to invest $1.63 in stocks. Brennan’s strategy adjusted to daily returns and borrowed 28¢ on average. **Each dollar invested ended up worth 69¢ under Merton and 71¢ under Brennan.**

[![Stock exposure from 2000 to 2004. Merton held 1.63 times wealth in stocks. Brennan fell from 1.53 to 1.05 in October 2002 and ended at 1.24.](figures/learning-2000-04.png)](figures/fig5_weight_path.pdf)

## Three ways to model expected returns

I use stochastic control to find the stock allocation that maximizes expected utility of terminal wealth. I solve the Hamilton–Jacobi–Bellman equation under three assumptions about the stock’s expected return, or *drift*.

- **Merton** treats the initial estimate as exact and keeps the stock weight constant.
- **Brennan** uses a Kalman filter to learn a fixed but unknown drift and adjusts the portfolio for estimation risk.
- **Ornstein–Uhlenbeck (OU)** tracks a hidden drift that changes over time and reverts toward a long-run mean.

## What the backtest shows

Before each window, I fit the models using only earlier data, beginning in 1962. Portfolios rebalance daily without trading costs and can borrow at the risk-free rate.

**Annualized certainty-equivalent growth** is the guaranteed annual return the investor would accept in place of the uncertain five-year outcomes. The table uses the same risk preference as the chart (γ = −1).

| Test windows | Merton | Brennan | OU |
| --- | ---: | ---: | ---: |
| All seven, 1990–2024 | 7.43% | 7.47% | 7.35% |
| Excluding 1995–99 | 5.28% | 5.16% | 5.14% |

**Excluding 1995–99 reverses the ranking of Brennan and Merton.** The table uses Brennan’s baseline prior and an OU mean-reversion speed of 0.5 per year. The [calibration tests](results/ou_identification.csv) could not identify that speed reliably. Across three speeds and [three levels of risk aversion](results/performance.csv), mean reversion offered no consistent advantage.

## Reproduce the results

**Figures only.** With Python 3.12, run these commands from the repository root to redraw the paper’s five figures from [saved results](results/). No raw data are required.

```bash
python -m pip install -r requirements.txt
python src/figures.py
```

**Full backtest.** The raw data are excluded from the repository. Obtain both daily series through Wharton Research Data Services (WRDS) and save the CSVs in `data/`. Use matching trading dates from 1962 through 2024 and simple returns in decimals.

| Local file | Series | Required columns |
| --- | --- | --- |
| `crsp_index_1000500_daily.csv` | CRSP value-weighted total return for the S&P 500 universe, index 1000500 | `INDNO`, `DlyCalDt`, `DlyTotRet` |
| `risk_free_rates.csv` | Fama–French daily risk-free rate | `date`, `rf` |

```bash
python src/backtest.py
python src/figures.py
```

The backtest writes [calibration estimates](results/calibration.csv) and outcomes to `results/`. The [plotting script](src/figures.py) writes PDFs and PNGs to [figures/](figures/).