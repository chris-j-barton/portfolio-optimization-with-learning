"""Calibrate the three portfolio models and backtest them over 1990–2024."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"

DT = 1 / 252
WINDOW_YEARS = 5
TEST_YEARS = range(1990, 2025, WINDOW_YEARS)
GAMMAS = (0.5, -1.0, -4.0)
PRIOR_SDS = (0.02, 0.05, 0.10)
KAPPAS = (0.1, 0.5, 2.0)
BASELINE = "Brennan (v0=s2/T)"


def load_data():
    index = pd.read_csv(DATA / "crsp_index_1000500_daily.csv", parse_dates=["DlyCalDt"])
    rates = pd.read_csv(DATA / "risk_free_rates.csv", parse_dates=["date"])
    if not index["INDNO"].eq(1000500).all():
        raise ValueError("Expected CRSP index 1000500.")

    returns = index.set_index("DlyCalDt")["DlyTotRet"].rename("ret")
    rf = rates.set_index("date")["rf"]
    for dates in (returns.index, rf.index):
        if dates.hasnans or not dates.is_unique:
            raise ValueError("Each input should have one observation per trading day.")

    data = pd.concat([returns, rf], axis=1).sort_index().loc["1962":"2024"]
    if not np.isfinite(data.to_numpy()).all() or (data.ret <= -1).any():
        raise ValueError("Check for missing dates, missing rates or invalid returns.")
    if len(data) != 15_858:
        raise ValueError("Expected 15,858 matched trading days from 1962 through 2024.")
    if data.rf.mean() / DT > 0.5:
        raise ValueError("Check that daily risk-free rates are expressed as decimals.")
    return data


def calibrate(train):
    log_returns = np.log1p(train.ret.to_numpy())
    years = len(train) * DT
    sigma2 = log_returns.var(ddof=1) / DT
    mu = log_returns.mean() / DT + sigma2 / 2
    r = train.rf.mean() / DT
    return {
        "train_years": years,
        "mu_hat": mu,
        "sigma2": sigma2,
        "sigma": np.sqrt(sigma2),
        "r": r,
        "sharpe": (mu - r) / np.sqrt(sigma2),
        "v0": sigma2 / years,
        "prior_sd": np.sqrt(sigma2 / years),
    }


def ou_diagnostic(returns):
    """Check whether the first two monthly autocovariances admit an OU fit."""
    n = len(returns) // 21
    monthly = np.log1p(returns[:21 * n]).reshape(n, 21).sum(axis=1)
    x = monthly - monthly.mean()
    cov1 = x[:-1] @ x[1:] / n
    cov2 = x[:-2] @ x[2:] / n
    ratio = cov2 / cov1 if cov1 else np.nan
    admissible = cov1 > 0 and 0 < ratio < 1
    implied = 21 / len(returns)  # v0 * (21 * DT) / sigma2 under the baseline prior
    return {
        "n_blocks": n,
        "rho1_hat": cov1 / x.var(),
        "rho1_se": 1 / np.sqrt(n),
        "rho1_implied_base": implied,
        "snr_implied_over_se": implied * np.sqrt(n),
        "cov2_over_cov1": ratio,
        "admissible": admissible,
        "kappa_ratio_est": -np.log(ratio) / (21 * DT) if admissible else np.nan,
        "blocks_needed_95": (1.96 / implied) ** 2,
    }


def brennan_filter(returns, mu, sigma2, v0):
    """Posterior at the start of each trading day, with a fresh prior per window."""
    t = np.arange(len(returns)) * DT
    log_change = np.r_[0, np.log1p(returns).cumsum()[:-1]]
    v = v0 * sigma2 / (sigma2 + v0 * t)
    m = (sigma2 * mu + v0 * (log_change + sigma2 * t / 2)) / (sigma2 + v0 * t)
    return m, v


def ou_filter(returns, start, mu_bar, sigma2, kappa, eta):
    """Filter from 1962, retaining only the test window and its initial state."""
    v0 = eta**2 / (2 * kappa)
    delta = np.sqrt(kappa**2 + eta**2 / sigma2)
    a, b = sigma2 * (delta - kappa), sigma2 * (delta + kappa)

    # The backward Runge–Kutta steps also need the variance at each midpoint.
    t = np.arange(2 * len(returns) + 1) * DT / 2
    ratio = (v0 - a) / (v0 + b) * np.exp(-2 * delta * t)
    v = (a + b * ratio) / (1 - ratio)

    m = np.empty(len(returns))
    estimate = mu_bar
    for j, ret in enumerate(returns):
        m[j] = estimate
        innovation = ret - estimate * DT
        estimate += kappa * (mu_bar - estimate) * DT + v[2 * j] / sigma2 * innovation
    return m[start:], v[2 * start:]


def ou_weights(m, v, mu_bar, r, sigma2, kappa, eta, gamma):
    """Solve for B and C backward from zero. A does not enter the stock weight."""
    scale = (1 - gamma) * sigma2
    g = gamma / scale
    horizon = len(m) * DT

    # With a stationary prior, v(t) and U(T - t) decrease for positive gamma.
    # Check the first singularity of the closed form before integrating.
    if gamma > 0:
        delta = kappa**2 - eta**2 * g
        d = v[0] * g - kappa
        if delta < 0:
            s = np.sqrt(-delta)
            if s * horizon >= np.arctan2(s, d):
                return None
        elif delta == 0:
            if d * horizon >= 1:
                return None
        else:
            s = np.sqrt(delta)
            if d * np.tanh(s * horizon) >= s:
                return None

    def derivatives(state, variance):
        B, C = state
        drift = kappa - g * variance
        q = variance**2 / scale
        dB = 2 * drift * B - g / 2 - 2 * q * B**2
        dC = (drift - 2 * q * B) * C - 2 * kappa * (mu_bar - r) * B
        return np.array([dB, dC])

    state = np.zeros(2)
    weights = np.empty(len(m))
    for j in reversed(range(len(m))):
        left, mid, right = v[2 * j:2 * j + 3]
        k1 = derivatives(state, right)
        k2 = derivatives(state - DT * k1 / 2, mid)
        k3 = derivatives(state - DT * k2 / 2, mid)
        k4 = derivatives(state - DT * k3, left)
        state -= DT * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        B, C = state
        weights[j] = ((1 + 2 * B * left) * (m[j] - r) + C * left) / scale
    return weights


def summarize(windows):
    rows = []
    for (gamma, name), group in windows.groupby(["gamma", "strategy"], sort=False):
        valid = group[group.status != "skipped"]
        wealth = valid.terminal_wealth.to_numpy()
        ce = np.nan
        if len(wealth):
            if gamma < 0 and (wealth == 0).any():
                ce = 0.0
            else:
                ce = np.mean(wealth**gamma) ** (1 / gamma)

        rows.append({
            "gamma": gamma,
            "strategy": name,
            "windows": len(valid),
            "skipped": len(group) - len(valid),
            "avg_weight": valid.avg_weight.mean(),
            "ce": ce,
            "ce_growth_pa": ce ** (1 / WINDOW_YEARS) - 1,
            "min_terminal_wealth": valid.terminal_wealth.min(),
        })
    return pd.DataFrame(rows)


def main():
    data = load_data()
    calibration, diagnostics, outcomes, paths = [], [], [], []

    for window, year in enumerate(TEST_YEARS, start=1):
        start = data.index.searchsorted(pd.Timestamp(year, 1, 1))
        end = data.index.searchsorted(pd.Timestamp(year + WINDOW_YEARS, 1, 1))
        train, test = data.iloc[:start], data.iloc[start:end]
        params = calibrate(train)
        calibration.append({
            "window": window, "window_years": f"{year}-{year + WINDOW_YEARS - 1}",
            "train_end": train.index[-1].date(), "train_days": len(train),
            "test_start": test.index[0].date(), "test_days": len(test), **params,
        })
        diagnostics.append({"window": window, **ou_diagnostic(train.ret.to_numpy())})

        mu, r, sigma2 = params["mu_hat"], params["r"], params["sigma2"]
        ret, rf = test.ret.to_numpy(), test.rf.to_numpy()
        remaining = np.arange(len(test), 0, -1) * DT

        priors = {BASELINE: params["v0"]}
        priors.update({f"Brennan sd={sd:.0%}": sd**2 for sd in PRIOR_SDS})
        brennan = {
            name: brennan_filter(ret, mu, sigma2, v0) for name, v0 in priors.items()
        }

        # Each filter is common to all three levels of risk aversion.
        ou_grid = {f"OU k={k}": (k, params["prior_sd"]) for k in KAPPAS}
        ou_grid.update({f"OU k=0.5 sd={sd:.0%}": (0.5, sd) for sd in PRIOR_SDS})
        history = data.ret.iloc[:end].to_numpy()
        ou = {}
        for name, (kappa, sd) in ou_grid.items():
            eta = np.sqrt(2 * kappa) * sd
            m, v = ou_filter(history, start, mu, sigma2, kappa, eta)
            ou[name] = (m, v, kappa, eta)

        for gamma in GAMMAS:
            scale = (1 - gamma) * sigma2
            weights = {"Merton": np.full(len(test), (mu - r) / scale)}
            for name, (m, v) in brennan.items():
                denominator = scale - gamma * v * remaining
                weights[name] = (m - r) / denominator if (denominator > 0).all() else None

            for name, (m, v, kappa, eta) in ou.items():
                weights[name] = ou_weights(m, v, mu, r, sigma2, kappa, eta, gamma)

            for name, w in weights.items():
                row = {"window": window, "gamma": gamma, "strategy": name}
                if w is None:
                    outcomes.append({**row, "status": "skipped"})
                    continue
                if not np.isfinite(w).all():
                    raise ArithmeticError(f"Nonfinite weights for {name}, {year}, gamma={gamma}")

                growth = 1 + rf + w * (ret - rf)
                ruined = (growth <= 0).any()
                outcomes.append({
                    **row,
                    "status": "ruin" if ruined else "ok",
                    "avg_weight": w.mean(),
                    "terminal_wealth": 0.0 if ruined else growth.prod(),
                })

            if gamma == -1 and year in (1990, 2000, 2010, 2020):
                paths.append(pd.DataFrame({
                    "window": window, "date": test.index, "gamma": gamma,
                    "merton_weight": weights["Merton"], "brennan_weight": weights[BASELINE],
                    "filtered_drift": brennan[BASELINE][0],
                }))

    windows = pd.DataFrame(outcomes)
    performance = summarize(windows)
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(calibration).to_csv(RESULTS / "calibration.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(RESULTS / "ou_identification.csv", index=False)
    windows.to_csv(RESULTS / "by_window.csv", index=False)
    performance.to_csv(RESULTS / "performance.csv", index=False)
    # Only the plotting copy is rounded. All performance statistics use full precision.
    plot_data = pd.concat(paths).round({"merton_weight": 3, "brennan_weight": 3, "filtered_drift": 4})
    plot_data.to_csv(RESULTS / "weight_paths.csv", index=False)
    print(performance.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
