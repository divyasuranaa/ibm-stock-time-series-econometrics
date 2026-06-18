# Methodology

## Problem 1 - Descriptive Analysis

Daily IBM log returns are computed as:

```text
r_t = log(P_t) - log(P_{t-1})
```

The analysis checks stationarity, normality, white noise behaviour, and volatility clustering using ADF, KPSS, Jarque-Bera, Ljung-Box, ARCH-LM, ACF and PACF methods.

## Problem 2 - Trading Strategy Evaluation

The project evaluates whether conditional mean models can generate profitable trading signals. ARMA and ARMA-GARCH strategies are compared with a moving average crossover strategy and a buy-and-hold benchmark.

Performance metrics include annualised return, annualised volatility, Sharpe ratio, cumulative return, maximum drawdown, number of trades, transaction costs, and directional accuracy.

## Problem 3 - HAR Volatility Forecasting

The HAR model forecasts IBM daily price spread:

```text
Spread_t = log(High_t) - log(Low_t)
```

The HAR model uses daily, weekly, and monthly volatility components and is compared with an AR(1) benchmark using MSPE, MAPE, QLIKE, Diebold-Mariano tests, and Mincer-Zarnowitz regressions.
