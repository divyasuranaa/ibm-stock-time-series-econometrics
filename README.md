# IBM Stock Time-Series Econometrics Analysis

## Project Overview

This project analyses IBM stock behaviour using time-series econometric methods in MATLAB. It examines daily IBM stock data from 2010 to 2024 and focuses on return stationarity, distributional properties, volatility clustering, trading strategy performance, and volatility forecasting.

The project has three parts:

1. Descriptive analysis of IBM daily log returns
2. Performance evaluation of ARMA, ARMA-GARCH, moving average, and buy-and-hold trading strategies
3. HAR model forecasting of IBM daily price spread

## Business Problem

Daily stock returns can look random, but volatility may still be predictable. This project investigates whether IBM returns contain exploitable patterns for trading and whether volatility can be forecasted using econometric models.

Key questions:

- Are IBM log returns stationary?
- Do IBM returns follow a normal distribution?
- Is there evidence of volatility clustering?
- Can ARMA or ARMA-GARCH models generate profitable trading signals?
- Does a HAR model improve volatility forecasting compared with AR(1)?

## Tools Used

- MATLAB
- Time-Series Econometrics
- ARMA Models
- GARCH Models
- HAR Model
- Moving Average Trading Strategy
- Diebold-Mariano Test
- Mincer-Zarnowitz Regression
- Financial Data Analysis

## Dataset

The project uses IBM daily price data from 2010 to 2024, including closing price, high price, low price, and daily log returns.

The raw Bloomberg dataset is not included in the public repository because of data licensing restrictions. A small sample file is included in `data/sample_data.csv` to show the expected data format. To reproduce the full analysis, place the full raw file as:

```text
data/raw/ibm_bloomberg_csv.csv
```

Expected columns:

```text
Date, PX_LAST, PX_BID, PX_LOW, PX_HIGH, PX_OPEN, PX_VOLUME
```

## Methodology

### 1. Descriptive Analysis

IBM daily log returns were analysed using summary statistics, ADF test, KPSS test, Jarque-Bera test, Ljung-Box test, ARCH-LM test, ACF and PACF analysis.

### 2. Trading Strategy Evaluation

The project compares ARMA, ARMA-GARCH, MA(5,20), and buy-and-hold strategies. Performance is evaluated using annualised return, volatility, Sharpe ratio, cumulative return, maximum drawdown, transaction costs, and directional accuracy.

### 3. HAR Volatility Forecasting

A Heterogeneous Autoregressive model is used to forecast IBM daily price spread. It is compared with an AR(1) benchmark using MSPE, MAPE, QLIKE, Diebold-Mariano testing, and Mincer-Zarnowitz regression.

## Key Findings

- IBM log returns are stationary, while price levels are non-stationary.
- Returns are non-normal, left-skewed, and fat-tailed.
- Strong volatility clustering is present in IBM returns.
- ARMA and ARMA-GARCH trading strategies did not outperform the MA(5,20) or buy-and-hold benchmarks after transaction costs.
- The HAR model outperformed AR(1) in volatility forecasting, especially under MSPE.
- IBM daily return direction was difficult to predict, but volatility showed stronger persistence and forecastability.

## Repository Structure

```text
ibm-stock-time-series-econometrics/
│
├── README.md
├── LICENSE
├── .gitignore
├── data/
│   ├── README.md
│   ├── sample_data.csv
│   └── raw/
├── src/
├── outputs/
│   ├── figures/
│   └── tables/
├── report/
└── docs/
```

## How to Run

1. Open MATLAB.
2. Place the full IBM raw data file in `data/raw/ibm_bloomberg_csv.csv`.
3. Add the `src/` folder to the MATLAB path.
4. Run the scripts in this order:

```matlab
problem1_descriptive_analysis
problem2_trading_strategies
problem3_har_forecasting
```

5. Output tables and figures will be saved automatically in the `outputs/` folder.

## Project Relevance

This project is relevant for quantitative finance, risk analytics, financial modelling, investment research, data analytics, trading strategy research, and portfolio risk management roles.

## Author

Divya Surana  
MSc Quantitative Finance  
University of Manchester
