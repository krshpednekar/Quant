# Project 3 : Realized Volatility Forecasting — XGBoost vs GARCH(1,1)

Forecasts **next-day realized volatility** and benchmarks a gradient-boosted tree model against a classic **GARCH(1,1)** econometric model, a standard baseline for volatility forecasting.

## Pipeline

1. **Download OHLCV data**
   - Retrieve historical market data using `yfinance`.

2. **Calculate realized volatility**
   - Compute rolling standard deviation of log returns.
   - Use forward realized volatility as the prediction target.

3. **Engineer features**
   - Lagged volatility features
   - Calendar features
   - Return features
   - Price range features
   - Parkinson volatility estimator
   - Volume features

4. **Fit GARCH(1,1)**
   - Model log returns using the `arch` package.
   - Generate the GARCH volatility forecast as the econometric baseline.

5. **Fit XGBoost**
   - Train an `XGBRegressor` using the engineered features.
   - Generate the machine-learning volatility forecast.

6. **Compare forecasts**
   - Compare XGBoost and GARCH forecasts against actual forward realized volatility.
   - Evaluate using:
     - RMSE
     - MAE

## Models

### GARCH(1,1)

A classical econometric model that captures volatility clustering and persistence in financial returns.

### XGBoost

A gradient-boosted decision-tree model that learns nonlinear relationships between lagged volatility, returns, price ranges, volume, and other engineered features.

## Usage

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python main.py --ticker SPY --start 2015-01-01 --end 2025-01-01
```

## Example

```text
Ticker: SPY
Start: 2015-01-01
End: 2025-01-01

Target: Next-day realized volatility

Models:
- GARCH(1,1)
- XGBoost

Metrics:
- RMSE
- MAE
```

## Key Concepts

- Volatility Forecasting
- Realized Volatility
- Log Returns
- Volatility Clustering
- GARCH(1,1)
- XGBoost
- Parkinson Volatility
- Feature Engineering
- Time-Series Modeling
- RMSE
- MAE

## Disclaimer

This project is for educational and research purposes only. It is not financial advice and should not be used as the sole basis for real-world trading or investment decisions.