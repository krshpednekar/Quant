# LSTM Price Forecasting & Walk-Forward Backtesting

An end-to-end **deep learning quantitative trading pipeline** that uses a PyTorch LSTM to forecast next-day stock returns and evaluates the resulting trading strategy using a realistic walk-forward backtest.

The project combines **technical feature engineering, sequence modeling, expanding-window validation, volatility-adjusted position sizing, transaction costs, and risk-adjusted performance metrics** into a single research pipeline.

> **Note:** This project is intended for quantitative research and educational purposes. It is not financial advice and should not be used as-is for live trading.

---

## Overview

Traditional machine-learning experiments often use a single train/test split. For financial time series, this can provide an unrealistic picture of performance because market data is sequential and future information must never influence the past.

This project addresses that problem using **walk-forward validation**.

The model:

1. Downloads historical OHLCV data using `yfinance`
2. Engineers multiple market features
3. Creates sequential lookback windows
4. Trains an LSTM to predict the next trading day's return
5. Periodically retrains using an expanding historical dataset
6. Generates predictions only for unseen future observations
7. Converts predictions into volatility-adjusted trading positions
8. Applies transaction costs
9. Compares strategy performance against buy-and-hold
10. Calculates Sharpe, Sortino, maximum drawdown, and Calmar ratios

The core pipeline follows:

```text
Historical OHLCV Data
        │
        ▼
Feature Engineering
        │
        ├── Returns
        ├── RSI
        ├── MACD
        ├── Volatility
        └── Volume Z-Score
        │
        ▼
Standardization
        │
        ▼
Sequence Generation
        │
        ▼
      LSTM
        │
        ▼
Next-Day Return Prediction
        │
        ▼
Volatility-Adjusted Signal
        │
        ▼
Transaction Costs
        │
        ▼
Walk-Forward Backtest
        │
        ├── Sharpe
        ├── Sortino
        ├── Max Drawdown
        └── Calmar
```

---

## Features

The model uses a multivariate feature set rather than relying only on historical prices.

### 1. Daily Return

```text
ret = Close[t] / Close[t-1] - 1
```

Measures the percentage change in closing price from one trading day to the next.

### 2. RSI

A 14-period Relative Strength Index is calculated and normalized to approximately `[0, 1]`.

```text
RSI / 100
```

### 3. MACD

The project calculates the difference between 12-period and 26-period exponential moving averages and normalizes it by the closing price.

```text
MACD = EMA(12) - EMA(26)
normalized MACD = MACD / Close
```

### 4. Short-Term Volatility

10-day rolling standard deviation of daily returns.

```text
volatility_10
```

### 5. Medium-Term Volatility

30-day rolling standard deviation of daily returns.

```text
volatility_30
```

### 6. Volume Z-Score

Volume is standardized relative to its recent 20-day history.

```text
volume_z =
    (Volume - rolling_mean(20))
    / rolling_std(20)
```

The feature set used by the model is:

```python
FEATURE_COLS = [
    "ret",
    "rsi_14",
    "macd",
    "volatility_10",
    "volatility_30",
    "volume_z"
]
```

The prediction target is the **next-day return**.

---

## Model Architecture

The forecasting model is an LSTM implemented using PyTorch.

```text
Input Sequence
     │
     ▼
 LSTM Layer 1
     │
     ▼
 LSTM Layer 2
     │
     ▼
 Last Hidden State
     │
     ▼
 Linear Layer
     │
     ▼
 ReLU
     │
     ▼
 Dropout
     │
     ▼
 Linear Layer
     │
     ▼
Predicted Next-Day Return
```

### Default Architecture

| Parameter | Value |
|---|---:|
| Input features | 6 |
| Hidden size | 64 |
| LSTM layers | 2 |
| Dropout | 0.2 |
| Dense layer | 32 |
| Optimizer | Adam |
| Learning rate | `1e-3` |
| Weight decay | `1e-5` |
| Loss | MSE |
| Gradient clipping | `1.0` |
| Default epochs | 15 |
| Default lookback | 20 trading days |

The LSTM receives a sequence of historical observations and predicts the return of the following trading day.

---

## Why Walk-Forward Validation?

Financial markets are time-dependent, so randomly splitting observations into training and testing sets can introduce unrealistic assumptions.

Instead, this project uses an **expanding-window walk-forward approach**.

For example:

```text
Initial Training
──────────────────────────────►
                              │ Predict
                              ▼
──────────────────────────────┼──────
                              │

Expanded Training
────────────────────────────────────►
                                    │ Predict
                                    ▼
────────────────────────────────────┼──────
```

The model is periodically retrained using all historical data available up to that point.

Future observations are never included in the training dataset.

The default configuration retrains approximately every **126 trading days (~6 months)**.

---

## Walk-Forward Process

For every walk-forward block:

### Step 1 — Select historical training data

```python
train_X_raw = X_all[:start]
train_y = y_all[:start]
```

Only data available before the prediction period is used.

### Step 2 — Fit the scaler

The `StandardScaler` is fitted exclusively on the training data.

```python
scaler.fit(train_X_raw)
```

This prevents future observations from influencing feature normalization.

### Step 3 — Transform training data

```python
train_X = scaler.transform(train_X_raw)
```

### Step 4 — Create sequences

The LSTM receives a fixed-length historical window.

With the default:

```text
lookback = 20
```

each prediction uses the previous 20 trading days of features.

### Step 5 — Train a new LSTM

The model is trained on the historical data available at that point.

### Step 6 — Predict the future block

The trained model predicts observations in the next walk-forward block.

### Step 7 — Expand the training window

The newly observed period becomes part of the historical dataset for the next training cycle.

---

## Trading Signal

The raw LSTM prediction is converted into a bounded trading position.

The model prediction is normalized by recent volatility:

```python
raw_signal = tanh(predicted_return / volatility)
```

This produces a bounded signal between approximately:

```text
-1 ───────── 0 ───────── +1
Short                  Long
```

The position is then explicitly clipped:

```python
position = raw_signal.clip(-1, 1)
```

### Interpretation

```text
+1  → Full long exposure
 0  → No directional exposure
-1  → Full short exposure
```

Because the prediction is scaled by volatility, the strategy attempts to avoid treating the same predicted return equally across very different volatility regimes.

---

## Backtesting

The backtest uses the model's previous position to calculate the current day's strategy return.

```python
strategy_ret = position.shift(1) * ret
```

Using the shifted position avoids assuming that the strategy can trade using information from the same return it is trying to capture.

### Transaction Costs

Transaction costs are modeled using turnover:

```python
turnover = position.diff().abs()
```

The default transaction cost is:

```text
5 basis points
```

or:

```text
0.05%
```

The cost is deducted according to the amount by which the portfolio position changes.

```text
Strategy Return
      │
      ├── Position × Market Return
      │
      └── Transaction Costs
              │
              ▼
       Net Strategy Return
```

---

## Performance Metrics

The project reports several standard quantitative strategy metrics.

### Total Return

Compares the final strategy equity with the initial equity.

```text
Total Return = Final Equity - 1
```

### Sharpe Ratio

Measures risk-adjusted return relative to return volatility.

```text
Sharpe =
sqrt(252) × mean(return) / std(return)
```

### Sortino Ratio

Similar to Sharpe, but focuses on downside volatility.

```text
Sortino =
sqrt(252) × mean(return) / downside_std
```

### Maximum Drawdown

Measures the largest decline from a previous equity peak.

```text
Drawdown =
Equity / Running Maximum Equity - 1
```

### Calmar Ratio

Compares annualized return with maximum drawdown.

```text
Calmar =
Annualized Return / Maximum Drawdown
```

The program also calculates a **buy-and-hold benchmark** for comparison.

---

## Requirements

Python 3.11+ is recommended.

Install the dependencies:

```bash
pip install -r requirements.txt
```

The main libraries used by the project are:

```text
numpy
pandas
yfinance
matplotlib
torch
scikit-learn
```

---

## Usage

Run the default configuration:

```bash
python main.py
```

This uses:

```text
Ticker:       QQQ
Start:        2012-01-01
End:          2025-01-01
Lookback:     20 days
Retraining:   126 days
Minimum train: 500 observations
Epochs:       15
```

The program also supports command-line configuration.

### Custom ticker

```bash
python main.py --ticker SPY
```

### Custom date range

```bash
python main.py \
    --ticker QQQ \
    --start 2015-01-01 \
    --end 2025-01-01
```

### Change lookback window

```bash
python main.py --lookback 30
```

### Change retraining frequency

```bash
python main.py --retrain_every 63
```

### Change minimum training size

```bash
python main.py --min_train 750
```

### Change number of epochs

```bash
python main.py --epochs 25
```

### Example full command

```bash
python main.py \
    --ticker QQQ \
    --start 2012-01-01 \
    --end 2025-01-01 \
    --lookback 20 \
    --retrain_every 126 \
    --min_train 500 \
    --epochs 15
```

---

## Output

After the walk-forward process finishes, the program reports:

```text
=== Walk-forward out-of-sample backtest results ===
Total return (strategy) : ...
Total return (buy&hold) : ...
Sharpe ratio            : ...
Sortino ratio           : ...
Max drawdown            : ...
Calmar ratio            : ...
```

It also generates:

```text
lstm_walkforward_results.png
```

The visualization contains two charts.

### Equity Curve

Compares:

```text
LSTM Strategy
vs.
Buy & Hold
```

### Position Exposure

Shows the model's position over time:

```text
+1 → Full Long
 0 → Neutral
-1 → Full Short
```

---

## Project Structure

```text
lstm-price-forecast/
│
├── main.py
├── requirements.txt
├── README.md
│
└── lstm_walkforward_results.png
```

---

## Data Pipeline

The complete data flow is:

```text
Yahoo Finance
     │
     ▼
Historical OHLCV
     │
     ▼
Feature Engineering
     │
     ▼
Remove NaN observations
     │
     ▼
Walk-Forward Training
     │
     ├── Fit StandardScaler
     ├── Create sequences
     ├── Train LSTM
     └── Predict unseen block
     │
     ▼
Predicted Returns
     │
     ▼
Volatility Normalization
     │
     ▼
Position Sizing
     │
     ▼
Transaction Costs
     │
     ▼
Equity Curve
     │
     ▼
Performance Metrics
```

---

## Reproducibility

The project sets the PyTorch random seed:

```python
torch.manual_seed(42)
```

This improves reproducibility of model initialization and training behavior.

However, complete bit-for-bit reproducibility can still depend on the hardware, PyTorch version, and execution environment.

---

## Important Backtesting Considerations

Although the project is designed to provide a more realistic evaluation than a simple train/test split, it is still a research backtest.

Several real-world factors are not modeled in full detail, including:

- Bid-ask spreads
- Market impact
- Slippage beyond the fixed transaction cost
- Borrowing costs for short positions
- Short-sale constraints
- Liquidity constraints
- Taxes
- Broker execution behavior
- Corporate actions beyond the downloaded data handling
- Hyperparameter selection bias

Therefore, strong historical performance should **not** be interpreted as evidence of guaranteed future profitability.

---

## Potential Improvements

The current implementation provides a strong foundation for further quantitative research.

Possible extensions include:

### Model Improvements

- GRU comparison
- Transformer-based time-series model
- Temporal Convolutional Networks
- Bidirectional vs unidirectional architecture experiments
- Attention mechanisms
- Ensemble forecasting

### Feature Engineering

Additional features could include:

- ATR
- Bollinger Bands
- Stochastic Oscillator
- ADX
- Momentum
- Multi-timeframe returns
- Market breadth
- VIX
- Sector-relative strength
- Cross-asset features

### Backtesting

The backtest could be extended with:

- Slippage models
- Bid/ask spread modeling
- Position limits
- Portfolio-level risk constraints
- Volatility targeting
- Stop-loss / take-profit rules
- Dynamic transaction costs
- Portfolio optimization

### Model Evaluation

Additional evaluation could include:

- MAE
- RMSE
- Directional accuracy
- Hit rate
- Prediction-return correlation
- Information coefficient
- Profit factor
- Turnover
- Exposure
- Long/short attribution

---

## Research Philosophy

The main objective of this project is not simply to maximize prediction accuracy.

For financial forecasting, a model can have reasonable predictive accuracy while producing an unprofitable trading strategy.

Therefore, the project focuses on the complete chain:

```text
Prediction
    ↓
Signal
    ↓
Position
    ↓
Transaction Costs
    ↓
Portfolio Returns
    ↓
Risk-Adjusted Performance
```

This makes the project more representative of an actual quantitative research workflow.

---

## Disclaimer

This project is for **educational and quantitative research purposes only**.

Historical backtest performance does not guarantee future results. Machine-learning models can overfit historical market behavior, and real-world trading involves risks that may not be captured by this backtest.

Do not use the generated signals as financial advice or as a standalone system for live trading.

---
