# Project 1 : Next-Day Stock Trend Classifier

Predicts whether a stock's closing price will go **UP** or **DOWN** the next trading day using classic technical indicators and a Random Forest classifier.

## Pipeline

1. Download OHLCV data using `yfinance`
2. Engineer technical features:
   - SMA
   - EMA
   - RSI
   - MACD
   - Bollinger Bands
   - Volume Z-score
3. Create the target label:
   - `1` if the next day's close is higher than today's close
   - `0` otherwise
4. Perform a time-based train/test split with **no shuffling** to avoid lookahead leakage
5. Train a `RandomForestClassifier`
6. Evaluate the model and plot feature importance
7. Run a simple backtest:
   - Go **long** when the model predicts UP
   - Stay **flat** when the model predicts DOWN

## Usage

Install the dependencies:

```bash
pip install -r requirements.txt