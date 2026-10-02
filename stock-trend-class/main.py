import argparse
import warnings 

import numpy as np
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt 
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

warnings.filterwarnings("ignore")

#-------------------------------------------
#  Technical Indicator Functions
#-------------------------------------------

def rsi(series: pd.Series, period: int = 14) -> pd.Series:
  delta = series.diff()
  gain = delta.clip(lower=0).rolling(period).mean()
  loss = -delta.clip(upper=0).rolling(period).mean()
  rs = gain/(loss + 1e-9)
  return 100 - (100/(1+rs))

def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
  ema_fast = series.ewm(span = fast, adjust=False).mean()
  ema_slow = series.ewm(span=slow, adjust=False).mean()
  macd_line = ema_fast - ema_slow
  signal_line = macd_line.ewm(span=signal, adjust=False).mean()
  return macd_line, signal_line

def build_features(df: pd.DataFrame) -> pd.DataFrame:
  out = df.copy()
  out["ret_1d"] = out["Close"].pct_change()
  out["sma_10"] = out["Close"].rolling(10).mean()
  out["sma_50"] = out["Close"].rolling(50).mean()
  out["ema_10"] = out["Close"].ewm(span=10, adjust=False).mean()
  out["sma_ratio"] = out["sma_10"] / out["sma_50"]
  out["rsi_14"] = rsi(out["Close"], 14)
  macd_line, signal_line = macd(out["Close"])
  out["macd"] = macd_line
  out["macd_signal"] = signal_line
  out["macd_hist"] = macd_line = signal_line
  out["bb_mid"] = out["Close"].rolling(20).mean()
  out["bb_std"] = out["Close"].rolling(20).std()
  out["bb_pct"] = (out["Close"] - out["bb_mid"])/(2*out["bb_std"]+1e-9)
  out["vol_z"] = (out["Volume"] - out["Volume"].rolling(20).mean()) / (out["Volume"].rolling(20).std()+ 1e-9)
  out["volatility_10"] = out["ret_1d"].rolling(20).std()

  out["target"] = (out["Close"].shift(-1) > out["Close"]).astype(int)

  out = out.dropna()
  return out 

FEATURE_COLS = [
  "ret_1d", "sma_ratio", "rsi_14", "macd", "macd_signal", "macd_hist",
  "bb_pct", "vol_z", "volatility_10",
]

#-------------------------------------------
# Backtest
#-------------------------------------------
def backtest(df: pd.DataFrame, preds: np.ndarray, test_idx) -> pd.DataFrame:
  bt = df.loc[test_idx].copy()
  bt["signal"] = preds
  bt["strategy_ret"] = bt["signal"] * bt["ret_1d"].shift(-1)
  bt["buy_hold_ret"] = bt["ret_1d"].shift(-1)
  bt = bt.dropna()
  bt["strategy_equity"] = (1 + bt["strategy_ret"]).cumprod()
  bt["buy_hold_equity"] = (1 + bt["buy_hold_ret"]).cumprod()
  return bt

def sharpe_ratio(returns: pd.Series, periods_per_year: int = 252) -> float: 
  if returns.std() == 0:
    return 0.0
  return np.sqrt(periods_per_year) * returns.mean() / returns.std()

def max_drawdown(equity: pd.Series) -> float:
    roll_max = equity.cummax()
    dd = equity/roll_max - 1
    return dd.min()


#------------------------------------------
# Main
#------------------------------------------
def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--ticker", default="AAPL")
  parser.add_argument("--start", default="2015-01-01")
  parser.add_argument("--end", default="2025-01-01")
  parser.add_argument("--test_size", type=float, default=0.2)
  args = parser.parse_args()

  print(f"Downloading {args.ticker} data...")
  raw = yf.download(args.ticker, start=args.start, end=args.end, progress=False)
  if isinstance(raw.columns, pd.MultiIndex):
    raw.columns = raw.columns.get_level_values(0)

  data = build_features(raw)
  X, y = data[FEATURE_COLS], data["target"]

  split = int(len(data) * (1 - args.test_size))
  X_train, X_test = X.iloc[:split], X.iloc[split:]
  y_train, y_test = y.iloc[:split], y.iloc[split:]
  test_idx = X_test.index

  model = RandomForestClassifier(
      n_estimators=400, max_depth=6, min_samples_leaf=20, random_state=42, n_jobs=-1,
  )
  model.fit(X_train, y_train)

  preds = model.predict(X_test)
  proba = model.predict_proba(X_test)[:, 1]

  print("\n=== CLassification performance (held-out test set) ===")
  print(f"Accuracy: {accuracy_score(y_test, preds):.4f}")
  print(classification_report(y_test, preds, target_names=["DOWN", "UP"]))
  print("Confusion matrix:\n", confusion_matrix(y_test, preds))


  importance = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values()

  bt = backtest(data, preds, test_idx)
  strat_sharpe = sharpe_ratio(bt["strategy_ret"])
  bh_sharpe = sharpe_ratio(bt["buy_hold_ret"])
  print("\n=== Backtest (test period, no transaction costs) ===")
  print(f"Strategy total return : {bt['strategy_equity'].iloc[-1] - 1:.2%}")
  print(f"Buy & Hold total return : {bt['buy_hold_equity'].iloc[-1] - 1:.2%}")
  print(f"Strategy Sharpe : {strat_sharpe:.2f}")
  print(f"Buy & Hold Sharpe : {bh_sharpe:.2f}")
  print(f"Strategy Max Drawdown : {max_drawdown(bt['strategy_equity']):.2%}")

  fig, axes = plt.subplots(2, 1, figsize=(11,9))
  axes[0].plot(bt.index, bt["strategy_equity"], label="ML Strategy")
  axes[0].plot(bt.index, bt["buy_hold_equity"], label="Buy & Hold", alpha=0.7)
  axes[0].set_title(f"{args.ticker}: ML Trend Strategy vs Buy & HOld (out-of-sample)")
  axes[0].legend()
  axes[0].grid(alpha=0.3)

  importance.plot(kind="barh",ax=axes[1], color="steelblue")
  axes[1].set_title("Random Forest Feature Importance")

  plt.tight_layout()
  plt.savefig("stock_trend_results.png", dpi=150)
  print("\nSaved chart -> stock_trend_results.png")

if __name__ == "__main__":
    main()