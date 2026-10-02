"""
Project 4 (Intermediate): Statistical Arbitrage - Kalman Filter Hedge Ratio + ML Signal Filter
----------------------------------------------------------------------------------------------
Upgrades the novice pairs-trade (Project 2) two ways:
    1. The hedge ratio is no longer static - it's estimated with a Kalman filter,
    so it adapts every day as the relationship between the two assets drifts.
    2. Instead of blindly trading every z-score threshold crossing, a
        gradient-boosted classifier is trained to predict whether a given "spread
        is stretched" event is likely to mean-revert profitably within the next N
        days, and only high-confidence signals are traded.

Pipeline:
    1. Download OHLCV for two correlated tickers
    2. Run a 1D Kalman filter to get a time-varying hedge ratio (beta_t)
    3. Build the dynamic spread and its z-score
    4. Label historical z-score extremes: did the spread revert profitably
        within 'label_horizon' days? -> binary target
    5. Train XGBoost classifier pn spread/market features to predict this
    6. Backtest: only trade when z-score is extreme AND classifier confidence
        exceeds a threshold

Usage:
    pip install -r requirements.txt
    python main.py --a GOOGL --b META --start 2015-01-01 --end 2025-01-01
"""

import argparse
import warnings
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report

warnings.filterwarnings("ignore")

#---------------------------------------------------------------------#
# 1D Kalman filter for a time-varying hedge ratio
# --------------------------------------------------------------------#
def kalman_hedge_ratio(price_a: pd.Series, price_b: pd.Series, delta: float=1e-4,
                       r_var: float=1e-3) -> pd.Series:
    """
    State: beta_t (hedge_ratio). Observation: price_a = beta_t * price_b + noise.
    Random-walk state transition -> delta controls how fast heta can drift,
    """
    n = len(price_a)
    beta = np.zeros(n)
    P = 1.0            #state covariance
    Q = delta          #process noise
    R = r_var          #observation noice
    beta_t = 0.0

    a = price_a.values
    b = price_b.values

    for t in range(n):
        #Predcit
        P = P + Q
        #Update
        x = b[t]
        y = a[t]
        S = x * P * x + R
        K = P * x / S
        beta_t = beta_t + K * (y - x * beta_t)
        P = (1 - K * x) * P
        beta[t] = beta_t

    return pd.Series(beta, index=price_a.index)

def zscore(series: pd.Series, window: int = 30) -> pd.Series:
    mu = series.rolling(window).mean()
    sigma = series.rolling(window).std()
    return (series - mu ) / (sigma + 1e-9)

def build_dataset(prices: pd.DataFrame, entry_z: float = 1.5, label_horizon: int = 5,
                  z_window: int = 30) -> pd.DataFrame:
    df = prices.copy()
    df["beta"] = kalman_hedge_ratio(df["A"], df["B"])
    df["spread"] = df["A"] - df["beta"] + df["B"]
    df["z"] = zscore(df["spread"], z_window)
    df["z_change"] = df["z"].diff()
    df["ret_A"] = df["A"].pct_change()
    df["ret_B"] = df["B"].pct_change()
    df["corr_20"] = df["ret_A"].rolling(20).corr(df["ret_B"])
    df["spread_vol"] = df["spread"].rolling(20).std()
    df["beta_change_5"] = df["beta"].diff(5)

    # Future spread Z, 'label_horizon' days ahead -> did |z| shrink toward 0
    # (i.e. did the extreme mean-revert)?
    future_z = df["z"].shift(-label_horizon)
    df["reverted"] = (df["z"].abs() > future_z.abs()).astype(int)

    df = df.dropna()
    df["is_extreme"] = (df["z"].abs() > entry_z).astype(int)
    return df

FEATURE_COLS = ["z", "z_change", "corr_20", "spread_vol","beta_change_5", "beta"]


def backtest(df: pd.DataFrame, trade_mask: pd.Series, entry_z: float, exit_z: float,
             cost_bps: float = 5) -> pd.DataFrame:
    bt = df.copy()
    signal = pd.Series(0, index=bt.index)
    position = 0
    for i, (idx, row) in enumerate(bt.iterrows()):
        if position == 0:
            if trade_mask.loc[idx] and row["z"] > entry_z:
                position = -1 # spread too high -> short spread
            elif trade_mask.loc[idx] and row["z"] < -entry_z:
                position = 1
        elif position == 1 and row["z"] >= -exit_z:
            position = 0
        elif position == -1 and row["z"] <= exit_z:
            position = 0
        signal.iloc[i] = position

    bt["signal"] = signal.shift(1).fillna(0)
    gross_ret = bt["signal"] * (bt["ret_A"] - bt["beta"] * bt["ret_B"])
    turnover = bt["signal"].diff().abs().fillna(0)
    costs = turnover * (cost_bps / 10_000)
    bt["strategy_ret"] = gross_ret - costs
    bt["equity"] = (1 + bt["strategy_ret"].fillna(0)).cumprod()
    return bt

def sharpe_ratio(returns: pd.Series, periods_per_year: int = 252) -> float:
    r = returns.dropna()
    return np.sqrt(periods_per_year) * r.mean() / (r.std() + 1e-9)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", default="GOOGL")
    parser.add_argument("--b", default="META")
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--end", default="2025-01-01")
    parser.add_argument("--entry_z", type=float, default=1.5)
    parser.add_argument("--exit_z", type=float, default=0.3)
    parser.add_argument("--label_horizon", type=int, default=5)
    parser.add_argument("--confidence", type=float, default=0.6,
                        help="Min classifier probability to take a trade")
    parser.add_argument("--test_size", type=float, default=0.3)
    args = parser.parse_args()

    print(f"Downloading {args.a} / {args.b} ...")
    raw = yf.download([args.a, args.b], start=args.start, end=args.end,
                      progress=False)["Close"]
    raw=raw.dropna()
    raw.columns = ["A", "B"]

    data = build_dataset(raw, args.entry_z, args.label_horizon)

    split = int(len(data) * (1 - args.test_size))
    train, test = data.iloc[:split], data.iloc[split:]

    x_train, y_train = train[FEATURE_COLS], train["reverted"]
    x_test, y_test = test[FEATURE_COLS], test["reverted"]

    clf = XGBClassifier(
        m_estimator=300, max_depth=3, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=42,
        eval_metrics="logloss",
    )
    clf.fit(x_train, y_train)
    proba_test = clf.predict_proba(x_test)[:, 1]
    preds_test = (proba_test >= 0.5).astype(int)

    print("\n=== Classifier: does this pread extreme mean-revert? ===")
    print(f"Accuracy: {accuracy_score(y_test, preds_test):.4f}")
    print(classification_report(y_test, preds_test))

    #Trade mask: only trade extremes the classifier is confident about
    confident = pd.Series(proba_test >= args.confidence, index=test.index)

    bt_ml = backtest(test, confident, args.entry_z, args.exit_z)
    always_trade = pd.Series(True, index=test.index)
    bt_naive = backtest(test, always_trade, args.entry_z, args.exit_z)

    print("\n === Backtest: ML-filtered vs naive (trade every extreme) - TEST period only ===")
    print(f"ML-filtered  | Return: {bt_ml['equity'].iloc[-1]-1:.2%}"
          f"Sharpe: {sharpe_ratio(bt_ml['strategy_ret']):.2f}"
          f"Trades: {int((bt_ml['signal'].diff().abs()>0).sum())}")
    print(f"Naive       | Return: {bt_naive['equity'].iloc[-1]-1:.2%}"
          f"Sharpe: {sharpe_ratio(bt_naive['strategy_ret']):.2f}"
          f"Trades: {int((bt_naive['signal'].diff().abs()>0).sum())}")

    fig, axes = plt.subplots(3, 1, figsize=(11, 11))
    axes[0].plot(data.index, data["beta"], color="darkgreen")
    axes[0].set_title(f"Kalman-Filtered Time-Varying Hedge Ratio ({args.a} vs {args.b}")
    axes[0].grid(alpha=0.3)

    axes[1].plot(test.index, test["z"], color="purple")
    axes[1].axhline(args.entry_z, color="red", ls="--", lw=1)
    axes[1].axhline(args.entry_z, color="green", ls="--", lw=1)
    axes[1].set_title("Spread Z-Score (test period)")
    axes[1].grid(alpha=0.3)

    axes[2].plot(bt_ml.index, bt_ml['equity'], label="ML-filtered")
    axes[2].plot(bt_naive.index, bt_naive['equity'], label='Naive (trade every extreme', alpha = 0.8)
    axes[2].set_title("Equity Curve: ML-Filtered vs Naive Stat-Arb")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("stat_arb_results.png", dpi=150)
    print("\nSaved chart -> stat_arb_results.png")

if __name__ == "__main__":
    main()