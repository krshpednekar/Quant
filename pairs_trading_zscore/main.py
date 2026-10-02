import argparse
import warnings
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.stattools import adfuller, coint

warnings.filterwarnings("ignore")

def download_pair(a: str, b: str, start: str, end: str) -> pd.DataFrame:
    data = yf.download([a, b], start=start, end=end, progress=False)["Close"]
    data = data.dropna()
    data.columns = ["A", "B"]
    return data

def hedge_ratio(prices: pd.DataFrame) -> float:
    """Fit price_A ~ beta * price_B using linear regression."""
    reg = LinearRegression()
    reg.fit(prices[["B"]], prices["A"])
    return float(reg.coef_[0])

def build_spread(prices: pd.DataFrame, beta: float) -> pd.Series:
    return prices["A"] - beta * prices["B"]

def zscore(series: pd.Series, window: int = 30) -> pd.Series:
    mu = series.rolling(window).mean()
    sigma = series.rolling(window).std()
    return (series - mu) / (sigma + 1e-9)

def generate_signals(z: pd.Series, entry: float = 2.0, exit_: float = 0.5) -> pd.Series:
    """
    +1 : long spread (long A, long B)
    -1 : short spread (short A, long B)
     0 : flat
    Position is held until z crosses back through the exit threshold.
    """
    signal = pd.Series(0, index=z.index)
    position = 0
    for i, val in enumerate(z):
        if position == 0:
            if val > entry:
                position = -1
        elif position == 1 and val >= -exit_:
            position = 0
        elif position == -1 and val <= exit_:
            position = 0
        signal.iloc[i] = position
    return signal

def backtest(prices: pd.DataFrame, beta: float, signal: pd.Series, cost_bps: float = 5)-> pd.DataFrame:
    bt = prices.copy()
    bt["ret_A"] = bt["A"].pct_change()
    bt["ret_B"] = bt["B"].pct_change()
    bt["signal"] = signal.shift(1).fillna(0) #trade on next bar

    #spread return: long A/short beta*B when signal=+1, opposite when -1
    gross_ret = bt["signal"] * (bt["ret_A"] - beta * bt["ret_B"])

    #transaction costs whenever the signal changes
    turnover = bt["signal"].diff().abs().fillna(0)
    costs = turnover * (cost_bps / 10_000)

    bt["strategy_ret"] = gross_ret - costs
    bt["equity"] = (1 + bt["strategy_ret"].fillna(0)).cumprod()
    return bt

def sharpe_ratio(returns: pd.Series, periods_per_year: int = 252)->float:
    r = returns.dropna()
    return np.sqrt(periods_per_year) * r.mean() / (r.std() + 1e-9)

def max_drawdown(equity: pd.Series)->float:
    roll_max = equity.cummax()
    return (equity / roll_max - 1).min()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", default="KO", help="Ticker A")
    parser.add_argument("--b", default="PEP", help="Ticker B")
    parser.add_argument("--start", default="2016-01-01")
    parser.add_argument("--end", default="2026-01-01")
    parser.add_argument("--entry", type=float, default=2.0)
    parser.add_argument("--exit", dest="exit_", type=float, default=0.5)
    parser.add_argument("--window", type=int, default=30)
    args = parser.parse_args()

    print(f"Downloading {args.a} / {args.b} ...")
    prices = download_pair(args.a, args.b, args.start, args.end)

    #Cointegration test on full sample ( diagnostic only)
    score, pvalue, _ = coint(prices["A"], prices["B"])
    print(f"\nEagle-Granger cointegration test p-value: {pvalue: .4f}")
    if pvalue > 0.05:
        print("WARNING: pair does not show strong statistical cointegration "
              "(p > 0.05). Strategy risk is higher - consider a different pair.")

    beta = hedge_ratio(prices)
    print(f"Estimated hedge ratio (beta): {beta: .4f}")

    spread = build_spread(prices, beta)
    adf_stat, adf_p, *_ = adfuller(spread.dropna())
    print(f"ADF test on spread p-value: {adf_p: .4f}"
          f"({'stationary' if adf_p < 0.05 else 'NOT clearly stationary'})")

    z = zscore(spread, args.window)
    signal = generate_signals(z, args.entry, args.exit_)

    bt = backtest(prices, beta, signal)
    bt = bt.dropna(subset=["equity"])

    total_return = bt["equity"].iloc[-1] - 1
    n_trades = int((signal.diff().abs() > 0).sum())
    print("\n===Backtest results===")
    print(f"Total return :{total_return: .2%}")
    print(f"Sharpe ratio :{sharpe_ratio(bt['strategy_ret']):.2f}")
    print(f"Max drawdown :{max_drawdown(bt['equity']): .2%}")
    print(f"Number of trades :{n_trades}")

    fig, axes = plt.subplots(3,1, figsize=(11, 11), sharex=False)
    axes[0].plot(prices.index, prices["A"], label=args.a)
    axes[0].plot(prices.index, prices["B"], label=args.b)
    axes[0].set_title(f"{args.a} vs {args.b} price")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(z.index, z, color="purple", label="Spread z-score")
    axes[1].axhline(args.entry, color="red", ls="--", lw=1)
    axes[1].axhline(-args.entry, color="green", ls="--", lw=1)
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_title("Spread Z-Score with entry thresholds")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(bt.index, bt["equity"], color="steelblue")
    axes[2].set_title(f"Pairs Trading Equity Curve (Sharpe={sharpe_ratio(bt['strategy_ret']): .2f}")
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("pairs_trading_results.png", dpi=150)
    print("\nSaved chart -> pairs_trading_results.png")

if __name__ == "__main__":
    main()