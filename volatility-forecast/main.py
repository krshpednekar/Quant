import argparse
import warnings
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor
from arch import arch_model

warnings.filterwarnings("ignore")

TRADING_DAYS = 252

def parkinson_range_vol(df: pd.DataFrame) -> pd.Series:
    """High-low range based volatility estimator (more efficient than close-to-close)."""
    hl = np.log(df["High"] / df["Low"]) ** 2
    factor = 1.0 / (4.0 * np.log(2.0))
    return np.sqrt(factor * hl)

def build_features(df: pd.DataFrame, horizon: int = 1, vol_window: int = 10) -> pd.DataFrame:
    out = df.copy()
    out["log_ret"] = np.log(out["Close"] / out["Close"].shift(1))

    #Target: forward realized vol over 'horizon' days (annualized)
    out["realized_vol"] = out["log_ret"].rolling(vol_window).std() * np.sqrt(TRADING_DAYS)
    out["target_vol"] = out["realized_vol"].shift(-horizon)

    #Features (all known at time t, no lookahead)
    for lag in [1, 5, 10, 20]:
        out[f"vol_lag_{lag}"] = out["realized_vol"].shift(lag-1)
    out["ret_lag_1"] = out["log_ret"].shift(1)
    out["abs_ret_lag_1"] = out["log_ret"].shift(1).abs()
    out["parkinson_vol"] = parkinson_range_vol(out).rolling(vol_window).mean()
    out["vol_of_vol"] = out["realized_vol"].rolling(20).std()
    out["volume_z"] = (out["Volume"] - out["Volume"].rolling(20).mean()) / (out["Volume"].rolling(20).std() + 1e-9)

    out["ret_skew_20"] = out["log_ret"].rolling(20).skew()
    return out.dropna()

FEATURE_COLS = [
    "vol_lag_1", "vol_lag_5", "vol_lag_10", "vol_lag_20", "ret_lag_1",
    "abs_ret_lag_1", "parkinson_vol", "vol_of_vol", "volume_z", "ret_skew_20",
]

def fit_garch_forecast(log_ret: pd.Series, train_end_idx: int, n_forecast: int) -> np.ndarray:
    """Rolling one-step-ahead GARCH(1, 1) forecasts over the test period."""
    returns_pct = log_ret.dropna() * 100 # arch works best on percentage returns
    forecasts = []
    for i in range(n_forecast):
        window = returns_pct.iloc[: train_end_idx+i]
        model = arch_model(window, vol="Garch", p=1, q=1, dist="normal", rescale=False)
        res = model.fit(disp="off")
        f = res.forecast(horizon=1, reindex=False)
        daily_var = f.variance.values[-1, 0]
        annual_vol = np.sqrt(daily_var / 100**2 * TRADING_DAYS)
        forecasts.append(annual_vol)
    return np.array(forecasts)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", default="SPY")
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--end", default="2025-01-01")
    parser.add_argument("--test_size", type=float, default=0.15)
    parser.add_argument("--garch_sample", type=int, default=150,
                        help="Rolling GARCH refit is slow' evaluate on this many"
                        "most-recent test points instead of the full test set.")

    args = parser.parse_args()
    print(f"Downloading {args.ticker} data...")
    raw = yf.download(args.ticker, start=args.start, end=args.end, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    data = build_features(raw)
    x, y = data[FEATURE_COLS], data["target_vol"]

    split = int(len(data) * (1 - args.test_size))
    x_train, x_test = x.iloc[:split], x.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    # --- XGBoost model ---
    xgb = XGBRegressor(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )
    xgb.fit(x_train, y_train)
    xgb_preds = xgb.predict(x_test)

    xgb_rmse = np.sqrt(mean_squared_error(y_test, xgb_preds))
    xgb_mae = mean_absolute_error(y_test, xgb_preds)

    print("\n=== XGBoost volatility forecast ===")
    print(f"RMSE: {xgb_rmse: 4f} MAE: {xgb_mae: 4f}")

    # --- GARCH(1, 1) benchmark (rolling refit on last `garch_sample` points) ---
    n_g = min(args.garch_sample, len(x_test))
    print(f"\n Fitting rolling GARCH(1, 1) benchmark on the last {n_g} test points "
          f"(this refits daily - may take a minute)...")
    garch_start = split + (len(x_test) - n_g)
    garch_preds = fit_garch_forecast(data["log_ret"], garch_start, n_g)
    y_test_g = y_test.iloc[-n_g:]

    garch_rmse = np.sqrt(mean_squared_error(y_test_g, garch_preds))
    garch_mae = mean_absolute_error(y_test_g, garch_preds)

    print("\n=== GARCH(1, 1) volatility forecast (same recent window) ===")
    print(f"RMSE: {garch_rmse: 4f} MAE: {garch_mae: .4f}")

    xgb_preds_g = xgb_preds[-n_g:]
    xgb_rmse_g = np.sqrt(mean_squared_error(y_test_g, xgb_preds_g))
    print(f"\n(XGBoost RMSE on the *same* recent window for fair comparison: {xgb_rmse_g:.4f}")
    winner = "XGBoost" if xgb_rmse_g < garch_rmse else "GARCH(1, 1)"
    print(f"-->{winner} had lower RMSE on this window.")

    importances = pd.Series(xgb.feature_importances_, index=FEATURE_COLS).sort_values()

    fig, axes = plt.subplots(2,1, figsize=(11, 9))
    idx = y_test_g.index
    axes[0].plot(idx, y_test_g.values, label="Realized vol (actual)", color="black", lw=1.5)
    axes[0].plot(idx, xgb_preds_g, label="XGBoost forecast", alpha=0.85)
    axes[0].plot(idx, garch_preds, label="GARCH(1, 1) forecast", alpha=0.85)
    axes[0].set_title(f"{args.ticker}: Annualized Volatility Forecast Comparison")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    importances.plot(kind="barh", ax=axes[1], color="darkorange")
    axes[1].set_title("XGBoost Feature Importance")

    plt.tight_layout()
    plt.savefig("volatility_forecast_results.png", dpi=150)
    print("\nSaved chart -> volatility_forecast_results.png")

if __name__ == "__main__":
    main()

