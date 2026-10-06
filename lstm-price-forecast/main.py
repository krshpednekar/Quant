import argparse
import warnings
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
torch.manual_seed(42)
TRADING_DAYS = 252

#-------------#
# FEATURES
# ------------#
def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = -delta.clip(upper=0).rolling(period).mean()
    rs = gain / (loss + 1e-9)
    return 100 - (100 / (1 + rs))

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ret"] = out["Close"].pct_change()
    out["log_ret"] = np.log(out["Close"] / out["Close"].shift(1))
    out["rsi_14"] = rsi(out["Close"] / 100.0)
    ema_fast = out["Close"].ewm(span=12, adjust=False).mean()
    ema_slow = out["Close"].ewm(span=26, adjust=False).mean()
    out["macd"] = (ema_fast - ema_slow) / out["Close"]
    out["volatility_10"] = out["ret"].rolling(10).std()
    out["volatility_30"] = out["ret"].rolling(30).std()
    out["volume_z"] = (out["Volume"] - out["Volume"].rolling(20).mean()) / (
            out["Volume"].rolling(20).std() + 1e-9)
    out["target"] = out["ret"].shift(-1)
    return out.dropna()

FEATURE_COLS = ["ret", "rsi_14", "macd", "volatility_10", "volatility_30", "volume_z"]

#------------------#
#DATASET/MODEL
#------------------#
class SequenceDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, lookback: int):
        self.x, self.y, self.lookback = x, y, lookback

    def __len__(self):
        return len(self.x) - self.lookback

    def __getitem__(self, idx):
        seq = self.x[idx: idx+self.lookback]
        target = self.y[idx + self.lookback]
        return torch.tensor(seq, dtype=torch.float32), torch.tensor(target, dtype=torch.float32)

class LSTMForecaster(nn.Module):
    def __init__(self, n_features: int, hidden_size: int = 64, num_layers: int = 2,
                 dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32,1)
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head(last).squeeze(-1)

def train_model(model, train_loader, epochs=20, lr=1e-3, device="cpu"):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = nn.MSELoss()
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item() * len(xb)
    return model

#-------------------------------------------#
# WALK-FORWARD ENGINE
#-------------------------------------------#
def walk_forward(data: pd.DataFrame, lookback: int, retrain_every: int, min_train: int, epochs: int, device: str):
    scaler = StandardScaler()
    x_all = data[FEATURE_COLS].values
    y_all = data["target"].values

    preds = np.full(len(data), np.nan)
    model = None

    start = min_train
    while start < len(data) - 1:
        end = min(start + retrain_every, len(data))

        train_x_raw = x_all[:start]
        train_y = y_all[:start]
        scaler.fit(train_x_raw)
        train_x = scaler.transform(train_x_raw)

        ds = SequenceDataset(train_x, train_y, lookback)
        loader = DataLoader(ds, batch_size=64, shuffle=True)

        model = LSTMForecaster(n_features=len(FEATURE_COLS)).to(device)
        model = train_model(model, loader, epochs=epochs, device=device)

        #Predict on the block [start, end] using data up to each point
        model.eval()
        eval_x_raw = x_all[max(0, start - lookback): end]
        eval_x = scaler.transform(eval_x_raw)
        with torch.no_grad():
            for i in range(start, end):
                local_i = i-max(0, start-lookback)
                seq = eval_x[local_i-lookback: local_i]
                if len(seq) < lookback:
                    continue
                seq_t = torch.tensor(seq, dtype=torch.float32).unsqueeze(0).to(device)
                preds[i] = model(seq_t).item()

        print(f"Walk-forward block trained on {start} samples,"
              f"predicted indices [{start}:{end}]")
        start = end

    return preds

#--------------------------------------#
# Backtest & metrics
#--------------------------------------#
def backtest(data: pd.DataFrame, preds: np.ndarray, cost_bps: float = 5) -> pd.DataFrame:
    bt = data.copy()
    bt["pred"] = preds
    bt = bt.dropna(subset=["pred"])

    vol = bt["volatility_10"].replace(0, np.nan)
    raw_signal = np.tanh(bt["pred"] / (vol + 1e-6)) # vol-normalized, bounded position
    bt["position"] = raw_signal.clip(-1, 1)

    bt["strategy_ret"] = bt["position"].shift(1) * bt["ret"]
    turnover = bt["position"].diff().abs().fillna(0)
    bt["strategy_ret"] -= turnover * (cost_bps / 10_000)

    bt["equity"] = (1 + bt["strategy_ret"].fillna(0)).cumprod()
    bt["bh_equity"] = (1 + bt["ret"].fillna(0)).cumprod()
    return bt

def sharpe(returns): return np.sqrt(TRADING_DAYS * returns.mean() / (returns.std() + 1e-9))

def sortino(returns):
    downside = returns[returns < 0]
    d_std = downside.std() if len(downside) else 1e-9
    return np.sqrt(TRADING_DAYS) * returns.mean() / (d_std + 1e-9)

def max_drawdown(equity):
    return (equity / equity.cummax() - 1).min()

def calmar(returns, equity):
    ann_ret = (1 + returns.mean()) ** TRADING_DAYS - 1
    mdd = abs(max_drawdown(equity))
    return ann_ret / (mdd + 1e-9)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", default="QQQ")
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--end", default="2025-01-01")
    parser.add_argument("--lookback", type=int, default=20)
    parser.add_argument("--retrain_every", type=int, default=126, help="~6 months")
    parser.add_argument("--min_train", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    print(f"Downloading {args.ticker} data...")
    raw = yf.download(args.ticker, start=args.start, end=args.end, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    data = build_features(raw)
    print(f"{len(data)} usable rows after feature engineering.")

    print("\nRunning walk-forward LSTM training + prediction "
          "(this is the slow, honest part - no shortcuts)...")
    preds = walk_forward(data, args.lookback, args.retrain_every, args.min_train,
                         args.epochs, device)

    bt = backtest(data, preds)

    print("\n=== Walk-Forward out-of-sample backtest results ===")
    print(f"Total return (strategy) : {bt['equity'].iloc[-1]-1:.2%}")
    print(f"Total return (buy&hold) : {bt['bh_equity'].iloc[-1]-1:.2%}")
    print(f"Sharpe ratio            : {sharpe(bt['strategy_ret']):.2f}")
    print(f"Sortino ratio           : {sortino(bt['strategy_ret']):.2f}")
    print(f"Max drawdown            : {max_drawdown(bt['equity']):.2%}")
    print(f"Calmar ratio            : {calmar(bt['strategy_ret'], bt['equity']):.2f}")

    fig, axes = plt.subplots(2, 1, figsize=(11,8))
    axes[0].plot(bt.index, bt['equity'], label="LSTM Strategy")
    axes[0].plot(bt.index, bt['bh_equity'], label="Buy & Hold", alpha=0.7)
    axes[0].set_title(f"{args.ticker}: Walk-Forward LSTM Strategy vs Buy & Hold")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(bt.index, bt['position'], color='darkred', lw=0.8)
    axes[1].set_title("Model Position Sizing Over Time (-1 = full short, +1 = full long)")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("lstm_walkforward_results.png", dpi=150)
    print("\nSaved chart -> lstm_walkforward_results.png")

if __name__ == "__main__":
     main()