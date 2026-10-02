# Project 4: Statistical Arbitrage — Kalman Filter Hedge Ratio + ML Signal Filter

An advanced statistical arbitrage strategy that upgrades the basic pairs-trading approach from Project 2 in two ways:

1. **Dynamic hedge ratio** — Instead of using a static hedge ratio, a Kalman filter estimates a time-varying hedge ratio that adapts as the relationship between the two assets changes.
2. **ML signal filter** — Instead of trading every Z-score threshold crossing, an XGBoost classifier predicts whether an extreme spread is likely to mean-revert profitably within the next `N` days. Only high-confidence signals are traded.

## Pipeline

1. **Download OHLCV data**
   - Retrieve historical price and volume data for two correlated assets.

2. **Estimate a dynamic hedge ratio**
   - Apply a 1D Kalman filter.
   - Estimate a time-varying hedge ratio `β_t`.

3. **Build the dynamic spread**
   - Calculate the spread using the time-varying hedge ratio.
   - Calculate the corresponding spread Z-score.

4. **Create the ML target**
   - Identify historical extreme Z-score events.
   - Determine whether the spread subsequently reverted profitably within `label_horizon` days.
   - Convert the outcome into a binary classification target.

5. **Train the XGBoost classifier**
   - Use spread and market features to predict whether an extreme spread is likely to mean-revert profitably.

6. **Backtest the strategy**
   - Enter trades only when:
     - The spread Z-score is sufficiently extreme.
     - The classifier confidence exceeds the specified threshold.
   - Apply the corresponding long/short pairs-trading position.

## Strategy Components

### Kalman Filter

The Kalman filter allows the hedge ratio to change over time rather than assuming that the relationship between the two assets remains constant.

```text
β_t = Time-varying hedge ratio
```

### Dynamic Spread

The spread is calculated using the current hedge ratio:

```text
Spread_t = Price_A,t - β_t × Price_B,t
```

### ML Signal Filter

The XGBoost classifier evaluates extreme spread events and predicts whether they are likely to revert profitably within the selected prediction horizon.

The final trading signal therefore combines:

```text
Extreme Z-score
        +
High ML confidence
        ↓
    Trade Signal
```

## Usage

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the strategy:

```bash
python main.py --a GOOGL --b META --start 2015-01-01 --end 2025-01-01
```

## Example

```text
Asset A: GOOGL
Asset B: META

Strategy: Statistical Arbitrage
Hedge Ratio: Kalman Filter
Signal Filter: XGBoost Classifier
Spread: Dynamic
Signal: Spread Z-score + ML confidence
```

## Key Concepts

- Statistical Arbitrage
- Pairs Trading
- Kalman Filter
- Dynamic Hedge Ratio
- Mean Reversion
- Spread Z-score
- XGBoost Classification
- Binary Classification
- Feature Engineering
- Signal Filtering
- Backtesting

## Disclaimer

This project is for educational and research purposes only. It is not financial advice and should not be used as the sole basis for real-world trading or investment decisions.