# Project 2 : Statistical Pairs Trading with a Regression Hedge Ratio

A classic **market-neutral quantitative trading strategy** that uses linear regression to calculate a hedge ratio and identify mean-reversion opportunities between two historically related stocks.

## Strategy Pipeline

1. **Select two historically correlated stocks**
   - Example: `KO / PEP`
   - Or two stocks from the same industry, such as banks.

2. **Estimate the hedge ratio**
   
   Fit a linear regression:

   ```text
   Price_A = β × Price_B + α
   ```

   The regression coefficient `β` is used as the **hedge ratio**.

3. **Construct the spread**

   ```text
   Spread = Price_A - β × Price_B
   ```

4. **Test for stationarity / cointegration**
   
   Use the **Engle-Granger cointegration test / Augmented Dickey-Fuller (ADF)** approach to determine whether the spread exhibits mean-reverting behavior.

5. **Calculate the spread Z-score**
   
   When the absolute Z-score exceeds the entry threshold:
   - Enter a mean-reversion trade.
   - If the spread is unusually high, go **short the rich leg** and **long the cheap leg**.
   - If the spread is unusually low, go **long the cheap leg** and **short the rich leg**.

   Exit the position when the Z-score reverts toward `0`.

6. **Backtest the strategy**
   
   Use a vectorized backtesting engine and include **transaction costs** to make the results more realistic.

## Usage

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the strategy:

```bash
python main.py --a KO --b PEP --start 2016-01-01 --end 2026-01-01
```

## Example Pair

```text
Asset A: KO
Asset B: PEP

Strategy: Statistical Pairs Trading
Hedge Ratio: Linear Regression
Spread: Price_A - β × Price_B
Signal: Spread Z-score
Entry: |Z-score| > entry threshold
Exit: Z-score reverts toward 0
```

## Key Concepts

- Linear Regression
- Hedge Ratio
- Market-Neutral Trading
- Pairs Trading
- Cointegration
- Augmented Dickey-Fuller (ADF) Test
- Z-score
- Mean Reversion
- Transaction Costs
- Vectorized Backtesting

## Disclaimer

This project is for educational and research purposes only. It is not financial advice and should not be used as the sole basis for real-world trading decisions.