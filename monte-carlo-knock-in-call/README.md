# Monte Carlo: Knock-In Call Option

Prices a knock-in call option using Monte Carlo simulation of the underlying asset's price paths.

## What it does
- Simulates many price paths for the underlying asset
- Applies the knock-in barrier condition (the option only becomes active if the barrier is hit)
- Estimates the option price as the discounted average payoff

## Tools
Python, NumPy, pandas, matplotlib

## How to run
Open `Monte_Carlo_Knock_In_Call.ipynb` in Google Colab or Jupyter and run all cells.
