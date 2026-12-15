# Implied Volatility Surface Completion

Machine-learning approach to filling missing implied volatilities on an equity-index option surface, built for the **National Quant Finance Olympiad (NQFO) 2026**.

**Author:** Pranshu Agrawal

---

## Problem

An implied volatility (IV) surface is a 3D map of how option-implied volatility varies across strike prices and maturities. Traders and risk managers rely on it being complete and consistent.

In real markets, the surface always has holes: options that don't trade on a given day have no price, and therefore no IV. In this task, about 30-45% of IV values in six months of synthetic NIFTY50-style index option data are missing. The goal is to predict them as accurately as possible, scored by **RMSE** on hidden ground-truth values, while keeping the surface consistent with no-arbitrage principles.

The full problem statement is in [`docs/problem_statement.pdf`](docs/problem_statement.pdf).

## Approach

Under Black-Scholes, IV would be flat across strikes and maturities. In practice it forms a smile or skew, so the model is built around that structure.

**1. Log-moneyness as the core feature**
Using `k = ln(K/S)` measures distance from the at-the-money point and lets the model generalise across price levels. Polynomial terms capture the smile's curvature, following the form:

```
σ_IV(k) = α₀ + α₁·k + α₂·k²
```

**2. Daily volatility anchor (regime proxy)**
The data has three hidden market regimes (calm, normal, turbulent), shared by all options on a given date. For each trading day, the median observed IV acts as a baseline for the overall volatility level:

- Low median IV → calm
- Moderate median IV → normal
- High median IV → turbulent

The anchor also stabilises predictions on days where ATM data is sparse.

**3. OTM prioritisation**
Out-of-the-money options are more liquid, widely used for hedging, and less affected by intrinsic-value noise than deep in-the-money options. An OTM flag lets the model lean on these more reliable observations.

**4. SVI-inspired features**
A full SVI model is not fitted. Instead, SVI-inspired features such as total variance (`σ²·τ`), curvature through polynomial terms, and normalised moneyness guide the model toward economically consistent behaviour.

**5. Model: Gradient Boosting Regressor**
Gradient boosting is non-parametric, so it adapts to curvature that rigid parametric fits can miss. It builds 300 shallow trees in sequence, each fitted to the residuals of the previous ones, and a small learning rate keeps the surface smooth rather than jagged.

```python
GradientBoostingRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    random_state=42,
)
```

For the full reasoning, see [`docs/methodology.pdf`](docs/methodology.pdf).

## Data

The dataset was provided by the NQFO organisers and is included in `data/` for reproducibility. All credit for the data belongs to the organisers.

| File                         | Description                                                       |
| ---------------------------- | ----------------------------------------------------------------- |
| `data/train.csv`             | Historical option data (first ~75% of dates)                      |
| `data/test.csv`              | Remaining ~25% of dates; `iv_observed` is NaN for rows to predict |
| `data/sample_submission.csv` | Submission template                                               |

Schema:

| Column           | Description                                             |
| ---------------- | ------------------------------------------------------- |
| `row_id`         | Unique row identifier                                   |
| `date`           | Trading date (YYYY-MM-DD)                               |
| `spot`           | Index level on that date (₹)                            |
| `strike`         | Option strike price (₹), in ₹50 increments              |
| `moneyness`      | Strike / Spot (1.0 = at-the-money)                      |
| `option_type`    | `call` or `put`                                         |
| `maturity_label` | `1M`, `2M`, `3M`, or `6M`                               |
| `maturity_days`  | Days to expiry: 30, 60, 91, or 182                      |
| `tau`            | Time to maturity in years (`maturity_days / 252`)       |
| `iv_observed`    | Implied volatility in %; NaN where it must be predicted |

## Usage

```bash
git clone https://github.com/<your-username>/nqfo-iv-surface.git
cd nqfo-iv-surface
pip install -r requirements.txt
python solution.py
```

## Repository layout

| Path               | Purpose                                                                           |
| ------------------ | --------------------------------------------------------------------------------- |
| `solution.py`      | Full pipeline: load → features → train → predict → constraints → `submission.csv` |
| `submission.csv`   | Final predictions (`row_id,iv_predicted`)                                         |
| `data/`            | Competition data (`train.csv`, `test.csv`, `sample_submission.csv`)               |
| `docs/`            | Problem statement, methodology write-up, presentation slides                      |
| `requirements.txt` | Python dependencies                                                               |
