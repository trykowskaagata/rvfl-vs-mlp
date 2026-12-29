# RVFL vs MLP – Neural Network Regression from Scratch

A **Random Vector Functional Link (RVFL)** regressor implemented from scratch in NumPy with a scikit-learn compatible API, tuned with Optuna and statistically compared with scikit-learn's `MLPRegressor`.

## About the project

An RVFL network draws its hidden-layer weights **once at random and never trains them**. Only the output weights are learned, in closed form, with ridge regression:

$$\hat{y} = \beta_0 + \beta_1^T x + \beta_2^T h(Wx + b)$$

This makes training a single linear system instead of iterative gradient descent – fast, deterministic for a given seed, and with no local minima.

## What's inside

- `RVFLRegressor` class (inherits from `BaseEstimator` and `RegressorMixin`), so it works with `Pipeline` and `cross_val_score`
- 4 activation functions (sigmoid, tanh, ReLU, Gaussian), optional direct input–output links, unpenalised intercept
- Hyperparameter tuning with **Optuna (TPE sampler)** and K-fold cross-validation for both models
- A fair comparison: same data split, metric and preprocessing for both models
- **Paired bootstrap test** (B = 1000) with 95% confidence intervals for the MSE and R² differences
- Diagnostic plots: predicted vs actual, residuals, fitted function, hyperparameter importance

## Results (project report)

| Model | Held-out MSE | Held-out R² |
|---|---|---|
| **RVFL** (597 neurons, ReLU, direct links) | **0.133** | **0.918** |
| MLPRegressor (103, 58, 29) | 0.239 | 0.853 |

Both bootstrap confidence intervals excluded zero, so RVFL was significantly better, and it trained orders of magnitude faster.

## Tech stack

Python · NumPy · pandas · scikit-learn · Optuna · Matplotlib · Seaborn

## How to run

Open `RVFL_vs_MLP.ipynb` in Jupyter or Google Colab and run all cells. The data is loaded straight from the course repository.

```bash
pip install numpy pandas scikit-learn optuna matplotlib seaborn
```

---
*Project for the course "Python Libraries for Data Analysis", University of Łódź.*
