# CIR Short-Rate Yield Curve Reconstruction

A research-oriented quantitative finance project focused on reconstructing the complete sovereign yield curve using the Cox–Ingersoll–Ross (CIR) short-rate model with only the 3-Month Treasury Yield as the observable input. The project investigates whether a single short-term interest rate can be used to recover medium- and long-term maturities through a theoretically grounded term-structure framework while avoiding information leakage from longer maturities.

## Project Objective

Traditional yield curve forecasting approaches often rely on information from multiple maturities, which can introduce information leakage when reconstructing the term structure. This project addresses a more challenging problem:

> Can the complete yield curve be reconstructed using only the 3-month yield as the observable predictor?

To answer this question, the project develops, calibrates, and evaluates the Cox–Ingersoll–Ross (CIR) short-rate model under multiple estimation frameworks and assesses its ability to generate realistic term structures across maturities.

## Key Features

### Interest Rate Modelling

- Cox–Ingersoll–Ross (CIR) short-rate process
- Mean-reverting stochastic interest rate dynamics
- Non-negative interest rate enforcement
- Analytical bond pricing formulation

### Simulation Framework

Implementation and comparison of:

- Euler discretization
- Full-truncation Euler scheme
- Exact CIR simulation

### Parameter Calibration

Multiple estimation approaches:

- Ordinary Least Squares (OLS)
- Maximum Likelihood Estimation (MLE)
- Generalized Method of Moments (GMM)

### Yield Curve Reconstruction

- Reconstruction of the complete term structure
- Uses only the 3-Month yield as model input
- No information leakage from longer maturities
- In-sample and out-of-sample evaluation

### Model Diagnostics

- Residual analysis
- Error decomposition by maturity
- Calibration diagnostics
- Distributional analysis of simulated rates

### Advanced Extension

- CIR++ implementation
- Shifted short-rate framework for improved curve fitting
- Comparative performance assessment

## Main Deliverable

The complete analysis is contained in:

`notebooks/CIR_Yield_Curve_Reconstruction.ipynb`

The notebook is designed to run seamlessly on:

- Google Colab
- Jupyter Notebook
- VS Code Jupyter Environment

## Dataset Requirements

Place the yield curve dataset at:

`data/raw/yield_curve.csv`

or update the `DATA_PATH` variable inside the notebook.

### Expected Columns

```text
Date
3M
6M
9M
1Y
2Y
5Y
10Y
20Y
30Y
```

Example:

| Date | 3M | 6M | 1Y | 5Y | 10Y | 30Y |
|------|----|----|----|-----|------|------|
| 2020-01-02 | 1.52 | 1.55 | 1.58 | 1.69 | 1.88 | 2.33 |

### Data Handling

The preprocessing pipeline automatically:

- Parses date columns
- Handles missing values
- Detects percentage-formatted yields
- Converts yields into decimal representation
- Performs consistency checks

## Repository Structure

```text
.
├── data/
│   └── raw/
│       └── yield_curve.csv
│
├── notebooks/
│   └── CIR_Yield_Curve_Reconstruction.ipynb
│
├── reports/
│
├── scripts/
│   └── build_notebook.py
│
├── src/
│
├── tests/
│
├── README.md
├── requirements.txt
└── pyproject.toml
```

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd CIR-Yield-Curve-Reconstruction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Build Notebook

```bash
python scripts/build_notebook.py
```

## Validation

Verify source files compile successfully:

```bash
python -m compileall src scripts
```

## Evaluation Framework

Model performance is assessed through:

- In-sample reconstruction accuracy
- Out-of-sample forecasting performance
- Maturity-wise RMSE analysis
- Residual diagnostics
- Calibration stability
- Comparison across estimation techniques

## Research Questions

This project investigates:

1. How effectively can a CIR model recover the full yield curve from a single short-term rate?
2. Which calibration technique produces the most stable parameter estimates?
3. How does reconstruction accuracy vary across maturities?
4. What limitations emerge when using a one-factor short-rate model?
5. Does the CIR++ extension materially improve curve fitting?

## Technologies Used

- Python
- NumPy
- Pandas
- SciPy
- Statsmodels
- Matplotlib
- Jupyter Notebook

## Disclaimer

This project is intended for educational and research purposes only. It does not constitute financial advice, investment recommendations, or trading guidance.