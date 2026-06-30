# Project-for-Topics-in-Data-Science---Market-Analysis-with-the-use-of-Data
# Market Analysis: Socioeconomic Determinants of Crime (OECD Data)

A regression-based data science project analyzing the relationship between socioeconomic factors (GDP, unemployment, education, health coverage, etc.) and homicide rates across OECD countries.

## Overview

This project investigates which socioeconomic and demographic variables best explain variation in **homicide rates per 100k population** across OECD countries, using an OECD dataset. The analysis combines classical statistical regression (OLS) with machine learning (Random Forest) to both interpret relationships and assess predictive performance.

## Target Variable

- `Homicides_per_100k`

## Methodology

1. **Data Preparation** — Loads the OECD dataset and applies a log transformation to `GDP_per_capita` for better interpretability.
2. **Descriptive Statistics** — Computes summary statistics (mean, std, skewness, missing values) for the key analysis variables and exports them to Excel.
3. **OLS Regression**
   - A base linear regression model using all relevant predictors.
   - An enhanced model that adds an interaction term between `Unemployment` and `Health_Coverage_Index`.
4. **Random Forest Regression** *(optional, disabled by default)*
   - Runs multiple iterations with different random seeds to assess model stability.
   - Computes feature importance with uncertainty estimates (mean ± std) and 95% confidence intervals.
   - Compares performance against Linear Regression on a held-out test set.
5. **Model Evaluation** — R², MAE, and RMSE are reported for all models.

## Files

| File | Description |
|---|---|
| `SCRIPT.py` | Main analysis script |
| `OECD_Dataset_Regression_Ready.csv` | Dataset used for the analysis |
| `Παράγοντες που Οδηγούν στο Έγκλημα.pptx` | Presentation slides summarizing the findings |

## Requirements

```
pandas
numpy
statsmodels
matplotlib
seaborn
scikit-learn
scipy
openpyxl
```

Install with:
```bash
pip install pandas numpy statsmodels matplotlib seaborn scikit-learn scipy openpyxl
```

## How to Run

```bash
python SCRIPT.py
```

By default, the script runs the OLS regression analysis and descriptive statistics. To also run the Random Forest analysis with stability testing across multiple iterations, open `SCRIPT.py` and set:

```python
RUN_RANDOM_FOREST = True
```

at the top of the file. Note: this step can take a while to run depending on your machine.

## Output

Running the script generates:
- `descriptive_statistics.xlsx` — summary statistics for key variables
- `feature_importance_analysis.csv` — Random Forest feature importance rankings (if enabled)
- Console output with OLS model summaries, R²/MAE/RMSE metrics, and model comparisons

## Context

This project was developed as part of a university course in Topics in Data Science.

