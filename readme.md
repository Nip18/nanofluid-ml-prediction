# Predicting Thermophysical Properties of Nanofluids using Machine Learning

This repository contains the code and results for a 3rd semester team mini project focused on predicting thermophysical properties of nanofluids using machine learning algorithms.

## Project Overview
- Prediction of Heat Transfer Coefficient (HTC)
- Programmatic computation of Nusselt number
- Comparison of Random Forest and XGBoost regression models
- Evaluation using R², RMSE, and MAE
- Feature importance analysis

## Methods Used
- Random Forest Regressor
- XGBoost Regressor
- StandardScaler
- Label Encoding

## Dataset
The dataset consists of experimental nanofluid properties such as nanoparticle type, base fluid, volume fraction, temperature, flow velocity, and thermophysical parameters.
A sample dataset is provided. The full dataset was sourced from Kaggle.

## Results
Both models achieved high accuracy for HTC prediction (R² > 0.99). Feature importance analysis highlighted the role of flow velocity, temperature, and thermal conductivity.

## How to Run
```bash
pip install -r requirements.txt
python scripts/main_separate_models_report_fixed.py
