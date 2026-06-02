# Bird Migration Failure Prediction

## Overview
Binary classification pipeline to predict bird migration failure on a 
10,000-observation dataset. Built for Advanced Data Analytics course (2026).

## Key Results
| Model | Recall (Fail class) | AUC-ROC |
|-------|-------------------|---------|
| Logistic Regression | baseline | - |
| Random Forest (tuned) | - | - |
| **XGBoost (tuned)** | **0.87** | best |

- Decision threshold optimized to **0.56** via Stratified 5-fold CV (1,080 runs)
- SHAP group analysis: **Behavioral 43.8%** > Environmental 30.7% > Technological 25.5%

## Tech Stack
`Python` `XGBoost` `scikit-learn` `SHAP` `pandas` `numpy` `matplotlib`

## Structure
├── Bird_Migration.ipynb   # Full pipeline: EDA → Modeling → SHAP
└── README.md

## How to Run
```bash
pip install xgboost shap scikit-learn pandas numpy matplotlib gdown
```
Open `Bird_Migration.ipynb` in Jupyter or Google Colab.  
Data loads automatically from Google Drive via `gdown`.
