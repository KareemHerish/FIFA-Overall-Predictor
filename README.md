# ⚽ FIFA 22 Overall Rating Predictor

Predict a FIFA 22 player's **Overall rating** from their profile and attributes.
The project covers the full workflow: data cleaning, exploratory analysis, feature engineering,
model comparison, and a minimal Streamlit app for inference.

## Demo

```bash
streamlit run main.py
```

A single form takes the player's attributes and returns the predicted rating with its tier
(Low, Average, Good, Very good, World class).

## Results

15 regression models were trained on an 80/20 split (`random_state=42`).
The deployed model is a **Gradient Boosting** pipeline.

| Model | Test R² | RMSE |
| --- | --- | --- |
| Stacking | 0.966 | 1.17 |
| **Gradient Boosting (deployed)** | **0.965** | **1.20** |
| Bagging | 0.964 | 1.21 |
| SVR | 0.964 | 1.22 |
| Random Forest | 0.958 | 1.31 |
| Linear Regression | 0.874 | 2.27 |

The full comparison is in the notebook.

## Project structure

```
.
├── main.py                  # Streamlit app
├── models/
│   └── player_overall_model.pkl   # Preprocessing + Gradient Boosting pipeline
├── notebooks/
│   └── Player_Overall_Prediction.ipynb
├── data/
│   └── FIFA22_official_data.csv
├── reports/
│   └── training_log.csv     # Neural network training history
├── docs/
│   └── FIFA_22_Documentation.pdf
├── .streamlit/config.toml   # App theme
├── requirements.txt         # App dependencies
└── requirements-dev.txt     # Notebook dependencies
```

## Getting started

```bash
git clone https://github.com/<your-username>/fifa-overall-predictor.git
cd fifa-overall-predictor

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run main.py
```

To re-run the notebook, install the extra dependencies first:

```bash
pip install -r requirements-dev.txt
jupyter lab notebooks/Player_Overall_Prediction.ipynb
```

## Pipeline

1. **Cleaning**: parse money and unit strings, drop columns with over 90% missing values, impute the rest.
2. **Feature engineering**: BMI-based fitness level, split work rate, age/role/overall groups.
3. **Transforms**: `log1p` on `Value`, `Wage`, `Special` and `Release Clause`.
4. **Preprocessing**: ordinal encoding, one-hot encoding for `Position`, and standard scaling.
5. **Modeling**: 15 regressors compared, grid search on Gradient Boosting, plus a neural network.

## Deploy on Streamlit Community Cloud

1. Push the repository to GitHub.
2. Create a new app on [share.streamlit.io](https://share.streamlit.io) and select `main.py`.
3. Deploy. Dependencies are read from `requirements.txt`.

`scikit-learn` is pinned to `1.6.1`, the version used to train the saved model.

## Data

FIFA 22 player ratings dataset. See `docs/FIFA_22_Documentation.pdf` for the column descriptions.
