"""Streamlit app: predict a FIFA 22 player's Overall rating."""
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "models" / "player_overall_model.pkl"

FEET = ["Right", "Left"]
WORK_RATES = [f"{a}/{d}" for a, d in product(["High", "Medium", "Low"], repeat=2)]
LOG_COLUMNS = ["Value", "Wage", "Special", "Release_Clause"]

# column, label, min, max, default, step
NUMERIC_FIELDS = [
    ("Potential", "Potential", 40, 99, 80, 1),
    ("Special", "Special", 500, 2500, 1800, 10),
    ("International_Reputation", "Intl. reputation", 1, 5, 1, 1),
    ("Value", "Value (€)", 0, 300_000_000, 5_000_000, 100_000),
    ("Wage", "Wage (€)", 0, 1_000_000, 20_000, 1_000),
    ("Release_Clause", "Release clause (€)", 0, 600_000_000, 10_000_000, 100_000),
    ("Height", "Height (cm)", 140, 220, 180, 1),
    ("Weight", "Weight (kg)", 40, 130, 75, 1),
    ("Weak_Foot", "Weak foot", 1, 5, 3, 1),
    ("Skill_Moves", "Skill moves", 1, 5, 2, 1),
    ("Crossing", "Crossing", 1, 99, 60, 1),
    ("Finishing", "Finishing", 1, 99, 60, 1),
    ("SprintSpeed", "Sprint speed", 1, 99, 70, 1),
    ("Agility", "Agility", 1, 99, 70, 1),
    ("Stamina", "Stamina", 1, 99, 70, 1),
    ("Strength", "Strength", 1, 99, 70, 1),
]

TIERS = [(60, "Low"), (70, "Average"), (80, "Good"), (90, "Very good"), (100, "World class")]

CSS = """
<style>
#MainMenu, footer, header {visibility: hidden;}
.block-container {max-width: 760px; padding-top: 4rem;}
h1, [data-testid="stHeading"] h1 {font-family: Georgia, 'Times New Roman', serif !important;
    font-weight: 400 !important; font-size: 2.4rem !important; text-align: center;
    padding-bottom: 1.5rem;}
[data-testid="stForm"] {background: #fff; border: 1px solid #E8E6DC;
    border-radius: 18px; padding: 1.6rem; box-shadow: 0 2px 12px rgba(20,20,19,.04);}
[data-baseweb="input"], [data-baseweb="select"] > div {border-radius: 10px;}
label p {font-size: .82rem; color: #6B6A64;}
.stButton button, [data-testid="stFormSubmitButton"] button {
    border-radius: 12px; height: 2.9rem; font-weight: 500;}
.result {text-align: center; margin-top: 2rem;}
.result .rating {font-family: Georgia, 'Times New Roman', serif;
    font-size: 6rem; line-height: 1; color: #C96442;}
.result .tier {color: #6B6A64; margin-top: .5rem; font-size: 1.05rem;}
</style>
"""


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def fitness_level(height_cm: float, weight_kg: float) -> str:
    bmi = weight_kg / (height_cm / 100) ** 2
    if bmi < 18.5:
        return "Underweight"
    if bmi < 25:
        return "Fit"
    if bmi < 30:
        return "Overweight"
    return "Obese"


def tier_for(rating: int) -> str:
    return next(name for limit, name in TIERS if rating < limit)


def build_features(model, values: dict) -> pd.DataFrame:
    """Apply the same preprocessing used in training and order the columns."""
    attacking, defensive = values.pop("Work_Rate").split("/")
    values["Attacking_WorkRate"] = attacking
    values["Defensive_WorkRate"] = defensive
    values["Fitness_level"] = fitness_level(values["Height"], values["Weight"])
    for col in LOG_COLUMNS:
        values[col] = np.log1p(values[col])
    return pd.DataFrame([values])[list(model.feature_names_in_)]


def positions(model) -> list[str]:
    encoder = model.named_steps["preprocessor"].named_transformers_["ohe"]
    return [p for p in encoder.categories_[0] if p not in ("SUB", "RES")]


def main():
    st.set_page_config(page_title="FIFA Overall Predictor", page_icon="⚽")
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("FIFA Overall Predictor")

    model = load_model()
    position_options = positions(model)

    with st.form("player"):
        cols = st.columns(3)
        values = {
            "Position": cols[0].selectbox("Position", position_options, index=position_options.index("CM")),
            "Preferred_Foot": cols[1].selectbox("Preferred foot", FEET),
            "Work_Rate": cols[2].selectbox("Work rate", WORK_RATES, index=WORK_RATES.index("Medium/Medium")),
        }
        for i, (col, label, low, high, default, step) in enumerate(NUMERIC_FIELDS):
            values[col] = cols[i % 3].number_input(label, low, high, default, step)
        submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

    if submitted:
        rating = int(np.clip(round(model.predict(build_features(model, values))[0]), 0, 99))
        st.markdown(
            f'<div class="result"><div class="rating">{rating}</div>'
            f'<div class="tier">{tier_for(rating)}</div></div>',
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
