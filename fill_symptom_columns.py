"""
Fill symptom columns in survey.csv with random integers 1–5 (inclusive).
Re-run after editing SEED if you need a new draw; then retrain with model.py.
"""
import numpy as np
import pandas as pd

SEED = 42
SURVEY_PATH = "survey.csv"
COLS = [
    "interest_loss",
    "persistent_sadness",
    "panic_attacks",
    "self_harm_thoughts",
    "appetite_change",
]


def main() -> None:
    df = pd.read_csv(SURVEY_PATH)
    rng = np.random.default_rng(SEED)
    n = len(df)
    for c in COLS:
        df[c] = rng.integers(1, 6, size=n)
    df.to_csv(SURVEY_PATH, index=False)
    print(f"Wrote {n} rows to {SURVEY_PATH} (seed={SEED})")


if __name__ == "__main__":
    main()
