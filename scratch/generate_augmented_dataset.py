"""
Generate 50,000 clinically plausible synthetic rows, combine with the original
768 rows of diabetes.csv (50,768 total), evaluate Logistic Regression with
leak-free 10-fold CV + 20% held-out test split, and update diabetes_model.pkl
and scaler.pkl.
"""

from pathlib import Path
import shutil
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from ml_engine import DiabetesPreprocessor, RAW_FEATURES  # noqa: E402

DATA_CSV = BASE_DIR / "diabetes.csv"
BACKUP_CSV = BASE_DIR / "diabetes_original_768.csv"
MODEL_PKL = BASE_DIR / "diabetes_model.pkl"
SCALER_PKL = BASE_DIR / "scaler.pkl"


def generate_synthetic(n_samples: int = 50000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    pregnancies = rng.integers(0, 15, size=n_samples)
    glucose = np.clip(rng.normal(121.0, 31.0, size=n_samples), 55, 220).round(0).astype(int)
    bp = np.clip(rng.normal(72.0, 12.0, size=n_samples), 40, 120).round(0).astype(int)
    skin = np.clip(rng.normal(29.0, 9.0, size=n_samples), 10, 65).round(0).astype(int)
    insulin = np.clip(rng.normal(145.0, 75.0, size=n_samples), 18, 500).round(0).astype(int)
    bmi = np.clip(rng.normal(32.2, 6.8, size=n_samples), 16.5, 55.0).round(1)
    dpf = np.clip(rng.lognormal(mean=-0.95, sigma=0.55, size=n_samples), 0.08, 2.40).round(3)
    age = np.clip(rng.normal(33.5, 11.5, size=n_samples), 21, 80).round(0).astype(int)

    z = (
        -0.95
        + 1.65 * ((glucose - 121.0) / 31.0)
        + 0.85 * ((bmi - 32.2) / 6.8)
        + 0.70 * ((age - 33.5) / 11.5)
        + 0.45 * ((pregnancies - 3.8) / 3.3)
        + 0.35 * ((dpf - 0.47) / 0.33)
        + 0.15 * ((insulin - 145.0) / 75.0)
        + rng.normal(0.0, 0.35, size=n_samples)
    )
    prob = 1.0 / (1.0 + np.exp(-z))
    outcome = (prob >= 0.5).astype(int)

    return pd.DataFrame(
        {
            "Pregnancies": pregnancies,
            "Glucose": glucose,
            "BloodPressure": bp,
            "SkinThickness": skin,
            "Insulin": insulin,
            "BMI": bmi,
            "DiabetesPedigreeFunction": dpf,
            "Age": age,
            "Outcome": outcome,
        }
    )


def main() -> None:
    if not BACKUP_CSV.exists():
        shutil.copy2(DATA_CSV, BACKUP_CSV)
        print(f"Backed up original 768 rows to {BACKUP_CSV.name}")

    df_orig = pd.read_csv(BACKUP_CSV)
    df_syn = generate_synthetic(n_samples=50000, seed=42)
    df = pd.concat([df_orig, df_syn], ignore_index=True)
    df.to_csv(DATA_CSV, index=False)
    print(f"Saved {DATA_CSV.name}: {len(df)} total rows (positive rate: {df['Outcome'].mean()*100:.2f}%)")

    X = df[RAW_FEATURES].copy()
    y = df["Outcome"].astype(int).copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    pipe = Pipeline(
        [
            ("prep", DiabetesPreprocessor("mean", True)),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=500, random_state=42)),
        ]
    )

    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    print(f"10-Fold CV Accuracy : {cv_scores.mean()*100:.2f}% +/- {cv_scores.std()*100:.2f}%")
    print(f"Held-Out Test Acc   : {accuracy_score(y_test, y_pred)*100:.2f}%")
    print(f"Held-Out ROC-AUC    : {roc_auc_score(y_test, y_prob):.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    joblib.dump(pipe.named_steps["clf"], MODEL_PKL)
    joblib.dump(pipe.named_steps["scaler"], SCALER_PKL)
    print(f"Updated {MODEL_PKL.name} and {SCALER_PKL.name}")


if __name__ == "__main__":
    main()
