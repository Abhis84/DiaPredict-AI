"""
Diabetes Risk Prediction & ML Analytics Engine.

Encapsulates data loading, preprocessing (zero-value imputation & interaction
feature engineering matching lgstc-rgrsn.ipynb), saved model inference,
local/global explainability, counterfactual suggestions, batch CSV scoring,
multi-model stratified benchmarking, custom model training, and EDA payloads.
"""

from __future__ import annotations

import io
import math
from pathlib import Path
import threading
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "diabetes.csv"
SAVED_MODEL_PATH = BASE_DIR / "diabetes_model.pkl"
SAVED_SCALER_PATH = BASE_DIR / "scaler.pkl"
SAVED_RF_MODEL_PATH = BASE_DIR / "diabetes_rf_model.pkl"
SAVED_RF_SCALER_PATH = BASE_DIR / "rf_scaler.pkl"

RAW_FEATURES: list[str] = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

ENGINEERED_FEATURES: list[str] = ["GlucoseBMI", "GlucoseAge"]
ALL_FEATURES: list[str] = RAW_FEATURES + ENGINEERED_FEATURES
INVALID_ZERO_COLS: list[str] = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]

FEATURE_METADATA: dict[str, dict[str, Any]] = {
    "Pregnancies": {
        "label": "Pregnancies",
        "unit": "count",
        "min": 0,
        "max": 20,
        "step": 1,
        "default": 2,
        "normal_range": "0 – 6",
        "allow_zero": True,
        "description": "Number of times pregnant.",
    },
    "Glucose": {
        "label": "Plasma Glucose",
        "unit": "mg/dL",
        "min": 0,
        "max": 250,
        "step": 1,
        "default": 115,
        "normal_range": "70 – 139 mg/dL (2-hr OGTT)",
        "allow_zero": False,
        "description": "Plasma glucose concentration at 2 hours in an oral glucose tolerance test.",
    },
    "BloodPressure": {
        "label": "Blood Pressure (Diastolic)",
        "unit": "mm Hg",
        "min": 0,
        "max": 140,
        "step": 1,
        "default": 72,
        "normal_range": "60 – 80 mm Hg",
        "allow_zero": False,
        "description": "Diastolic blood pressure measurement.",
    },
    "SkinThickness": {
        "label": "Triceps Skinfold Thickness",
        "unit": "mm",
        "min": 0,
        "max": 100,
        "step": 1,
        "default": 26,
        "normal_range": "10 – 40 mm",
        "allow_zero": False,
        "description": "Triceps skinfold thickness used to estimate body fat reserves.",
    },
    "Insulin": {
        "label": "2-Hour Serum Insulin",
        "unit": "µU/mL",
        "min": 0,
        "max": 900,
        "step": 1,
        "default": 120,
        "normal_range": "16 – 166 µU/mL",
        "allow_zero": False,
        "description": "2-Hour serum insulin concentration.",
    },
    "BMI": {
        "label": "Body Mass Index (BMI)",
        "unit": "kg/m²",
        "min": 0.0,
        "max": 70.0,
        "step": 0.1,
        "default": 28.5,
        "normal_range": "18.5 – 24.9 kg/m²",
        "allow_zero": False,
        "description": "Weight in kg divided by height in meters squared.",
    },
    "DiabetesPedigreeFunction": {
        "label": "Diabetes Pedigree Function",
        "unit": "score",
        "min": 0.05,
        "max": 2.5,
        "step": 0.01,
        "default": 0.42,
        "normal_range": "0.08 – 0.65",
        "allow_zero": True,
        "description": "Genetic & familial diabetes risk score based on family history.",
    },
    "Age": {
        "label": "Age",
        "unit": "years",
        "min": 18,
        "max": 100,
        "step": 1,
        "default": 32,
        "normal_range": "21 – 81 years (dataset)",
        "allow_zero": True,
        "description": "Patient age in years.",
    },
}

PATIENT_PRESETS: list[dict[str, Any]] = [
    {
        "id": "low_risk",
        "name": "Healthy / Low Risk",
        "badge": "Low Risk",
        "values": {
            "Pregnancies": 1,
            "Glucose": 92,
            "BloodPressure": 68,
            "SkinThickness": 22,
            "Insulin": 85,
            "BMI": 23.4,
            "DiabetesPedigreeFunction": 0.24,
            "Age": 25,
        },
    },
    {
        "id": "borderline",
        "name": "Borderline / Pre-Diabetic",
        "badge": "Moderate",
        "values": {
            "Pregnancies": 3,
            "Glucose": 134,
            "BloodPressure": 78,
            "SkinThickness": 30,
            "Insulin": 155,
            "BMI": 31.8,
            "DiabetesPedigreeFunction": 0.52,
            "Age": 39,
        },
    },
    {
        "id": "high_risk",
        "name": "Elevated Metabolic Risk",
        "badge": "High Risk",
        "values": {
            "Pregnancies": 7,
            "Glucose": 176,
            "BloodPressure": 88,
            "SkinThickness": 36,
            "Insulin": 240,
            "BMI": 38.6,
            "DiabetesPedigreeFunction": 0.94,
            "Age": 52,
        },
    },
    {
        "id": "missing_zeros",
        "name": "Incomplete Labs (Zero Imputation)",
        "badge": "Imputed",
        "values": {
            "Pregnancies": 4,
            "Glucose": 148,
            "BloodPressure": 72,
            "SkinThickness": 0,
            "Insulin": 0,
            "BMI": 33.6,
            "DiabetesPedigreeFunction": 0.63,
            "Age": 45,
        },
    },
]


class DiabetesPreprocessor(BaseEstimator, TransformerMixin):
    """Leak-free scikit-learn transformer for zero imputation + interaction features."""

    def __init__(
        self,
        impute_strategy: str = "mean",
        use_engineered_features: bool = True,
    ) -> None:
        self.impute_strategy = impute_strategy
        self.use_engineered_features = use_engineered_features

    def fit(self, X: pd.DataFrame, y: Any = None) -> "DiabetesPreprocessor":
        df = self._ensure_df(X).copy()
        self.impute_values_: dict[str, float] = {}
        if self.impute_strategy in ("mean", "median"):
            for col in INVALID_ZERO_COLS:
                series = pd.to_numeric(df[col], errors="coerce").replace(0, np.nan)
                val = series.mean() if self.impute_strategy == "mean" else series.median()
                self.impute_values_[col] = float(val) if not np.isnan(val) else 0.0
        self.feature_names_out_ = (
            list(ALL_FEATURES) if self.use_engineered_features else list(RAW_FEATURES)
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = self._ensure_df(X).copy()
        for col in RAW_FEATURES:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
        if self.impute_strategy in ("mean", "median"):
            for col in INVALID_ZERO_COLS:
                fill_val = self.impute_values_.get(col, 0.0)
                df[col] = df[col].replace(0, np.nan).fillna(fill_val)
        else:
            df = df.fillna(0.0)

        if self.use_engineered_features:
            df["GlucoseBMI"] = df["Glucose"] * df["BMI"]
            df["GlucoseAge"] = df["Glucose"] * df["Age"]
            return df[ALL_FEATURES]
        return df[RAW_FEATURES]

    @staticmethod
    def _ensure_df(X: Any) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X[RAW_FEATURES]
        return pd.DataFrame(X, columns=RAW_FEATURES)


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return default


def _build_estimator(name: str, params: dict[str, Any] | None = None) -> BaseEstimator:
    p = params or {}
    cw = p.get("class_weight") or None
    if cw == "none":
        cw = None

    if name == "Logistic Regression":
        c_val = float(p.get("C", 1.0))
        max_iter = int(p.get("max_iter", 500))
        if c_val <= 0 or max_iter < 1:
            raise ValueError("Logistic Regression requires C > 0 and max_iter >= 1.")
        return LogisticRegression(
            C=c_val,
            max_iter=max_iter,
            class_weight=cw,
            random_state=42,
        )
    if name == "Decision Tree":
        max_depth = p.get("max_depth", 4)
        max_depth = None if max_depth in (None, "", 0, "None") else int(max_depth)
        min_leaf = int(p.get("min_samples_leaf", 4))
        if (max_depth is not None and max_depth < 1) or min_leaf < 1:
            raise ValueError("Decision Tree requires max_depth >= 1 and min_samples_leaf >= 1.")
        return DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_leaf=min_leaf,
            criterion=str(p.get("criterion", "gini")),
            class_weight=cw,
            random_state=42,
        )
    if name == "Random Forest":
        max_depth = p.get("max_depth", 5)
        max_depth = None if max_depth in (None, "", 0, "None") else int(max_depth)
        n_est = int(p.get("n_estimators", 250))
        min_leaf = int(p.get("min_samples_leaf", 4))
        if n_est < 1 or (max_depth is not None and max_depth < 1) or min_leaf < 1:
            raise ValueError("Random Forest requires n_estimators >= 1, max_depth >= 1, and min_samples_leaf >= 1.")
        return RandomForestClassifier(
            n_estimators=n_est,
            max_depth=max_depth,
            min_samples_leaf=min_leaf,
            class_weight=cw,
            random_state=42,
        )
    if name == "KNN":
        n_neighbors = int(p.get("n_neighbors", 7))
        if n_neighbors < 1:
            raise ValueError("KNN requires n_neighbors >= 1.")
        return KNeighborsClassifier(
            n_neighbors=n_neighbors,
            weights=str(p.get("weights", "uniform")),
        )
    if name == "SVM":
        c_val = float(p.get("C", 1.0))
        if c_val <= 0:
            raise ValueError("SVM requires C > 0.")
        return SVC(
            C=c_val,
            kernel=str(p.get("kernel", "rbf")),
            probability=True,
            class_weight=cw,
            random_state=42,
        )
    if name == "Naive Bayes":
        vs = float(p.get("var_smoothing", 1e-9))
        if vs <= 0:
            raise ValueError("Naive Bayes requires var_smoothing > 0.")
        return GaussianNB(var_smoothing=vs)
    raise ValueError(f"Unsupported model: {name}")


class DiabetesMLEngine:
    """Central service managing dataset, active model, predictions, benchmarks, and training."""

    def __init__(self, store: Any = None) -> None:
        self.store = store
        self.df = pd.read_csv(DATA_PATH)
        self.saved_model = joblib.load(SAVED_MODEL_PATH)
        self.saved_scaler = joblib.load(SAVED_SCALER_PATH)

        scaler_features = list(
            getattr(self.saved_scaler, "feature_names_in_", ALL_FEATURES)
        )
        self.saved_impute_means: dict[str, float] = {
            col: float(self.saved_scaler.mean_[scaler_features.index(col)])
            for col in INVALID_ZERO_COLS
            if col in scaler_features
        }

        # Built-in models (Logistic Regression + Random Forest)
        self.builtin_models: dict[str, dict[str, Any]] = {
            "saved_logreg": {
                "id": "saved_logreg",
                "name": "Logistic Regression (Saved Notebook Model)",
                "algorithm": "Logistic Regression",
                "source": "diabetes_model.pkl + scaler.pkl",
                "use_engineered_features": True,
                "impute_strategy": "mean",
                "impute_values": dict(self.saved_impute_means),
                "feature_names": list(scaler_features),
                "model": self.saved_model,
                "scaler": self.saved_scaler,
            }
        }
        if SAVED_RF_MODEL_PATH.is_file() and SAVED_RF_SCALER_PATH.is_file():
            rf_model = joblib.load(SAVED_RF_MODEL_PATH)
            rf_scaler = joblib.load(SAVED_RF_SCALER_PATH)
            rf_features = list(getattr(rf_scaler, "feature_names_in_", ALL_FEATURES))
            rf_impute_means = {
                col: float(rf_scaler.mean_[rf_features.index(col)])
                for col in INVALID_ZERO_COLS
                if col in rf_features
            }
            self.builtin_models["saved_rf"] = {
                "id": "saved_rf",
                "name": "Random Forest (Trained Model)",
                "algorithm": "Random Forest",
                "source": "diabetes_rf_model.pkl + rf_scaler.pkl",
                "use_engineered_features": True,
                "impute_strategy": "mean",
                "impute_values": rf_impute_means,
                "feature_names": rf_features,
                "model": rf_model,
                "scaler": rf_scaler,
            }

        self.active_model_info: dict[str, Any] = self.builtin_models["saved_logreg"]
        self.custom_models: dict[str, dict[str, Any]] = {}
        self._benchmark_cache: dict[str, Any] | None = None
        self._state_lock = threading.Lock()
        self._load_persisted_models()

    def _load_persisted_models(self) -> None:
        if not self.store:
            return
        from storage import SAVED_MODELS_DIR

        for rec in self.store.list_custom_models():
            mp = Path(rec["model_path"])
            sp = Path(rec["scaler_path"])
            if not mp.is_file():
                mp = SAVED_MODELS_DIR / mp.name
            if not sp.is_file():
                sp = SAVED_MODELS_DIR / sp.name
            if mp.is_file() and sp.is_file():
                try:
                    self.custom_models[rec["id"]] = {
                        "id": rec["id"],
                        "name": rec["name"],
                        "algorithm": rec["algorithm"],
                        "source": rec["source"],
                        "use_engineered_features": rec["use_engineered_features"],
                        "impute_strategy": rec["impute_strategy"],
                        "impute_values": rec["impute_values"],
                        "feature_names": rec["feature_names"],
                        "model": joblib.load(mp),
                        "scaler": joblib.load(sp),
                        "metrics": rec["metrics"],
                        "params": rec["params"],
                    }
                except Exception as exc:  # noqa: BLE001
                    print(f"[ML] Warning: failed to load persisted model {rec['id']}: {exc}")

    def get_metadata(self) -> dict[str, Any]:
        return {
            "dataset_rows": int(len(self.df)),
            "dataset_cols": int(len(self.df.columns)),
            "positive_count": int((self.df["Outcome"] == 1).sum()),
            "negative_count": int((self.df["Outcome"] == 0).sum()),
            "features": FEATURE_METADATA,
            "raw_features": RAW_FEATURES,
            "engineered_features": ENGINEERED_FEATURES,
            "invalid_zero_cols": INVALID_ZERO_COLS,
            "presets": PATIENT_PRESETS,
            "active_model": self._serialize_model_summary(self.active_model_info),
            "available_models": [
                self._serialize_model_summary(m)
                for m in self.builtin_models.values()
            ]
            + [
                self._serialize_model_summary(m)
                for m in self.custom_models.values()
            ],
        }

    def _saved_summary(self) -> dict[str, Any]:
        return {
            "id": "saved_logreg",
            "name": "Logistic Regression (Saved Notebook Model)",
            "algorithm": "Logistic Regression",
            "source": "diabetes_model.pkl + scaler.pkl",
            "use_engineered_features": True,
            "impute_strategy": "mean",
            "is_active": self.active_model_info["id"] == "saved_logreg",
        }

    def _serialize_model_summary(self, info: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": info["id"],
            "name": info["name"],
            "algorithm": info["algorithm"],
            "source": info["source"],
            "use_engineered_features": info["use_engineered_features"],
            "impute_strategy": info["impute_strategy"],
            "is_active": info["id"] == self.active_model_info["id"],
            "metrics": info.get("metrics"),
        }

    def get_random_patient(self, outcome_filter: int | None = None) -> dict[str, Any]:
        subset = self.df
        if outcome_filter in (0, 1):
            subset = self.df[self.df["Outcome"] == outcome_filter]
        row = subset.sample(n=1).iloc[0]
        return {
            "values": {
                col: (
                    float(row[col])
                    if col in ("BMI", "DiabetesPedigreeFunction")
                    else int(row[col])
                )
                for col in RAW_FEATURES
            },
            "actual_outcome": int(row["Outcome"]),
        }

    def _prepare_frame(
        self,
        df_raw: pd.DataFrame,
        model_info: dict[str, Any],
        impute_zeros: bool = True,
    ) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
        df = df_raw[RAW_FEATURES].copy()
        for col in RAW_FEATURES:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

        imputations: list[dict[str, Any]] = []
        impute_values = model_info["impute_values"]
        if impute_zeros and model_info["impute_strategy"] != "none":
            for col in INVALID_ZERO_COLS:
                fill_val = impute_values.get(col, 0.0)
                mask = df[col].isna() | (df[col] == 0)
                if len(df) == 1 and bool(mask.iloc[0]):
                    imputations.append(
                        {
                            "feature": col,
                            "original": 0.0 if pd.isna(df[col].iloc[0]) else float(df[col].iloc[0]),
                            "imputed": round(fill_val, 2),
                        }
                    )
                df.loc[mask, col] = fill_val
        else:
            df = df.fillna(0.0)

        if model_info["use_engineered_features"]:
            df["GlucoseBMI"] = df["Glucose"] * df["BMI"]
            df["GlucoseAge"] = df["Glucose"] * df["Age"]
            df = df[ALL_FEATURES]
        else:
            df = df[RAW_FEATURES]
        return df, imputations

    def _predict_df(
        self,
        df_processed: pd.DataFrame,
        model_info: dict[str, Any],
    ) -> np.ndarray:
        scaler = model_info["scaler"]
        model = model_info["model"]
        scaled = scaler.transform(df_processed)
        if hasattr(model, "predict_proba"):
            return model.predict_proba(scaled)[:, 1]
        if hasattr(model, "decision_function"):
            scores = model.decision_function(scaled)
            return 1.0 / (1.0 + np.exp(-scores))
        return model.predict(scaled).astype(float)

    def predict_single(
        self,
        payload: dict[str, Any],
        threshold: float = 0.5,
        impute_zeros: bool = True,
        model_id: str | None = None,
    ) -> dict[str, Any]:
        model_info = self._resolve_model(model_id)
        row = {col: _safe_float(payload.get(col, FEATURE_METADATA[col]["default"])) for col in RAW_FEATURES}
        raw_df = pd.DataFrame([row])

        processed_df, imputations = self._prepare_frame(raw_df, model_info, impute_zeros=impute_zeros)
        prob = float(self._predict_df(processed_df, model_info)[0])
        prediction = int(prob >= threshold)

        if prob < 0.30:
            risk_tier = "Low Risk"
        elif prob < 0.60:
            risk_tier = "Moderate Risk"
        else:
            risk_tier = "High Risk"

        contributions = self._explain_single(processed_df, prob, model_info)
        counterfactuals = self._generate_counterfactuals(row, prob, model_info, impute_zeros)

        return {
            "probability": round(prob, 4),
            "probability_pct": round(prob * 100.0, 2),
            "prediction": prediction,
            "prediction_label": "Diabetes Positive" if prediction == 1 else "Diabetes Negative",
            "risk_tier": risk_tier,
            "threshold": round(threshold, 2),
            "impute_zeros": impute_zeros,
            "model_used": self._serialize_model_summary(model_info),
            "processed_features": {
                k: round(float(processed_df.iloc[0][k]), 3) for k in processed_df.columns
            },
            "imputations": imputations,
            "contributions": contributions,
            "counterfactuals": counterfactuals,
        }

    def _resolve_model(self, model_id: str | None) -> dict[str, Any]:
        if not model_id or model_id == self.active_model_info["id"]:
            return self.active_model_info
        if model_id in self.builtin_models:
            return self.builtin_models[model_id]
        if model_id in self.custom_models:
            return self.custom_models[model_id]
        raise ValueError(f"Unknown model_id: {model_id}")

    def _explain_single(
        self,
        processed_df: pd.DataFrame,
        base_prob: float,
        model_info: dict[str, Any],
    ) -> list[dict[str, Any]]:
        scaler = model_info["scaler"]
        model = model_info["model"]
        features = list(processed_df.columns)
        scaled = scaler.transform(processed_df)[0]

        contribs: list[dict[str, Any]] = []
        if hasattr(model, "coef_"):
            coefs = model.coef_[0]
            for idx, feat in enumerate(features):
                impact = float(coefs[idx] * scaled[idx])
                contribs.append(
                    {
                        "feature": feat,
                        "value": round(float(processed_df.iloc[0][feat]), 3),
                        "z_score": round(float(scaled[idx]), 2),
                        "impact": round(impact, 4),
                        "unit_type": "log-odds",
                        "direction": "increases" if impact >= 0 else "decreases",
                    }
                )
        else:
            # Model-agnostic baseline-ablation explainability (replace feature's z-score with 0 = training mean)
            for idx, feat in enumerate(features):
                perturbed = scaled.copy()
                perturbed[idx] = 0.0
                if hasattr(model, "predict_proba"):
                    p_baseline = float(model.predict_proba(perturbed.reshape(1, -1))[0, 1])
                else:
                    p_baseline = float(model.predict(perturbed.reshape(1, -1))[0])
                impact = float((base_prob - p_baseline) * 100.0)
                contribs.append(
                    {
                        "feature": feat,
                        "value": round(float(processed_df.iloc[0][feat]), 3),
                        "z_score": round(float(scaled[idx]), 2),
                        "impact": round(impact, 2),
                        "unit_type": "% prob shift",
                        "direction": "increases" if impact >= 0 else "decreases",
                    }
                )

        contribs.sort(key=lambda item: abs(item["impact"]), reverse=True)
        return contribs

    def _generate_counterfactuals(
        self,
        raw_row: dict[str, float],
        base_prob: float,
        model_info: dict[str, Any],
        impute_zeros: bool,
    ) -> list[dict[str, Any]]:
        impute_values = model_info.get("impute_values", {})
        use_impute = impute_zeros and model_info.get("impute_strategy") != "none"
        effective_row = {
            col: (
                float(impute_values.get(col, 0.0))
                if (use_impute and col in INVALID_ZERO_COLS and raw_row[col] == 0)
                else float(raw_row[col])
            )
            for col in RAW_FEATURES
        }

        scenarios = []
        if effective_row["Glucose"] > 0:
            scenarios.append(("Glucose", max(70.0, effective_row["Glucose"] * 0.85), "15% lower Glucose"))
        if effective_row["BMI"] > 0:
            scenarios.append(("BMI", max(18.5, effective_row["BMI"] - 4.0), "BMI reduced by 4.0 kg/m²"))
        scenarios.append(("BloodPressure", 75.0, "Blood Pressure stabilized at 75 mm Hg"))
        scenarios.append(("Insulin", 110.0, "Insulin optimized to 110 µU/mL"))

        results: list[dict[str, Any]] = []
        for col, new_val, label in scenarios:
            from_val = effective_row[col]
            if abs(new_val - from_val) < 0.5:
                continue
            modified = dict(effective_row)
            modified[col] = round(new_val, 1)
            df_mod, _ = self._prepare_frame(pd.DataFrame([modified]), model_info, impute_zeros=impute_zeros)
            new_prob = float(self._predict_df(df_mod, model_info)[0])
            delta_pct = round((new_prob - base_prob) * 100.0, 2)
            results.append(
                {
                    "title": label,
                    "feature": col,
                    "from_value": round(from_val, 1),
                    "to_value": round(new_val, 1),
                    "new_probability_pct": round(new_prob * 100.0, 2),
                    "delta_pct": delta_pct,
                }
            )
        results.sort(key=lambda item: item["delta_pct"])
        return results

    def predict_batch_csv(
        self,
        csv_text: str,
        threshold: float = 0.5,
        impute_zeros: bool = True,
        model_id: str | None = None,
    ) -> dict[str, Any]:
        df_in = pd.read_csv(io.StringIO(csv_text))
        if df_in.empty:
            raise ValueError("CSV contains no patient rows.")
        missing_cols = [c for c in RAW_FEATURES if c not in df_in.columns]
        if missing_cols:
            raise ValueError(f"CSV is missing required feature columns: {', '.join(missing_cols)}")

        model_info = self._resolve_model(model_id)
        processed_df, _ = self._prepare_frame(df_in, model_info, impute_zeros=impute_zeros)
        probs = self._predict_df(processed_df, model_info)
        preds = (probs >= threshold).astype(int)

        records: list[dict[str, Any]] = []
        has_outcome = "Outcome" in df_in.columns
        probs_pct = np.round(probs * 100.0, 2)
        tiers = np.where(probs < 0.30, "Low Risk", np.where(probs < 0.60, "Moderate Risk", "High Risk"))
        raw_dicts = df_in[RAW_FEATURES].apply(pd.to_numeric, errors="coerce").fillna(0.0).round(3).to_dict(orient="records")
        outcomes = (
            pd.to_numeric(df_in["Outcome"], errors="coerce").fillna(0).astype(int).tolist()
            if has_outcome
            else None
        )
        for idx, rec_raw in enumerate(raw_dicts):
            pred_val = int(preds[idx])
            rec = {
                "row": idx + 1,
                **rec_raw,
                "probability_pct": float(probs_pct[idx]),
                "prediction": pred_val,
                "prediction_label": "Positive" if pred_val == 1 else "Negative",
                "risk_tier": str(tiers[idx]),
            }
            if outcomes is not None:
                rec["actual_outcome"] = outcomes[idx]
            records.append(rec)

        eval_metrics = None
        if has_outcome:
            y_true = pd.to_numeric(df_in["Outcome"], errors="coerce").fillna(0).astype(int).values
            cm = confusion_matrix(y_true, preds, labels=[0, 1])
            eval_metrics = {
                "accuracy_pct": round(float(accuracy_score(y_true, preds)) * 100.0, 2),
                "precision_pct": round(float(precision_score(y_true, preds, zero_division=0)) * 100.0, 2),
                "recall_pct": round(float(recall_score(y_true, preds, zero_division=0)) * 100.0, 2),
                "f1_pct": round(float(f1_score(y_true, preds, zero_division=0)) * 100.0, 2),
                "auc": round(float(roc_auc_score(y_true, probs)), 4) if len(np.unique(y_true)) > 1 else None,
                "confusion_matrix": cm.tolist(),
            }

        positive_count = int(preds.sum())
        return {
            "total_rows": int(len(df_in)),
            "positive_count": positive_count,
            "negative_count": int(len(df_in) - positive_count),
            "positive_rate_pct": round(positive_count / max(1, len(df_in)) * 100.0, 2),
            "avg_probability_pct": round(float(np.mean(probs)) * 100.0, 2),
            "threshold": round(threshold, 2),
            "model_used": self._serialize_model_summary(model_info),
            "evaluation": eval_metrics,
            "rows": records,
        }

    def run_benchmark(
        self,
        test_size: float = 0.2,
        n_splits: int = 10,
        impute_strategy: str = "mean",
        use_engineered_features: bool = True,
    ) -> dict[str, Any]:
        cache_key = f"{test_size}_{n_splits}_{impute_strategy}_{use_engineered_features}"
        if self._benchmark_cache and self._benchmark_cache.get("cache_key") == cache_key:
            return self._benchmark_cache

        df_bench = self.df
        if len(df_bench) > 2000:
            df_bench = df_bench.sample(n=2000, random_state=42)
        X = df_bench[RAW_FEATURES].copy()
        y = df_bench["Outcome"].astype(int).copy()
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )

        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        base_models = {
            "Logistic Regression": _build_estimator("Logistic Regression", {"C": 10.0, "max_iter": 1000}),
            "Decision Tree": _build_estimator("Decision Tree", {"max_depth": 4, "min_samples_leaf": 5}),
            "Random Forest": _build_estimator("Random Forest", {"n_estimators": 200, "max_depth": 5, "min_samples_leaf": 4}),
            "KNN": _build_estimator("KNN", {"n_neighbors": 7}),
            "SVM": _build_estimator("SVM", {"kernel": "rbf", "C": 1.0}),
            "Naive Bayes": _build_estimator("Naive Bayes"),
        }

        leaderboard: list[dict[str, Any]] = []
        roc_curves: list[dict[str, Any]] = []
        pr_curves: list[dict[str, Any]] = []
        model_details: dict[str, Any] = {}

        for name, estimator in base_models.items():
            pipe = Pipeline(
                [
                    ("prep", DiabetesPreprocessor(impute_strategy, use_engineered_features)),
                    ("scaler", StandardScaler()),
                    ("clf", clone(estimator)),
                ]
            )
            cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
            pipe.fit(X_train, y_train)

            train_pred = pipe.predict(X_train)
            test_pred = pipe.predict(X_test)
            test_prob = pipe.predict_proba(X_test)[:, 1]

            fpr, tpr, _ = roc_curve(y_test, test_prob)
            roc_auc_val = auc(fpr, tpr)
            prec_curve, rec_curve, _ = precision_recall_curve(y_test, test_prob)

            # Downsample curve points smoothly for crisp frontend charts
            roc_points = [
                {"fpr": round(float(f), 4), "tpr": round(float(t), 4)}
                for f, t in zip(fpr, tpr)
            ]
            pr_step = max(1, len(prec_curve) // 60)
            pr_points = [
                {"recall": round(float(r), 4), "precision": round(float(p), 4)}
                for p, r in zip(prec_curve[::pr_step], rec_curve[::pr_step])
            ]

            feat_names = ALL_FEATURES if use_engineered_features else RAW_FEATURES
            clf = pipe.named_steps["clf"]
            importances: list[dict[str, Any]] = []
            if hasattr(clf, "feature_importances_"):
                for fname, val in zip(feat_names, clf.feature_importances_):
                    importances.append({"feature": fname, "importance": round(float(val), 4)})
            elif hasattr(clf, "coef_"):
                abs_coef = np.abs(clf.coef_[0])
                norm = abs_coef / max(1e-9, abs_coef.sum())
                for fname, val in zip(feat_names, norm):
                    importances.append({"feature": fname, "importance": round(float(val), 4)})
            importances.sort(key=lambda item: item["importance"], reverse=True)

            cm = confusion_matrix(y_test, test_pred, labels=[0, 1]).tolist()
            full_prob = pipe.predict_proba(self.df[RAW_FEATURES])[:, 1]
            entry = {
                "model": name,
                "train_accuracy_pct": round(float(accuracy_score(y_train, train_pred)) * 100.0, 2),
                "test_accuracy_pct": round(float(accuracy_score(y_test, test_pred)) * 100.0, 2),
                "cv_mean_pct": round(float(cv_scores.mean()) * 100.0, 2),
                "cv_std_pct": round(float(cv_scores.std()) * 100.0, 2),
                "precision_pct": round(float(precision_score(y_test, test_pred, zero_division=0)) * 100.0, 2),
                "recall_pct": round(float(recall_score(y_test, test_pred, zero_division=0)) * 100.0, 2),
                "f1_pct": round(float(f1_score(y_test, test_pred, zero_division=0)) * 100.0, 2),
                "auc": round(float(roc_auc_val), 4),
            }
            leaderboard.append(entry)
            roc_curves.append({"model": name, "auc": round(float(roc_auc_val), 4), "points": roc_points})
            pr_curves.append({"model": name, "points": pr_points})
            model_details[name] = {
                "confusion_matrix": cm,
                "cv_fold_scores_pct": [round(float(s) * 100.0, 2) for s in cv_scores],
                "y_test": y_test.tolist(),
                "y_prob": [round(float(p), 4) for p in test_prob],
                "y_prob_full": [round(float(p), 4) for p in full_prob],
                "feature_importances": importances,
            }

        leaderboard.sort(key=lambda item: item["auc"], reverse=True)
        payload = {
            "cache_key": cache_key,
            "config": {
                "train_rows": int(len(X_train)),
                "test_rows": int(len(X_test)),
                "test_size": test_size,
                "n_splits": n_splits,
                "impute_strategy": impute_strategy,
                "use_engineered_features": use_engineered_features,
            },
            "leaderboard": leaderboard,
            "roc_curves": roc_curves,
            "pr_curves": pr_curves,
            "y_full": self.df["Outcome"].astype(int).tolist(),
            "model_details": model_details,
        }
        self._benchmark_cache = payload
        return payload

    def activate_model(self, model_id: str) -> dict[str, Any]:
        info = self._resolve_model(model_id)
        self.active_model_info = info
        return self._serialize_model_summary(info)

    def get_eda_summary(self) -> dict[str, Any]:
        df = self.df.copy()
        cols = list(df.columns)
        corr = df.corr(numeric_only=True).round(3)

        zero_audit = []
        for col in RAW_FEATURES:
            zeros = int((df[col] == 0).sum())
            zero_audit.append(
                {
                    "feature": col,
                    "zero_count": zeros,
                    "zero_pct": round(zeros / len(df) * 100.0, 2),
                    "invalid_zero": col in INVALID_ZERO_COLS,
                    "mean": round(float(df[col].mean()), 2),
                    "median": round(float(df[col].median()), 2),
                    "std": round(float(df[col].std()), 2),
                    "min": round(float(df[col].min()), 2),
                    "max": round(float(df[col].max()), 2),
                }
            )

        distributions: dict[str, Any] = {}
        for col in RAW_FEATURES:
            vals = df[col].values
            counts_all, bin_edges = np.histogram(vals, bins=14)
            counts_pos, _ = np.histogram(df[df["Outcome"] == 1][col].values, bins=bin_edges)
            counts_neg, _ = np.histogram(df[df["Outcome"] == 0][col].values, bins=bin_edges)
            distributions[col] = {
                "bins": [
                    f"{round(float(bin_edges[i]), 1)}–{round(float(bin_edges[i+1]), 1)}"
                    for i in range(len(counts_all))
                ],
                "negative": counts_neg.tolist(),
                "positive": counts_pos.tolist(),
            }

        sample_df = df if len(df) <= 1500 else df.sample(n=1500, random_state=42)
        scatter_points = (
            sample_df[RAW_FEATURES + ["Outcome"]]
            .round(3)
            .assign(Outcome=sample_df["Outcome"].astype(int))
            .to_dict(orient="records")
        )

        return {
            "shape": [int(df.shape[0]), int(df.shape[1])],
            "duplicates": int(df.duplicated().sum()),
            "nulls": int(df.isnull().sum().sum()),
            "columns": cols,
            "correlation_matrix": corr.values.tolist(),
            "outcome_correlations": [
                {"feature": col, "corr": round(float(corr.loc[col, "Outcome"]), 3)}
                for col in RAW_FEATURES
            ],
            "zero_audit": zero_audit,
            "distributions": distributions,
            "records": scatter_points,
        }
