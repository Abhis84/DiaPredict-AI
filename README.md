# DiaPredict AI

**DiaPredict AI** is an interactive clinical machine learning web application for diabetes risk prediction, explainability, batch patient screening, multi-model benchmarking, and automated PDF report generation.

Built on a zero-dependency Python `ThreadingHTTPServer` backend (`app.py`) and a scikit-learn ML engine (`ml_engine.py`), it provides a persistent, local-first clinical analytics studio backed by SQLite.

---

## Key Features

- **Clinical Risk Prediction**: Real-time diabetes risk scoring using pre-trained Logistic Regression (`diabetes_model.pkl`) and Random Forest (`diabetes_rf_model.pkl`) models, with risk-tier classification (*Low Risk*, *Moderate Risk*, *High Risk*).
- **Explainability & Counterfactuals**: Local feature-contribution breakdowns, global feature importance, and actionable counterfactual suggestions.
- **Batch CSV Screening**: Upload and score patient cohorts in bulk from CSV files.
- **Multi-Model Benchmarking & Custom Training**: Stratified cross-validation benchmarking across multiple classifiers (Logistic Regression, Random Forest, SVC, KNN, Decision Tree, Gaussian Naive Bayes) and custom model training saved to `saved_models/`.
- **Exploratory Data Analysis (EDA)**: Built-in dataset statistics and distribution payloads.
- **Vector PDF Report Generation**: Generates A4 clinical risk assessment and batch screening PDFs using `matplotlib`'s non-interactive PDF backend (`pdf_report.py`), stored in `reports/`.
- **Persistent History**: Thread-safe SQLite repository (`glucosense_history.db` via `storage.py`) that persists sessions, clinical diagnoses, task logs, custom models, and generated PDF report records across server restarts.

---

## Project Structure

```text
DiaPredict AI/
├── app.py                    # ThreadingHTTPServer web server & REST API
├── ml_engine.py              # Preprocessing, feature engineering, inference, benchmarking & EDA
├── pdf_report.py             # A4 vector PDF report generator (matplotlib Agg/Pdf)
├── storage.py                # Thread-safe SQLite persistence layer
├── run_ui.bat                # Windows launcher script (uses .venv if present)
├── requirements.txt          # Python dependencies
├── diabetes.csv              # Primary diabetes dataset
├── diabetes_model.pkl        # Pre-trained Logistic Regression model
├── scaler.pkl                # Feature scaler for Logistic Regression
├── diabetes_rf_model.pkl     # Pre-trained Random Forest model
├── rf_scaler.pkl             # Feature scaler for Random Forest
├── lgstc-rgrsn.ipynb         # Model exploration & training notebook
├── static/                   # Frontend web UI assets
├── reports/                  # Generated clinical & batch PDF reports
└── saved_models/             # Custom-trained model artifacts
```

---

## Getting Started

### Prerequisites

- Python 3.10+ (recommended)
- `pip`

### Installation

1. Navigate to the project directory:
   ```bash
   cd "DiaPredict AI"
   ```

2. (Optional) Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS/Linux
   source .venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running the Application

**Option 1: Windows Launcher**
Double-click `run_ui.bat` or run it from the terminal:
```bat
run_ui.bat
```
This automatically uses `.venv\Scripts\python.exe` if available and opens the dashboard in your default browser.

**Option 2: Python CLI**
```bash
python app.py --open
```

---

## Dataset & Feature Engineering

The ML pipeline in `ml_engine.py` operates on 8 clinical input features and 2 engineered interaction features:

- **Raw Features**: `Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`
- **Engineered Features**: `GlucoseBMI`, `GlucoseAge`
- **Preprocessing**: Invalid zero values in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` are imputed prior to scaling and inference.

---

## Dependencies

Core libraries listed in `requirements.txt`:
- `numpy`
- `pandas`
- `scikit-learn`
- `scipy`
- `joblib`
- `matplotlib`
- `seaborn`
- `tabulate`
- `openpyxl`
