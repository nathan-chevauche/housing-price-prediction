# Housing Price Prediction — California Housing

End-to-end machine learning project that predicts the **median house value** of California districts (regression task) using the public **California Housing** dataset shipped with scikit-learn.

The repository is organised as a small but production-style ML pipeline: reusable preprocessing, multi-model comparison via cross-validation, hyperparameter tuning with `GridSearchCV`, persisted artifacts, and a separate evaluation script that produces diagnostic plots.

---

## Project structure

```
housing-price-prediction/
├── data/                       # Persisted train/test splits (created at run time)
│   ├── X_test.csv
│   └── y_test.csv
├── notebooks/
│   └── exploration.ipynb       # EDA: shape, missing values, distributions,
│                               #      correlation heatmap, target analysis
├── src/
│   ├── preprocessing.py        # load_data / get_features_and_target / build_preprocessor
│   ├── train.py                # 5-fold CV across 5 models + GridSearchCV on the winner
│   └── evaluate.py             # Loads best_model.pkl, prints metrics, saves plots
├── models/                     # Trained model + diagnostic figures (created at run time)
│   ├── best_model.pkl
│   ├── predicted_vs_actual.png
│   ├── residuals_distribution.png
│   └── feature_importance.png
├── requirements.txt
└── README.md
```

---

## Approach

1. **Load** the California Housing dataset directly from `sklearn.datasets.fetch_california_housing` (20,640 districts, 8 numerical features, target = `MedHouseVal` in $100k).
2. **Explore** the data in [notebooks/exploration.ipynb](notebooks/exploration.ipynb): distributions, missing values, correlations, geographic structure.
3. **Preprocess** with a reusable `ColumnTransformer`:
   - `SimpleImputer(strategy="median")` for robustness to outliers,
   - `StandardScaler()` for linear models.
4. **Compare 5 models** with **5-fold cross-validation** scored on **RMSE**:
   - Linear Regression, Ridge, Lasso, Random Forest, Gradient Boosting.
5. **Tune** the best model with `GridSearchCV` over a compact, meaningful grid.
6. **Persist** the tuned `Pipeline` (preprocessor + estimator) to `models/best_model.pkl`, and the held-out test set to `data/`.
7. **Evaluate** on the test set: RMSE, MAE, R², plus three diagnostic plots (predicted vs actual, residuals distribution, feature importance).

Reproducibility: every estimator and every split uses `random_state=42`.

---

## Models compared

| Model              | Tuned hyperparameters                                                           |
|--------------------|---------------------------------------------------------------------------------|
| Linear Regression  | —                                                                               |
| Ridge              | `alpha ∈ {0.01, 0.1, 1, 10, 100}`                                               |
| Lasso              | `alpha ∈ {0.001, 0.01, 0.1, 1}`                                                 |
| Random Forest      | `n_estimators ∈ {100, 200}`, `max_depth ∈ {None, 10, 20}`, `min_samples_split ∈ {2, 5}` |
| Gradient Boosting  | `n_estimators ∈ {100, 200}`, `learning_rate ∈ {0.05, 0.1}`, `max_depth ∈ {3, 5}` |

---

## How to run

### 1. Install dependencies

```bash
cd housing-price-prediction
python -m venv .venv
# Windows
.\.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Explore the data (optional)

```bash
jupyter notebook notebooks/exploration.ipynb
```

### 3. Train models, tune the best, and persist artifacts

```bash
python src/train.py
```

This runs the 5-fold CV comparison, runs `GridSearchCV` on the winner, and writes:

- `models/best_model.pkl`
- `data/X_test.csv`, `data/y_test.csv`

### 4. Evaluate the saved model on the held-out test set

```bash
python src/evaluate.py
```

This prints RMSE / MAE / R² and saves the diagnostic plots under `models/`.

Each module can also be run standalone — `python src/preprocessing.py` performs a quick smoke test of the data loading and transformation pipeline.

---

## Tech stack

- **Python 3.10+**
- **scikit-learn** — dataset, `Pipeline`, `ColumnTransformer`, models, CV, GridSearch, metrics
- **pandas** / **numpy** — data manipulation
- **matplotlib** / **seaborn** — EDA and diagnostic plots
- **joblib** — model serialisation
- **Jupyter** — exploratory notebook

---

## Results

> The values below are placeholders — they are filled in by `src/train.py` and `src/evaluate.py` when you run the pipeline. Indicative magnitudes for this dataset are also shown for reference.

### Cross-validated RMSE on the training split (5-fold)

| Model              | RMSE (mean ± std)     |
|--------------------|----------------------:|
| Linear Regression  | 0.7205 ± 0.0139       |
| Ridge              | 0.7205 ± 0.0139       |
| Lasso              | 1.1562 ± 0.0122       |
| Random Forest      | 0.5109 ± 0.0116       |
| Gradient Boosting  | 0.5321 ± 0.0116       |

**Winner:** Random Forest (RMSE = 0.5109)

### Held-out test set (best tuned model)

Best model: **Random Forest** with `n_estimators=200, max_depth=None, min_samples_split=2`

| Metric | Value |
|--------|------:|
| RMSE   | 0.5038 |
| MAE    | 0.3268 |
| R²     | 0.8063 |

Diagnostic figures: `models/predicted_vs_actual.png`, `models/residuals_distribution.png`, `models/feature_importance.png`.

---

## Author

**Nathan** — EFREI Paris, AI & Big Data
