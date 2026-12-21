# Walmart Weekly Sales Forecasting

**Live demo:** [https://walmart-sales-forecasting-n7ucozwak6s6z4ra6jpvxn.streamlit.app/](https://walmart-sales-forecasting-n7ucozwak6s6z4ra6jpvxn.streamlit.app/)

End-to-end machine learning project predicting weekly sales for 45 Walmart stores using historical sales, holiday indicators, and macroeconomic factors.

## Results

| Model | RMSE ($) | MAE ($) | R² | MAPE |
|---|---|---|---|---|
| **XGBoost (best)** | 51,265 | 35,953 | **0.9907** | 3.74% |
| Random Forest | 52,530 | 35,858 | 0.9902 | 3.56% |
| Gradient Boosting | 61,141 | 42,158 | 0.9867 | 4.23% |
| Ridge Regression | 73,300 | 53,087 | 0.9809 | 5.69% |
| Linear Regression | 81,147 | 59,777 | 0.9766 | 6.49% |
| *Baseline: 4-week rolling mean (no model)* | 70,886 | 49,180 | 0.9821 | 4.76% |
| *Baseline: last week's sales (no model)* | 79,029 | 51,838 | 0.9778 | 4.99% |

**Key findings:**
- R² is high for every method because weekly sales are very persistent, so R² alone says little. The fair comparison is against naive baselines: XGBoost cuts RMSE by about 28% versus a 4-week rolling mean and about 35% versus "same as last week".
- Tree-based ensembles substantially outperform linear models — retail sales patterns are non-linear and interaction-driven.
- A store's own sales history (average level + 4-week rolling trend) accounts for ~80% of predictive power, far more than macroeconomic factors.
- Holiday weeks show a reliable ~7.8% sales lift over non-holiday weeks.
- Fuel price, CPI, unemployment, and temperature contribute marginally to weekly-level predictions.

## Limitations

- Forecasts are one week ahead and use the store's actual recent sales (lag and rolling features); this is not a multi-week-ahead forecast.
- `Store_Avg_Sales` is computed over the full period, including test weeks. Recomputing it on training data only changed test R² from 0.9907 to 0.9906, so the effect is negligible, but a strict setup would use training data only.
- Single chronological hold-out (last ~15% of weeks); no rolling-origin cross-validation.

## Project Structure

```
walmart-sales-forecasting/
├── data/                  # Raw dataset
├── notebooks/             # Full executed Jupyter notebook (EDA -> modeling -> evaluation)
├── src/                   # Standalone pipeline script
├── models/                # Serialized best model + scaler (.pkl)
├── results/               # Charts, metrics CSVs, metadata.json
├── reports/                # Written report (Word + PDF)
├── requirements.txt
└── README.md
```

## Pipeline

1. **EDA** — sales trends, store performance spread, holiday effect, correlation analysis, seasonality
2. **Feature engineering** — calendar features, cyclical week encoding, lag features, rolling statistics, store-level baselines
3. **Time-aware train/test split** — chronological split (no shuffling) to prevent data leakage
4. **Model training** — Linear Regression, Ridge, Random Forest (tuned via `RandomizedSearchCV`), Gradient Boosting, XGBoost
5. **Evaluation** — RMSE, MAE, R², MAPE on a held-out chronological test set
6. **Diagnostics** — actual vs. predicted, residuals, feature importance
7. **Serialization** — best model saved as `.pkl` for inference

## Live Demo

Run the interactive Streamlit app to forecast sales for any store/week:

```bash
streamlit run app.py
```

Or deploy it for free on [Streamlit Community Cloud](https://share.streamlit.io) — see deployment notes below.

## Setup

```bash
git clone https://github.com/<your-username>/walmart-sales-forecasting.git
cd walmart-sales-forecasting
pip install -r requirements.txt
```

## Usage

Run the full pipeline script:

```bash
python src/pipeline.py
```

Or open the notebook for the full walkthrough with explanations and inline charts:

```bash
jupyter notebook notebooks/Walmart_Sales_Forecasting.ipynb
```

Load the trained model for inference:

```python
import joblib
model = joblib.load("models/best_model_xgboost.pkl")
predictions = model.predict(X_new)  # X_new must match the feature schema in results/metadata.json
```

## Dataset

45 Walmart stores, weekly sales from February 2010 to October 2012. Columns: `Store`, `Date`, `Weekly_Sales`, `Holiday_Flag`, `Temperature`, `Fuel_Price`, `CPI`, `Unemployment`.

## License

MIT
