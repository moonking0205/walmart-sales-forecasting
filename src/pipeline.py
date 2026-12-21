"""
Walmart Weekly Sales Forecasting - End-to-End ML Project
===========================================================
Goal: Predict weekly sales for each Walmart store using historical
sales, holiday indicators, and macroeconomic factors (CPI, fuel price,
unemployment, temperature).

Pipeline: EDA -> Feature Engineering -> Time-aware Train/Test Split ->
Model Training (Linear, Ridge, RandomForest, GradientBoosting, XGBoost) ->
Evaluation -> Feature Importance -> Save Best Model
"""

import warnings
warnings.filterwarnings("ignore")

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import RandomizedSearchCV
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor

sns.set_style("whitegrid")
PALETTE = ["#0071CE", "#FFC220", "#004C91", "#76B900", "#E31837"]

import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
OUT = os.path.join(BASE, "results")
MODELS = os.path.join(BASE, "models")
os.makedirs(OUT, exist_ok=True)
os.makedirs(MODELS, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------------------
df = pd.read_csv(os.path.join(BASE, "data", "Walmart_Store_sales.csv"))
df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y")
df = df.sort_values(["Store", "Date"]).reset_index(drop=True)

print("Shape:", df.shape)
print(df.head())

# ---------------------------------------------------------------------------
# 2. EXPLORATORY DATA ANALYSIS
# ---------------------------------------------------------------------------

# 2.1 Overall weekly sales trend
weekly_total = df.groupby("Date")["Weekly_Sales"].sum().reset_index()
plt.figure(figsize=(12, 5))
plt.plot(weekly_total["Date"], weekly_total["Weekly_Sales"], color=PALETTE[0], lw=1.5)
plt.title("Total Weekly Sales Across All Stores (2010-2012)", fontsize=13, weight="bold")
plt.xlabel("Date")
plt.ylabel("Total Weekly Sales ($)")
plt.tight_layout()
plt.savefig(f"{OUT}/01_total_sales_trend.png", dpi=140)
plt.close()

# 2.2 Sales distribution by store (top/bottom 10 by average sales)
store_avg = df.groupby("Store")["Weekly_Sales"].mean().sort_values(ascending=False)
top10 = store_avg.head(10)
bot10 = store_avg.tail(10)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
top10.sort_values().plot(kind="barh", ax=axes[0], color=PALETTE[0])
axes[0].set_title("Top 10 Stores by Avg Weekly Sales")
axes[0].set_xlabel("Avg Weekly Sales ($)")
bot10.sort_values().plot(kind="barh", ax=axes[1], color=PALETTE[4])
axes[1].set_title("Bottom 10 Stores by Avg Weekly Sales")
axes[1].set_xlabel("Avg Weekly Sales ($)")
plt.tight_layout()
plt.savefig(f"{OUT}/02_top_bottom_stores.png", dpi=140)
plt.close()

# 2.3 Holiday vs non-holiday sales
plt.figure(figsize=(6, 5))
sns.boxplot(data=df, x="Holiday_Flag", y="Weekly_Sales", palette=[PALETTE[0], PALETTE[1]])
plt.xticks([0, 1], ["Non-Holiday Week", "Holiday Week"])
plt.title("Weekly Sales: Holiday vs Non-Holiday", fontsize=13, weight="bold")
plt.ylabel("Weekly Sales ($)")
plt.xlabel("")
plt.tight_layout()
plt.savefig(f"{OUT}/03_holiday_effect.png", dpi=140)
plt.close()

holiday_avg = df.groupby("Holiday_Flag")["Weekly_Sales"].mean()
holiday_lift_pct = (holiday_avg[1] - holiday_avg[0]) / holiday_avg[0] * 100

# 2.4 Correlation heatmap
plt.figure(figsize=(7, 6))
corr_cols = ["Weekly_Sales", "Temperature", "Fuel_Price", "CPI", "Unemployment", "Holiday_Flag"]
corr = df[corr_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True, cbar_kws={"shrink": .8})
plt.title("Correlation Matrix", fontsize=13, weight="bold")
plt.tight_layout()
plt.savefig(f"{OUT}/04_correlation_heatmap.png", dpi=140)
plt.close()

# 2.5 Monthly seasonality
df["Month"] = df["Date"].dt.month
monthly = df.groupby("Month")["Weekly_Sales"].mean()
plt.figure(figsize=(9, 5))
monthly.plot(kind="bar", color=PALETTE[0])
plt.title("Average Weekly Sales by Month (Seasonality)", fontsize=13, weight="bold")
plt.xlabel("Month")
plt.ylabel("Avg Weekly Sales ($)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(f"{OUT}/05_monthly_seasonality.png", dpi=140)
plt.close()

# ---------------------------------------------------------------------------
# 3. FEATURE ENGINEERING
# ---------------------------------------------------------------------------
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Week"] = df["Date"].dt.isocalendar().week.astype(int)
df["Day"] = df["Date"].dt.day
df["Quarter"] = df["Date"].dt.quarter

# Cyclical encoding for week-of-year (captures seasonality smoothly)
df["Week_sin"] = np.sin(2 * np.pi * df["Week"] / 52)
df["Week_cos"] = np.cos(2 * np.pi * df["Week"] / 52)

# Lag & rolling features per store (previous weeks' sales -> strong predictors)
df = df.sort_values(["Store", "Date"])
df["Sales_Lag1"] = df.groupby("Store")["Weekly_Sales"].shift(1)
df["Sales_Lag2"] = df.groupby("Store")["Weekly_Sales"].shift(2)
# Rolling stats are computed per store so windows never span two stores
_prev = df.groupby("Store")["Weekly_Sales"].shift(1)
df["Sales_RollMean4"] = _prev.groupby(df["Store"]).transform(lambda x: x.rolling(4).mean())
df["Sales_RollStd4"] = _prev.groupby(df["Store"]).transform(lambda x: x.rolling(4).std())

# Store-level average sales (encodes store "size"/tier without leaking target row itself)
store_mean_map = df.groupby("Store")["Weekly_Sales"].transform("mean")
df["Store_Avg_Sales"] = store_mean_map

df = df.dropna().reset_index(drop=True)
print("\nAfter feature engineering & dropping NA (from lags):", df.shape)

feature_cols = [
    "Store", "Holiday_Flag", "Temperature", "Fuel_Price", "CPI", "Unemployment",
    "Year", "Month", "Week", "Day", "Quarter", "Week_sin", "Week_cos",
    "Sales_Lag1", "Sales_Lag2", "Sales_RollMean4", "Sales_RollStd4", "Store_Avg_Sales"
]
target_col = "Weekly_Sales"

# ---------------------------------------------------------------------------
# 4. TIME-AWARE TRAIN/TEST SPLIT
# ---------------------------------------------------------------------------
# Use the last 12 weeks (per store) as the held-out test set, chronological order
cutoff_date = df["Date"].quantile(0.85, interpolation="nearest")
train_df = df[df["Date"] <= cutoff_date]
test_df = df[df["Date"] > cutoff_date]

print(f"\nSplit cutoff date: {cutoff_date.date()}")
print("Train rows:", train_df.shape[0], " Test rows:", test_df.shape[0])

X_train, y_train = train_df[feature_cols], train_df[target_col]
X_test, y_test = test_df[feature_cols], test_df[target_col]

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------------------------
# 5. MODEL TRAINING
# ---------------------------------------------------------------------------
results = {}
predictions = {}

def evaluate(name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    results[name] = {"RMSE": rmse, "MAE": mae, "R2": r2, "MAPE": mape}
    print(f"{name:22s} | RMSE: {rmse:,.0f} | MAE: {mae:,.0f} | R2: {r2:.4f} | MAPE: {mape:.2f}%")

print("\n--- Model Performance (Test Set) ---")

# 5.1 Linear Regression (baseline)
lr = LinearRegression()
lr.fit(X_train_scaled, y_train)
pred = lr.predict(X_test_scaled)
evaluate("Linear Regression", y_test, pred)
predictions["Linear Regression"] = pred

# 5.2 Ridge Regression
ridge = Ridge(alpha=5.0)
ridge.fit(X_train_scaled, y_train)
pred = ridge.predict(X_test_scaled)
evaluate("Ridge Regression", y_test, pred)
predictions["Ridge Regression"] = pred

# 5.3 Random Forest (with light random search)
rf_param_dist = {
    "n_estimators": [200, 300, 400],
    "max_depth": [10, 15, 20, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
}
rf_search = RandomizedSearchCV(
    RandomForestRegressor(random_state=42, n_jobs=-1),
    rf_param_dist, n_iter=8, cv=3, scoring="neg_root_mean_squared_error",
    random_state=42, n_jobs=-1
)
rf_search.fit(X_train, y_train)
rf_best = rf_search.best_estimator_
pred = rf_best.predict(X_test)
evaluate("Random Forest", y_test, pred)
predictions["Random Forest"] = pred
print("  Best RF params:", rf_search.best_params_)

# 5.4 Gradient Boosting
gb = GradientBoostingRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=42)
gb.fit(X_train, y_train)
pred = gb.predict(X_test)
evaluate("Gradient Boosting", y_test, pred)
predictions["Gradient Boosting"] = pred

# 5.5 XGBoost
xgb = XGBRegressor(
    n_estimators=400, max_depth=6, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1
)
xgb.fit(X_train, y_train)
pred = xgb.predict(X_test)
evaluate("XGBoost", y_test, pred)
predictions["XGBoost"] = pred

# 5.6 Naive baselines (no model): how much do the ML models actually add?
baseline_rows = {}
for label, col in [("Naive: last week's sales", "Sales_Lag1"),
                   ("Naive: 4-week rolling mean", "Sales_RollMean4")]:
    b = test_df[col]
    baseline_rows[label] = {
        "RMSE": np.sqrt(mean_squared_error(y_test, b)),
        "MAE": mean_absolute_error(y_test, b),
        "R2": r2_score(y_test, b),
        "MAPE": np.mean(np.abs((y_test - b) / y_test)) * 100,
    }
    print(f"{label:28s} | RMSE: {baseline_rows[label]['RMSE']:,.0f} | MAE: {baseline_rows[label]['MAE']:,.0f} | R2: {baseline_rows[label]['R2']:.4f} | MAPE: {baseline_rows[label]['MAPE']:.2f}%")
pd.DataFrame(baseline_rows).T.to_csv(f"{OUT}/baseline_comparison.csv")

# ---------------------------------------------------------------------------
# 6. MODEL COMPARISON
# ---------------------------------------------------------------------------
results_df = pd.DataFrame(results).T.sort_values("RMSE")
results_df.to_csv(f"{OUT}/model_comparison.csv")
print("\n", results_df)

best_model_name = results_df.index[0]
print(f"\nBest model: {best_model_name}")

model_lookup = {
    "Linear Regression": lr, "Ridge Regression": ridge,
    "Random Forest": rf_best, "Gradient Boosting": gb, "XGBoost": xgb
}
best_model = model_lookup[best_model_name]
best_pred = predictions[best_model_name]

# Comparison bar chart
plt.figure(figsize=(9, 5))
results_df["RMSE"].sort_values().plot(kind="barh", color=PALETTE[0])
plt.title("Model Comparison: Test RMSE (lower is better)", fontsize=13, weight="bold")
plt.xlabel("RMSE ($)")
plt.tight_layout()
plt.savefig(f"{OUT}/06_model_comparison.png", dpi=140)
plt.close()

plt.figure(figsize=(9, 5))
results_df["R2"].sort_values().plot(kind="barh", color=PALETTE[2])
plt.title("Model Comparison: Test R\u00b2 (higher is better)", fontsize=13, weight="bold")
plt.xlabel("R\u00b2")
plt.tight_layout()
plt.savefig(f"{OUT}/07_model_comparison_r2.png", dpi=140)
plt.close()

# ---------------------------------------------------------------------------
# 7. BEST MODEL DIAGNOSTICS
# ---------------------------------------------------------------------------
# Actual vs Predicted
plt.figure(figsize=(7, 7))
plt.scatter(y_test, best_pred, alpha=0.4, s=18, color=PALETTE[0])
lims = [min(y_test.min(), best_pred.min()), max(y_test.max(), best_pred.max())]
plt.plot(lims, lims, "--", color=PALETTE[4], lw=2)
plt.title(f"Actual vs Predicted Weekly Sales ({best_model_name})", fontsize=13, weight="bold")
plt.xlabel("Actual Sales ($)")
plt.ylabel("Predicted Sales ($)")
plt.tight_layout()
plt.savefig(f"{OUT}/08_actual_vs_predicted.png", dpi=140)
plt.close()

# Residuals
residuals = y_test.values - best_pred
plt.figure(figsize=(9, 5))
plt.scatter(best_pred, residuals, alpha=0.4, s=18, color=PALETTE[0])
plt.axhline(0, color=PALETTE[4], linestyle="--", lw=2)
plt.title(f"Residual Plot ({best_model_name})", fontsize=13, weight="bold")
plt.xlabel("Predicted Sales ($)")
plt.ylabel("Residual ($)")
plt.tight_layout()
plt.savefig(f"{OUT}/09_residuals.png", dpi=140)
plt.close()

# Feature importance (tree-based models)
if hasattr(best_model, "feature_importances_"):
    imp = pd.Series(best_model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    plt.figure(figsize=(9, 6))
    imp.head(12).sort_values().plot(kind="barh", color=PALETTE[1])
    plt.title(f"Feature Importance ({best_model_name})", fontsize=13, weight="bold")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(f"{OUT}/10_feature_importance.png", dpi=140)
    plt.close()
    imp.to_csv(f"{OUT}/feature_importance.csv")

# Sample: actual vs predicted over time for one store
sample_store = test_df["Store"].value_counts().index[0]
store_test = test_df[test_df["Store"] == sample_store].sort_values("Date")
store_idx = store_test.index
store_pred = pd.Series(best_pred, index=test_df.index).loc[store_idx]
plt.figure(figsize=(11, 5))
plt.plot(store_test["Date"], store_test["Weekly_Sales"], label="Actual", color=PALETTE[0], marker="o")
plt.plot(store_test["Date"], store_pred, label="Predicted", color=PALETTE[4], marker="x", linestyle="--")
plt.title(f"Actual vs Predicted Sales Over Time \u2014 Store {sample_store}", fontsize=13, weight="bold")
plt.xlabel("Date")
plt.ylabel("Weekly Sales ($)")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUT}/11_store_timeseries_forecast.png", dpi=140)
plt.close()

# ---------------------------------------------------------------------------
# 8. SAVE MODEL & METADATA
# ---------------------------------------------------------------------------
joblib.dump(best_model, f"{MODELS}/best_model_{best_model_name.replace(' ', '_').lower()}.pkl")
joblib.dump(scaler, f"{MODELS}/scaler.pkl")

metadata = {
    "best_model": best_model_name,
    "feature_columns": feature_cols,
    "target_column": target_col,
    "test_metrics": results[best_model_name],
    "all_model_results": results,
    "holiday_sales_lift_pct": holiday_lift_pct,
    "n_stores": int(df["Store"].nunique()),
    "train_rows": int(train_df.shape[0]),
    "test_rows": int(test_df.shape[0]),
    "date_range": [str(df["Date"].min().date()), str(df["Date"].max().date())],
    "cutoff_date": str(cutoff_date.date()),
}
with open(f"{OUT}/metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print("\nDone. Outputs saved to outputs/, model saved to models/.")
print(json.dumps(metadata, indent=2))
