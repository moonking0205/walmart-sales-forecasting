"""
Walmart Weekly Sales Forecasting — Streamlit App
==================================================
Interactive demo for the trained XGBoost model. Pick a store and a date,
tweak conditions (holiday, temperature, fuel price, CPI, unemployment),
and get a predicted weekly sales figure. Lag/rolling features are
auto-computed from the store's real historical sales up to that date.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import xgboost as xgb

BASE = os.path.dirname(os.path.abspath(__file__))
PALETTE = ["#0071CE", "#FFC220", "#004C91", "#76B900", "#E31837"]

st.set_page_config(page_title="Walmart Sales Forecasting", page_icon="🛒", layout="wide")

# ---------------------------------------------------------------------------
# Load model, scaler, data, metadata (cached so it only runs once)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    model = xgb.XGBRegressor()
    model.load_model(os.path.join(BASE, "models", "best_model_xgboost.json"))
    return model

@st.cache_resource
def load_metadata():
    with open(os.path.join(BASE, "results", "metadata.json")) as f:
        return json.load(f)

@st.cache_data
def load_data():
    df = pd.read_csv(os.path.join(BASE, "data", "Walmart_Store_sales.csv"))
    df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y")
    return df.sort_values(["Store", "Date"]).reset_index(drop=True)

model = load_model()
metadata = load_metadata()
data = load_data()
FEATURE_COLS = metadata["feature_columns"]

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🛒 Walmart Weekly Sales Forecasting")
st.caption(
    f"Predicting weekly sales with **{metadata['best_model']}** — "
    f"R² = {metadata['test_metrics']['R2']:.3f}, "
    f"MAPE = {metadata['test_metrics']['MAPE']:.2f}% on held-out test data."
)

tab_predict, tab_insights = st.tabs(["🔮 Predict", "📊 Model Insights"])

# ---------------------------------------------------------------------------
# TAB 1: Predict
# ---------------------------------------------------------------------------
with tab_predict:
    st.subheader("Forecast a store's weekly sales")
    st.write(
        "Choose a store and a target week. Economic conditions auto-fill from the "
        "closest historical record for that store, and recent sales history "
        "(lags/rolling averages) is pulled from that store's real data — but you "
        "can override anything to explore what-if scenarios."
    )

    col1, col2 = st.columns(2)
    with col1:
        store = st.selectbox("Store", sorted(data["Store"].unique()), index=0)
    with col2:
        store_dates = data.loc[data["Store"] == store, "Date"]
        default_date = store_dates.max()
        target_date = st.date_input(
            "Target week (date)",
            value=default_date,
            min_value=store_dates.min(),
            max_value=store_dates.max() + pd.Timedelta(weeks=8),
        )
    target_date = pd.Timestamp(target_date)

    store_hist = data[(data["Store"] == store) & (data["Date"] < target_date)].sort_values("Date")

    if store_hist.empty:
        st.warning("No history available for this store before the selected date. Pick a later date.")
        st.stop()

    nearest = store_hist.iloc[-1]  # most recent known record before target date, used as defaults

    st.markdown("##### Conditions for this week")
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        holiday_flag = st.selectbox("Holiday week?", [0, 1], index=int(nearest["Holiday_Flag"]),
                                     format_func=lambda x: "Yes" if x == 1 else "No")
    with c2:
        temperature = st.number_input("Temperature (°F)", value=float(nearest["Temperature"]))
    with c3:
        fuel_price = st.number_input("Fuel Price ($)", value=float(nearest["Fuel_Price"]), format="%.3f")
    with c4:
        cpi = st.number_input("CPI", value=float(nearest["CPI"]), format="%.4f")
    with c5:
        unemployment = st.number_input("Unemployment (%)", value=float(nearest["Unemployment"]))

    with st.expander("Advanced: override recent sales history (lags / rolling stats)"):
        st.caption("These default to the store's real recent sales — override to test what-if scenarios.")
        recent4 = store_hist.tail(4)["Weekly_Sales"]
        default_lag1 = float(store_hist.iloc[-1]["Weekly_Sales"])
        default_lag2 = float(store_hist.iloc[-2]["Weekly_Sales"]) if len(store_hist) >= 2 else default_lag1
        default_rollmean4 = float(recent4.mean())
        default_rollstd4 = float(recent4.std()) if len(recent4) > 1 else 0.0
        default_store_avg = float(data.loc[data["Store"] == store, "Weekly_Sales"].mean())

        ac1, ac2, ac3 = st.columns(3)
        with ac1:
            sales_lag1 = st.number_input("Last week's sales ($)", value=default_lag1)
            sales_lag2 = st.number_input("2 weeks ago sales ($)", value=default_lag2)
        with ac2:
            roll_mean4 = st.number_input("4-week rolling avg ($)", value=default_rollmean4)
            roll_std4 = st.number_input("4-week rolling std dev ($)", value=default_rollstd4)
        with ac3:
            store_avg = st.number_input("Store's all-time avg sales ($)", value=default_store_avg)

    # Build the feature row exactly as the training pipeline does
    week = int(target_date.isocalendar().week)
    row = pd.DataFrame([{
        "Store": store,
        "Holiday_Flag": holiday_flag,
        "Temperature": temperature,
        "Fuel_Price": fuel_price,
        "CPI": cpi,
        "Unemployment": unemployment,
        "Year": target_date.year,
        "Month": target_date.month,
        "Week": week,
        "Day": target_date.day,
        "Quarter": target_date.quarter,
        "Week_sin": np.sin(2 * np.pi * week / 52),
        "Week_cos": np.cos(2 * np.pi * week / 52),
        "Sales_Lag1": sales_lag1,
        "Sales_Lag2": sales_lag2,
        "Sales_RollMean4": roll_mean4,
        "Sales_RollStd4": roll_std4,
        "Store_Avg_Sales": store_avg,
    }])[FEATURE_COLS]

    if st.button("Predict Weekly Sales", type="primary"):
        pred = model.predict(row)[0]
        st.markdown("### Result")
        st.metric(f"Predicted weekly sales — Store {store}, week of {target_date.date()}", f"${pred:,.0f}")

        actual_row = data[(data["Store"] == store) & (data["Date"] == target_date)]
        if not actual_row.empty:
            actual = float(actual_row["Weekly_Sales"].iloc[0])
            err_pct = (pred - actual) / actual * 100
            st.info(f"Actual recorded sales for this exact week: **${actual:,.0f}** (prediction was {err_pct:+.1f}% off)")

        st.markdown("##### Recent trend for this store")
        recent_plot = pd.concat([store_hist.tail(12)[["Date", "Weekly_Sales"]]])
        fig, ax = plt.subplots(figsize=(9, 3.5))
        ax.plot(recent_plot["Date"], recent_plot["Weekly_Sales"], marker="o", color=PALETTE[0], label="Actual (history)")
        ax.scatter([target_date], [pred], color=PALETTE[4], zorder=5, s=90, label="Prediction")
        ax.legend()
        ax.set_ylabel("Weekly Sales ($)")
        fig.tight_layout()
        st.pyplot(fig)

# ---------------------------------------------------------------------------
# TAB 2: Model Insights
# ---------------------------------------------------------------------------
with tab_insights:
    st.subheader("Model comparison")
    results_df = pd.DataFrame(metadata["all_model_results"]).T.sort_values("RMSE")
    st.dataframe(results_df.style.format({"RMSE": "{:,.0f}", "MAE": "{:,.0f}", "R2": "{:.4f}", "MAPE": "{:.2f}%"}))

    img_col1, img_col2 = st.columns(2)
    with img_col1:
        st.image(os.path.join(BASE, "results", "06_model_comparison.png"), caption="Test RMSE by model")
        st.image(os.path.join(BASE, "results", "08_actual_vs_predicted.png"), caption="Actual vs. predicted (XGBoost)")
    with img_col2:
        st.image(os.path.join(BASE, "results", "10_feature_importance.png"), caption="Feature importance (XGBoost)")
        st.image(os.path.join(BASE, "results", "03_holiday_effect.png"), caption="Holiday vs. non-holiday sales")

    st.subheader("Key findings")
    st.markdown(f"""
- Holiday weeks show a **{metadata['holiday_sales_lift_pct']:.1f}%** average sales lift over non-holiday weeks.
- A store's own sales history (average level + 4-week rolling trend) drives the large majority of predictive power.
- Macro factors (fuel price, CPI, unemployment, temperature) contribute marginally at the weekly level.
- Trained on {metadata['train_rows']:,} rows, tested on {metadata['test_rows']:,} rows (chronological split, cutoff {metadata['cutoff_date']}).
""")

st.divider()
st.caption("Built with XGBoost + scikit-learn. Source: Walmart_Store_sales.csv (45 stores, 2010–2012).")
