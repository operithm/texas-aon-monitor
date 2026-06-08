# dashboard/streamlit_app.py
import streamlit as st
import pandas as pd
import os
import plotly.express as px
from datetime import datetime

# --- RELIABLE PATH TO DATA ---
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
DATA_DIR = os.path.join(project_root, "data")
PREDICTIONS_PATH = os.path.join(DATA_DIR, "predictions.csv")

# --- LOAD DATA ---
preds = None
if os.path.exists(PREDICTIONS_PATH):
    try:
        preds = pd.read_csv(PREDICTIONS_PATH)
        if not preds.empty:
            preds['Draw_Date'] = pd.to_datetime(preds['Draw_Date'])
            st.success(f"✅ Loaded {len(preds)} sessions from {PREDICTIONS_PATH}")
        else:
            st.warning("Predictions file is empty.")
    except Exception as e:
        st.error(f"❌ Failed to load predictions.csv: {e}")
else:
    st.warning(f"📁 predictions.csv not found at: {PREDICTIONS_PATH}")
    st.write("👉 Run `monitor.py` to generate data.")

# --- EARLY EXIT IF NO DATA ---
if preds is None or preds.empty:
    st.stop()

# --- DYNAMIC COLUMN SELECTION ---
# Essential columns
essential_cols = ['Draw_Date', 'Period', 'Machine', 'Ball_Set', 'True_Draw']
available_cols = [col for col in essential_cols if col in preds.columns]

# Optional prediction columns
prediction_cols = [f'Top_Prediction_{i}' for i in range(1, 6)]
has_predictions = any(col in preds.columns for col in prediction_cols)

# Optional bias columns
has_bias = 'Bias_Score' in preds.columns
has_top_ball = 'Top_Predicted_Ball' in preds.columns
if has_top_ball:
    available_cols.append('Top_Predicted_Ball')

# --- SIDEBAR FILTERS ---
with st.sidebar:
    st.header("FilterWhere")

    # Period filter
    periods = st.multiselect(
        "Period",
        options=preds['Period'].unique() if 'Period' in preds.columns else [],
        default=preds['Period'].unique() if 'Period' in preds.columns else []
    )

    # Machine filter
    machines = st.multiselect(
        "Machine",
        options=preds['Machine'].unique() if 'Machine' in preds.columns else [],
        default=preds['Machine'].unique()[:5] if 'Machine' in preds.columns else []
    )

    # Apply filters
    filtered = preds.copy()
    if 'Period' in filtered.columns and periods:
        filtered = filtered[filtered['Period'].isin(periods)]
    if 'Machine' in filtered.columns and machines:
        filtered = filtered[filtered['Machine'].isin(machines)]

# --- MAIN DASHBOARD ---
st.title("🎰 Texas Lottery All or Nothing Monitor")

# Row 1: Recent Sessions
st.subheader("📊 Recent Sessions")
if available_cols:
    display_df = filtered[available_cols].tail(10)
    st.dataframe(display_df, use_container_width=True)
else:
    st.write("No displayable columns found.")

# Row 2: Top Predictions (if available)
if has_predictions:
    # Most Recent Session
    last_row = filtered.iloc[-1]

    st.subheader("🎯 Top 5 'ALL' Predictions (Match all 12)")
    for i in range(1, 6):
        col_key = f'Top_Prediction_All_{i}'
        if col_key in last_row and last_row[col_key]:
            st.text(f"**All {i}:** {last_row[col_key]}")

    st.subheader("🚫 Top 5 'NOTHING' Predictions (Match none)")
    for i in range(1, 6):
        col_key = f'Top_Prediction_Nothing_{i}'
        if col_key in last_row and last_row[col_key]:
            st.text(f"**Nothing {i}:** {last_row[col_key]}")
    else:
        st.info("No sessions match current filters.")

# Row 3: Bias Over Time (if available)
if has_bias:
    st.subheader("📈 Bias Over Time")
    if not filtered.empty:
        fig1 = px.line(
            filtered,
            x='Draw_Date',
            y='Bias_Score',
            color='Machine',
            title="Hardware Bias Score Over Time"
        )
        st.plotly_chart(fig1, use_container_width=True)
    else:
        st.info("No data to display for bias trend.")

# Row 4: Top Predicted Balls (if available)
if has_top_ball:
    st.subheader("🔝 Most Frequently Top-Predicted Balls")
    valid_top_balls = filtered[filtered['Top_Predicted_Ball'] > 0]['Top_Predicted_Ball']
    if not valid_top_balls.empty:
        ball_counts = valid_top_balls.value_counts().sort_index()
        fig2 = px.bar(
            x=ball_counts.index,
            y=ball_counts.values,
            labels={'x': 'Ball Number', 'y': 'Times Predicted Top'},
            title="Top-Predicted Ball Frequency"
        )
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("No top ball predictions available.")

# Footer
last_modified = datetime.fromtimestamp(os.path.getmtime(PREDICTIONS_PATH)).strftime(
    '%Y-%m-%d %H:%M:%S') if os.path.exists(PREDICTIONS_PATH) else "never"
st.caption(f"Data last updated: {last_modified} | Refresh page to see new data")