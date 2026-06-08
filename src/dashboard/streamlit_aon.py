# dashboard/streamlit_app.py
import sys

import streamlit as st
import pandas as pd
import os
import time
from datetime import datetime, timedelta
from src.analysis.reward_service import RewardService
from src.utils.reward_calculator import validate_ticket_format

# Create reward service instance (add this after your existing imports)
reward_service = RewardService()

from src.analysis.bucket_analyzer import BucketDiscrepancyAnalyzer
discrepancy_analyzer = BucketDiscrepancyAnalyzer()

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# --- PATH SETUP ---
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
PREDICTIONS_PATH = os.path.join(project_root, "data", "predictions.csv")

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Texas AON Monitor",
    page_icon="🎰",
    layout="wide"
)

# --- AUTO-REFRESH ---
# Streamlit auto-reruns every 30 seconds
if 'last_run' not in st.session_state:
    st.session_state.last_run = time.time()


# --- LOAD DATA ---
@st.cache_data(ttl=30)  # Refresh every 30 seconds
def load_latest_prediction():
    """Load only the latest prediction session."""
    if not os.path.exists(PREDICTIONS_PATH):
        return None

    try:
        df = pd.read_csv(PREDICTIONS_PATH)
        if df.empty:
            return None

        # Convert to datetime and get latest
        df['Draw_Date'] = pd.to_datetime(df['Draw_Date'])
        latest_row = df.loc[df['Draw_Date'].idxmax()]
        return latest_row.to_dict()
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None


# --- MAIN APP ---
st.title("🎰 Texas Lottery All or Nothing Monitor")
st.caption("Real-time predictions based on pre-test draw analysis")

# Load latest prediction
latest = load_latest_prediction()

if latest is None:
    st.warning("🔄 Waiting for first prediction...")
    st.info("Run `monitor.py` to start generating predictions.")
else:
    # --- HEADER METADATA ---
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("📅 Draw Date", latest['Draw_Date'].strftime('%Y-%m-%d'))

    with col2:
        st.metric("⏰ Period", latest['Period'])

    with col3:
        st.metric("🔧 Hardware", f"{latest['Machine']}_{latest['Ball_Set']}")

    # --- BIAS SCORE ---
    bias_score = latest.get('Bias_Score', 0.0)
    bias_color = "🔴" if bias_score > 0.12 else "🟢" if bias_score > 0.05 else "⚪"
    st.markdown(f"### {bias_color} Hardware Bias Score: {bias_score:.3f}")

    if bias_score > 0.12:
        st.warning("⚠️ High bias detected - predictions may be more reliable!")
    elif bias_score > 0.05:
        st.info("ℹ️ Moderate bias detected")
    else:
        st.success("✅ Low bias - near random behavior")

    # --- CONFIDENCE INDICATOR ---
    confidence = latest.get('Prediction_Confidence', 0.0)
    confidence_pct = confidence * 100

    # Confidence color coding with icons
    if confidence >= 0.7:
        conf_color = "🟢"
        conf_text = "High"
        conf_icon = "✅"
    elif confidence >= 0.4:
        conf_color = "🟡"
        conf_text = "Medium"
        conf_icon = "⚠️"
    else:
        conf_color = "🔴"
        conf_text = "Low"
        conf_icon = "❌"

    st.markdown(f"### {conf_color} Prediction Confidence: {confidence_pct:.1f}% ({conf_text}) {conf_icon}")

    # Confidence explanation
    confidence_col1, confidence_col2 = st.columns(2)

    with confidence_col1:
        if confidence >= 0.7:
            st.success("✅ **High Confidence**\n\nStrong hardware bias with stable predictions")
        elif confidence >= 0.4:
            st.info("ℹ️ **Medium Confidence**\n\nModerate bias - predictions reasonably reliable")
        else:
            st.warning("⚠️ **Low Confidence**\n\nWeak bias or poor convergence - use predictions cautiously")

    with confidence_col2:
        # Add a simple progress bar for visual confidence
        st.markdown("**Confidence Level**")
        confidence_bar = st.progress(int(confidence * 100))
        st.caption("Higher = More Reliable Predictions")

    # --- PREDICTIONS ---
    st.markdown("### 🎯 Top 'ALL' Predictions (Match all 12)")
    for i in range(1, 6):
        pred_key = f'Top_Prediction_All_{i}'
        if pred_key in latest and latest[pred_key]:
            st.text(f"**Prediction {i}:** {latest[pred_key]}")
        else:
            st.text(f"Prediction {i}: (not available)")

    st.markdown("### 🚫 Top 'NOTHING' Predictions (Match none)")
    for i in range(1, 6):
        pred_key = f'Top_Prediction_Nothing_{i}'
        if pred_key in latest and latest[pred_key]:
            st.text(f"**Prediction {i}:** {latest[pred_key]}")
        else:
            st.text(f"Prediction {i}: (not available)")

    # --- TRUE DRAW (if available) ---
    if latest.get('True_Draw'):
        st.markdown("### ✅ Official Draw")
        st.text(latest['True_Draw'])

        # --- OVERLAP ANALYSIS ---
        try:
            true_nums = set(map(int, latest['True_Draw'].split()))

            # Check All predictions
            all_overlap = []
            for i in range(1, 6):
                pred_key = f'Top_Prediction_All_{i}'
                if pred_key in latest and latest[pred_key]:
                    pred_nums = set(map(int, latest[pred_key].split()))
                    overlap = len(true_nums & pred_nums)
                    all_overlap.append(overlap)
                else:
                    all_overlap.append(0)

            # Check Nothing predictions
            nothing_overlap = []
            for i in range(1, 6):
                pred_key = f'Top_Prediction_Nothing_{i}'
                if pred_key in latest and latest[pred_key]:
                    pred_nums = set(map(int, latest[pred_key].split()))
                    overlap = len(true_nums & pred_nums)  # Should be 0 for "Nothing" win
                    nothing_overlap.append(overlap)
                else:
                    nothing_overlap.append(12)

            # Display overlap
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**'All' Prediction Overlap**")
                for i, overlap in enumerate(all_overlap, 1):
                    if overlap == 12:
                        st.success(f"✅ Prediction {i}: {overlap}/12 (ALL MATCH!)")
                    else:
                        st.text(f"Prediction {i}: {overlap}/12")

            with col2:
                st.markdown("**'Nothing' Prediction Overlap**")
                for i, overlap in enumerate(nothing_overlap, 1):
                    if overlap == 0:
                        st.success(f"✅ Prediction {i}: {overlap}/12 (NOTHING MATCH!)")
                    else:
                        st.text(f"Prediction {i}: {overlap}/12")

        except Exception as e:
            st.error(f"Overlap analysis failed: {e}")

# Add this section to your Streamlit app
st.header("📊 Bucket-Level Discrepancy Analysis")

# Load summary
summary = discrepancy_analyzer.get_discrepancy_summary()

if summary['total_sessions'] > 0:
    st.subheader("📈 Model Calibration Summary")
    col1, col2, col3 = st.columns(3)
    col1.metric("High Confidence Rate", f"{summary['high_confidence_rate']:.1%}")
    col2.metric("Exact d-Vector Match", f"{summary['d_vector_exact_match_rate']:.1%}")
    col3.metric("Close d-Vector Match", f"{summary['d_vector_close_match_rate']:.1%}")

    col4, col5 = st.columns(2)
    col4.metric("Avg Posterior L1 Distance", f"{summary['avg_posterior_l1_distance']:.2f}")
    col5.metric("Avg d-Vector L1 Distance", f"{summary['avg_d_vector_l1_distance']:.2f}")

    # Show recent discrepancies
    st.subheader("📋 Recent Discrepancy Records")
    recent_discrepancies = discrepancy_analyzer.load_discrepancies(limit=50)

    if recent_discrepancies:
        disc_df = pd.DataFrame(recent_discrepancies)
        display_cols = [
            'draw_date', 'period', 'machine', 'ball_set',
            'prediction_confidence', 'high_confidence_prediction',
            'posterior_l1_distance', 'd_vector_l1_distance',
            'd_vector_exact_match', 'd_vector_close_match'
        ]
        display_cols = [col for col in display_cols if col in disc_df.columns]
        st.dataframe(disc_df[display_cols], use_container_width=True)
    else:
        st.info("No discrepancy records available.")
else:
    st.info("No discrepancy data available yet.")
# --- ADD THIS REWARD TRACKING SECTION TO YOUR STREAMLIT APP ---
st.header("🏆 Reward Tracking & Validation")

# Date range selector with default to last 30 days
col1, col2, col3 = st.columns(3)
with col1:
    # Default to last 30 days
    default_start = datetime.now() - timedelta(days=30)
    start_date = st.date_input("Start Date", value=default_start)
with col2:
    end_date = st.date_input("End Date", value=datetime.now())
with col3:
    limit = st.number_input("Max Results", min_value=10, max_value=1000, value=100, step=10)

# Additional filters
st.subheader("🔍 Filters")
col4, col5, col6 = st.columns(3)
with col4:
    period_options = ["", "Morning", "Day", "Evening", "Night"]
    period_filter = st.selectbox("Period", period_options)
with col5:
    machine_filter = st.text_input("Machine (e.g., M1, Unknown)")
with col6:
    ball_set_filter = st.text_input("Ball Set (e.g., 101, 0)")

# Load performance summary
try:
    summary = reward_service.get_performance_summary(
        start_date=str(start_date),
        end_date=str(end_date)
    )
except Exception as e:
    st.error(f"Error loading performance data: {e}")
    summary = reward_service._empty_summary()

# Display summary metrics
st.subheader("📊 Performance Summary")
if summary['total_sessions'] > 0:
    metric_cols = st.columns(4)
    metric_cols[0].metric("Total Sessions", summary['total_sessions'])
    metric_cols[1].metric("Total Prize", f"${summary['total_prize']:,.2f}")
    metric_cols[2].metric("Net Gain", f"${summary['total_net_gain']:,.2f}")
    metric_cols[3].metric("ROI", f"{summary['roi_percentage']:.2f}%")

    # Display prize breakdown
    st.subheader("🎯 Prize Breakdown")
    prize_cols = st.columns(5)
    prize_cols[0].metric("Jackpots ($250K)", summary['jackpot_wins'])
    prize_cols[1].metric("Prize $500", summary['prize_500_wins'])
    prize_cols[2].metric("Prize $50", summary['prize_50_wins'])
    prize_cols[3].metric("Prize $10", summary['prize_10_wins'])
    prize_cols[4].metric("Prize $2", summary['prize_2_wins'])

    # Display session date range
    date_range = summary.get('date_range', {})
    st.caption(f"📅 Data range: {date_range.get('start', 'N/A')} to {date_range.get('end', 'N/A')}")
else:
    st.info("No performance data available for the selected date range.")
    st.stop()  # Stop here if no data

# Display detailed predictions table
st.subheader("📋 Detailed Predictions")

try:
    predictions = reward_service.get_predictions_by_date_range(
        start_date=str(start_date),
        end_date=str(end_date),
        period=period_filter if period_filter else None,
        machine=machine_filter if machine_filter else None,
        ball_set=ball_set_filter if ball_set_filter else None,
        limit=int(limit)
    )
except Exception as e:
    st.error(f"Error loading prediction data: {e}")
    predictions = []

if predictions:
    # Create display dataframe with selected columns
    display_cols = [
        'draw_date', 'period', 'machine', 'ball_set', 'true_draw',
        'total_prize', 'net_gain', 'best_match',
        'jackpot_250k_count', 'prize_500_count'
    ]

    # Filter columns that exist in the data
    available_cols = [col for col in display_cols if col in predictions[0]]
    display_df = pd.DataFrame(predictions)[available_cols]

    # Format columns for display
    if 'draw_date' in display_df.columns:
        display_df['draw_date'] = pd.to_datetime(display_df['draw_date']).dt.strftime('%Y-%m-%d')
    if 'total_prize' in display_df.columns:
        display_df['total_prize'] = display_df['total_prize'].apply(lambda x: f"${x:,.2f}" if pd.notna(x) else "$0.00")
    if 'net_gain' in display_df.columns:
        display_df['net_gain'] = display_df['net_gain'].apply(lambda x: f"${x:,.2f}" if pd.notna(x) else "$0.00")

    st.dataframe(display_df, use_container_width=True)

    # Option to show individual tickets
    st.subheader("🎫 Individual Ticket Details")
    if st.checkbox("Show Individual Ticket Performance"):
        if predictions:
            # Create session selector
            session_options = []
            for p in predictions:
                session_str = f"{p.get('draw_date', 'N/A')} {p.get('period', 'N/A')} ({p.get('machine', 'N/A')}_{p.get('ball_set', 'N/A')})"
                session_options.append(session_str)

            selected_session_idx = st.selectbox(
                "Select Session",
                options=range(len(session_options)),
                format_func=lambda x: session_options[x]
            )

            if selected_session_idx is not None and selected_session_idx < len(predictions):
                session = predictions[selected_session_idx]

                # Display individual tickets
                ticket_data = []
                for i in range(10):
                    ticket_key = f'ticket_{i + 1}'
                    if ticket_key in session and session[ticket_key]:
                        ticket_info = {
                            'Ticket #': i + 1,
                            'Type': session.get(f'ticket_{i + 1}_type', 'unknown'),
                            'Numbers': session[ticket_key],
                            'Matches': session.get(f'ticket_{i + 1}_matches', 0),
                            'Prize': f"${session.get(f'ticket_{i + 1}_prize', 0):,.2f}"
                        }
                        ticket_data.append(ticket_info)

                if ticket_data:
                    ticket_df = pd.DataFrame(ticket_data)


                    # Color-code by prize amount
                    def color_prize(val):
                        prize_val = float(val.replace('$', '').replace(',', ''))
                        if prize_val >= 250000:
                            return 'background-color: #FFD700'  # Gold
                        elif prize_val >= 500:
                            return 'background-color: #C0C0C0'  # Silver
                        elif prize_val >= 50:
                            return 'background-color: #CD7F32'  # Bronze
                        elif prize_val > 0:
                            return 'background-color: #90EE90'  # Light green
                        else:
                            return ''  # No color for $0


                    styled_df = ticket_df.style.applymap(color_prize, subset=['Prize'])
                    st.dataframe(styled_df, use_container_width=True)
                else:
                    st.write("No ticket data available for this session.")
else:
    st.info("No prediction data found for the selected criteria.")

# --- Best/Worst Performing Sessions ---
st.subheader("🏆 Best & Worst Performing Sessions")

try:
    best_sessions = reward_service.get_best_performing_sessions(limit=5)
    worst_sessions = reward_service.get_worst_performing_sessions(limit=5)
except Exception as e:
    st.error(f"Error loading best/worst sessions: {e}")
    best_sessions = worst_sessions = []

col1, col2 = st.columns(2)

with col1:
    st.write("**Top 5 Best Sessions**")
    if best_sessions:
        best_df = pd.DataFrame(best_sessions)
        if not best_df.empty:
            # Select relevant columns
            best_cols = ['draw_date', 'period', 'net_gain', 'best_match']
            best_cols = [col for col in best_cols if col in best_df.columns]
            best_display = best_df[best_cols].head(5)
            best_display['draw_date'] = pd.to_datetime(best_display['draw_date']).dt.strftime('%Y-%m-%d')
            best_display['net_gain'] = best_display['net_gain'].apply(
                lambda x: f"${x:,.2f}" if pd.notna(x) else "$0.00")
            st.dataframe(best_display, use_container_width=True)
    else:
        st.write("No data available")

with col2:
    st.write("**Top 5 Worst Sessions**")
    if worst_sessions:
        worst_df = pd.DataFrame(worst_sessions)
        if not worst_df.empty:
            worst_cols = ['draw_date', 'period', 'net_gain', 'best_match']
            worst_cols = [col for col in worst_cols if col in worst_df.columns]
            worst_display = worst_df[worst_cols].head(5)
            worst_display['draw_date'] = pd.to_datetime(worst_display['draw_date']).dt.strftime('%Y-%m-%d')
            worst_display['net_gain'] = worst_display['net_gain'].apply(
                lambda x: f"${x:,.2f}" if pd.notna(x) else "$0.00")
            st.dataframe(worst_display, use_container_width=True)
    else:
        st.write("No data available")

# Add a separator before your existing footer
st.markdown("---")

# --- FOOTER --- #
file_modified = datetime.fromtimestamp(os.path.getmtime(PREDICTIONS_PATH))
st.caption(f"Last updated: {file_modified.strftime('%Y-%m-%d %H:%M:%S')} | Auto-refresh every 30s")

# --- AUTO-REFRESH TRIGGER ---
# Force rerun every 30 seconds
time.sleep(30)
st.rerun()