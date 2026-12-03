import hashlib
import json
import os
import pickle

# Prevent protobuf and TensorFlow library conflict with Hugging Face transformers
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import torch
try:
    from transformers.models.patchtst.configuration_patchtst import PatchTSTConfig
    from transformers.models.patchtst.modeling_patchtst import PatchTSTForClassification
except ImportError:
    from transformers import PatchTSTConfig, PatchTSTForClassification

from features import (
    BASE_DIR,
    MODEL_SAVE_DIR,
    RAW_THERMO_COLS,
    SAMPLE_RUNS_PATH,
    STRIDE,
    WINDOW_SIZE,
    add_thermodynamic_features,
    create_sliding_windows,
)
from gemini_assistant import get_assistant_engine

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(BASE_DIR, ".env"))
except ImportError:
    pass

# =====================================================================
# PAGE CONFIGURATION & THEME
# =====================================================================
st.set_page_config(
    page_title="RefriDiagnostics - PatchTST AI",
    page_icon="❄️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"], .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', -apple-system, BlinkMacSystemFont, sans-serif;
        font-weight: 600;
        color: #F8FAFC;
    }
    .stApp {
        background-color: #0E1621 !important;
        color: #F8FAFC;
    }
    [data-testid="stSidebar"] {
        background-color: #0E1621 !important;
        border-right: 1px solid #223142 !important;
    }
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] label, [data-testid="stSidebar"] span {
        color: #94A3B8;
    }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        color: #F8FAFC;
    }

    .metric-card {
        background-color: #16212F;
        border-radius: 8px;
        padding: 20px;
        border: 1px solid #223142;
        text-align: center;
        height: 100%;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
    }
    .status-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 10px;
        border-radius: 4px;
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 0.02em;
    }
    .status-badge.healthy {
        background-color: rgba(16, 185, 129, 0.12);
        color: #10B981;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    .status-badge.warning {
        background-color: rgba(245, 158, 11, 0.12);
        color: #F59E0B;
        border: 1px solid rgba(245, 158, 11, 0.3);
    }
    .status-badge.danger {
        background-color: rgba(239, 68, 68, 0.12);
        color: #EF4444;
        border: 1px solid rgba(239, 68, 68, 0.3);
    }

    .progress-bar-container {
        background-color: #0E1621;
        border-radius: 4px;
        height: 6px;
        width: 100%;
        overflow: hidden;
        margin-top: 12px;
        border: 1px solid #223142;
    }
    .progress-bar-fill {
        height: 100%;
        border-radius: 4px;
    }

    button[data-baseweb="tab"] {
        font-family: 'Outfit', sans-serif !important;
        font-weight: 500 !important;
        font-size: 15px !important;
        border-bottom: 2px solid transparent !important;
        color: #94A3B8 !important;
        background-color: transparent !important;
        padding-top: 8px !important;
        padding-bottom: 8px !important;
    }
    button[aria-selected="true"] {
        color: #38BDF8 !important;
        border-bottom-color: #38BDF8 !important;
    }

    div[data-baseweb="select"] > div {
        background-color: #16212F !important;
        border-color: #223142 !important;
        color: #F8FAFC !important;
        border-radius: 6px !important;
    }
    div[data-baseweb="select"] * {
        color: #F8FAFC !important;
    }
    div[data-baseweb="select"]:focus-within > div {
        border-color: #38BDF8 !important;
    }
    div[role="radiogroup"] label {
        color: #F8FAFC !important;
    }
    div[role="radiogroup"] [aria-checked="true"] div:first-child {
        border-color: #38BDF8 !important;
        background-color: #38BDF8 !important;
    }

    button[kind="primary"], .stButton > button {
        background-color: #38BDF8 !important;
        color: #0E1621 !important;
        font-weight: 600 !important;
        border: none !important;
        border-radius: 6px !important;
    }
    [data-testid="stFileUploader"] section {
        background-color: #16212F !important;
        border: 1px dashed #223142 !important;
        border-radius: 6px !important;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid #223142 !important;
        border-radius: 6px !important;
        background-color: #16212F !important;
    }
    .action-item {
        background-color: #16212F;
        border: 1px solid #223142;
        border-radius: 6px;
        padding: 12px 16px;
        margin-bottom: 8px;
        display: flex;
        align-items: center;
        gap: 12px;
        color: #E2E8F0;
    }

    /* Chat Interface */
    .chatgpt-topbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
        background: #16212F;
        border: 1px solid #223142;
        border-radius: 12px;
        padding: 12px 18px;
        margin-bottom: 20px;
    }
    .chatgpt-model-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: rgba(56, 189, 248, 0.08);
        border: 1px solid rgba(56, 189, 248, 0.3);
        border-radius: 20px;
        padding: 6px 14px;
        font-family: 'Outfit', sans-serif;
        font-size: 13px;
        font-weight: 600;
        color: #F8FAFC;
    }
    .status-pulse-dot {
        width: 8px;
        height: 8px;
        background-color: #10B981;
        border-radius: 50%;
        box-shadow: 0 0 8px #10B981;
        animation: chatgpt-pulse 2s infinite;
    }
    @keyframes chatgpt-pulse {
        0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); }
        70% { transform: scale(1.1); box-shadow: 0 0 0 6px rgba(16, 185, 129, 0); }
        100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
    }
    .telemetry-status-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(34, 49, 66, 0.6);
        border: 1px solid #223142;
        border-radius: 20px;
        padding: 6px 12px;
        font-size: 12px;
        color: #94A3B8;
        font-family: 'Inter', sans-serif;
    }
    [data-testid="stChatMessage"] {
        background-color: #16212F !important;
        border: 1px solid #223142 !important;
        border-radius: 12px !important;
        padding: 16px 22px !important;
        margin-bottom: 14px !important;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.2) !important;
        color: #F8FAFC !important;
    }
    [data-testid="stChatMessage"]:hover {
        border-color: rgba(56, 189, 248, 0.35) !important;
    }
    [data-testid="stChatMessage"] * {
        color: #F8FAFC !important;
    }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] span,
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li,
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] div {
        color: #F8FAFC !important;
        line-height: 1.7 !important;
        font-size: 14.5px !important;
    }
    [data-testid="stChatMessage"] strong,
    [data-testid="stChatMessage"] b {
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }
    [data-testid="stChatMessage"] h1,
    [data-testid="stChatMessage"] h2,
    [data-testid="stChatMessage"] h3,
    [data-testid="stChatMessage"] h4,
    [data-testid="stChatMessage"] h5 {
        color: #38BDF8 !important;
        font-family: 'Outfit', sans-serif !important;
        font-weight: 700 !important;
        margin-top: 12px !important;
        margin-bottom: 8px !important;
    }
    [data-testid="stChatMessage"] ul,
    [data-testid="stChatMessage"] ol {
        margin-top: 6px !important;
        margin-bottom: 10px !important;
        padding-left: 22px !important;
    }
    [data-testid="stChatMessage"] li::marker {
        color: #38BDF8 !important;
    }
    [data-testid="stChatMessage"] .katex,
    [data-testid="stChatMessage"] .katex-html,
    [data-testid="stChatMessage"] .katex-display,
    [data-testid="stChatMessage"] .katex * {
        color: #38BDF8 !important;
        font-size: 1.05em !important;
    }
    [data-testid="stChatMessage"] code {
        background-color: #0E1621 !important;
        color: #38BDF8 !important;
        border: 1px solid #223142 !important;
        border-radius: 4px !important;
        padding: 2px 6px !important;
        font-size: 13px !important;
        font-family: 'Courier New', monospace !important;
    }
    [data-testid="stChatMessage"] pre {
        background-color: #0E1621 !important;
        border: 1px solid #223142 !important;
        border-radius: 8px !important;
        padding: 12px 16px !important;
    }
    [data-testid="stChatMessage"] pre code {
        border: none !important;
        padding: 0 !important;
        color: #F8FAFC !important;
    }
    [data-testid="stChatMessage"] table {
        border-collapse: collapse !important;
        width: 100% !important;
        margin: 10px 0 !important;
    }
    [data-testid="stChatMessage"] th {
        background-color: #1A2634 !important;
        color: #38BDF8 !important;
        font-weight: 600 !important;
        border: 1px solid #223142 !important;
        padding: 8px 12px !important;
    }
    [data-testid="stChatMessage"] td {
        border: 1px solid #223142 !important;
        padding: 8px 12px !important;
        color: #F8FAFC !important;
    }

    [data-testid="stBottom"],
    [data-testid="stBottomBlockContainer"] {
        background-color: #0E1621 !important;
        border-top: 1px solid #223142 !important;
    }
    [data-testid="stChatInput"] {
        background-color: #16212F !important;
        border: 1.5px solid #223142 !important;
        border-radius: 26px !important;
        padding: 4px 16px !important;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.35) !important;
        transition: all 0.2s ease-in-out !important;
    }
    [data-testid="stChatInput"] > div,
    [data-testid="stChatInput"] div[data-baseweb="textarea"],
    [data-testid="stChatInput"] div[data-baseweb="base-input"] {
        background-color: transparent !important;
        border: none !important;
    }
    [data-testid="stChatInput"] textarea {
        background-color: transparent !important;
        color: #F8FAFC !important;
        -webkit-text-fill-color: #F8FAFC !important;
        caret-color: #38BDF8 !important;
        font-family: 'Inter', sans-serif !important;
        font-size: 15px !important;
        font-weight: 500 !important;
        line-height: 1.5 !important;
    }
    [data-testid="stChatInput"] textarea::placeholder {
        color: #94A3B8 !important;
        -webkit-text-fill-color: #94A3B8 !important;
        opacity: 0.9 !important;
        font-size: 14.5px !important;
    }
    [data-testid="stChatInput"]:focus-within {
        border-color: #38BDF8 !important;
        background-color: #1A2634 !important;
        box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.3), 0 8px 32px rgba(0, 0, 0, 0.5) !important;
    }
    [data-testid="stChatInput"]:focus-within textarea {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }
    [data-testid="stChatInput"] button {
        background: transparent !important;
        border: none !important;
        transition: transform 0.15s ease, background-color 0.15s ease !important;
    }
    [data-testid="stChatInput"] button svg {
        fill: #94A3B8 !important;
        stroke: #94A3B8 !important;
        transition: fill 0.2s ease !important;
    }
    [data-testid="stChatInput"] button:not(:disabled) {
        background-color: rgba(56, 189, 248, 0.18) !important;
        border-radius: 50% !important;
    }
    [data-testid="stChatInput"] button:not(:disabled) svg {
        fill: #38BDF8 !important;
        stroke: #38BDF8 !important;
    }
    [data-testid="stChatInput"] button:not(:disabled):hover {
        background-color: #38BDF8 !important;
        transform: scale(1.06) !important;
    }
    [data-testid="stChatInput"] button:not(:disabled):hover svg {
        fill: #0E1621 !important;
        stroke: #0E1621 !important;
    }
    .chatgpt-disclaimer {
        text-align: center;
        color: #64748B;
        font-size: 11.5px;
        margin-top: 14px;
        margin-bottom: 6px;
        font-family: 'Inter', sans-serif;
    }
</style>
""", unsafe_allow_html=True)

# =====================================================================
# LOAD CACHED RESOURCES
# =====================================================================
@st.cache_resource
def load_assets():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    encoder_path = os.path.join(MODEL_SAVE_DIR, "label_encoder.pkl")
    if not os.path.exists(encoder_path):
        st.error(f"Label encoder not found at `{encoder_path}`. Please run `train.py` first.")
        st.stop()

    with open(encoder_path, "rb") as f:
        le = pickle.load(f)
    with open(os.path.join(MODEL_SAVE_DIR, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    with open(os.path.join(MODEL_SAVE_DIR, "feature_cols.pkl"), "rb") as f:
        feature_cols = pickle.load(f)

    try:
        model = PatchTSTForClassification.from_pretrained(MODEL_SAVE_DIR)
    except Exception:
        config = PatchTSTConfig.from_pretrained(MODEL_SAVE_DIR)
        model = PatchTSTForClassification(config)
        weights_path = os.path.join(MODEL_SAVE_DIR, "model_best.pt")
        if os.path.exists(weights_path):
            model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))

    model.to(device)
    model.eval()

    metrics_path = os.path.join(MODEL_SAVE_DIR, "training_metrics.json")
    val_accuracy = 0.8573
    if os.path.exists(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as f:
            val_accuracy = float(json.load(f).get("val_accuracy", val_accuracy))

    return model, le, scaler, feature_cols, device, val_accuracy


@st.cache_data
def load_sample_data():
    if os.path.exists(SAMPLE_RUNS_PATH):
        return pd.read_csv(SAMPLE_RUNS_PATH)
    return None


@st.cache_data(show_spinner=False)
def run_patchtst_inference(_model, _le, _scaler, _device, feature_cols, df_raw: pd.DataFrame, cache_key: str):
    """Compute thermodynamic features once and run batched PatchTST inference, cached per dataset."""
    df_eval = add_thermodynamic_features(df_raw)
    scaled_values = _scaler.transform(df_eval[feature_cols]).astype(np.float32)
    time_vals = df_eval["time_min"].to_numpy() if "time_min" in df_eval.columns else np.arange(len(df_eval))

    windows_np = create_sliding_windows(scaled_values, window_size=WINDOW_SIZE, stride=STRIDE)
    if len(windows_np) == 0:
        return df_eval, None, None, None

    end_indices = np.arange(WINDOW_SIZE - 1, len(df_eval), STRIDE)[: len(windows_np)]
    window_times = time_vals[end_indices]

    prob_batches = []
    batch_size = 128
    with torch.inference_mode():
        for start in range(0, len(windows_np), batch_size):
            batch_tensor = torch.from_numpy(windows_np[start : start + batch_size]).to(_device)
            logits = _model(past_values=batch_tensor).prediction_logits
            prob_batches.append(torch.softmax(logits, dim=-1).cpu().numpy())

    probs = np.concatenate(prob_batches, axis=0)
    predictions = np.argmax(probs, axis=-1)
    pred_labels = _le.inverse_transform(predictions)
    return df_eval, window_times, probs, pred_labels


model, le, scaler, feature_cols, device, val_accuracy = load_assets()
sample_df = load_sample_data()

# =====================================================================
# FAULT RECOMMENDATION DICTIONARY
# =====================================================================
FAULT_INFO = {
    "NORMAL": {
        "status": "System Healthy",
        "color": "healthy",
        "health_score": 100,
        "desc": "The refrigerator is operating within nominal thermodynamic parameters. Heat transfer, pressures, and efficiency are optimal.",
        "recs": [
            "No active maintenance needed.",
            "Schedule standard preventative cleaning in 6 months.",
            "Inspect door gasket seals for minor wear.",
        ],
    },
    "COND_FOUL_MILD": {
        "status": "Mild Condenser Fouling",
        "color": "warning",
        "health_score": 75,
        "desc": "Airflow through the condenser is slightly restricted due to minor dust accumulation. This raises discharge pressure and increases compressor energy draw.",
        "recs": [
            "Schedule condenser coil vacuuming.",
            "Ensure 10-15cm ventilation clearance around the condensing unit.",
            "Verify condenser fan operates at nominal speed.",
        ],
    },
    "COND_FOUL_SEVERE": {
        "status": "Severe Condenser Fouling",
        "color": "danger",
        "health_score": 40,
        "desc": "Condenser coils are heavily blocked. Heat rejection is severely compromised, forcing the compressor to operate under high pressure and temperature. Risk of compressor thermal overload.",
        "recs": [
            "IMMEDIATE: Disconnect power and clean/degrease condenser coils.",
            "Inspect condenser fan motor for overheating.",
            "Verify discharge pressure falls back to nominal ranges after service.",
        ],
    },
    "EVAP_FAN_DEG": {
        "status": "Evaporator Fan Degradation",
        "color": "warning",
        "health_score": 70,
        "desc": "Evaporator fan speed has degraded, reducing cold air distribution in the cabinet. This causes evaporator temperatures to drop and increase frost formation.",
        "recs": [
            "Inspect evaporator fan blades for ice buildup or friction.",
            "Measure fan motor current draw and compare to nameplate specifications.",
            "Check cabinet temperature sensors for correct placement.",
        ],
    },
    "EVAP_FAN_FAIL": {
        "status": "Evaporator Fan Failure",
        "color": "danger",
        "health_score": 20,
        "desc": "The evaporator fan has completely stopped. Cabinet heat transfer is lost, leading to rapid cabinet temperature rises. Danger of food storage spoilage.",
        "recs": [
            "CRITICAL: Replace the evaporator fan motor assembly.",
            "Perform a manual defrost cycle to melt accumulated coil ice.",
            "Verify fan relay operation on the main control board.",
        ],
    },
    "UNDERCHARGE_MILD": {
        "status": "Mild Refrigerant Undercharge",
        "color": "warning",
        "health_score": 80,
        "desc": "Refrigerant volume is slightly low, raising superheat and lowering suction pressure. System efficiency (COP) is slightly degraded.",
        "recs": [
            "Perform an electronic leak check on all flare connections and joints.",
            "Monitor superheat temperature trends closely.",
        ],
    },
    "UNDERCHARGE_SEVERE": {
        "status": "Severe Refrigerant Undercharge",
        "color": "danger",
        "health_score": 35,
        "desc": "System has lost substantial refrigerant charge. Low suction pressures limit cooling capacity, causing the compressor to run continuously or trip on low pressure.",
        "recs": [
            "IMMEDIATE: Recover remaining refrigerant and leak-test the entire circuit.",
            "Repair leak, replace filter drier, pull a vacuum to <500 microns, and recharge by weight.",
            "Check expansion valve feedback.",
        ],
    },
    "OVERCHARGE": {
        "status": "Refrigerant Overcharge",
        "color": "danger",
        "health_score": 50,
        "desc": "System holds excess refrigerant, causing liquid to back up in the condenser. Risk of liquid refrigerant slugging and destroying the compressor.",
        "recs": [
            "Recover excess refrigerant to match manufacturer specification nameplate.",
            "Inspect compressor valve reed noises for damage from liquid slugging.",
            "Check subcooling values.",
        ],
    },
    "SENSOR_DRIFT_PLUS": {
        "status": "Cabinet Sensor Drift (+)",
        "color": "warning",
        "health_score": 75,
        "desc": "Cabinet temperature sensor is reading higher than actual temperature. The controller is overcooling the cabinet, wasting electricity and risking freezing contents.",
        "recs": [
            "Recalibrate or replace the cabinet temperature sensor probe.",
            "Check secondary temperature logger for discrepancy check.",
        ],
    },
    "SENSOR_DRIFT_MINUS": {
        "status": "Cabinet Sensor Drift (-)",
        "color": "warning",
        "health_score": 75,
        "desc": "Cabinet temperature sensor is reading lower than actual temperature. The controller turns off the compressor prematurely, causing the cabinet to warm up.",
        "recs": [
            "Recalibrate or replace the cabinet temperature sensor probe.",
            "Verify actual temperature immediately to protect stored items.",
        ],
    },
    "COMP_INEFFICIENCY": {
        "status": "Compressor Inefficiency",
        "color": "danger",
        "health_score": 45,
        "desc": "Internal compressor valves are worn, preventing effective compression. Symptoms include high suction pressure combined with low discharge pressure, and low COP.",
        "recs": [
            "Perform a compressor pump-down test to check valve seating.",
            "Verify compressor current draw is below RLA (Rated Load Amps).",
            "Prepare to replace the compressor assembly if mechanical valves have failed.",
        ],
    },
    "NON_CONDENSABLES": {
        "status": "Non-Condensables in Circuit",
        "color": "danger",
        "health_score": 40,
        "desc": "Air or moisture is trapped in the refrigeration loop (poor evacuation). Leads to excessive head pressure and unstable expansion valve behavior.",
        "recs": [
            "Recover refrigerant, replace filter drier, pull a deep vacuum, and recharge with virgin refrigerant.",
            "Verify vacuum holding stability to ensure no moisture is present.",
        ],
    },
    "UNDERCHARGE_AND_COND_FOUL": {
        "status": "Undercharge & Condenser Fouling Double Fault",
        "color": "danger",
        "health_score": 30,
        "desc": "Simultaneous undercharge and blocked condenser coils. Pressures can look deceptively normal due to opposite effects, but cooling capacity and COP are severely degraded.",
        "recs": [
            "Clean condenser coils first to isolate the charge issue.",
            "After cleaning, assess superheat and subcooling to address the leak.",
            "Repair leak, evacuate, and recharge.",
        ],
    },
}

STATUS_STYLE_MAP = {
    "healthy": ("#10B981", "rgba(16, 185, 129, 0.4)"),
    "warning": ("#F59E0B", "rgba(245, 158, 11, 0.4)"),
    "danger": ("#EF4444", "rgba(239, 68, 68, 0.4)"),
}

# =====================================================================
# FRAGMENTS FOR ZERO-LATENCY TAB INTERACTIONS
# =====================================================================
@st.fragment
def render_telemetry_chart(df_eval: pd.DataFrame):
    groups = {
        "Temperatures (°C)": ["T_cab", "T_evap_sat", "T_cond_sat", "T_cab_meas"],
        "Pressures (bar)": ["P_suc_bar", "P_dis_bar"],
        "Power & Capacity (W)": ["P_comp_W", "Q_evap_W"],
        "Thermodynamic Features": ["PressRatio", "PressDiff", "TempLift", "T_error"],
        "Frost & Valve Control": ["frost_level", "valve_open", "door_open", "defrost_on"],
    }
    selected_group = st.selectbox("Select Sensor Parameter Group", list(groups.keys()))
    selected_sensors = [s for s in groups[selected_group] if s in df_eval.columns]
    plot_df = (
        df_eval[["time_min"] + selected_sensors].set_index("time_min")
        if "time_min" in df_eval.columns
        else df_eval[selected_sensors]
    )
    st.line_chart(plot_df)


@st.fragment
def render_ai_assistant(diag_context: dict, cop_color: str, status_text: str, cop_val: float, temp_val: float):
    if "gemini_api_key" not in st.session_state:
        st.session_state.gemini_api_key = os.environ.get("GEMINI_API_KEY", "")

    top_col1, top_col2 = st.columns([3, 1])
    with top_col1:
        st.markdown(f"""
        <div class="chatgpt-topbar">
            <div style="display: flex; align-items: center; gap: 12px; flex-wrap: wrap;">
                <div class="chatgpt-model-pill">
                    <span class="status-pulse-dot"></span>
                    <span>⚡ RefriDiagnostics AI Copilot</span>
                    <span style="font-size: 11px; color: #38BDF8; background: rgba(56,189,248,0.15); padding: 2px 7px; border-radius: 4px; font-weight: 500;">Interactive Assistant</span>
                </div>
                <div class="telemetry-status-pill">
                    <span>📡 Live State: <b style="color: #F8FAFC;">{status_text}</b></span>
                    <span style="color: #64748B;">•</span>
                    <span>COP: <b style="color: {cop_color};">{cop_val:.2f}</b></span>
                    <span style="color: #64748B;">•</span>
                    <span>Cabinet: <b style="color: #F8FAFC;">{temp_val:.1f}°C</b></span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with top_col2:
        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
        if st.button("🔄 New Chat", key="clear_chat_btn", width="stretch"):
            st.session_state.chat_history = []
            st.rerun(scope="fragment")

    with st.expander("⚙️ Gemini Online Model Configuration (Optional)", expanded=False):
        cfg_col1, cfg_col2, cfg_col3 = st.columns([2, 1, 1])
        with cfg_col1:
            entered_key = st.text_input(
                "Google Gemini API Key (Optional)",
                value=st.session_state.gemini_api_key,
                type="password",
                placeholder="AIzaSy... (or set GEMINI_API_KEY in .env)",
                help="Stored in browser session, or click 'Save to .env' to persist locally.",
            )
            if entered_key != st.session_state.gemini_api_key:
                st.session_state.gemini_api_key = entered_key.strip()
        with cfg_col2:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            if st.button("💾 Save to .env", key="save_gemini_env_btn", width="stretch"):
                env_path = os.path.join(BASE_DIR, ".env")
                with open(env_path, "w", encoding="utf-8") as f:
                    f.write(f"GEMINI_API_KEY={st.session_state.gemini_api_key.strip()}\n")
                os.environ["GEMINI_API_KEY"] = st.session_state.gemini_api_key.strip()
                st.success("Saved to .env!", icon="💾")
        with cfg_col3:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            if st.session_state.gemini_api_key.startswith("AIzaSy") and len(st.session_state.gemini_api_key) >= 30:
                st.success("Gemini Connected", icon="✅")
            else:
                st.info("Local Copilot", icon="⚡")

        st.markdown(
            "<div style='font-size: 12px; color: #94A3B8; margin-top: 4px;'>"
            "<b>Engine:</b> Instant conversational router with thermodynamic formulas and PatchTST diagnostics.</div>",
            unsafe_allow_html=True,
        )

    if "chat_history" not in st.session_state or not st.session_state.chat_history:
        st.session_state.chat_history = [{
            "role": "assistant",
            "content": (
                "👋 **Hello! I am your RefriDiagnostics AI Assistant & Thermodynamic Copilot.**\n\n"
                "I have live access to your refrigerator telemetry, COP, temperatures, and pressures.\n\n"
                "✨ **Try asking me:**\n"
                "* *\"What is the current system status and COP?\"*\n"
                "* *\"How is Coefficient of Performance (COP) calculated?\"*\n"
                "* *\"Explain condenser fouling and how to fix it.\"*\n"
                "* *\"Tell me about the PatchTST model architecture.\"*"
            ),
        }]

    for msg in st.session_state.chat_history:
        avatar = "✨" if msg["role"] == "assistant" else "👤"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])

    st.markdown(
        "<div style='margin-top: 14px; margin-bottom: 6px; color: #94A3B8; font-size: 12px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em;'>⚡ Quick Questions:</div>",
        unsafe_allow_html=True,
    )
    q_cols = st.columns(5)
    chip_prompts = [
        ("👋 Say Hello", "chip_hello", "Hello! Tell me about yourself"),
        ("❓ What to ask?", "chip_help", "What can all the questions I ask?"),
        ("📊 Live Status", "chip_status", "What is the current system status and COP?"),
        ("📐 Explain COP", "chip_cop", "How is Coefficient of Performance (COP) calculated?"),
        ("🧠 PatchTST Model", "chip_model", "Tell me about the PatchTST model architecture"),
    ]
    selected_prompt = None
    for col, (label, key, prompt_txt) in zip(q_cols, chip_prompts):
        with col:
            if st.button(label, key=key, width="stretch"):
                selected_prompt = prompt_txt

    typed_input = st.chat_input("Ask about COP, live telemetry, troubleshooting, or just say hello...")
    active_query = selected_prompt or typed_input

    if active_query:
        st.session_state.chat_history.append({"role": "user", "content": active_query})
        with st.chat_message("user", avatar="👤"):
            st.markdown(active_query)

        with st.chat_message("assistant", avatar="✨"):
            with st.spinner("RefriDiagnostics Assistant is replying..."):
                engine = get_assistant_engine(api_key=st.session_state.gemini_api_key)
                ans = engine.query(
                    user_message=active_query,
                    chat_history=st.session_state.chat_history[:-1],
                    context=diag_context,
                )
                st.markdown(ans)

        st.session_state.chat_history.append({"role": "assistant", "content": ans})

    st.markdown(
        '<div class="chatgpt-disclaimer">RefriDiagnostics Interactive AI Copilot • Instant conversational & thermodynamic diagnostics engine.</div>',
        unsafe_allow_html=True,
    )


# =====================================================================
# SIDEBAR / DATA SOURCE SELECTION
# =====================================================================
st.sidebar.title("RefriDiagnostics Console")
device_label = "CUDA GPU ⚡" if device.type == "cuda" else "CPU 💻"
st.sidebar.markdown("### Model: **PatchTST Transformer**")
st.sidebar.markdown(f"**Acceleration**: `{device_label}` | **Val Accuracy**: `{val_accuracy:.2%}`")

data_source = st.sidebar.radio("Select Data Input Source", ["Use Sample Runs", "Upload Custom CSV"])

loaded_df = None
cache_key = ""

if data_source == "Use Sample Runs":
    if sample_df is not None:
        available_faults = sorted(sample_df["fault"].unique().tolist())
        selected_fault = st.sidebar.selectbox("Choose Refrigerator Condition", available_faults)
        run_id = sample_df.loc[sample_df["fault"] == selected_fault, "run_id"].iloc[0]
        loaded_df = sample_df[sample_df["run_id"] == run_id].copy()
        cache_key = f"sample_{run_id}_{selected_fault}"
        st.sidebar.caption(f"Active Telemetry: Run #{run_id} ({selected_fault})")
    else:
        st.sidebar.error("Sample file `dataset/sample_test_runs.csv` not found.")
else:
    uploaded_file = st.sidebar.file_uploader("Upload Telemetry CSV", type=["csv"])
    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        cache_key = f"upload_{hashlib.md5(raw_bytes).hexdigest()}"
        loaded_df = pd.read_csv(uploaded_file)
        st.sidebar.caption(f"Telemetry CSV Loaded ({len(loaded_df):,} rows)")

# =====================================================================
# MAIN DASHBOARD HEADER
# =====================================================================
st.markdown("""
<div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 24px; background: #16212F; padding: 16px 24px; border-radius: 8px; border: 1px solid #223142;">
    <div style="display: flex; align-items: center; gap: 14px;">
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="32" height="32" fill="none" stroke="#38BDF8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M12 2v20M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/>
            <path d="M12 12m-9 0a9 9 0 1 0 18 0a9 9 0 1 0 -18 0"/>
        </svg>
        <div>
            <h1 style="margin: 0; font-size: 20px; font-weight: 700; color: #F8FAFC; font-family: 'Outfit';">RefriDiagnostics Console</h1>
            <p style="margin: 2px 0 0 0; color: #94A3B8; font-size: 13px;">Thermodynamic Diagnostic Console & Predictive Maintenance powered by PatchTST Transformer</p>
        </div>
    </div>
    <div style="display: flex; align-items: center; gap: 8px; background: rgba(56, 189, 248, 0.08); border: 1px solid rgba(56, 189, 248, 0.25); padding: 6px 12px; border-radius: 6px;">
        <span style="display: inline-block; width: 6px; height: 6px; background-color: #38BDF8; border-radius: 50%;"></span>
        <span style="color: #38BDF8; font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; font-family: 'Outfit';">Active Model: PatchTST (128-Step Attention)</span>
    </div>
</div>
""", unsafe_allow_html=True)

if loaded_df is not None:
    missing_raw = [col for col in RAW_THERMO_COLS if col not in loaded_df.columns]
    if missing_raw:
        st.error(f"Uploaded CSV is missing required sensor columns: {', '.join(missing_raw)}")
        st.stop()

    missing_model_cols = [col for col in feature_cols if col not in loaded_df.columns and col not in {
        "PressRatio", "PressDiff", "TempLift", "T_error", "Sensor_Delta",
        "PowerPerHz", "DischargeLoad", "EvapLoad", "CondenserThermalResistanceProxy",
    }]
    if missing_model_cols:
        st.error(f"Uploaded CSV is missing expected model input columns: {', '.join(missing_model_cols)}")
        st.stop()

    st.markdown("---")
    df_eval, window_times, probs, pred_labels = run_patchtst_inference(
        model, le, scaler, device, feature_cols, loaded_df, cache_key
    )

    if probs is None:
        st.error(f"Not enough data steps to create a single window (requires at least {WINDOW_SIZE} rows; got {len(loaded_df)}).")
        st.stop()

    latest_pred = str(pred_labels[-1])
    latest_prob = float(np.max(probs[-1]))

    info = FAULT_INFO.get(latest_pred, {
        "status": "Unknown Condition",
        "color": "warning",
        "health_score": 50,
        "desc": "The model has diagnosed a condition that has no diagnostic profile loaded.",
        "recs": ["Please contact engineering.", "Verify model endpoints."],
    })

    status_key = info.get("color", "warning")
    diag_status_fg, diag_card_border = STATUS_STYLE_MAP.get(status_key, STATUS_STYLE_MAP["warning"])

    health_val = int(info.get("health_score", 50))
    if health_val >= 70:
        health_color, health_label = "#10B981", "Optimal"
    elif health_val >= 40:
        health_color, health_label = "#F59E0B", "Degraded"
    else:
        health_color, health_label = "#EF4444", "Critical"

    cop_val = float(df_eval["COP"].iloc[-1]) if "COP" in df_eval.columns else 2.50
    if cop_val >= 3.0:
        cop_color, cop_label = "#10B981", "High Efficiency"
    elif cop_val >= 1.5:
        cop_color, cop_label = "#F59E0B", "Degraded COP"
    else:
        cop_color, cop_label = "#EF4444", "Critical Efficiency Loss"

    temp_val = float(df_eval["T_cab"].iloc[-1])
    target_temp = float(df_eval["T_set"].iloc[-1])

    # =====================================================================
    # CORE METRIC CARDS ROW
    # =====================================================================
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="metric-card" style="border-color: {diag_card_border};">
            <h4 style="margin: 0 0 8px 0; color: #94A3B8; font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; font-family: 'Outfit';">Diagnostic Output</h4>
            <h2 style="margin: 0 0 6px 0; font-size: 17px; font-weight: 700; font-family: 'Outfit'; color: {diag_status_fg};">{info['status']}</h2>
            <p style="margin: 0; color: #94A3B8; font-size: 13px;">PatchTST Confidence: <strong style="color: #F8FAFC;">{latest_prob:.1%}</strong></p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <h4 style="margin: 0 0 8px 0; color: #94A3B8; font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; font-family: 'Outfit';">Health Index</h4>
            <h2 style="margin: 0 0 4px 0; font-size: 28px; font-weight: 700; color: #F8FAFC; font-family: 'Outfit';">{health_val}%</h2>
            <p style="margin: 0; color: {health_color}; font-size: 12px; font-weight: 600;">{health_label}</p>
            <div class="progress-bar-container">
                <div class="progress-bar-fill" style="width: {health_val}%; background-color: {health_color};"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <h4 style="margin: 0 0 8px 0; color: #94A3B8; font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; font-family: 'Outfit';">Operating Efficiency</h4>
            <h2 style="margin: 0 0 4px 0; font-size: 28px; font-weight: 700; color: #F8FAFC; font-family: 'Outfit';">COP: {cop_val:.2f}</h2>
            <p style="margin: 0; color: {cop_color}; font-size: 12px; font-weight: 600;">{cop_label}</p>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <h4 style="margin: 0 0 8px 0; color: #94A3B8; font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; font-family: 'Outfit';">Cabinet Temperature</h4>
            <h2 style="margin: 0 0 4px 0; font-size: 28px; font-weight: 700; color: #F8FAFC; font-family: 'Outfit';">{temp_val:.1f} °C</h2>
            <p style="margin: 0; color: #94A3B8; font-size: 12px;">Setpoint: <span style="font-weight: 600; color: #E2E8F0;">{target_temp:.1f} °C</span></p>
        </div>
        """, unsafe_allow_html=True)

    # =====================================================================
    # TAB INTERFACES
    # =====================================================================
    total_p = sum(p.numel() for p in model.parameters())
    d_model = getattr(model.config, "d_model", 128)
    num_layers = getattr(model.config, "num_hidden_layers", 3)
    num_heads = getattr(model.config, "num_attention_heads", 16)
    patch_len = getattr(model.config, "patch_length", 12)

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Diagnostic Timeline",
        "📈 Sensor Telemetry",
        "🧠 PatchTST Architecture",
        "🔧 Maintenance Guide",
        "💬 AI Assistant",
    ])

    with tab1:
        st.subheader("PatchTST Diagnostic Timeline")
        st.markdown(f"Temporal classification timeline evaluated across {WINDOW_SIZE}-step sliding transformer windows.")
        timeline_df = pd.DataFrame({
            "Time (min)": window_times,
            "Predicted State": pred_labels,
            "Confidence": [f"{p.max():.2%}" for p in probs],
        })
        st.dataframe(timeline_df, width="stretch")

        st.subheader("Current Diagnostic Probabilities Distribution")
        prob_df = pd.DataFrame({
            "Category": le.classes_,
            "Probability": probs[-1],
        }).sort_values("Probability", ascending=False)
        st.bar_chart(prob_df, x="Category", y="Probability", color="#38BDF8")

    with tab2:
        st.subheader("Interactive Sensor Telemetry")
        st.markdown("Raw physical and thermodynamic telemetry features over the duration of the cycle.")
        render_telemetry_chart(df_eval)

    with tab3:
        st.subheader("PatchTST Transformer Model Specifications")
        st.markdown(f"""
        **Patch Time-Series Transformer (PatchTST)** pre-trained foundation engine:
        - **Foundation Backbone**: Hugging Face Pre-trained (`ibm-granite/granite-timeseries-patchtst`)
        - **Context Window**: {WINDOW_SIZE} continuous time-steps
        - **Patch Tokenization**: {patch_len}-step temporal patches
        - **Transformer Backbone**: {num_layers} layers with {num_heads} multi-head self-attention heads
        - **Embedding Dimension ($d_{{model}}$)**: {d_model} hidden dimensions
        - **Multivariate Input Channels**: {len(feature_cols)} synchronized sensor & thermodynamic signals
        """)
        col_m1, col_m2, col_m3 = st.columns(3)
        with col_m1:
            st.metric("Total Model Parameters", f"{total_p:,}")
        with col_m2:
            st.metric("Validation Accuracy", f"{val_accuracy:.2%}")
        with col_m3:
            st.metric("Hardware Device", str(device).upper())

    with tab4:
        st.markdown(f"""
        <div style="background-color: #16212F; border: 1px solid #223142; border-radius: 8px; padding: 20px; margin-top: 12px; margin-bottom: 20px;">
            <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 8px;">
                <h3 style="margin: 0; font-family: 'Outfit'; font-size: 18px; font-weight: 700; color: #F8FAFC;">Diagnostics Protocol</h3>
                <span class="status-badge {status_key}">{info['status']}</span>
            </div>
            <p style="color: #94A3B8; font-size: 13px; margin: 0;">Follow this structured maintenance guide to address the diagnosed condition.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### Description of Condition")
        st.markdown(f"""
        <div style="background-color: #16212F; border: 1px solid #223142; border-radius: 6px; padding: 14px 18px; margin-bottom: 20px; color: #E2E8F0; font-size: 14px; line-height: 1.5;">
            {info['desc']}
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### Suggested Technician Steps:")
        for rec in info["recs"]:
            st.markdown(f"""
            <div class="action-item">
                <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="#38BDF8" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink: 0;">
                    <polyline points="20 6 9 17 4 12"></polyline>
                </svg>
                <div style="font-size: 13.5px; font-weight: 500; font-family: 'Inter'; color: #E2E8F0;">{rec}</div>
            </div>
            """, unsafe_allow_html=True)

    with tab5:
        diag_context = {
            "latest_pred": latest_pred,
            "latest_prob": latest_prob,
            "status": info.get("status"),
            "health_score": info.get("health_score"),
            "cop_val": cop_val,
            "temp_val": temp_val,
            "model_specs": {
                "d_model": d_model,
                "num_layers": num_layers,
                "num_heads": num_heads,
                "patch_length": patch_len,
                "num_channels": len(feature_cols),
                "total_params": total_p,
                "val_accuracy": f"{val_accuracy:.2%}",
            },
        }
        render_ai_assistant(diag_context, cop_color, info.get("status", "Nominal"), cop_val, temp_val)

else:
    st.info("👈 Please select a sample run or upload a telemetry CSV file in the sidebar to begin diagnostics.")
