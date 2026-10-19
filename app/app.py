import tensorflow as tf
from tensorflow.keras.layers import Layer
from pathlib import Path

# Fix quantization issues
original_layer_init = Layer.__init__
def patched_layer_init(self, *args, **kwargs):
    kwargs.pop('quantization_config', None)
    original_layer_init(self, *args, **kwargs)
Layer.__init__ = patched_layer_init

import streamlit as st
import numpy as np
import pickle
import time
from PIL import Image
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ──────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="FoodieAI — Smart Nutrition",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ──────────────────────────────────────────────
# SESSION STATE
# ──────────────────────────────────────────────
if 'total_calories' not in st.session_state:
    st.session_state.total_calories = 0
if 'meal_history' not in st.session_state:
    st.session_state.meal_history = []
if 'analyzed' not in st.session_state:
    st.session_state.analyzed = False

# ──────────────────────────────────────────────
# GLOBAL CSS — DARK PROFESSIONAL THEME
# ──────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── BASE ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0d1117;
    color: #e6edf3;
}

/* ── SIDEBAR ── */
[data-testid="stSidebar"] {
    background: #161b22 !important;
    border-right: 1px solid #21262d !important;
}

[data-testid="stSidebar"] * {
    color: #e6edf3 !important;
}

/* ── HIDE STREAMLIT DEFAULTS ── */
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stDecoration"] { display: none; }

/* ── BRAND HEADER ── */
.brand-header {
    text-align: center;
    padding: 50px 20px 30px;
}
.brand-logo {
    font-size: 3.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #58a6ff 0%, #3fb950 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -1px;
    line-height: 1.1;
}
.brand-tagline {
    color: #8b949e;
    font-size: 1.05rem;
    font-weight: 400;
    margin-top: 8px;
    letter-spacing: 0.3px;
}
.brand-divider {
    width: 60px;
    height: 3px;
    background: linear-gradient(90deg, #58a6ff, #3fb950);
    border-radius: 2px;
    margin: 18px auto 0;
}

/* ── STAT CARDS (SIDEBAR) ── */
.stat-card {
    background: #21262d;
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 18px 20px;
    margin-bottom: 12px;
    transition: border-color 0.2s;
}
.stat-card:hover { border-color: #58a6ff; }
.stat-label {
    color: #8b949e;
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 6px;
}
.stat-value {
    color: #e6edf3;
    font-size: 1.6rem;
    font-weight: 700;
}
.stat-unit {
    color: #58a6ff;
    font-size: 0.85rem;
    font-weight: 500;
    margin-left: 4px;
}

/* ── UPLOAD ZONE ── */
.upload-zone {
    background: #161b22;
    border: 2px dashed #30363d;
    border-radius: 16px;
    padding: 40px 30px;
    text-align: center;
    transition: border-color 0.3s;
}
.upload-zone:hover { border-color: #58a6ff; }
.upload-icon { font-size: 2.5rem; margin-bottom: 12px; }
.upload-title {
    color: #e6edf3;
    font-size: 1rem;
    font-weight: 600;
    margin-bottom: 4px;
}
.upload-hint { color: #8b949e; font-size: 0.82rem; }

/* ── RESULT CARD ── */
.result-card {
    background: linear-gradient(135deg, #161b22 0%, #1c2128 100%);
    border: 1px solid #30363d;
    border-radius: 16px;
    padding: 28px;
    position: relative;
    overflow: hidden;
}
.result-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #58a6ff, #3fb950);
}
.result-label {
    color: #8b949e;
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-bottom: 8px;
}
.result-name {
    color: #e6edf3;
    font-size: 2rem;
    font-weight: 800;
    margin-bottom: 6px;
    letter-spacing: -0.5px;
}
.confidence-bar-bg {
    background: #21262d;
    border-radius: 6px;
    height: 8px;
    margin-top: 12px;
    overflow: hidden;
}
.confidence-bar-fill {
    height: 100%;
    border-radius: 6px;
    background: linear-gradient(90deg, #58a6ff, #3fb950);
    transition: width 0.8s ease;
}
.confidence-text {
    color: #3fb950;
    font-size: 0.85rem;
    font-weight: 600;
    margin-top: 6px;
}

/* ── NUTRITION METRICS ── */
.nut-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin-top: 20px;
}
.nut-card {
    background: #21262d;
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 16px;
    text-align: center;
}
.nut-icon { font-size: 1.4rem; margin-bottom: 6px; }
.nut-label {
    color: #8b949e;
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 4px;
}
.nut-value {
    color: #e6edf3;
    font-size: 1.15rem;
    font-weight: 700;
}

/* ── SENTIMENT BADGE ── */
.badge-positive {
    display: inline-block;
    background: rgba(63, 185, 80, 0.15);
    border: 1px solid #3fb950;
    color: #3fb950;
    padding: 6px 16px;
    border-radius: 20px;
    font-weight: 700;
    font-size: 0.9rem;
}
.badge-neutral {
    display: inline-block;
    background: rgba(88, 166, 255, 0.15);
    border: 1px solid #58a6ff;
    color: #58a6ff;
    padding: 6px 16px;
    border-radius: 20px;
    font-weight: 700;
    font-size: 0.9rem;
}
.badge-negative {
    display: inline-block;
    background: rgba(248, 81, 73, 0.15);
    border: 1px solid #f85149;
    color: #f85149;
    padding: 6px 16px;
    border-radius: 20px;
    font-weight: 700;
    font-size: 0.9rem;
}

/* ── SECTION HEADER ── */
.section-header {
    color: #8b949e;
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-bottom: 14px;
    padding-bottom: 8px;
    border-bottom: 1px solid #21262d;
}

/* ── TABS ── */
.stTabs [data-baseweb="tab-list"] {
    background: #161b22;
    border-radius: 10px;
    padding: 4px;
    gap: 4px;
    border: 1px solid #21262d;
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: #8b949e;
    border-radius: 8px;
    font-weight: 600;
    font-size: 0.85rem;
    padding: 8px 20px;
    border: none;
}
.stTabs [aria-selected="true"] {
    background: #21262d !important;
    color: #e6edf3 !important;
}

/* ── BUTTONS ── */
.stButton > button {
    background: linear-gradient(135deg, #238636, #2ea043);
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    font-size: 0.88rem;
    padding: 10px 20px;
    width: 100%;
    transition: all 0.2s;
    letter-spacing: 0.3px;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #2ea043, #3fb950);
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(63, 185, 80, 0.3);
}

/* ── FILE UPLOADER ── */
[data-testid="stFileUploader"] {
    background: #161b22;
    border: 2px dashed #30363d;
    border-radius: 12px;
    padding: 10px;
    transition: border-color 0.3s;
}
[data-testid="stFileUploader"]:hover { border-color: #58a6ff; }
[data-testid="stFileUploader"] label { color: #8b949e !important; }

/* ── TEXT INPUT ── */
.stTextInput > div > div > input {
    background: #21262d !important;
    border: 1px solid #30363d !important;
    border-radius: 8px !important;
    color: #e6edf3 !important;
    font-size: 0.9rem !important;
    padding: 10px 14px !important;
}
.stTextInput > div > div > input:focus {
    border-color: #58a6ff !important;
    box-shadow: 0 0 0 3px rgba(88, 166, 255, 0.15) !important;
}

/* ── DATAFRAME ── */
[data-testid="stDataFrame"] {
    background: #161b22;
    border-radius: 12px;
    border: 1px solid #21262d;
    overflow: hidden;
}

/* ── SPINNER ── */
.stSpinner > div { border-top-color: #58a6ff !important; }

/* ── IMAGE ── */
[data-testid="stImage"] img {
    border-radius: 12px;
    border: 1px solid #21262d;
}

/* ── EXPANDER ── */
details {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 12px;
    padding: 4px 12px;
}
summary { color: #8b949e; font-weight: 600; cursor: pointer; }

/* ── RESET BTN ── */
.reset-btn button {
    background: #21262d !important;
    border: 1px solid #30363d !important;
    color: #8b949e !important;
}
.reset-btn button:hover {
    border-color: #f85149 !important;
    color: #f85149 !important;
    box-shadow: none !important;
}

/* ── HISTORY EMPTY ── */
.empty-state {
    text-align: center;
    padding: 60px 20px;
    color: #8b949e;
}
.empty-state-icon { font-size: 3rem; margin-bottom: 16px; }
.empty-state-text { font-size: 1rem; font-weight: 500; }
.empty-state-sub { font-size: 0.85rem; margin-top: 6px; opacity: 0.7; }

/* ── FOOTER ── */
.footer {
    text-align: center;
    padding: 30px 0 20px;
    color: #484f58;
    font-size: 0.78rem;
    border-top: 1px solid #21262d;
    margin-top: 40px;
}
.footer span { color: #58a6ff; }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# LOAD MODELS
# ──────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_resources():
    # Resolve models/ relative to this file → works on any machine
    base = Path(__file__).parent.parent / "models"
    cv_m  = tf.keras.models.load_model(base / "final_food_model.h5",  compile=False)
    nlp_m = tf.keras.models.load_model(base / "sentiment_lstm.h5",    compile=False)
    with open(base / "tokenizer.pkl", 'rb') as f:
        tk = pickle.load(f)
    return cv_m, nlp_m, tk

with st.spinner("🔄  Loading AI models..."):
    cv_model, nlp_model, tokenizer = load_resources()


# ──────────────────────────────────────────────
# DATA
# ──────────────────────────────────────────────
FOOD_NUTRITION = {
    'Baked Potato':   {"cal": 93,  "pro": "2.5g", "carb": "21g",  "icon": "🥔"},
    'Crispy Chicken': {"cal": 260, "pro": "25g",  "carb": "10g",  "icon": "🍗"},
    'Donut':          {"cal": 452, "pro": "4.9g", "carb": "51g",  "icon": "🍩"},
    'Fries':          {"cal": 312, "pro": "3.4g", "carb": "41g",  "icon": "🍟"},
    'Hot Dog':        {"cal": 290, "pro": "10g",  "carb": "2.4g", "icon": "🌭"},
    'Sandwich':       {"cal": 250, "pro": "12g",  "carb": "30g",  "icon": "🥪"},
    'Taco':           {"cal": 226, "pro": "9g",   "carb": "20g",  "icon": "🌮"},
    'Taquito':        {"cal": 240, "pro": "8g",   "carb": "28g",  "icon": "🌯"},
    'apple_pie':      {"cal": 237, "pro": "1.9g", "carb": "34g",  "icon": "🥧"},
    'burger':         {"cal": 295, "pro": "17g",  "carb": "24g",  "icon": "🍔"},
    'butter_naan':    {"cal": 310, "pro": "9g",   "carb": "50g",  "icon": "🫓"},
    'chai':           {"cal": 40,  "pro": "0g",   "carb": "10g",  "icon": "☕"},
    'chapati':        {"cal": 120, "pro": "3g",   "carb": "23g",  "icon": "🫓"},
    'cheesecake':     {"cal": 321, "pro": "5g",   "carb": "25g",  "icon": "🍰"},
    'chicken_curry':  {"cal": 110, "pro": "15g",  "carb": "3g",   "icon": "🍛"},
    'chole_bhature':  {"cal": 450, "pro": "12g",  "carb": "55g",  "icon": "🍱"},
    'dal_makhani':    {"cal": 150, "pro": "5g",   "carb": "18g",  "icon": "🍲"},
    'dhokla':         {"cal": 160, "pro": "6g",   "carb": "17g",  "icon": "🧆"},
    'fried_rice':     {"cal": 163, "pro": "3g",   "carb": "28g",  "icon": "🍚"},
    'ice_cream':      {"cal": 207, "pro": "3.5g", "carb": "24g",  "icon": "🍨"},
    'idli':           {"cal": 39,  "pro": "1g",   "carb": "8g",   "icon": "🫓"},
    'jalebi':         {"cal": 150, "pro": "0.5g", "carb": "35g",  "icon": "🍬"},
    'kaathi_rolls':   {"cal": 250, "pro": "10g",  "carb": "30g",  "icon": "🌯"},
    'kadai_paneer':   {"cal": 180, "pro": "8g",   "carb": "6g",   "icon": "🍛"},
    'kulfi':          {"cal": 136, "pro": "4g",   "carb": "15g",  "icon": "🍦"},
    'masala_dosa':    {"cal": 168, "pro": "4g",   "carb": "29g",  "icon": "🫔"},
    'momos':          {"cal": 35,  "pro": "1.5g", "carb": "6g",   "icon": "🥟"},
    'omelette':       {"cal": 154, "pro": "11g",  "carb": "0.6g", "icon": "🍳"},
    'paani_puri':     {"cal": 36,  "pro": "1g",   "carb": "7g",   "icon": "🫙"},
    'pakode':         {"cal": 75,  "pro": "2g",   "carb": "8g",   "icon": "🧆"},
    'pav_bhaji':      {"cal": 400, "pro": "9g",   "carb": "55g",  "icon": "🍱"},
    'pizza':          {"cal": 266, "pro": "11g",  "carb": "33g",  "icon": "🍕"},
    'samosa':         {"cal": 262, "pro": "3.5g", "carb": "24g",  "icon": "🥟"},
    'sushi':          {"cal": 130, "pro": "3g",   "carb": "28g",  "icon": "🍣"},
}

CLASS_NAMES = list(FOOD_NUTRITION.keys())

MOOD_CONFIG = {
    0: {"label": "Negative",  "emoji": "😞", "badge": "badge-negative"},
    1: {"label": "Neutral",   "emoji": "😐", "badge": "badge-neutral"},
    2: {"label": "Positive",  "emoji": "😍", "badge": "badge-positive"},
}


# ──────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 24px 0 20px;'>
        <div style='font-size:2rem; margin-bottom:8px;'>🍽️</div>
        <div style='color:#e6edf3; font-size:1.1rem; font-weight:700; letter-spacing:-0.3px;'>FoodieAI</div>
        <div style='color:#484f58; font-size:0.72rem; margin-top:4px; font-weight:500; letter-spacing:1px; text-transform:uppercase;'>Smart Nutrition Engine</div>
    </div>
    <hr style='border-color:#21262d; margin: 0 0 20px;'>
    """, unsafe_allow_html=True)

    st.markdown("<div class='section-header'>📊 Session Overview</div>", unsafe_allow_html=True)

    total = st.session_state.total_calories
    count = len(st.session_state.meal_history)

    # Goal bar (2000 kcal daily recommended)
    goal  = 2000
    pct   = min(total / goal * 100, 100)
    color = "#3fb950" if pct < 70 else "#d29922" if pct < 90 else "#f85149"

    st.markdown(f"""
    <div class='stat-card'>
        <div class='stat-label'>Total Calories</div>
        <div class='stat-value'>{total}<span class='stat-unit'>kcal</span></div>
        <div style='background:#30363d; border-radius:4px; height:6px; margin-top:10px; overflow:hidden;'>
            <div style='width:{pct:.1f}%; height:100%; background:{color}; border-radius:4px; transition:width 0.5s;'></div>
        </div>
        <div style='color:#484f58; font-size:0.72rem; margin-top:6px;'>{pct:.0f}% of daily goal (2000 kcal)</div>
    </div>

    <div class='stat-card'>
        <div class='stat-label'>Meals Logged</div>
        <div class='stat-value'>{count}<span class='stat-unit'>items</span></div>
    </div>
    """, unsafe_allow_html=True)

    if count > 0:
        avg = total // count
        st.markdown(f"""
        <div class='stat-card'>
            <div class='stat-label'>Avg per Meal</div>
            <div class='stat-value'>{avg}<span class='stat-unit'>kcal</span></div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='margin-top:16px;'></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-header'>⚙️  Controls</div>", unsafe_allow_html=True)

    st.markdown("<div class='reset-btn'>", unsafe_allow_html=True)
    if st.button("🔄  Reset Session", use_container_width=True):
        st.session_state.total_calories = 0
        st.session_state.meal_history   = []
        st.session_state.analyzed       = False
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("""
    <hr style='border-color:#21262d; margin: 20px 0;'>
    <div style='color:#484f58; font-size:0.72rem; text-align:center; line-height:1.8;'>
        <div style='margin-bottom:6px;'>🧠 ResNet-50 · Transfer Learning</div>
        <div style='margin-bottom:6px;'>📝 LSTM · Sentiment Analysis</div>
        <div>🍽️ 34 Food Categories</div>
    </div>
    """, unsafe_allow_html=True)


# ──────────────────────────────────────────────
# MAIN — HEADER
# ──────────────────────────────────────────────
st.markdown("""
<div class='brand-header'>
    <div class='brand-logo'>FoodieAI</div>
    <div class='brand-tagline'>AI-powered food recognition & smart nutrition tracking</div>
    <div class='brand-divider'></div>
</div>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# TABS
# ──────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["⚡  Analyze", "📜  History", "ℹ️  About"])


# ══════════════════════════════════════════════
# TAB 1 — ANALYZE
# ══════════════════════════════════════════════
with tab1:
    col_left, col_right = st.columns([1, 1], gap="large")

    # ── LEFT: Upload
    with col_left:
        st.markdown("<div class='section-header'>📤 Upload Food Image</div>", unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Drop your image here",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed"
        )

        if uploaded:
            img = Image.open(uploaded)
            st.image(img, use_container_width=True, caption="")
            st.markdown(f"""
            <div style='color:#484f58; font-size:0.75rem; text-align:center; margin-top:6px;'>
                {uploaded.name} · {img.size[0]}×{img.size[1]}px
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class='upload-zone'>
                <div class='upload-icon'>📷</div>
                <div class='upload-title'>Drop an image or click to browse</div>
                <div class='upload-hint'>JPG, PNG, WEBP · Max 200 MB</div>
            </div>
            """, unsafe_allow_html=True)

    # ── RIGHT: Results
    with col_right:
        if uploaded:
            with st.spinner("Running inference..."):
                img_rgb  = img.convert("RGB").resize((160, 160))
                x        = tf.keras.utils.img_to_array(img_rgb)
                x        = preprocess_input(x)
                x        = np.expand_dims(x, axis=0)
                preds    = cv_model.predict(x, verbose=0)
                idx      = int(np.argmax(preds[0]))
                food     = CLASS_NAMES[idx] if idx < len(CLASS_NAMES) else "Unknown"
                conf     = float(preds[0][idx]) * 100
                food_icon = FOOD_NUTRITION.get(food, {}).get("icon", "🍽️")

            st.markdown("<div class='section-header'>🎯 Classification Result</div>", unsafe_allow_html=True)
            st.markdown(f"""
            <div class='result-card'>
                <div class='result-label'>Detected Food Item</div>
                <div class='result-name'>{food_icon}  {food.replace("_", " ").title()}</div>
                <div class='confidence-bar-bg'>
                    <div class='confidence-bar-fill' style='width:{conf:.1f}%;'></div>
                </div>
                <div class='confidence-text'>✓ {conf:.1f}% Confidence</div>
            </div>
            """, unsafe_allow_html=True)

            # Nutrition
            if food in FOOD_NUTRITION:
                info = FOOD_NUTRITION[food]
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("<div class='section-header'>🥗 Nutritional Information</div>", unsafe_allow_html=True)
                st.markdown(f"""
                <div class='nut-grid'>
                    <div class='nut-card'>
                        <div class='nut-icon'>🔥</div>
                        <div class='nut-label'>Energy</div>
                        <div class='nut-value'>{info['cal']} <small style='font-size:0.65rem; color:#8b949e;'>kcal</small></div>
                    </div>
                    <div class='nut-card'>
                        <div class='nut-icon'>💪</div>
                        <div class='nut-label'>Protein</div>
                        <div class='nut-value'>{info['pro']}</div>
                    </div>
                    <div class='nut-card'>
                        <div class='nut-icon'>🌾</div>
                        <div class='nut-label'>Carbs</div>
                        <div class='nut-value'>{info['carb']}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # Review
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("<div class='section-header'>💬 Meal Feedback (Optional)</div>", unsafe_allow_html=True)
            review = st.text_input("", placeholder="How was this meal? e.g. It was absolutely delicious!", label_visibility="collapsed")

            sentiment_result = None
            if review:
                with st.spinner("Analyzing sentiment..."):
                    seq  = tokenizer.texts_to_sequences([review.lower()])
                    pad  = pad_sequences(seq, maxlen=100, padding='post')
                    prob = nlp_model.predict(pad, verbose=0)
                    sidx = int(np.argmax(prob))
                    mood = MOOD_CONFIG[sidx]
                    sentiment_result = mood

                st.markdown(f"""
                <div style='display:flex; align-items:center; gap:12px; padding:14px 18px;
                            background:#161b22; border:1px solid #21262d; border-radius:10px; margin-top:10px;'>
                    <span style='font-size:1.4rem;'>{mood['emoji']}</span>
                    <div>
                        <div style='color:#8b949e; font-size:0.7rem; font-weight:700; text-transform:uppercase; letter-spacing:1px;'>Sentiment Detected</div>
                        <span class='{mood["badge"]}'>{mood['label']}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<div style='margin-top:16px;'></div>", unsafe_allow_html=True)
            if food in FOOD_NUTRITION:
                if st.button("💾  Save to Daily Log", use_container_width=True):
                    entry = {
                        "Food":     food.replace("_", " ").title(),
                        "Calories": FOOD_NUTRITION[food]['cal'],
                        "Protein":  FOOD_NUTRITION[food]['pro'],
                        "Carbs":    FOOD_NUTRITION[food]['carb'],
                        "Mood":     (f"{sentiment_result['emoji']} {sentiment_result['label']}" if sentiment_result else "—"),
                        "Comment":  review if review else "—",
                    }
                    st.session_state.meal_history.append(entry)
                    st.session_state.total_calories += entry['Calories']
                    st.balloons()
                    time.sleep(1)
                    st.rerun()
        else:
            st.markdown("""
            <div style='display:flex; flex-direction:column; align-items:center; justify-content:center;
                        height:400px; color:#484f58; text-align:center;'>
                <div style='font-size:3rem; margin-bottom:16px; opacity:0.4;'>🤖</div>
                <div style='font-size:1rem; font-weight:600;'>Waiting for input</div>
                <div style='font-size:0.82rem; margin-top:6px; opacity:0.7;'>Upload a food image to start analysis</div>
            </div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════
# TAB 2 — HISTORY
# ══════════════════════════════════════════════
with tab2:
    st.markdown("<div class='section-header'>📑 Meal History Log</div>", unsafe_allow_html=True)

    if st.session_state.meal_history:
        import pandas as pd
        df = pd.DataFrame(st.session_state.meal_history)
        st.dataframe(df, use_container_width=True, hide_index=True)

        # Summary bar
        total_c = sum(e['Calories'] for e in st.session_state.meal_history)
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Calories", f"{total_c} kcal")
        c2.metric("Meals Logged",   f"{len(st.session_state.meal_history)}")
        c3.metric("Avg / Meal",     f"{total_c // len(st.session_state.meal_history)} kcal")
    else:
        st.markdown("""
        <div class='empty-state'>
            <div class='empty-state-icon'>📭</div>
            <div class='empty-state-text'>No meals logged yet</div>
            <div class='empty-state-sub'>Analyze a food image and save it to your daily log.</div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════
# TAB 3 — ABOUT
# ══════════════════════════════════════════════
with tab3:
    st.markdown("<div class='section-header'>🧠 How It Works</div>", unsafe_allow_html=True)

    a1, a2 = st.columns(2, gap="large")
    with a1:
        st.markdown("""
        <div style='background:#161b22; border:1px solid #21262d; border-radius:16px; padding:28px;
                    border-top: 3px solid #58a6ff;'>
            <div style='color:#58a6ff; font-weight:700; font-size:1rem; margin-bottom:12px;'>
                🔬 Computer Vision — ResNet-50
            </div>
            <div style='color:#8b949e; font-size:0.88rem; line-height:1.7;'>
                Utilizes <b style='color:#e6edf3;'>ResNet-50</b> with Transfer Learning, fine-tuned on a
                curated dataset of <b style='color:#e6edf3;'>34 food categories</b>. Residual skip connections
                allow the model to learn deep feature representations without the vanishing gradient problem,
                achieving high classification accuracy across diverse cuisines.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with a2:
        st.markdown("""
        <div style='background:#161b22; border:1px solid #21262d; border-radius:16px; padding:28px;
                    border-top: 3px solid #3fb950;'>
            <div style='color:#3fb950; font-weight:700; font-size:1rem; margin-bottom:12px;'>
                📝 NLP Sentiment — Bi-LSTM
            </div>
            <div style='color:#8b949e; font-size:0.88rem; line-height:1.7;'>
                A <b style='color:#e6edf3;'>Long Short-Term Memory (LSTM)</b> network processes user
                meal reviews in natural language. The model captures sequential context and long-range
                dependencies, classifying feedback into <b style='color:#e6edf3;'>Positive, Neutral,
                or Negative</b> sentiment categories.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='section-header'>📊 Model Specifications</div>", unsafe_allow_html=True)

    import pandas as pd
    specs_df = pd.DataFrame([
        {"Component": "Food Classifier",  "Architecture": "ResNet-50",    "Input":  "160×160 px RGB",  "Output": "34 classes (softmax)"},
        {"Component": "Sentiment Model",  "Architecture": "LSTM",          "Input":  "Text sequence",   "Output": "3 classes (neg/neu/pos)"},
    ])
    st.dataframe(specs_df, use_container_width=True, hide_index=True)


# ──────────────────────────────────────────────
# FOOTER
# ──────────────────────────────────────────────
st.markdown("""
<div class='footer'>
    Built with <span>♥</span> using TensorFlow & Streamlit &nbsp;·&nbsp; Neural Networks Course 2026
</div>
""", unsafe_allow_html=True)