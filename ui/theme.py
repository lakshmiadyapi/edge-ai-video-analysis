"""
ui/theme.py — Premium dark theme for the Edge AI dashboard.
"""

DARK_CSS = """
<style>

/* ── Google Font ─────────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Global ──────────────────────────────────────────────────────── */
* { font-family: 'Inter', sans-serif !important; }

html, body, [class*="css"] {
    background-color: #080c14 !important;
    color: #e2e8f0 !important;
}

.stApp {
    background: linear-gradient(135deg, #080c14 0%, #0d1526 50%, #080c14 100%);
    min-height: 100vh;
}

/* ── Sidebar ─────────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1526 0%, #111827 100%) !important;
    border-right: 1px solid rgba(99,102,241,0.2);
}

section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] .stRadio label span {
    color: #cbd5e1 !important;
}

/* ── Title ───────────────────────────────────────────────────────── */
h1 {
    background: linear-gradient(90deg, #6366f1, #a855f7, #ec4899);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-weight: 700 !important;
    font-size: 2.2rem !important;
    letter-spacing: -0.5px;
    padding-bottom: 4px;
}

h2, h3 {
    color: #a5b4fc !important;
    font-weight: 600 !important;
    letter-spacing: -0.3px;
}

/* ── Metric cards ────────────────────────────────────────────────── */
div[data-testid="metric-container"] {
    background: linear-gradient(135deg, #1e1b4b 0%, #1a1a3e 100%);
    border: 1px solid rgba(99,102,241,0.35);
    border-radius: 16px;
    padding: 20px 16px;
    box-shadow: 0 4px 24px rgba(99,102,241,0.12), 0 1px 4px rgba(0,0,0,0.4);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}

div[data-testid="metric-container"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 32px rgba(99,102,241,0.22);
}

div[data-testid="metric-container"] label {
    color: #94a3b8 !important;
    font-size: 0.75rem !important;
    font-weight: 500 !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

div[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #e2e8f0 !important;
    font-size: 1.9rem !important;
    font-weight: 700 !important;
}

/* ── Buttons ─────────────────────────────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 10px 24px !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    letter-spacing: 0.02em;
    box-shadow: 0 4px 15px rgba(99,102,241,0.35);
    transition: all 0.2s ease !important;
}

.stButton > button:hover {
    background: linear-gradient(135deg, #4f46e5, #7c3aed) !important;
    box-shadow: 0 6px 20px rgba(99,102,241,0.5) !important;
    transform: translateY(-1px);
}

.stButton > button:disabled {
    background: linear-gradient(135deg, #374151, #4b5563) !important;
    box-shadow: none !important;
    transform: none !important;
    opacity: 0.6 !important;
}

/* ── Tabs ────────────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    background-color: #111827;
    border-radius: 12px;
    padding: 4px;
    gap: 4px;
}

.stTabs [data-baseweb="tab"] {
    background-color: transparent !important;
    color: #94a3b8 !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    padding: 8px 20px !important;
    transition: all 0.2s ease;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    color: white !important;
    box-shadow: 0 2px 10px rgba(99,102,241,0.4);
}

.stTabs [data-baseweb="tab-highlight"] {
    background-color: transparent !important;
}

/* ── Slider ──────────────────────────────────────────────────────── */
.stSlider [data-baseweb="slider"] div[role="slider"] {
    background-color: #6366f1 !important;
    border-color: #6366f1 !important;
}

.stSlider [data-baseweb="slider"] [data-testid="stThumbValue"] {
    color: #e2e8f0 !important;
}

/* ── Select / Dropdowns ──────────────────────────────────────────── */
.stSelectbox > div > div {
    background-color: #1e293b !important;
    border: 1px solid rgba(99,102,241,0.3) !important;
    border-radius: 10px !important;
    color: #e2e8f0 !important;
}

/* ── Radio ───────────────────────────────────────────────────────── */
.stRadio [data-baseweb="radio"] div {
    border-color: #6366f1 !important;
}

/* ── Alerts / Info boxes ─────────────────────────────────────────── */
div[data-testid="stAlert"] {
    background: linear-gradient(135deg, #1e1b4b, #1a1a3e) !important;
    border: 1px solid rgba(99,102,241,0.4) !important;
    border-radius: 12px !important;
    color: #c7d2fe !important;
}

/* ── DataFrames ──────────────────────────────────────────────────── */
.stDataFrame {
    border: 1px solid rgba(99,102,241,0.2) !important;
    border-radius: 12px !important;
    overflow: hidden;
}

.stDataFrame [data-testid="stDataFrameResizable"] {
    background-color: #111827 !important;
}

/* ── Progress bar ────────────────────────────────────────────────── */
.stProgress > div > div > div {
    background: linear-gradient(90deg, #6366f1, #a855f7) !important;
    border-radius: 999px;
}

.stProgress > div > div {
    background-color: #1e293b !important;
    border-radius: 999px;
}

/* ── Spinner ─────────────────────────────────────────────────────── */
.stSpinner > div { border-top-color: #6366f1 !important; }

/* ── File uploader ───────────────────────────────────────────────── */
[data-testid="stFileUploadDropzone"] {
    background-color: #1e293b !important;
    border: 2px dashed rgba(99,102,241,0.4) !important;
    border-radius: 12px !important;
}

/* ── Divider ─────────────────────────────────────────────────────── */
hr {
    border-color: rgba(99,102,241,0.2) !important;
    margin: 1.5rem 0 !important;
}

/* ── Expander ────────────────────────────────────────────────────── */
details {
    background: linear-gradient(135deg, #1e1b4b22, #1a1a3e22) !important;
    border: 1px solid rgba(99,102,241,0.25) !important;
    border-radius: 12px !important;
    padding: 4px 12px !important;
}

/* ── Number input ────────────────────────────────────────────────── */
.stNumberInput input {
    background-color: #1e293b !important;
    border: 1px solid rgba(99,102,241,0.3) !important;
    border-radius: 8px !important;
    color: #e2e8f0 !important;
}

/* ── Checkbox ────────────────────────────────────────────────────── */
.stCheckbox label span { color: #cbd5e1 !important; }

/* ── Section headers ─────────────────────────────────────────────── */
.section-header {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 8px 0 12px 0;
    border-bottom: 1px solid rgba(99,102,241,0.2);
    margin-bottom: 12px;
}

/* ── Status badge ────────────────────────────────────────────────── */
.status-live {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(16,185,129,0.15);
    border: 1px solid rgba(16,185,129,0.4);
    border-radius: 999px;
    padding: 3px 12px;
    font-size: 0.75rem;
    font-weight: 600;
    color: #34d399;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}

.status-idle {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(107,114,128,0.15);
    border: 1px solid rgba(107,114,128,0.4);
    border-radius: 999px;
    padding: 3px 12px;
    font-size: 0.75rem;
    font-weight: 600;
    color: #9ca3af;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}

.pulse {
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #34d399;
    animation: pulse 1.4s ease-in-out infinite;
}

@keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50%       { opacity: 0.4; transform: scale(0.85); }
}

/* ── Video feed border ───────────────────────────────────────────── */
[data-testid="stImage"] img {
    border-radius: 14px;
    border: 1px solid rgba(99,102,241,0.3);
    box-shadow: 0 8px 32px rgba(0,0,0,0.5);
}

/* ── Tooltip / hover card ────────────────────────────────────────── */
.info-card {
    background: linear-gradient(135deg, #1e1b4b, #1a1a3e);
    border: 1px solid rgba(99,102,241,0.3);
    border-radius: 14px;
    padding: 16px 20px;
    margin: 8px 0;
}

</style>
"""


def inject_theme(st_module) -> None:
    st_module.markdown(DARK_CSS, unsafe_allow_html=True)
