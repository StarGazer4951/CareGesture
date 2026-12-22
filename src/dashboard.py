"""CareGesture Stage 3 — Dark-theme Caregiver Dashboard (Streamlit + SQLite).

Run from the project root:
    .\\.venv\\Scripts\\streamlit.exe run src\\dashboard.py
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sqlite3

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from request_db import (
    DB_PATH,
    REQUEST_TYPES,
    acknowledge_request,
    clear_all_requests,
    clear_manual_requests,
    complete_request,
    create_request,
    get_counts,
    get_recent_activity,
    get_request_stats_by_type,
    init_db,
    list_requests,
    read_webcam_heartbeat,
    seed_demo_requests,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_CONFIG_PATH = PROJECT_ROOT / "reports" / "model_v2_config.json"

# Visual metadata for each request type
REQUEST_META: dict[str, dict[str, str]] = {
    "Help": {"icon": "🚨", "hint": "Immediate assistance requested"},
    "Call caregiver": {"icon": "📞", "hint": "Please visit patient bedside"},
    "Comfort": {"icon": "👍", "hint": "Patient feels comfortable"},
    "Discomfort": {"icon": "⚠️", "hint": "Patient reports discomfort / pain"},
    "Food": {"icon": "🍽️", "hint": "Meal or nutrition requested"},
    "Water": {"icon": "💧", "hint": "Hydration / water requested"},
}

STATUS_STYLE: dict[str, tuple[str, str]] = {
    "Pending": ("badge-pending", "#F59E0B"),
    "Acknowledged": ("badge-acknowledged", "#3B82F6"),
    "Completed": ("badge-completed", "#A3E635"),
}

st.set_page_config(
    page_title="CareGesture · Caregiver Dashboard",
    page_icon="💚",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_theme() -> None:
    """Apply dark-charcoal + almost-black sidebar + neon-lime SaaS styling."""
    st.markdown(
        """
        <style>
        /* Core canvas */
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {
            background-color: #0B0D10;
            color: #F4F6F9;
            overflow-x: hidden;
        }
        header[data-testid="stHeader"] {
            background-color: #0B0D10;
        }
        .block-container,
        [data-testid="stMainBlockContainer"] {
            width: 100%;
            max-width: 100% !important;
            padding-top: 1.25rem;
            padding-bottom: 2rem;
            padding-left: 1.4rem;
            padding-right: 1.4rem;
            box-sizing: border-box;
        }
        [data-testid="stHorizontalBlock"] {
            min-width: 0;
            width: 100%;
        }
        [data-testid="stColumn"] {
            min-width: 0 !important;
        }

        /* Almost-black sidebar */
        section[data-testid="stSidebar"] {
            background-color: #07090C;
            border-right: 1px solid #1C212A;
            min-width: 215px !important;
            max-width: 245px !important;
        }
        section[data-testid="stSidebar"] * {
            color: #D7DEE8;
        }
        section[data-testid="stSidebar"] .stRadio > div {
            gap: 0.35rem;
        }
        section[data-testid="stSidebar"] .stRadio label {
            background: transparent;
            border: 1px solid transparent;
            border-radius: 12px;
            padding: 0.55rem 0.85rem;
            transition: all 0.15s ease;
            cursor: pointer;
        }
        section[data-testid="stSidebar"] .stRadio label:hover {
            background: #12161D;
            border-color: #232A36;
        }
        section[data-testid="stSidebar"] .stRadio label:has(input:checked) {
            background: rgba(163, 230, 53, 0.12);
            border: 1px solid rgba(163, 230, 53, 0.45);
        }
        section[data-testid="stSidebar"] .stRadio label:has(input:checked) p {
            color: #B6F047 !important;
            font-weight: 600;
        }
        section[data-testid="stSidebar"] .stRadio label div[data-testid="stMarkdownContainer"] p {
            font-size: 0.92rem;
            margin: 0;
        }
        /* Hide default radio circle for clean nav-pill look */
        section[data-testid="stSidebar"] .stRadio input[type="radio"],
        section[data-testid="stSidebar"] .stRadio label > div:first-child {
            display: none !important;
        }

        /* Typography helpers */
        .cg-page-title {
            font-size: 1.7rem;
            font-weight: 700;
            color: #F8FAFC;
            letter-spacing: -0.02em;
            margin: 0;
            line-height: 1.2;
        }
        .cg-page-subtitle {
            font-size: 0.88rem;
            color: #8E99A8;
            margin: 0.25rem 0 0 0;
        }
        .cg-live-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            background: rgba(163, 230, 53, 0.10);
            border: 1px solid rgba(163, 230, 53, 0.32);
            color: #BEF264;
            padding: 0.32rem 0.78rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .cg-live-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #A3E635;
            box-shadow: 0 0 8px #A3E635;
            display: inline-block;
        }

        /* KPI cards */
        .cg-kpi {
            background: #141820;
            border: 1px solid #222935;
            border-radius: 16px;
            padding: 1rem 1.05rem;
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.32);
            box-sizing: border-box;
            width: 100%;
            min-width: 0;
            overflow: hidden;
        }
        .cg-kpi-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.4rem;
            margin-bottom: 0.5rem;
        }
        .cg-kpi-label {
            font-size: 0.78rem;
            font-weight: 500;
            color: #93A0B0;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }
        .cg-kpi-icon {
            font-size: 1rem;
            width: 30px;
            height: 30px;
            border-radius: 9px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            background: #1C222D;
            border: 1px solid #2A3342;
        }
        .cg-kpi-val {
            font-size: 2.15rem;
            font-weight: 700;
            color: #FFFFFF;
            line-height: 1.1;
            margin-bottom: 0.25rem;
        }
        .cg-kpi-sub {
            font-size: 0.78rem;
            color: #7D8998;
        }
        .cg-kpi-amber { border-top: 2px solid #F59E0B; }
        .cg-kpi-blue  { border-top: 2px solid #3B82F6; }
        .cg-kpi-lime  { border-top: 2px solid #A3E635; }

        /* Section cards */
        .cg-panel {
            background: #141820;
            border: 1px solid #222935;
            border-radius: 16px;
            padding: 1rem 1.05rem;
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.28);
            margin-bottom: 0.85rem;
            box-sizing: border-box;
            width: 100%;
            min-width: 0;
            overflow: hidden;
        }
        .cg-section-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            flex-wrap: wrap;
            margin-bottom: 0.75rem;
        }
        .cg-section-title {
            font-size: 1.0rem;
            font-weight: 650;
            color: #F4F6F9;
            margin: 0;
        }
        .cg-section-meta {
            font-size: 0.76rem;
            color: #7E8A99;
        }

        /* Request cards */
        .cg-req-card {
            background: #181D27;
            border: 1px solid #262E3C;
            border-radius: 14px;
            padding: 0.85rem 0.95rem;
            margin-bottom: 0.45rem;
            box-sizing: border-box;
            width: 100%;
            min-width: 0;
            overflow: hidden;
        }
        .cg-req-card-pending { border-left: 3px solid #F59E0B; }
        .cg-req-card-ack     { border-left: 3px solid #3B82F6; }
        .cg-req-card-done    { border-left: 3px solid #A3E635; }
        .cg-req-card-new {
            border-color: rgba(163, 230, 53, 0.72) !important;
            border-left: 4px solid #A3E635 !important;
            box-shadow: 0 0 0 1px rgba(163, 230, 53, 0.25), 0 8px 24px rgba(163, 230, 53, 0.12);
            background: #1B231E !important;
        }
        .cg-new-badge {
            display: inline-block;
            padding: 0.14rem 0.48rem;
            border-radius: 999px;
            font-size: 0.66rem;
            font-weight: 750;
            letter-spacing: 0.05em;
            color: #090C0B;
            background: #A3E635;
            margin-left: 0.4rem;
            vertical-align: middle;
        }

        /* Prominent pending alert & new-notification banners */
        .cg-pending-banner {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.6rem;
            flex-wrap: wrap;
            background: rgba(245, 158, 11, 0.12);
            border: 1px solid rgba(245, 158, 11, 0.45);
            border-radius: 14px;
            padding: 0.7rem 1rem;
            margin-bottom: 0.85rem;
            color: #FDE68A;
            font-size: 0.88rem;
        }
        .cg-notif-banner {
            background: rgba(163, 230, 53, 0.12);
            border: 1px solid rgba(163, 230, 53, 0.50);
            border-radius: 14px;
            padding: 0.72rem 1rem;
            margin-bottom: 0.65rem;
            color: #ECFCCB;
            font-size: 0.86rem;
        }
        .cg-detector-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.28rem 0.7rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            margin-right: 0.4rem;
        }
        .cg-det-online {
            background: rgba(163, 230, 53, 0.10);
            border: 1px solid rgba(163, 230, 53, 0.35);
            color: #BEF264;
        }
        .cg-det-offline {
            background: rgba(245, 158, 11, 0.10);
            border: 1px solid rgba(245, 158, 11, 0.35);
            color: #FBBF24;
        }
        .cg-det-unknown {
            background: #141820;
            border: 1px solid #2A3342;
            color: #93A0B0;
        }
        .cg-req-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            flex-wrap: wrap;
        }
        .cg-req-left {
            display: flex;
            align-items: center;
            gap: 0.75rem;
        }
        .cg-req-icon {
            width: 38px;
            height: 38px;
            border-radius: 11px;
            background: #11151C;
            border: 1px solid #262F3D;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-size: 1.15rem;
        }
        .cg-req-title {
            font-size: 1rem;
            font-weight: 650;
            color: #F8FAFC;
            line-height: 1.25;
        }
        .cg-req-meta {
            font-size: 0.78rem;
            color: #8E99A8;
            margin-top: 0.12rem;
        }

        /* Status & source pills */
        .cg-badge {
            display: inline-block;
            padding: 0.22rem 0.62rem;
            border-radius: 999px;
            font-size: 0.73rem;
            font-weight: 600;
            letter-spacing: 0.02em;
        }
        .badge-pending {
            background: rgba(245, 158, 11, 0.14);
            border: 1px solid rgba(245, 158, 11, 0.42);
            color: #FBBF24;
        }
        .badge-acknowledged {
            background: rgba(59, 130, 246, 0.14);
            border: 1px solid rgba(59, 130, 246, 0.42);
            color: #60A5FA;
        }
        .badge-completed {
            background: rgba(163, 230, 53, 0.14);
            border: 1px solid rgba(163, 230, 53, 0.42);
            color: #BEF264;
        }
        .cg-src-pill {
            display: inline-block;
            padding: 0.18rem 0.52rem;
            border-radius: 999px;
            font-size: 0.7rem;
            color: #A4B0C0;
            background: #11151C;
            border: 1px solid #262E3B;
            margin-left: 0.35rem;
        }

        /* Bar chart rows */
        .cg-stat-row {
            margin-bottom: 0.62rem;
        }
        .cg-stat-head {
            display: flex;
            justify-content: space-between;
            font-size: 0.8rem;
            color: #CBD5E1;
            margin-bottom: 0.25rem;
        }
        .cg-stat-track {
            background: #0E1218;
            border-radius: 999px;
            height: 8px;
            overflow: hidden;
            border: 1px solid #202733;
        }
        .cg-stat-fill {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #65A30D, #A3E635);
        }

        /* Recent activity rows */
        .cg-act-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.6rem;
            padding: 0.48rem 0;
            border-bottom: 1px solid #1E2530;
            font-size: 0.82rem;
        }
        .cg-act-row:last-child { border-bottom: none; }
        .cg-act-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
            margin-right: 0.5rem;
            flex-shrink: 0;
        }

        /* Empty state */
        .cg-empty {
            background: #141820;
            border: 1px dashed #2A3342;
            border-radius: 14px;
            padding: 1.8rem 1rem;
            text-align: center;
            color: #8E99A8;
            font-size: 0.9rem;
        }

        /* Neon-lime primary buttons + sleek dark secondary buttons */
        button[kind="primary"],
        [data-testid="stBaseButton-primary"] {
            background-color: #A3E635 !important;
            color: #090C0B !important;
            border: 1px solid #A3E635 !important;
            border-radius: 10px !important;
            font-weight: 650 !important;
            box-shadow: 0 2px 12px rgba(163, 230, 53, 0.22) !important;
        }
        button[kind="primary"]:hover,
        [data-testid="stBaseButton-primary"]:hover {
            background-color: #B6F047 !important;
            border-color: #B6F047 !important;
        }
        button[kind="secondary"],
        [data-testid="stBaseButton-secondary"] {
            background-color: #1A202B !important;
            color: #E2E8F0 !important;
            border: 1px solid #2B3444 !important;
            border-radius: 10px !important;
            font-weight: 550 !important;
        }
        button[kind="secondary"]:hover,
        [data-testid="stBaseButton-secondary"]:hover {
            border-color: #A3E635 !important;
            color: #FFFFFF !important;
        }

        /* Expander, tabs, slider, and tag accent consistency (neon lime #A3E635) */
        details[data-testid="stExpander"] {
            background: #141820 !important;
            border: 1px solid #232B38 !important;
            border-radius: 14px !important;
        }
        div[data-testid="stTabs"] button[aria-selected="true"],
        div[data-testid="stTabs"] button[aria-selected="true"] p {
            color: #A3E635 !important;
        }
        div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
            background-color: #A3E635 !important;
        }
        div[data-testid="stSlider"] [role="slider"] {
            background-color: #A3E635 !important;
            border-color: #A3E635 !important;
            box-shadow: 0 0 0 3px rgba(163, 230, 53, 0.22) !important;
        }
        div[data-testid="stSlider"] [data-testid="stSliderThumbValue"] {
            color: #A3E635 !important;
        }
        div[data-testid="stSlider"] > div > div > div > div {
            background-color: #A3E635 !important;
        }
        [data-baseweb="tag"] {
            background-color: rgba(163, 230, 53, 0.14) !important;
            border: 1px solid rgba(163, 230, 53, 0.40) !important;
            color: #BEF264 !important;
        }
        [data-baseweb="tag"] span,
        [data-baseweb="tag"] svg {
            color: #BEF264 !important;
            fill: #BEF264 !important;
        }
        input[type="checkbox"]:checked + div,
        [data-testid="stCheckbox"] label span[aria-checked="true"] {
            background-color: #A3E635 !important;
            border-color: #A3E635 !important;
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid #222935;
            border-radius: 12px;
            overflow: hidden;
        }

        /* Responsive tightening for smaller laptop / desktop widths */
        @media (max-width: 1180px) {
            .block-container,
            [data-testid="stMainBlockContainer"] {
                padding-left: 0.9rem;
                padding-right: 0.9rem;
            }
            .cg-kpi { padding: 0.85rem 0.9rem; }
            .cg-kpi-val { font-size: 1.75rem; }
            .cg-kpi-label { font-size: 0.72rem; }
            .cg-panel { padding: 0.85rem 0.9rem; }
        }
        @media (max-width: 900px) {
            .cg-kpi-val { font-size: 1.5rem; }
            .cg-req-title { font-size: 0.92rem; }
            .cg-req-meta { font-size: 0.72rem; }
        }
        @media (max-width: 768px) {
            .block-container,
            [data-testid="stMainBlockContainer"] {
                padding-left: 0.65rem;
                padding-right: 0.65rem;
                padding-top: 0.85rem;
            }
            .cg-page-title { font-size: 1.38rem; }
            button[kind="primary"],
            button[kind="secondary"],
            [data-testid="stBaseButton-primary"],
            [data-testid="stBaseButton-secondary"] {
                min-height: 44px !important;
                font-size: 0.9rem !important;
            }
            .cg-pending-banner,
            .cg-notif-banner {
                font-size: 0.82rem;
                padding: 0.65rem 0.8rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_html(html: str) -> None:
    """Render HTML cleanly without CommonMark treating indented lines as code."""
    cleaned = "\n".join(line.lstrip() for line in html.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def format_time_ago(timestamp_str: str | None) -> str:
    if not timestamp_str:
        return ""
    try:
        dt = datetime.strptime(timestamp_str, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return timestamp_str
    secs = max(0, int((datetime.now() - dt).total_seconds()))
    if secs < 10:
        return "just now"
    if secs < 60:
        return f"{secs}s ago"
    mins = secs // 60
    if mins < 60:
        return f"{mins}m ago"
    hrs = mins // 60
    if hrs < 24:
        return f"{hrs}h ago"
    return f"{hrs // 24}d ago"


def load_model_config() -> dict:
    if MODEL_CONFIG_PATH.exists():
        try:
            return json.loads(MODEL_CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def detector_badge_html(hb: dict) -> str:
    state = hb.get("state", "unknown")
    if state == "online":
        return f'<span class="cg-detector-pill cg-det-online">● Cam Online · {hb.get("fps", 0):.0f} FPS</span>'
    if state == "offline":
        return '<span class="cg-detector-pill cg-det-offline">● Cam Offline</span>'
    return '<span class="cg-detector-pill cg-det-unknown">● Manual Mode</span>'


def init_notification_state() -> None:
    """Seed notification tracking with existing pending IDs so startup never spams."""
    if "notif_initialized" not in st.session_state:
        try:
            existing = list_requests(statuses=["Pending"], limit=200)
            st.session_state["notified_ids"] = {int(r["id"]) for r in existing}
        except sqlite3.Error:
            st.session_state["notified_ids"] = set()
        st.session_state["active_alerts"] = []
        st.session_state["sound_seq"] = 0
        st.session_state["sound_enabled"] = False
        st.session_state["notif_initialized"] = True


def check_new_pending_notifications(pending_reqs: list[dict]) -> list[dict]:
    """Detect newly arrived Pending requests once per ID and trigger notifications."""
    init_notification_state()
    notified: set[int] = st.session_state["notified_ids"]
    newly_arrived = [r for r in pending_reqs if int(r["id"]) not in notified]

    if newly_arrived:
        for req in sorted(newly_arrived, key=lambda r: int(r["id"])):
            req_id = int(req["id"])
            notified.add(req_id)
            icon = REQUEST_META.get(req["request_type"], {}).get("icon", "🔔")
            src_label = "Live Cam" if req["source"] == "webcam" else "Manual"
            st.toast(
                f"New {req['request_type']} request ({src_label}) · {req['created_at']}",
                icon=icon,
            )
            st.session_state["active_alerts"].insert(0, {
                "id": req_id,
                "request_type": req["request_type"],
                "created_at": req["created_at"],
                "source": src_label,
                "icon": icon,
            })
        st.session_state["active_alerts"] = st.session_state["active_alerts"][:3]
        st.session_state["sound_seq"] = st.session_state.get("sound_seq", 0) + 1

        # Optional single gentle chime (ONLY when explicitly enabled by caregiver)
        if st.session_state.get("sound_enabled", False):
            seq = st.session_state["sound_seq"]
            components.html(
                f"""
                <script>
                (function() {{
                    try {{
                        const key = "cg_chime_{seq}";
                        if (window.sessionStorage.getItem(key)) return;
                        window.sessionStorage.setItem(key, "1");
                        const Ctx = window.AudioContext || window.webkitAudioContext;
                        if (!Ctx) return;
                        const ctx = new Ctx();
                        const osc = ctx.createOscillator();
                        const gain = ctx.createGain();
                        osc.type = "sine";
                        osc.frequency.value = 660;
                        gain.gain.setValueAtTime(0.08, ctx.currentTime);
                        gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.22);
                        osc.connect(gain);
                        gain.connect(ctx.destination);
                        osc.start();
                        osc.stop(ctx.currentTime + 0.23);
                    }} catch (e) {{}}
                }})();
                </script>
                """,
                height=0,
            )

    # Drop alerts for requests that are no longer Pending
    active_pending_ids = {int(r["id"]) for r in pending_reqs}
    st.session_state["active_alerts"] = [
        a for a in st.session_state["active_alerts"] if a["id"] in active_pending_ids
    ]
    return newly_arrived


def render_notification_banners(pending_reqs: list[dict], key_prefix: str) -> set[int]:
    """Show prominent pending bar + dismissible newly-arrived alert banner."""
    alerts = st.session_state.get("active_alerts", [])
    highlighted_ids = {int(a["id"]) for a in alerts}

    if alerts:
        items_html = " · ".join(
            f"<strong>{a['icon']} {a['request_type']}</strong> ({a['created_at']})"
            for a in alerts
        )
        col_msg, col_btn = st.columns([4.2, 1.0])
        with col_msg:
            render_html(
                f'<div class="cg-notif-banner"><strong>🔔 New incoming request:</strong> {items_html}</div>'
            )
        with col_btn:
            if st.button("Dismiss", key=f"{key_prefix}_dismiss_alerts", width="stretch"):
                st.session_state["active_alerts"] = []
                st.rerun()

    if pending_reqs:
        types_preview = ", ".join(dict.fromkeys(r["request_type"] for r in pending_reqs[:4]))
        render_html(
            f'<div class="cg-pending-banner">'
            f'<span><strong>⏳ {len(pending_reqs)} pending request(s) awaiting response</strong> · {types_preview}</span>'
            f'<span style="font-size:0.76rem;color:#FCD34D;">Prioritized below</span>'
            f'</div>'
        )
    return highlighted_ids


def render_header(title: str, subtitle: str, refresh_seconds: int, hb: dict | None = None) -> None:
    col_l, col_r = st.columns([3.0, 1.8])
    with col_l:
        st.markdown(
            f'<h1 class="cg-page-title">{title}</h1>'
            f'<p class="cg-page-subtitle">{subtitle}</p>',
            unsafe_allow_html=True,
        )
    with col_r:
        det_html = detector_badge_html(hb) if hb is not None else ""
        st.markdown(
            f'<div style="text-align:right;padding-top:0.35rem;">'
            f'{det_html}'
            f'<span class="cg-live-pill"><span class="cg-live-dot"></span>'
            f'Live · {refresh_seconds}s</span></div>',
            unsafe_allow_html=True,
        )
    st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)


def render_kpi_cards(counts: dict[str, int]) -> None:
    total = counts["Total"]
    active = counts["Pending"] + counts["Acknowledged"]
    c1, c2, c3 = st.columns(3, gap="small")

    with c1:
        render_html(
            f"""
            <div class="cg-kpi cg-kpi-amber">
            <div class="cg-kpi-top">
            <span class="cg-kpi-label">Pending Requests</span>
            <span class="cg-kpi-icon">⏳</span>
            </div>
            <div class="cg-kpi-val">{counts['Pending']}</div>
            <div class="cg-kpi-sub">{active} active · awaiting response</div>
            </div>
            """
        )
    with c2:
        render_html(
            f"""
            <div class="cg-kpi cg-kpi-blue">
            <div class="cg-kpi-top">
            <span class="cg-kpi-label">Acknowledged</span>
            <span class="cg-kpi-icon">👀</span>
            </div>
            <div class="cg-kpi-val">{counts['Acknowledged']}</div>
            <div class="cg-kpi-sub">Caregiver responding</div>
            </div>
            """
        )
    with c3:
        pct_done = (counts["Completed"] / total * 100) if total else 0.0
        render_html(
            f"""
            <div class="cg-kpi cg-kpi-lime">
            <div class="cg-kpi-top">
            <span class="cg-kpi-label">Completed</span>
            <span class="cg-kpi-icon">✓</span>
            </div>
            <div class="cg-kpi-val">{counts['Completed']}</div>
            <div class="cg-kpi-sub">{pct_done:.0f}% resolved · {total} total</div>
            </div>
            """
        )


def render_request_card(req: dict, key_prefix: str, is_new: bool = False) -> None:
    req_id = req["id"]
    req_type = req["request_type"]
    status = req["status"]
    meta = REQUEST_META.get(req_type, {"icon": "•", "hint": ""})
    badge_cls, _ = STATUS_STYLE.get(status, ("badge-pending", "#F59E0B"))

    # Highlight recently arrived Pending requests (either in active alert list or <20s old)
    is_fresh_pending = False
    if status == "Pending":
        try:
            age_s = (datetime.now() - datetime.strptime(req["created_at"], "%Y-%m-%d %H:%M:%S")).total_seconds()
            is_fresh_pending = is_new or age_s < 20
        except ValueError:
            is_fresh_pending = is_new

    card_mod = (
        "cg-req-card-pending" if status == "Pending"
        else ("cg-req-card-ack" if status == "Acknowledged" else "cg-req-card-done")
    )
    if is_fresh_pending:
        card_mod += " cg-req-card-new"
    new_pill = '<span class="cg-new-badge">NEW</span>' if is_fresh_pending else ""

    src_label = "Live Cam" if req["source"] == "webcam" else "Manual"
    conf_part = (
        f" · {req['confidence']:.0f}% conf ({req['sub_pose']})"
        if req["confidence"] is not None and req["sub_pose"]
        else ""
    )
    time_text = f"{req['created_at']} · {format_time_ago(req['created_at'])}"

    render_html(
        f"""
        <div class="cg-req-card {card_mod}">
        <div class="cg-req-row">
        <div class="cg-req-left">
        <div class="cg-req-icon">{meta['icon']}</div>
        <div style="min-width:0;">
        <div class="cg-req-title">{req_type}{new_pill}<span class="cg-src-pill">{src_label}</span></div>
        <div class="cg-req-meta">#{req_id} · {time_text}{conf_part}</div>
        </div>
        </div>
        <div><span class="cg-badge {badge_cls}">{status}</span></div>
        </div>
        </div>
        """
    )

    if status == "Pending":
        b1, b2, _ = st.columns([1.4, 1.3, 2.3])
        with b1:
            if st.button("Acknowledge", key=f"{key_prefix}_ack_{req_id}", width="stretch"):
                try:
                    acknowledge_request(req_id)
                except sqlite3.Error as exc:
                    st.error(f"Could not acknowledge request #{req_id}: {exc}")
                st.rerun()
        with b2:
            if st.button("Complete", key=f"{key_prefix}_done_{req_id}", type="primary", width="stretch"):
                try:
                    complete_request(req_id)
                except sqlite3.Error as exc:
                    st.error(f"Could not complete request #{req_id}: {exc}")
                st.rerun()
    elif status == "Acknowledged":
        b1, _ = st.columns([1.5, 3.5])
        with b1:
            if st.button("Complete", key=f"{key_prefix}_done_{req_id}", type="primary", width="stretch"):
                try:
                    complete_request(req_id)
                except sqlite3.Error as exc:
                    st.error(f"Could not complete request #{req_id}: {exc}")
                st.rerun()


def render_stats_panel(stats: dict[str, int]) -> None:
    total = sum(stats.values())
    max_val = max(stats.values()) if stats and max(stats.values()) > 0 else 1

    rows_html = []
    for req_type, count in sorted(stats.items(), key=lambda kv: (-kv[1], kv[0])):
        width_pct = (count / max_val) * 100
        icon = REQUEST_META.get(req_type, {}).get("icon", "")
        rows_html.append(
            f'<div class="cg-stat-row">'
            f'<div class="cg-stat-head"><span>{icon} {req_type}</span>'
            f'<span style="color:#E2E8F0;font-weight:600;">{count}</span></div>'
            f'<div class="cg-stat-track">'
            f'<div class="cg-stat-fill" style="width:{width_pct:.1f}%;"></div>'
            f'</div></div>'
        )

    render_html(
        f'<div class="cg-panel">'
        f'<div class="cg-section-head">'
        f'<h3 class="cg-section-title">Request Statistics</h3>'
        f'<span class="cg-section-meta">{total} total</span>'
        f'</div>'
        f'{"".join(rows_html)}'
        f'</div>'
    )


def render_recent_activity(events: list[dict]) -> None:
    if not events:
        body = '<div style="color:#7D8998;font-size:0.84rem;padding:0.5rem 0;">No activity recorded yet.</div>'
    else:
        items = []
        for ev in events:
            _, dot_color = STATUS_STYLE.get(ev["status"], ("", "#8E99A8"))
            items.append(
                f'<div class="cg-act-row">'
                f'<div style="display:flex;align-items:center;min-width:0;overflow:hidden;">'
                f'<span class="cg-act-dot" style="background:{dot_color};"></span>'
                f'<span style="color:#F1F5F9;font-weight:500;white-space:nowrap;">{ev["request_type"]}</span>'
                f'<span style="color:#7D8998;margin-left:0.35rem;white-space:nowrap;">· {ev["status"]}</span>'
                f'</div>'
                f'<span style="color:#7D8998;font-size:0.74rem;white-space:nowrap;">'
                f'{format_time_ago(ev["event_time"])}'
                f'</span></div>'
            )
        body = "".join(items)

    render_html(
        f'<div class="cg-panel">'
        f'<div class="cg-section-head">'
        f'<h3 class="cg-section-title">Recent Activity</h3>'
        f'<span class="cg-section-meta">Latest {len(events)}</span>'
        f'</div>'
        f'{body}'
        f'</div>'
    )


def render_manual_testing_controls(key_prefix: str) -> None:
    st.caption("Simulate patient requests without the webcam (saved as source = `manual` in SQLite).")
    cols = st.columns(3, gap="small")
    for idx, req_type in enumerate(REQUEST_TYPES):
        icon = REQUEST_META[req_type]["icon"]
        with cols[idx % 3]:
            if st.button(f"{icon} {req_type}", key=f"{key_prefix}_add_{req_type}", width="stretch"):
                try:
                    create_request(req_type, source="manual")
                    st.toast(f"Added sample request: {req_type}", icon=icon)
                except sqlite3.Error as exc:
                    st.error(f"Database write failed: {exc}")
                st.rerun()

    st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
    if st.button("Generate Demo Batch (4 requests)", key=f"{key_prefix}_seed", type="primary"):
        try:
            n = seed_demo_requests()
            st.toast(f"Added {n} demo requests.", icon="✨")
        except sqlite3.Error as exc:
            st.error(f"Database write failed: {exc}")
        st.rerun()


def main() -> None:
    try:
        init_db()
    except sqlite3.Error as exc:
        st.error(f"Could not initialize local SQLite database ({DB_PATH.name}): {exc}")
        st.stop()

    inject_theme()
    init_notification_state()

    if "refresh_seconds" not in st.session_state:
        st.session_state["refresh_seconds"] = 2

    refresh_seconds = int(st.session_state["refresh_seconds"])
    hb = read_webcam_heartbeat()

    # Sidebar
    with st.sidebar:
        render_html(
            """
            <div style="padding:0.35rem 0 1rem 0;">
            <div style="display:flex;align-items:center;gap:0.55rem;">
            <span style="width:32px;height:32px;border-radius:10px;background:rgba(163,230,53,0.16);border:1px solid rgba(163,230,53,0.45);display:inline-flex;align-items:center;justify-content:center;font-size:1rem;">💚</span>
            <div>
            <div style="font-size:1.1rem;font-weight:700;color:#F8FAFC;line-height:1.1;">CareGesture</div>
            <div style="font-size:0.72rem;color:#7D8998;">Caregiver Console · v2</div>
            </div>
            </div>
            </div>
            """
        )

        page = st.radio(
            "Navigation",
            options=["Overview", "Patient Requests", "Request History", "Settings"],
            label_visibility="collapsed",
        )

        counts_sb = get_counts()
        render_html("<hr style='border-color:#1C212A;margin:1.1rem 0 0.85rem 0;'>")
        render_html(
            f"""
            <div style="background:#11151C;border:1px solid #1F2632;border-radius:12px;padding:0.75rem 0.85rem;margin-bottom:0.65rem;">
            <div style="font-size:0.72rem;color:#7D8998;text-transform:uppercase;letter-spacing:0.05em;">Detector Status</div>
            <div style="margin-top:0.35rem;">{detector_badge_html(hb)}</div>
            </div>
            <div style="background:#11151C;border:1px solid #1F2632;border-radius:12px;padding:0.75rem 0.85rem;">
            <div style="font-size:0.72rem;color:#7D8998;text-transform:uppercase;letter-spacing:0.05em;">Queue Snapshot</div>
            <div style="display:flex;justify-content:space-between;margin-top:0.4rem;font-size:0.84rem;"><span style="color:#FBBF24;">Pending</span><strong style="color:#F8FAFC;">{counts_sb['Pending']}</strong></div>
            <div style="display:flex;justify-content:space-between;margin-top:0.2rem;font-size:0.84rem;"><span style="color:#60A5FA;">Acknowledged</span><strong style="color:#F8FAFC;">{counts_sb['Acknowledged']}</strong></div>
            <div style="display:flex;justify-content:space-between;margin-top:0.2rem;font-size:0.84rem;"><span style="color:#BEF264;">Completed</span><strong style="color:#F8FAFC;">{counts_sb['Completed']}</strong></div>
            </div>
            <div style="font-size:0.7rem;color:#5E6877;margin-top:0.95rem;line-height:1.4;">Academic prototype trained on HaGRID. Not validated for clinical use.</div>
            """
        )

    # ---------------- PAGE: OVERVIEW ----------------
    if page == "Overview":
        render_header(
            "Overview",
            "Live patient gesture requests prioritized for immediate caregiver response.",
            refresh_seconds,
            hb=hb,
        )

        @st.fragment(run_every=refresh_seconds)
        def live_overview_section() -> None:
            try:
                counts = get_counts()
                active_reqs = list_requests(statuses=["Pending", "Acknowledged"], limit=25)
                stats_by_type = get_request_stats_by_type()
                recent_events = get_recent_activity(limit=6)
            except sqlite3.Error as exc:
                st.error(f"Temporary database connection issue. Retrying on next refresh… ({exc})")
                return

            pending_only = [r for r in active_reqs if r["status"] == "Pending"]
            check_new_pending_notifications(pending_only)
            highlighted_ids = render_notification_banners(pending_only, key_prefix="ov")

            render_kpi_cards(counts)
            st.markdown("<div style='height:1.0rem'></div>", unsafe_allow_html=True)

            main_col, side_col = st.columns([1.6, 1.0], gap="medium")

            with main_col:
                render_html(
                    f"""
                    <div class="cg-section-head">
                    <h3 class="cg-section-title">Live Patient Requests</h3>
                    <span class="cg-section-meta">{len(active_reqs)} active · Pending shown first</span>
                    </div>
                    """
                )
                if not active_reqs:
                    render_html(
                        """
                        <div class="cg-empty">
                        <div style="font-size:1.45rem;margin-bottom:0.35rem;">💚</div>
                        <div style="color:#E2E8F0;font-weight:600;">All clear — no pending requests</div>
                        <div style="margin-top:0.25rem;">
                        New webcam gestures appear here automatically, or use the Manual Testing Panel below to try a sample request.
                        </div>
                        </div>
                        """
                    )
                else:
                    for req in active_reqs:
                        render_request_card(
                            req,
                            key_prefix="ov",
                            is_new=(int(req["id"]) in highlighted_ids),
                        )

            with side_col:
                render_stats_panel(stats_by_type)
                render_recent_activity(recent_events)

        live_overview_section()

        st.markdown("<div style='height:0.9rem'></div>", unsafe_allow_html=True)
        with st.expander("Manual Testing Panel — Generate Sample Requests", expanded=False):
            render_manual_testing_controls(key_prefix="ov_manual")

    # ---------------- PAGE: PATIENT REQUESTS ----------------
    elif page == "Patient Requests":
        render_header(
            "Patient Requests",
            "Full action queue for Pending and Acknowledged patient needs.",
            refresh_seconds,
            hb=hb,
        )

        sort_choice = st.selectbox(
            "Sort order",
            ["Newest first", "Oldest first (FIFO)"],
            index=0,
        )
        sort_dir = "ASC" if "Oldest" in sort_choice else "DESC"

        @st.fragment(run_every=refresh_seconds)
        def live_queue_section() -> None:
            try:
                counts = get_counts()
                pending = list_requests(statuses=["Pending"], order=sort_dir, limit=100)
                acked = list_requests(statuses=["Acknowledged"], order=sort_dir, limit=100)
            except sqlite3.Error as exc:
                st.error(f"Temporary database connection issue. Retrying… ({exc})")
                return

            check_new_pending_notifications(pending)
            highlighted_ids = render_notification_banners(pending, key_prefix="pq")

            tab_pending, tab_ack = st.tabs([
                f"Pending ({counts['Pending']})",
                f"Acknowledged ({counts['Acknowledged']})",
            ])
            with tab_pending:
                if not pending:
                    render_html(
                        '<div class="cg-empty">'
                        '<div style="font-size:1.3rem;margin-bottom:0.25rem;">💚</div>'
                        '<div style="color:#E2E8F0;font-weight:600;">No pending requests</div>'
                        '<div style="margin-top:0.2rem;">All incoming patient requests have been addressed.</div>'
                        '</div>'
                    )
                else:
                    for req in pending:
                        render_request_card(
                            req, key_prefix="qp", is_new=(int(req["id"]) in highlighted_ids)
                        )
            with tab_ack:
                if not acked:
                    render_html('<div class="cg-empty">No acknowledged requests waiting to be completed.</div>')
                else:
                    for req in acked:
                        render_request_card(req, key_prefix="qa")

        live_queue_section()

    # ---------------- PAGE: REQUEST HISTORY ----------------
    elif page == "Request History":
        render_header(
            "Request History",
            "Browse, filter, and export resolved and past patient requests.",
            refresh_seconds,
            hb=hb,
        )

        f1, f2, f3 = st.columns(3)
        with f1:
            sel_status = st.multiselect(
                "Status",
                ["Completed", "Acknowledged", "Pending"],
                default=["Completed", "Acknowledged", "Pending"],
            )
        with f2:
            sel_types = st.multiselect("Request Type", REQUEST_TYPES, default=REQUEST_TYPES)
        with f3:
            sel_sources = st.multiselect("Source", ["webcam", "manual"], default=["webcam", "manual"])

        try:
            rows = list_requests(
                statuses=sel_status or None,
                request_types=sel_types or None,
                sources=sel_sources or None,
                limit=500,
            )
        except sqlite3.Error as exc:
            st.error(f"Could not read request history: {exc}")
            rows = []

        if not rows:
            render_html('<div class="cg-empty">No requests match your current filters.</div>')
        else:
            df = pd.DataFrame(rows)
            df = df[[
                "id", "request_type", "status", "source", "confidence",
                "sub_pose", "created_at", "acknowledged_at", "completed_at",
            ]].copy()
            df.columns = [
                "ID", "Request Type", "Status", "Source", "Conf (%)",
                "Sub-pose", "Created", "Acknowledged", "Completed",
            ]
            st.caption(f"Showing {len(df)} record(s) persisted in SQLite (`{DB_PATH.name}`).")
            st.dataframe(df, width="stretch", hide_index=True)

            csv_bytes = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Export Filtered History (CSV)",
                data=csv_bytes,
                file_name="caregesture_request_history.csv",
                mime="text/csv",
                type="primary",
            )

    # ---------------- PAGE: SETTINGS ----------------
    elif page == "Settings":
        render_header(
            "Settings",
            "Dashboard preferences, system status, notifications, and demo controls.",
            refresh_seconds,
            hb=hb,
        )

        s1, s2 = st.columns(2, gap="medium")
        with s1:
            cfg = load_model_config()
            counts = get_counts()
            hb_cur = read_webcam_heartbeat()
            acc_line = (
                f"<div><strong>Held-out Test Accuracy:</strong> {cfg['test_meaning_acc'] * 100:.2f}% (mapped meanings)</div>"
                if "test_meaning_acc" in cfg
                else ""
            )
            cam_last = hb_cur.get("updated_at") or "Never started"
            render_html(
                f"""
                <div class="cg-panel">
                <div class="cg-section-head">
                <h3 class="cg-section-title">System Status</h3>
                {detector_badge_html(hb_cur)}
                </div>
                <div style="font-size:0.86rem;color:#CBD5E1;line-height:1.65;">
                <div><strong>Model:</strong> {cfg.get('model_name', 'Unknown')} (<code>{cfg.get('feature_set', 'v2')}</code>)</div>
                {acc_line}
                <div><strong>Database:</strong> <code>{DB_PATH.name}</code> (SQLite WAL)</div>
                <div><strong>Stored Requests:</strong> {counts['Total']} (Pending: {counts['Pending']}, Ack: {counts['Acknowledged']}, Done: {counts['Completed']})</div>
                <div><strong>Last Cam Heartbeat:</strong> {cam_last}</div>
                <div><strong>Webcam Sync:</strong> <code>src/live_prediction_v2.py</code> (8s cooldown)</div>
                </div>
                </div>
                """
            )

            new_refresh = st.slider(
                "Auto-refresh interval (seconds)",
                min_value=1,
                max_value=10,
                value=refresh_seconds,
            )
            if new_refresh != refresh_seconds:
                st.session_state["refresh_seconds"] = new_refresh
                st.rerun()

            sound_on = st.toggle(
                "Single gentle chime on new incoming request (opt-in)",
                value=bool(st.session_state.get("sound_enabled", False)),
                help="Plays one short beep per new request only while this browser tab is open. Never loops.",
            )
            st.session_state["sound_enabled"] = sound_on

        with s2:
            with st.container(border=True):
                st.markdown('<h3 class="cg-section-title" style="margin-bottom:0.4rem;">Manual Testing Panel</h3>', unsafe_allow_html=True)
                render_manual_testing_controls(key_prefix="set_manual")

            with st.expander("Database Maintenance"):
                if st.button("Clear Manual Test Rows"):
                    removed = clear_manual_requests()
                    st.success(f"Removed {removed} manual test rows.")
                    st.rerun()

                confirm_clear_all = st.checkbox("Confirm deleting ALL stored requests")
                if st.button("Clear All Requests", disabled=not confirm_clear_all):
                    removed = clear_all_requests()
                    st.success(f"Removed {removed} rows.")
                    st.rerun()


if __name__ == "__main__":
    main()
