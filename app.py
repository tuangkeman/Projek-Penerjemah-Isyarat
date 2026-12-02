"""
Aplikasi web Penerjemah Isyarat (Streamlit).

Jalankan:  streamlit run app.py
"""
from __future__ import annotations

import copy
import json
import logging
import tempfile
import threading
import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import config
from core.features import fitur_frame
from core.kb import BasisPengetahuan
from core.landmarks import DetektorTangan, ada_tangan, gambar_kerangka
from core.translator import Penerjemah, muat_model, simulasi

# Log debug untuk melacak masalah koneksi WebRTC (lihat di terminal).
# Setelah koneksi kamera stabil, ubah DEBUG menjadi WARNING.
logging.getLogger("aioice").setLevel(logging.DEBUG)
logging.getLogger("streamlit_webrtc").setLevel(logging.DEBUG)

# Konfigurasi ICE/STUN untuk WebRTC.
RTC_CONFIG = {
    "iceServers": [
        {"urls": ["stun:stun.l.google.com:19302"]},
        {"urls": ["stun:stun1.l.google.com:19302"]},
        {"urls": ["stun:global.stun.twilio.com:3478"]},
    ]
}

st.set_page_config(page_title="Penerjemah Isyarat", page_icon="I", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --navy: #102a43;
    --blue: #1976d2;
    --blue-soft: #eaf3ff;
    --ink: #243b53;
    --muted: #627d98;
    --line: #d9e2ec;
    --surface: #ffffff;
}

.stApp {
    background: #f5f8fc;
    color: var(--ink);
    font-family: "DM Sans", sans-serif;
}
.block-container {
    max-width: none !important;
    width: 100% !important;
    padding: 2rem 3rem 3rem !important;
}
h1, h2, h3, [data-testid="stMetricValue"] { font-family: "Space Grotesk", sans-serif; }
h1 { color: var(--navy); letter-spacing: -0.04em; }
h2, h3 { color: var(--navy); }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #102a43 0%, #163b5c 100%);
}
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h4,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #f0f4f8;
}
[data-testid="stSidebar"] [data-baseweb="select"] *,
[data-testid="stSidebar"] input,
[data-testid="stSidebar"] [data-testid="stSlider"] * {
    color: var(--ink) !important;
}
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.18); }
.sidebar-brand {
    border-bottom: 1px solid rgba(255, 255, 255, .16);
    margin-bottom: 1.15rem;
    padding: .35rem 0 1rem;
}
.sidebar-brand-title {
    color: #ffffff;
    font-family: "Space Grotesk", sans-serif;
    font-size: 1.42rem;
    font-weight: 700;
    letter-spacing: -.02em;
    line-height: 1.2;
}
.sidebar-brand-subtitle {
    color: #b7c8d8;
    font-size: .78rem;
    letter-spacing: .04em;
    margin-top: .42rem;
}
[data-testid="stTabs"] button {
    color: #486581 !important;
    font-weight: 600;
    font-size: 15px !important;
    line-height: 1.35;
    min-height: 3.25rem;
    min-width: auto;
    padding: .8rem 1.7rem .75rem !important;
    margin: 0 .45rem !important;
}
[data-testid="stTabs"] button *,
[data-testid="stTabs"] button [data-testid="stMarkdownContainer"],
[data-testid="stTabs"] button [data-testid="stMarkdownContainer"] p,
[data-testid="stTabs"] button span {
    color: #486581 !important;
    font-size: 15px !important;
}
[data-testid="stTabs"] button[aria-selected="true"] {
    color: #1264a3 !important;
    border-bottom-color: #1976d2 !important;
}
[data-testid="stTabs"] button[aria-selected="true"] *,
[data-testid="stTabs"] button[aria-selected="true"] [data-testid="stMarkdownContainer"],
[data-testid="stTabs"] button[aria-selected="true"] [data-testid="stMarkdownContainer"] p,
[data-testid="stTabs"] button[aria-selected="true"] span {
    color: #1264a3 !important;
}
[data-testid="stTabs"] button[role="tab"],
[data-testid="stTabs"] [role="tab"],
[data-testid="stTabs"] [data-baseweb="tab"] {
    color: #486581 !important;
    opacity: 1 !important;
    -webkit-text-fill-color: #486581 !important;
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"],
[data-testid="stTabs"] [role="tab"][aria-selected="true"],
[data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"] {
    color: #1264a3 !important;
    -webkit-text-fill-color: #1264a3 !important;
}
[data-testid="stTabs"] [role="tablist"] {
    border-bottom: 1px solid var(--line);
    gap: 1.2rem !important;
    margin: .35rem 0 1.1rem;
    padding: 0 1rem;
    width: 100%;
}
[data-testid="stTabs"] [data-baseweb="tab-border"] {
    width: 100%;
}
[data-testid="stMetric"] {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 1rem 1.15rem;
    box-shadow: 0 4px 16px rgba(16, 42, 67, .05);
}
[data-testid="stMetricLabel"] { color: var(--muted); }
[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 12px; }
.hero {
    background: linear-gradient(120deg, #102a43 0%, #1d5d8f 100%);
    border-radius: 18px;
    padding: 1.5rem 1.8rem;
    margin-bottom: 1.25rem;
    color: white;
    box-shadow: 0 10px 26px rgba(16, 42, 67, .16);
}
.hero-top {
    align-items: flex-start;
    display: flex;
    justify-content: space-between;
    gap: 1rem;
}
.hero h1 { color: white; margin: 0; font-size: 2.2rem; }
.hero p { color: #d9eaf7; margin: .4rem 0 0; font-size: 1.05rem; }
.hero-meta {
    align-items: center;
    background: rgba(255, 255, 255, .1);
    border: 1px solid rgba(255, 255, 255, .2);
    border-radius: 999px;
    color: #e8f3fb;
    display: flex;
    font-size: .78rem;
    font-weight: 600;
    gap: .45rem;
    padding: .5rem .75rem;
    white-space: nowrap;
}
.hero-meta::before {
    background: #72e0a1;
    border-radius: 50%;
    content: "";
    height: .45rem;
    width: .45rem;
}
.workspace-title {
    color: var(--navy);
    font-family: "Space Grotesk", sans-serif;
    font-size: 1.15rem;
    font-weight: 700;
    margin: .75rem 0 .65rem;
}
.camera-shell {
    background: #ffffff;
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: .8rem;
    box-shadow: 0 6px 20px rgba(16, 42, 67, .06);
}
.camera-note {
    background: #eef5fb;
    border-left: 3px solid var(--blue);
    border-radius: 8px;
    color: #486581;
    font-size: .88rem;
    line-height: 1.45;
    margin-top: .75rem;
    padding: .7rem .85rem;
}
.translation-panel {
    background: #ffffff;
    border: 1px solid var(--line);
    border-radius: 16px;
    box-shadow: 0 6px 20px rgba(16, 42, 67, .06);
    margin-bottom: .8rem;
    padding: 1.1rem 1.2rem;
}
.translation-panel .eyebrow {
    color: var(--muted);
    font-size: .74rem;
    font-weight: 700;
    letter-spacing: .1em;
    text-transform: uppercase;
}
.translation-panel .translation {
    color: var(--navy);
    font-family: "Space Grotesk", sans-serif;
    font-size: 1.55rem;
    font-weight: 700;
    line-height: 1.25;
    margin-top: .45rem;
    min-height: 2.1rem;
}
.translation-panel .hint { color: var(--muted); font-size: .85rem; margin-top: .4rem; }
.control-row { margin-bottom: .85rem; }
.control-row > div {
    background: #f0f5fa;
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: .35rem;
}
.panel-heading {
    color: var(--navy);
    font-family: "Space Grotesk", sans-serif;
    font-size: 1rem;
    font-weight: 700;
    margin: .1rem 0 .65rem;
}
.section-label {
    color: var(--muted);
    font-size: .78rem;
    font-weight: 700;
    letter-spacing: .1em;
    text-transform: uppercase;
    margin: .35rem 0 .45rem;
}
.result-card {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 1rem 1.2rem;
    min-height: 84px;
    box-shadow: 0 4px 16px rgba(16, 42, 67, .05);
}
.result-card:first-child {
    border-top: 3px solid var(--blue);
}
.result-card .eyebrow {
    color: var(--muted);
    font-size: .78rem;
    font-weight: 700;
    letter-spacing: .08em;
    text-transform: uppercase;
}
.result-card .value {
    color: var(--navy);
    font-family: "Space Grotesk", sans-serif;
    font-size: 1.35rem;
    font-weight: 700;
    margin-top: .35rem;
}
.result-card .sub { color: var(--muted); font-size: .88rem; margin-top: .2rem; }
.translation-card {
    background: #edf8f3;
    border: 1px solid #b7e4ca;
    border-radius: 16px;
    padding: 1.2rem 1.4rem;
    color: #155d3b;
    font-family: "Space Grotesk", sans-serif;
    font-size: 1.35rem;
    font-weight: 700;
}
.status-dot { color: #72e0a1; font-size: .9rem; }
div.stButton > button {
    background: #ffffff !important;
    color: #243b53 !important;
    border-radius: 10px;
    border: 1px solid var(--line);
    font-weight: 600;
    min-height: 2.5rem;
}
div.stButton > button p,
div.stButton > button span {
    color: #243b53 !important;
}
div.stButton > button:hover {
    background: #edf4fb !important;
    border-color: #9fb3c8;
}
div.stButton > button[kind="primary"] {
    background: var(--blue) !important;
    border-color: var(--blue) !important;
    color: white !important;
}
div.stButton > button[kind="primary"] p,
div.stButton > button[kind="primary"] span,
div.stButton > button[data-testid="stBaseButton-primary"] p,
div.stButton > button[data-testid="stBaseButton-primary"] span,
div.stButton > button[data-testid="stBaseButton-primary"] * {
    color: white !important;
}
div.stButton > button[data-testid="stBaseButton-primary"] {
    background: var(--blue) !important;
    border-color: var(--blue) !important;
    color: white !important;
}
[data-testid="stButton"] button p,
[data-testid="stButton"] button span {
    color: #243b53 !important;
}
[data-testid="stButton"] button[kind="primary"] p,
[data-testid="stButton"] button[kind="primary"] span,
[data-testid="stButton"] button[data-testid="stBaseButton-primary"] p,
[data-testid="stButton"] button[data-testid="stBaseButton-primary"] span,
[data-testid="stButton"] button[data-testid="stBaseButton-primary"] * {
    color: white !important;
}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary span {
    color: #243b53 !important;
}
[data-testid="stExpander"] {
    margin-top: 1rem;
    margin-bottom: .8rem;
}
[data-testid="stExpander"] summary {
    min-height: 3rem;
    padding: .8rem 1rem !important;
}
[data-testid="stExpander"] [data-testid="stExpanderDetails"] {
    padding: .85rem 1rem 1rem !important;
}
[data-testid="stTextInput"] input,
[data-testid="stFileUploader"] section,
[data-testid="stFileUploader"] section * {
    color: #243b53 !important;
}
[data-testid="stCaptionContainer"] {
    color: #486581 !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label p {
    color: #f0f4f8 !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
    gap: .6rem;
    margin-top: .35rem;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label {
    align-items: center;
    background: rgba(255, 255, 255, .08);
    border: 1px solid rgba(255, 255, 255, .24);
    border-radius: 12px;
    cursor: pointer;
    min-height: 3.2rem;
    padding: .65rem .8rem;
    transition: background .15s ease, border-color .15s ease, transform .15s ease;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:hover {
    background: rgba(255, 255, 255, .14);
    border-color: rgba(255, 255, 255, .5);
    transform: translateY(-1px);
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {
    background: #eaf3ff;
    border-color: #9fc7e8;
    box-shadow: 0 4px 12px rgba(0, 0, 0, .12);
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) p {
    color: #102a43 !important;
    font-weight: 700;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label p {
    font-size: .95rem;
    line-height: 1.25;
    margin: 0;
}
.model-status {
    background: rgba(255, 255, 255, .08);
    border: 1px solid rgba(255, 255, 255, .16);
    border-radius: 10px;
    color: #d9eaf7;
    font-size: .82rem;
    margin: .35rem 0;
    padding: .55rem .7rem;
}
.model-status strong { color: #72e0a1; }
.quick-start {
    background: #ffffff;
    border: 1px solid var(--line);
    border-radius: 16px;
    box-shadow: 0 4px 16px rgba(16, 42, 67, .05);
    margin: .2rem 0 1.15rem;
    padding: 1rem 1.2rem;
}
.quick-start-title {
    color: var(--navy);
    font-family: "Space Grotesk", sans-serif;
    font-size: 1rem;
    font-weight: 700;
    margin-bottom: .7rem;
}
.quick-start-grid {
    display: grid;
    gap: .7rem;
    grid-template-columns: repeat(3, 1fr);
}
.quick-start-step {
    background: #f5f8fc;
    border-radius: 10px;
    color: var(--muted);
    font-size: .86rem;
    line-height: 1.4;
    padding: .7rem .8rem;
}
.quick-start-step strong {
    color: var(--blue);
    display: block;
    font-size: .76rem;
    letter-spacing: .08em;
    margin-bottom: .2rem;
    text-transform: uppercase;
}
@media (max-width: 800px) {
    .quick-start-grid { grid-template-columns: 1fr; }
    .hero-top { display: block; }
    .hero-meta { display: inline-flex; margin-top: .9rem; }
}
@media (prefers-color-scheme: dark) {
    :root {
        --navy: #e6edf5;
        --ink: #d7e2ee;
        --muted: #a9bbcc;
        --line: #33495f;
        --surface: #17283a;
        --blue-soft: #1d3d5b;
    }
    .stApp { background: #0f1b27; color: var(--ink); }
    h1, h2, h3, [data-testid="stMetricValue"],
    .workspace-title, .panel-heading,
    .translation-panel .translation, .result-card .value {
        color: var(--navy) !important;
    }
    [data-testid="stTabs"] button *,
    [data-testid="stTabs"] button [data-testid="stMarkdownContainer"],
    [data-testid="stTabs"] button [data-testid="stMarkdownContainer"] p,
    [data-testid="stTabs"] button span {
        color: #b7c8d8 !important;
    }
    [data-testid="stTabs"] button[aria-selected="true"] *,
    [data-testid="stTabs"] button[aria-selected="true"] [data-testid="stMarkdownContainer"],
    [data-testid="stTabs"] button[aria-selected="true"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stTabs"] button[aria-selected="true"] span {
        color: #7fc0ff !important;
    }
    [data-testid="stTabs"] button[role="tab"],
    [data-testid="stTabs"] [role="tab"],
    [data-testid="stTabs"] [data-baseweb="tab"] {
        color: #d7e2ee !important;
        -webkit-text-fill-color: #d7e2ee !important;
    }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"],
    [data-testid="stTabs"] [role="tab"][aria-selected="true"],
    [data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"] {
        color: #8bc7ff !important;
        -webkit-text-fill-color: #8bc7ff !important;
    }
    [data-testid="stTabs"] [role="tablist"] { border-color: var(--line); }
    .quick-start, .camera-shell, .translation-panel, .result-card,
    [data-testid="stMetric"], [data-testid="stDataFrame"] {
        background: var(--surface);
        border-color: var(--line);
        box-shadow: 0 4px 16px rgba(0, 0, 0, .2);
    }
    .quick-start-step { background: #20364b; color: #b7c8d8; }
    .quick-start-step strong { color: #8bc7ff; }
    .camera-note { background: #183149; color: #b7c8d8; }
    .control-row > div { background: #172b3f; border-color: #33495f; }
    .translation-panel .eyebrow, .result-card .eyebrow,
    .translation-panel .hint, .result-card .sub { color: #a9bbcc; }
    div.stButton > button,
    [data-testid="stButton"] button {
        background: #203447 !important;
        border-color: #49647d !important;
    }
    div.stButton > button p,
    div.stButton > button span,
    [data-testid="stButton"] button p,
    [data-testid="stButton"] button span {
        color: #e6edf5 !important;
    }
    div.stButton > button[kind="primary"],
    div.stButton > button[data-testid="stBaseButton-primary"],
    [data-testid="stButton"] button[kind="primary"],
    [data-testid="stButton"] button[data-testid="stBaseButton-primary"] {
        background: #2778c7 !important;
        border-color: #65a9e8 !important;
    }
    div.stButton > button[kind="primary"] *,
    div.stButton > button[data-testid="stBaseButton-primary"] *,
    [data-testid="stButton"] button[kind="primary"] *,
    [data-testid="stButton"] button[data-testid="stBaseButton-primary"] * {
        color: #ffffff !important;
    }
    [data-testid="stExpander"],
    [data-testid="stExpander"] details,
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary *,
    [data-testid="stExpander"] [data-testid="stMarkdownContainer"],
    [data-testid="stExpander"] [data-testid="stMarkdownContainer"] * {
        color: #d7e2ee !important;
    }
    [data-testid="stExpander"] summary {
        background: #1b2c3d !important;
        border-color: #49647d !important;
        padding: .8rem 1rem !important;
    }
    [data-testid="stExpander"] > div,
    [data-testid="stExpander"] [data-testid="stExpanderDetails"] {
        background: #142536 !important;
        border-color: #49647d !important;
        padding: .85rem 1rem 1rem !important;
    }
    [data-testid="stExpander"] [data-testid="stCaptionContainer"] {
        color: #a9bbcc !important;
    }
}
@media (prefers-color-scheme: light) {
    :root {
        --navy: #102a43;
        --ink: #243b53;
        --muted: #486581;
        --line: #c7d4e0;
        --surface: #ffffff;
        --blue-soft: #eaf3ff;
    }
    .stApp { background: #eef3f8; color: var(--ink); }
    [data-testid="stTabs"] button *,
    [data-testid="stTabs"] button [data-testid="stMarkdownContainer"],
    [data-testid="stTabs"] button [data-testid="stMarkdownContainer"] p,
    [data-testid="stTabs"] button span {
        color: #486581 !important;
    }
    [data-testid="stTabs"] button[aria-selected="true"] *,
    [data-testid="stTabs"] button[aria-selected="true"] [data-testid="stMarkdownContainer"],
    [data-testid="stTabs"] button[aria-selected="true"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stTabs"] button[aria-selected="true"] span {
        color: #1264a3 !important;
    }
    [data-testid="stTabs"] button[role="tab"],
    [data-testid="stTabs"] [role="tab"],
    [data-testid="stTabs"] [data-baseweb="tab"] {
        color: #486581 !important;
        -webkit-text-fill-color: #486581 !important;
    }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"],
    [data-testid="stTabs"] [role="tab"][aria-selected="true"],
    [data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"] {
        color: #1264a3 !important;
        -webkit-text-fill-color: #1264a3 !important;
    }
    [data-testid="stTabs"] [role="tablist"] {
        border-color: #c7d4e0;
    }
    .quick-start, .camera-shell, .translation-panel, .result-card,
    [data-testid="stMetric"] {
        background: #ffffff;
        border-color: #c7d4e0;
        box-shadow: 0 6px 18px rgba(16, 42, 67, .08);
    }
    .quick-start-step { background: #f0f5fa; color: #486581; }
    .quick-start-step strong { color: #1264a3; }
    .camera-note { background: #e8f2fb; color: #486581; }
    .translation-panel .eyebrow, .result-card .eyebrow {
        color: #486581;
    }
    .translation-panel .hint, .result-card .sub {
        color: #627d98;
    }
    div.stButton > button,
    [data-testid="stButton"] button {
        background: #ffffff !important;
        border-color: #b7c8d8 !important;
    }
    div.stButton > button p,
    div.stButton > button span,
    [data-testid="stButton"] button p,
    [data-testid="stButton"] button span {
        color: #243b53 !important;
    }
    div.stButton > button[kind="primary"],
    div.stButton > button[data-testid="stBaseButton-primary"],
    [data-testid="stButton"] button[kind="primary"],
    [data-testid="stButton"] button[data-testid="stBaseButton-primary"] {
        background: #1976d2 !important;
        border-color: #1264a3 !important;
    }
    div.stButton > button[kind="primary"] *,
    div.stButton > button[data-testid="stBaseButton-primary"] *,
    [data-testid="stButton"] button[kind="primary"] *,
    [data-testid="stButton"] button[data-testid="stBaseButton-primary"] * {
        color: #ffffff !important;
    }
}
@media (max-width: 800px) {
    .block-container { padding: 1rem !important; }
    .hero { padding: 1.25rem; }
    .hero h1 { font-size: 1.65rem; }
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def sumber_daya():
    return {
        "kb": BasisPengetahuan(),
        "alfabet": muat_model(config.FILE_MODEL_ALFABET),
        "kata": muat_model(config.FILE_MODEL_KATA),
    }


@st.cache_resource
def model_yolo():
    if not config.FILE_MODEL_YOLO.exists():
        return None
    try:
        from ultralytics import YOLO
        return YOLO(str(config.FILE_MODEL_YOLO))
    except Exception as e:  # ultralytics belum terpasang
        st.warning(f"Model YOLO ada tapi tidak bisa dimuat: {e}")
        return None


@st.cache_resource
def detektor_foto():
    return DetektorTangan(mode="image")


R = sumber_daya()
if "penerjemah" not in st.session_state:
    st.session_state.penerjemah = Penerjemah(copy.deepcopy(R["kb"]), R["alfabet"], R["kata"])
    st.session_state.terucap = ""
PEN: Penerjemah = st.session_state.penerjemah
KB = PEN.kb

st.markdown("""
<div class="hero">
  <div class="hero-top">
    <div>
      <div class="section-label" style="color:#9fc7e8;">Aksesibilitas berbasis AI</div>
      <h1>Penerjemah Isyarat</h1>
      <p>Ubah bahasa isyarat menjadi teks Bahasa Indonesia secara real-time.</p>
      <div class="section-label" style="color:#9fc7e8;">Dibuat oleh Technobie</div>
    </div>
    <div class="hero-meta">Sistem siap digunakan</div>
  </div>
</div>
""", unsafe_allow_html=True)


def ucapkan(teks: str):
    """Text-to-speech memakai Web Speech API milik browser (gratis, tanpa internet tambahan)."""
    aman = json.dumps(teks)
    components.html(
        f"""<script>
        const synth = window.parent.speechSynthesis;
        const teks = {aman};
        const pilihSuara = () => {{
            const voices = synth.getVoices();
            const indonesia = voices.filter((voice) => /^id[-_]ID$/i.test(voice.lang));
            const perempuan = indonesia.find((voice) =>
                /gadis|female|google bahasa indonesia|damayanti|ayu|siti/i.test(voice.name)
            ) || indonesia[0];
            const u = new SpeechSynthesisUtterance(teks);
            u.lang = 'id-ID';
            u.rate = 0.92;
            u.pitch = 1.05;
            if (perempuan) u.voice = perempuan;
            synth.speak(u);
        }};
        let sudahBaca = false;
        const mulaiBaca = () => {{
            if (sudahBaca) return;
            sudahBaca = true;
            pilihSuara();
        }};
        synth.cancel();
        if (synth.getVoices().length) {{
            mulaiBaca();
        }} else {{
            synth.addEventListener('voiceschanged', mulaiBaca, {{ once: true }});
            window.setTimeout(mulaiBaca, 800);
        }}
        </script>""", height=0)


with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
      <div class="sidebar-brand-title">Penerjemah Isyarat</div>
      <div class="sidebar-brand-subtitle">Bahasa isyarat Indonesia · AI</div>
    </div>
    """, unsafe_allow_html=True)
    pilihan = st.radio("Mode isyarat", ["Alfabet (ejaan A–Z)", "Kata"],
                       help="Alfabet: tahan bentuk huruf sebentar, turunkan tangan untuk spasi. "
                            "Kata: lakukan satu isyarat utuh, lalu turunkan tangan.")
    mode = "alfabet" if pilihan.startswith("Alfabet") else "kata"
    PEN.set_mode(mode)
    if mode == "alfabet":
        st.caption("Mode Alfabet: tahan satu huruf hingga masuk ke Ejaan & glosa.")
    else:
        st.caption("Mode Kata: tahan satu isyarat sampai masuk ke Kata & glosa.")

    st.markdown("#### Status model")
    st.markdown(
        f'<div class="model-status"><strong>{"AKTIF" if R["alfabet"] else "BELUM SIAP"}</strong>'
        f' · Alfabet · {R["alfabet"].algoritma if R["alfabet"] else "belum tersedia"}</div>',
        unsafe_allow_html=True)
    st.markdown(
        f'<div class="model-status"><strong>{"AKTIF" if R["kata"] else "BELUM SIAP"}</strong>'
        f' · Kata · {R["kata"].algoritma if R["kata"] else "belum dilatih"}</div>',
        unsafe_allow_html=True)

    suara = st.toggle("Bacakan kalimat otomatis", value=True)
    tema = st.radio("Tema tampilan", ["Otomatis", "Light", "Dark"], horizontal=True,
                    help="Otomatis mengikuti tema sistem; Light dan Dark mengunci tampilan.")

    with st.expander("Parameter inferensi"):
        P = KB.parameter
        P["ambang_huruf"] = st.slider("Ambang keyakinan huruf", 0.2, 0.95, P["ambang_huruf"], 0.05)
        P["stabil_huruf_detik"] = st.slider("Huruf ditahan (detik)", 0.1, 1.5, P["stabil_huruf_detik"], 0.05)
        P["ambang_kata"] = st.slider("Ambang keyakinan kata", 0.2, 0.95, P["ambang_kata"], 0.05)
        P["stabil_kata_kali"] = st.slider("Kata stabil (kali prediksi)", 1, 5, int(P["stabil_kata_kali"]))
        P["jeda_kata_detik"] = st.slider("Jeda antar-kata ejaan (detik)", 0.5, 3.0, P["jeda_kata_detik"], 0.1)
        P["jeda_kalimat_detik"] = st.slider("Jeda akhir kalimat (detik)", 1.0, 6.0, P["jeda_kalimat_detik"], 0.1)


if tema == "Dark":
    st.markdown("""
    <style>
    .stApp { background: #0f1b27 !important; color: #d7e2ee !important; }
    h1, h2, h3, .workspace-title, .panel-heading,
    .translation-panel .translation, .result-card .value {
        color: #e6edf5 !important;
    }
    [data-testid="stTabs"] button *,
    [data-testid="stTabs"] button[role="tab"] {
        color: #d7e2ee !important;
        -webkit-text-fill-color: #d7e2ee !important;
    }
    [data-testid="stTabs"] button[aria-selected="true"] *,
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: #8bc7ff !important;
        -webkit-text-fill-color: #8bc7ff !important;
    }
    .quick-start, .camera-shell, .translation-panel, .result-card,
    [data-testid="stMetric"] {
        background: #17283a !important;
        border-color: #33495f !important;
    }
    .quick-start-step { background: #20364b !important; color: #b7c8d8 !important; }
    .camera-note { background: #183149 !important; color: #b7c8d8 !important; }
    .control-row > div { background: #172b3f !important; border-color: #33495f !important; }
    .control-row button,
    .control-row button * {
        background: #203447 !important;
        border-color: #49647d !important;
        color: #e6edf5 !important;
        -webkit-text-fill-color: #e6edf5 !important;
    }
    .control-row button:hover,
    .control-row button:hover * {
        background: #2778c7 !important;
        border-color: #65a9e8 !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }
    div.stButton > button, [data-testid="stButton"] button {
        background: #203447 !important;
        border-color: #49647d !important;
    }
    div.stButton > button *, [data-testid="stButton"] button * {
        color: #e6edf5 !important;
        -webkit-text-fill-color: #e6edf5 !important;
    }
    div.stButton > button:hover,
    [data-testid="stButton"] button:hover {
        background: #2778c7 !important;
        border-color: #65a9e8 !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        box-shadow: 0 0 0 2px rgba(101, 169, 232, .25) !important;
    }
    div.stButton > button:hover *,
    [data-testid="stButton"] button:hover * {
        background: #2778c7 !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }
    div.stButton > button[kind="primary"] *,
    div.stButton > button[data-testid="stBaseButton-primary"] *,
    [data-testid="stButton"] button[kind="primary"] *,
    [data-testid="stButton"] button[data-testid="stBaseButton-primary"] *,
    [data-testid="stBaseButton-primary"] * {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary *,
    [data-testid="stExpander"] [data-testid="stMarkdownContainer"] * {
        background: #1b2c3d !important;
        color: #d7e2ee !important;
    }
    [data-testid="stExpander"] > div,
    [data-testid="stExpander"] [data-testid="stExpanderDetails"] {
        background: #142536 !important;
        border-color: #49647d !important;
    }
    </style>
    """, unsafe_allow_html=True)
elif tema == "Light":
    st.markdown("""
    <style>
    :root {
        --navy: #102a43;
        --blue: #1976d2;
        --ink: #243b53;
        --muted: #486581;
        --line: #c7d4e0;
        --surface: #ffffff;
    }
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        background: #eef3f8 !important;
        color: #243b53 !important;
    }
    h1, h2, h3, h4,
    .workspace-title, .panel-heading, .quick-start-title,
    .translation-panel .translation, .result-card .value {
        color: #102a43 !important;
    }
    .hero h1,
    .hero h1 * {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }
    .hero p,
    .hero .section-label {
        color: #d9eaf7 !important;
        -webkit-text-fill-color: #d9eaf7 !important;
    }
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] .hero p {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }
    [data-testid="stSidebar"] h4,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h4 {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }
    .translation-panel .eyebrow, .result-card .eyebrow,
    .translation-panel .hint, .result-card .sub,
    [data-testid="stCaptionContainer"] {
        color: #486581 !important;
    }
    [data-testid="stMain"] label,
    [data-testid="stMain"] label p,
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stMain"] [data-testid="stCaptionContainer"],
    [data-testid="stMain"] [data-testid="stRadio"] *,
    [data-testid="stMain"] [data-testid="stFileUploader"] *,
    [data-testid="stMain"] [data-testid="stCameraInput"] * {
        color: #355b7d !important;
        -webkit-text-fill-color: #355b7d !important;
        opacity: 1 !important;
    }
    [data-testid="stMain"] h1,
    [data-testid="stMain"] h2,
    [data-testid="stMain"] h3,
    [data-testid="stMain"] h4,
    [data-testid="stMain"] [data-testid="stWidgetLabel"] * {
        color: #102a43 !important;
        -webkit-text-fill-color: #102a43 !important;
        opacity: 1 !important;
    }
    [data-testid="stTabs"] button *,
    [data-testid="stTabs"] button[role="tab"] {
        color: #355b7d !important;
        -webkit-text-fill-color: #355b7d !important;
        opacity: 1 !important;
    }
    [data-testid="stTabs"] button[aria-selected="true"] *,
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: #1264a3 !important;
        -webkit-text-fill-color: #1264a3 !important;
        opacity: 1 !important;
    }
    .quick-start, .camera-shell, .translation-panel, .result-card,
    [data-testid="stMetric"] {
        background: #ffffff !important;
        border-color: #c7d4e0 !important;
    }
    .quick-start-step { background: #f0f5fa !important; color: #486581 !important; }
    .camera-note { background: #e8f2fb !important; color: #486581 !important; }
    .quick-start-title { color: #102a43 !important; }
    .quick-start-step strong { color: #1264a3 !important; }
    .control-row > div { background: #f0f5fa !important; border-color: #c7d4e0 !important; }
    .control-row button,
    .control-row button * {
        background: #ffffff !important;
        border-color: #b7c8d8 !important;
        color: #243b53 !important;
        -webkit-text-fill-color: #243b53 !important;
    }
    .control-row button:hover,
    .control-row button:hover * {
        background: #1976d2 !important;
        border-color: #1264a3 !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }
    div.stButton > button, [data-testid="stButton"] button {
        background: #ffffff !important;
        border-color: #b7c8d8 !important;
        color: #243b53 !important;
    }
    div.stButton > button *, [data-testid="stButton"] button * {
        color: #243b53 !important;
        -webkit-text-fill-color: #243b53 !important;
    }
    div.stButton > button[kind="primary"] *,
    div.stButton > button[data-testid="stBaseButton-primary"] *,
    [data-testid="stButton"] button[kind="primary"] *,
    [data-testid="stButton"] button[data-testid="stBaseButton-primary"] *,
    [data-testid="stBaseButton-primary"] *,
    button[class*="primary"] * {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }
    div.stButton > button[kind="primary"],
    div.stButton > button[data-testid="stBaseButton-primary"],
    [data-testid="stButton"] button[kind="primary"],
    [data-testid="stButton"] button[data-testid="stBaseButton-primary"],
    button[class*="primary"] {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }
    .control-row > div:first-child button,
    .control-row > div:first-child button *,
    .control-row [data-testid="stButton"]:first-child button,
    .control-row [data-testid="stButton"]:first-child button * {
        background: #1976d2 !important;
        border-color: #1264a3 !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }
    div.stButton > button:hover,
    [data-testid="stButton"] button:hover {
        background: #1976d2 !important;
        border-color: #1264a3 !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }
    div.stButton > button:hover *,
    [data-testid="stButton"] button:hover * {
        background: #1976d2 !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary *,
    [data-testid="stExpander"] [data-testid="stMarkdownContainer"] * {
        background: #ffffff !important;
        color: #243b53 !important;
    }
    [data-testid="stExpander"] > div,
    [data-testid="stExpander"] [data-testid="stExpanderDetails"] {
        background: #f8fbfe !important;
        border-color: #c7d4e0 !important;
    }
    </style>
    """, unsafe_allow_html=True)

st.markdown("""
<style>
[data-testid="stSidebar"] [data-testid="stExpander"] summary,
[data-testid="stSidebar"] [data-testid="stExpander"] summary *,
[data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stExpanderDetails"],
[data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stMarkdownContainer"] * {
    background: #f8fbfe !important;
    color: #102a43 !important;
    -webkit-text-fill-color: #102a43 !important;
}
[data-testid="stSidebar"] [data-testid="stExpander"] {
    border: 1px solid #b7c8d8 !important;
    border-radius: 10px;
}
[data-testid="stSidebar"] [data-testid="stSlider"] label,
[data-testid="stSidebar"] [data-testid="stSlider"] label *,
[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stMarkdownContainer"] *,
[data-testid="stSidebar"] [data-testid="stSlider"] [data-baseweb="slider"] *,
[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stSliderValue"] {
    color: #243b53 !important;
    -webkit-text-fill-color: #243b53 !important;
    opacity: 1 !important;
}
[data-testid="stSidebar"] [data-testid="stSlider"] [data-baseweb="slider"] {
    margin-top: .2rem;
}
[data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"] {
    background: #1976d2 !important;
    border-color: #1264a3 !important;
}
[data-testid="stSidebar"] [data-testid="stSlider"] [data-baseweb="slider"] > div > div {
    background: #1976d2 !important;
}

.control-row > div {
    padding: .2rem !important;
}
.control-row [data-testid="stButton"] button,
.control-row div.stButton > button {
    height: 1.95rem !important;
    min-height: 1.95rem !important;
    padding: .15rem .2rem !important;
    font-size: .74rem !important;
    line-height: 1.15 !important;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
    width: 100% !important;
}
.control-row [data-testid="stButton"] button *,
.control-row div.stButton > button * {
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
    line-height: 1.15 !important;
}
.control-row [data-testid="stButton"] button:hover:not(:disabled),
.control-row div.stButton > button:hover:not(:disabled),
.control-row button[data-testid^="stBaseButton-"]:hover:not(:disabled),
.control-row button[kind="secondary"]:hover:not(:disabled) {
    background: #1976d2 !important;
    border-color: #1264a3 !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    box-shadow: 0 0 0 2px rgba(25, 118, 210, .2) !important;
    transform: translateY(-1px);
}
.control-row [data-testid="stButton"] button:hover:not(:disabled) *,
.control-row div.stButton > button:hover:not(:disabled) *,
.control-row button[data-testid^="stBaseButton-"]:hover:not(:disabled) *,
.control-row button[kind="secondary"]:hover:not(:disabled) * {
    background: transparent !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    overflow: visible !important;
    text-overflow: clip !important;
}
.control-row [data-testid="stButton"] button:focus-visible,
.control-row div.stButton > button:focus-visible {
    outline: 2px solid #65a9e8 !important;
    outline-offset: 2px;
}
div[data-testid="stButton"] > button,
div.stButton > button {
    min-height: 2rem !important;
    padding: .2rem .45rem !important;
    font-size: .8rem !important;
    line-height: 1.15 !important;
}
div[data-testid="stButton"] > button:hover:not(:disabled),
div.stButton > button:hover:not(:disabled),
div[data-testid="stButton"] > button[data-testid^="stBaseButton-"]:hover:not(:disabled),
div.stButton > button[kind="secondary"]:hover:not(:disabled) {
    background: #1976d2 !important;
    border-color: #1264a3 !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    box-shadow: 0 0 0 2px rgba(25, 118, 210, .2) !important;
}
div[data-testid="stButton"] > button:hover:not(:disabled) *,
div.stButton > button:hover:not(:disabled) * {
    background: transparent !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}
</style>
""", unsafe_allow_html=True)


if tema == "Light":
    st.markdown("""
    <style>
    :root, html, body, .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        color-scheme: light !important;
    }
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background: #eef3f8 !important;
        color: #243b53 !important;
    }
    [data-testid="stMain"] h1, [data-testid="stMain"] h2,
    [data-testid="stMain"] h3, [data-testid="stMain"] h4,
    [data-testid="stMain"] .value, [data-testid="stMain"] .translation {
        color: #102a43 !important;
        -webkit-text-fill-color: #102a43 !important;
    }
    .hero, .hero *, .hero h1, .hero p {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }
    .hero .section-label {
        color: #d9eaf7 !important;
        -webkit-text-fill-color: #d9eaf7 !important;
    }
    .quick-start, .camera-shell, .translation-panel, .result-card,
    [data-testid="stMetric"], [data-testid="stAlert"] {
        background: #ffffff !important;
        border-color: #c7d4e0 !important;
        color: #243b53 !important;
    }
    div[data-testid="stAlert"],
    div[data-testid="stAlert"] > div,
    div[data-testid="stAlert"] [data-testid="stMarkdownContainer"],
    div[data-testid="stAlert"] [data-testid="stMarkdownContainer"] * {
        background: #ffffff !important;
        color: #243b53 !important;
        -webkit-text-fill-color: #243b53 !important;
    }
    div[data-testid="stAlert"] * {
        background: transparent !important;
    }
    [data-testid="stExpander"],
    [data-testid="stExpander"] details,
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary *,
    [data-testid="stExpander"] [data-testid="stExpanderDetails"] {
        background: #ffffff !important;
        border-color: #c7d4e0 !important;
        color: #243b53 !important;
        -webkit-text-fill-color: #243b53 !important;
    }
    [data-testid="stDataFrame"],
    [data-testid="stDataFrame"] iframe {
        background: #ffffff !important;
        color-scheme: light !important;
    }
    [data-testid="stProgress"] > div,
    [data-testid="stProgress"] [role="progressbar"] { background: #d9e2ec !important; }
    [data-testid="stProgress"] [role="progressbar"] > div { background: #1976d2 !important; }
    [data-testid="stSidebar"] [data-testid="stExpander"] summary,
    [data-testid="stSidebar"] [data-testid="stExpander"] summary *,
    [data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stExpanderDetails"],
    [data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stMarkdownContainer"] * {
        background: #f8fbfe !important;
        color: #102a43 !important;
        -webkit-text-fill-color: #102a43 !important;
    }
    </style>
    """, unsafe_allow_html=True)
elif tema == "Dark":
    st.markdown("""
    <style>
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background: #0f1b27 !important;
        color: #d7e2ee !important;
    }
    [data-testid="stMain"] h1, [data-testid="stMain"] h2,
    [data-testid="stMain"] h3, [data-testid="stMain"] h4,
    [data-testid="stMain"] .value, [data-testid="stMain"] .translation {
        color: #e6edf5 !important;
        -webkit-text-fill-color: #e6edf5 !important;
    }
    .hero, .hero *, .hero h1, .hero p {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }
    .quick-start, .camera-shell, .translation-panel, .result-card,
    [data-testid="stMetric"], [data-testid="stAlert"] {
        background: #17283a !important;
        border-color: #33495f !important;
        color: #d7e2ee !important;
    }
    [data-testid="stAlert"] * {
        color: #d7e2ee !important;
        -webkit-text-fill-color: #d7e2ee !important;
    }
    [data-testid="stProgress"] > div,
    [data-testid="stProgress"] [role="progressbar"] { background: #33495f !important; }
    [data-testid="stProgress"] [role="progressbar"] > div { background: #65a9e8 !important; }
    [data-testid="stSidebar"] [data-testid="stExpander"] summary,
    [data-testid="stSidebar"] [data-testid="stExpander"] summary *,
    [data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stExpanderDetails"],
    [data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stMarkdownContainer"] * {
        background: #1b2c3d !important;
        color: #d7e2ee !important;
        -webkit-text-fill-color: #d7e2ee !important;
    }
    </style>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
    <style>
    @media (prefers-color-scheme: light) {
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
            background: #eef3f8 !important; color: #243b53 !important;
        }
        [data-testid="stAlert"] { background: #ffffff !important; color: #243b53 !important; }
        [data-testid="stAlert"] * { color: #243b53 !important; -webkit-text-fill-color: #243b53 !important; }
        [data-testid="stProgress"] > div,
        [data-testid="stProgress"] [role="progressbar"] { background: #d9e2ec !important; }
        [data-testid="stProgress"] [role="progressbar"] > div { background: #1976d2 !important; }
    }
    @media (prefers-color-scheme: dark) {
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
            background: #0f1b27 !important; color: #d7e2ee !important;
        }
        [data-testid="stAlert"] { background: #17283a !important; color: #d7e2ee !important; }
        [data-testid="stAlert"] * { color: #d7e2ee !important; -webkit-text-fill-color: #d7e2ee !important; }
        [data-testid="stProgress"] > div,
        [data-testid="stProgress"] [role="progressbar"] { background: #33495f !important; }
        [data-testid="stProgress"] [role="progressbar"] > div { background: #65a9e8 !important; }
        [data-testid="stSidebar"] [data-testid="stExpander"] summary,
        [data-testid="stSidebar"] [data-testid="stExpander"] summary *,
        [data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stExpanderDetails"],
        [data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stMarkdownContainer"] * {
            background: #1b2c3d !important;
            color: #d7e2ee !important;
            -webkit-text-fill-color: #d7e2ee !important;
        }
    }
    </style>
    """, unsafe_allow_html=True)


def panel_hasil(snap: dict, kunci: str):
    kalimat = snap["kalimat"] or "Belum ada hasil terjemahan"
    hint = "Tahan isyarat di depan kamera untuk mulai menerjemahkan." if not snap["kalimat"] else (
        "Kalimat siap dibacakan." if snap["kalimat_final"] else "Terjemahan sedang disusun.")
    st.markdown(f'<div class="translation-panel"><div class="eyebrow">Hasil terjemahan</div>'
                f'<div class="translation">{kalimat}</div>'
                f'<div class="hint">{hint}</div></div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1, 1, 1])
    with c1:
        prediksi = snap["prediksi"].replace("_", " ") if snap["prediksi"] else "Menunggu..."
        status = f"{snap['confidence'] * 100:.0f}% yakin" if snap["prediksi"] else (
            snap["status"] or ("Tangan belum terlihat" if not snap["tangan_ada"]
                               else "Menganalisis isyarat"))
        st.markdown(f'<div class="result-card"><div class="eyebrow">Isyarat terdeteksi</div>'
                    f'<div class="value">{prediksi}</div><div class="sub">{status}</div></div>',
                    unsafe_allow_html=True)
    with c2:
        ejaan = snap["buffer_huruf"] or "-"
        glosa = " ".join(snap["glosa"]) if snap["glosa"] else "-"
        judul_kartu = "Ejaan & glosa"
        nilai_kartu = ejaan
        sub_kartu = glosa
        if snap["mode"] == "kata":
            judul_kartu = "Kata & glosa"
            nilai_kartu = snap["prediksi"] or (snap["glosa"][-1] if snap["glosa"] else "-")
            sub_kartu = glosa if glosa != "-" else "Tahan isyarat hingga terkonfirmasi"
        st.markdown(f'<div class="result-card"><div class="eyebrow">{judul_kartu}</div>'
                    f'<div class="value">{nilai_kartu}</div><div class="sub">{sub_kartu}</div></div>',
                    unsafe_allow_html=True)
    with c3:
        kandidat = " · ".join(f"{l} {p * 100:.0f}%" for l, p in snap["top3"]) if snap["top3"] else "Belum ada kandidat"
        st.markdown(f'<div class="result-card"><div class="eyebrow">Kandidat teratas</div>'
                    f'<div class="sub" style="margin-top:.7rem">{kandidat}</div></div>',
                    unsafe_allow_html=True)
    if snap["kalimat"]:
        st.progress(min(1.0, max(0.0, snap["confidence"])),
                   text=f"Kepercayaan prediksi saat ini: {snap['confidence'] * 100:.0f}%")
    for p in snap["peringatan"][-1:]:
        st.error(p)
    if snap["saran"]:
        st.info(f"Saran respon: {snap['saran']}")
    if snap["saran_koreksi"]:
        sk = snap["saran_koreksi"]
        if st.button(f"Ganti '{sk['asli']}' menjadi '{sk['saran']}'", key=f"kor_{kunci}"):
            PEN.terapkan_koreksi()
    if snap["riwayat"]:
        with st.expander("Riwayat kalimat"):
            for k in reversed(snap["riwayat"]):
                st.write("•", k)


def tabel_jejak(log: list[dict], n: int = 12):
    if not log:
        st.caption("Belum ada aturan yang menyala.")
        return
    df = pd.DataFrame([{"Aturan": j["aturan"], "Nama": j["nama"],
                        "Hasil": "; ".join(j["detail"]), "Alasan": j["penjelasan"]}
                       for j in log[-n:][::-1]])
    st.dataframe(df, hide_index=True, width="stretch")


def tombol_kontrol(kunci: str):
    b1, b2, b3, b4 = st.columns(4)
    if b1.button("Selesai", key=f"sel_{kunci}",
                 help="Akhiri kalimat dan susun hasil terjemahan."):
        PEN.selesaikan()
    if b2.button("Hapus", key=f"del_{kunci}",
                 help="Hapus huruf atau kata terakhir."):
        PEN.hapus_terakhir()
    if b3.button("Reset", key=f"rst_{kunci}",
                 help="Kosongkan hasil dan mulai dari awal."):
        PEN.reset(mode)
        st.session_state.terucap = ""
    if b4.button("Baca", key=f"tts_{kunci}",
                 help="Bacakan hasil terjemahan."):
        if PEN.wm["kalimat"]:
            ucapkan(PEN.wm["kalimat"])


tab_rt, tab_foto, tab_video, tab_kb, tab_eval, tab_info = st.tabs(
    ["Real-time", "Foto", "Video", "Basis Pengetahuan", "Evaluasi", "Tentang"])

with tab_rt:
    try:
        import av
        from streamlit_webrtc import WebRtcMode, webrtc_streamer
        ada_webrtc = True
    except ImportError:
        ada_webrtc = False

    if not ada_webrtc:
        st.warning("Paket `streamlit-webrtc` belum terpasang. Jalankan `pip install streamlit-webrtc`.")
    elif (mode == "alfabet" and not R["alfabet"]) or (mode == "kata" and not R["kata"]):
        st.warning(f"Model {mode} belum dilatih. Lihat README langkah 1–2.")
    else:
        mode_label = "Alfabet (ejaan huruf)" if mode == "alfabet" else "Kata (isyarat utuh)"
        st.markdown(f"""
        <div class="quick-start">
          <div class="quick-start-title">Mulai menerjemahkan · {mode_label}</div>
          <div class="quick-start-grid">
            <div class="quick-start-step"><strong>01 · Siapkan</strong>
              Tekan START dan izinkan akses kamera.</div>
            <div class="quick-start-step"><strong>02 · Isyaratkan</strong>
              Letakkan tangan di tengah frame dengan cahaya dari depan.</div>
            <div class="quick-start-step"><strong>03 · Konfirmasi</strong>
              Tahan sebentar, lalu lihat hasil di panel sebelah kanan.</div>
          </div>
        </div>
        """, unsafe_allow_html=True)
        if "det_rt" not in st.session_state:
            st.session_state.det_rt = DetektorTangan(mode="video")
        det_rt, pen = st.session_state.det_rt, PEN
        rt_lock = threading.Lock()
        rt_state = {"terakhir": 0.0, "raw": None, "snap": None}

        def callback(frame):
            img = frame.to_ndarray(format="bgr24")
            sekarang = time.monotonic()
            with rt_lock:
                if rt_state["raw"] is None or sekarang - rt_state["terakhir"] >= 0.1:
                    deteksi_img = img
                    if img.shape[1] > 480:
                        tinggi = int(img.shape[0] * 480 / img.shape[1])
                        deteksi_img = cv2.resize(img, (480, tinggi))
                    rt_state["raw"] = det_rt.deteksi(
                        deteksi_img, int(sekarang * 1000))
                    rt_state["snap"] = pen.proses(rt_state["raw"])
                    rt_state["terakhir"] = sekarang
                raw, snap = rt_state["raw"], rt_state["snap"]
            img = cv2.flip(gambar_kerangka(img, raw), 1)
            teks = (f"{snap['prediksi']} {snap['confidence'] * 100:.0f}%"
                    if snap["prediksi"] else "Menunggu validasi")
            cv2.rectangle(img, (0, 0), (img.shape[1], 36), (0, 0, 0), -1)
            cv2.putText(img, teks, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 120), 2)
            if snap["buffer_huruf"]:
                cv2.putText(img, snap["buffer_huruf"], (260, 26), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 200, 255), 2)
            return av.VideoFrame.from_ndarray(img, format="bgr24")

        metode = st.radio(
            "Metode kamera",
            ["Kamera lokal (OpenCV)", "WebRTC (browser)"],
            horizontal=True,
            help="Kamera lokal membuka webcam langsung dari komputer yang menjalankan aplikasi, "
                 "tanpa WebRTC. Pakai ini jika WebRTC macet di 'Connection is taking longer...'.")
        kiri, kanan = st.columns([1.25, 1], gap="large")

        if metode.startswith("Kamera lokal"):
            with kiri:
                st.markdown('<div class="workspace-title">Kamera langsung</div>',
                            unsafe_allow_html=True)
                idx_kamera = st.number_input(
                    "Indeks kamera", min_value=0, max_value=9, value=0, step=1,
                    help="0 = kamera bawaan. Coba 1 atau 2 jika kamera tidak muncul.")
                cs, cx = st.columns(2)
                if cs.button("START", key="loc_start", type="primary"):
                    st.session_state.kamera_lokal = True
                if cx.button("STOP", key="loc_stop"):
                    st.session_state.kamera_lokal = False
                slot_video = st.empty()
                st.markdown('<div class="camera-note"><strong>Petunjuk penggunaan</strong><br>'
                            'Tekan START, lalu posisikan tangan di tengah frame dengan '
                            'pencahayaan dari depan. Tekan STOP untuk menutup kamera.</div>',
                            unsafe_allow_html=True)
            with kanan:
                st.markdown('<div class="workspace-title">Hasil dan kontrol</div>',
                            unsafe_allow_html=True)
                st.markdown('<div class="control-row">', unsafe_allow_html=True)
                tombol_kontrol("rt")
                st.markdown('</div>', unsafe_allow_html=True)
                slot_panel = st.empty()

            def render_panel(snap, nomor):
                with slot_panel.container():
                    panel_hasil(snap, f"loc{nomor}")
                    if suara and snap["kalimat_final"] and snap["kalimat"] != st.session_state.terucap:
                        st.session_state.terucap = snap["kalimat"]
                        ucapkan(snap["kalimat"])
                    with st.expander("Jejak penalaran (aturan yang menyala)", expanded=True):
                        tabel_jejak(snap["log"], 8)

            if not st.session_state.get("kamera_lokal", False):
                slot_video.info("Tekan START untuk membuka kamera.")
                render_panel(PEN.snapshot(), 0)
            else:
                cap = cv2.VideoCapture(int(idx_kamera))
                if not cap.isOpened():
                    cap.release()
                    st.session_state.kamera_lokal = False
                    slot_video.error(
                        "Kamera tidak bisa dibuka. Tutup aplikasi lain yang memakai kamera, "
                        "atau coba indeks kamera lain (1, 2, ...). Di Linux, pastikan akun kamu "
                        "ada di grup 'video'.")
                    render_panel(PEN.snapshot(), 0)
                else:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    terakhir_panel = 0.0
                    nomor = 0
                    try:
                        while True:
                            ok, frame = cap.read()
                            if not ok:
                                slot_video.error("Gagal membaca frame dari kamera.")
                                st.session_state.kamera_lokal = False
                                break
                            sekarang = time.monotonic()
                            kecil = frame
                            if frame.shape[1] > 480:
                                tinggi = int(frame.shape[0] * 480 / frame.shape[1])
                                kecil = cv2.resize(frame, (480, tinggi))
                            raw = det_rt.deteksi(kecil, int(sekarang * 1000))
                            snap = pen.proses(raw)
                            tampil = cv2.flip(gambar_kerangka(frame, raw), 1)
                            teks = (f"{snap['prediksi']} {snap['confidence'] * 100:.0f}%"
                                    if snap["prediksi"] else "Menunggu validasi")
                            cv2.rectangle(tampil, (0, 0), (tampil.shape[1], 36), (0, 0, 0), -1)
                            cv2.putText(tampil, teks, (10, 26), cv2.FONT_HERSHEY_SIMPLEX,
                                        0.8, (0, 255, 120), 2)
                            if snap["buffer_huruf"]:
                                cv2.putText(tampil, snap["buffer_huruf"], (260, 26),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
                            slot_video.image(tampil[:, :, ::-1])
                            if sekarang - terakhir_panel >= 0.4:
                                nomor += 1
                                render_panel(snap, nomor)
                                terakhir_panel = sekarang
                    finally:
                        cap.release()
        else:
            with kiri:
                st.markdown('<div class="workspace-title">Kamera langsung</div>',
                            unsafe_allow_html=True)
                st.markdown('<div class="camera-shell">', unsafe_allow_html=True)
                ctx = webrtc_streamer(
                    key="bisindo-rt",
                    mode=WebRtcMode.SENDRECV,
                    video_frame_callback=callback,
                    async_processing=True,
                    media_stream_constraints={"video": True, "audio": False},
                    rtc_configuration=RTC_CONFIG,
                )
                st.markdown('</div>', unsafe_allow_html=True)
                st.markdown('<div class="camera-note"><strong>Petunjuk penggunaan</strong><br>'
                            'Pilih START, izinkan akses kamera, lalu posisikan tangan di tengah '
                            'frame dengan pencahayaan dari depan.</div>', unsafe_allow_html=True)
            with kanan:
                st.markdown('<div class="workspace-title">Hasil dan kontrol</div>',
                            unsafe_allow_html=True)
                st.markdown('<div class="control-row">', unsafe_allow_html=True)
                tombol_kontrol("rt")
                st.markdown('</div>', unsafe_allow_html=True)

                @st.fragment(run_every=0.4 if ctx.state.playing else None)
                def panel_live():
                    snap = PEN.snapshot()
                    panel_hasil(snap, "rt")
                    if suara and snap["kalimat_final"] and snap["kalimat"] != st.session_state.terucap:
                        st.session_state.terucap = snap["kalimat"]
                        ucapkan(snap["kalimat"])
                    with st.expander("Jejak penalaran (aturan yang menyala)", expanded=True):
                        tabel_jejak(snap["log"], 8)

                panel_live()

with tab_foto:
    st.subheader("Kenali huruf dari foto")
    yolo = model_yolo()
    mesin = st.radio("Mesin", ["MediaPipe + ML (utama)"] + (["YOLO"] if yolo else []), horizontal=True)
    sumber = st.radio("Sumber gambar", ["Kamera", "Unggah file"], horizontal=True)
    berkas = st.camera_input("Ambil foto") if sumber == "Kamera" else \
        st.file_uploader("Unggah gambar", type=["jpg", "jpeg", "png"])
    if berkas is not None:
        img = cv2.imdecode(np.frombuffer(berkas.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        c1, c2 = st.columns(2)
        if mesin == "YOLO":
            hasil = yolo.predict(img, conf=0.25, verbose=False)[0]
            c1.image(hasil.plot()[:, :, ::-1], caption="Deteksi YOLO")
            if len(hasil.boxes):
                rows = [{"Huruf": hasil.names[int(b.cls)], "Keyakinan": f"{float(b.conf) * 100:.1f}%"}
                        for b in hasil.boxes]
                c2.dataframe(pd.DataFrame(rows), hide_index=True)
            else:
                c2.warning("Tidak ada isyarat terdeteksi.")
        else:
            raw = detektor_foto().deteksi(img)
            c1.image(gambar_kerangka(img.copy(), raw)[:, :, ::-1], caption="Landmark tangan")
            if not ada_tangan(raw):
                c2.warning("Tangan tidak terdeteksi. Coba cahaya lebih terang / tangan lebih dekat.")
            elif not R["alfabet"]:
                c2.warning("Model alfabet belum dilatih.")
            else:
                label, conf, top3 = R["alfabet"].prediksi(fitur_frame(raw))
                c2.metric("Huruf", label, f"{conf * 100:.1f}% yakin")
                c2.dataframe(pd.DataFrame(top3, columns=["Huruf", "Peluang"]), hide_index=True)
                if conf < KB.parameter["ambang_huruf"]:
                    c2.info("Keyakinan di bawah ambang (aturan R02/R03): sistem akan menganggap ini ragu-ragu.")

with tab_video:
    st.subheader("Terjemahkan video rekaman")
    st.caption(f"Mode yang dipakai: **{mode}** (ubah di sidebar). Turunkan tangan sebentar di antara isyarat.")
    vid = st.file_uploader("Unggah video", type=["mp4", "mov", "avi", "webm"])
    if vid is not None and st.button("Proses video"):
        model_ok = R["alfabet"] if mode == "alfabet" else R["kata"]
        if not model_ok:
            st.error(f"Model {mode} belum dilatih.")
        else:
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
                f.write(vid.getvalue())
            cap = cv2.VideoCapture(f.name)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
            pen_v = Penerjemah(KB, R["alfabet"], R["kata"], mode=mode)
            bar = st.progress(0.0, "Memproses...")
            with DetektorTangan(mode="video") as det:
                i = 0
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    h, w = frame.shape[:2]
                    if w > 640:
                        frame = cv2.resize(frame, (640, int(h * 640 / w)))
                    pen_v.proses(det.deteksi(frame, int(i * 1000 / fps)), i / fps)
                    i += 1
                    if i % 10 == 0:
                        bar.progress(min(1.0, i / total), f"Frame {i}/{total}")
            cap.release()
            snap = pen_v.selesaikan(i / fps + 10)
            bar.empty()
            panel_hasil(snap, "vid")
            kal = " ".join(snap["riwayat"] + ([snap["kalimat"]] if snap["kalimat"] else []))
            if kal and suara:
                ucapkan(kal)
            with st.expander("Jejak penalaran", expanded=False):
                tabel_jejak(snap["log"], 40)

with tab_kb:
    st.subheader("Simulator inferensi (tanpa kamera)")
    st.caption("Ketik urutan glosa dipisah spasi. Huruf ejaan ditulis satu-satu. "
               "Mesin inferensi yang dipakai SAMA dengan mode kamera.")
    contoh = ["NAMA SAYA B U D I", "NAMA KAMU SIAPA", "SAYA MAKAN TIDAK", "TOLONG SAYA SAKIT",
              "KAMU MAU MINUM APA", "SELAMAT PAGI TEMAN", "H A L L O"]
    pilih = st.selectbox("Contoh", contoh)
    masukan = st.text_input("Urutan isyarat", pilih)
    if st.button("Jalankan inferensi"):
        try:
            snap, jejak = simulasi(masukan.upper().split(), KB)
            st.success(f"### {snap['kalimat']}")
            for p in snap["peringatan"][-1:]:
                st.error(p)
            if snap["saran"]:
                st.info(snap["saran"])
            if snap["saran_koreksi"]:
                st.info(f"Saran koreksi ejaan: {snap['saran_koreksi']['asli']} menjadi "
                        f"{snap['saran_koreksi']['saran']}")
            tabel_jejak(jejak, 100)
        except ValueError as e:
            st.error(str(e))

    st.divider()
    st.subheader("Frame isyarat (representasi pengetahuan)")
    tipe = st.radio("Tampilkan", ["kata", "huruf"], horizontal=True)
    st.dataframe(pd.DataFrame(KB.daftar(tipe)), hide_index=True, width="stretch")

    st.subheader("Aturan produksi (IF-THEN)")
    st.dataframe(pd.DataFrame([{
        "ID": r["id"], "Nama": r["nama"], "Prioritas": r["prioritas"],
        "JIKA": " DAN ".join(
            f"{k.get('slot', '') + ' dari ' + k['dari'] if 'slot' in k else k['fakta']} {k['op']} "
            f"{k.get('nilai_param', k.get('nilai_fakta', k.get('nilai', '')))}" for k in r["jika"]),
        "MAKA": ", ".join(a["aksi"] for a in r["maka"]), "Penjelasan": r["penjelasan"]}
        for r in KB.aturan]), hide_index=True, width="stretch")

    st.subheader("Aturan penyusunan kalimat")
    st.dataframe(pd.DataFrame([{"ID": r["id"], "Jenis": r["jenis"], "Nama": r["nama"],
                                "Pola": " ".join(r.get("pola", [r.get("syarat", "")])),
                                "Hasil": str(r.get("kalimat", r.get("teks", r.get("tanda", r.get("urutan_baru", ""))))),
                                "Asumsi?": "Ya" if r.get("asumsi") else "Tidak"}
                               for r in KB.aturan_kalimat]), hide_index=True, width="stretch")

with tab_eval:
    for tipe in ("alfabet", "kata"):
        p_json = config.REPORT_DIR / f"perbandingan_{tipe}.json"
        if not p_json.exists():
            st.caption(f"Belum ada laporan model {tipe}.")
            continue
        st.subheader(f"Model {tipe}")
        df = pd.DataFrame(json.loads(p_json.read_text())).T
        st.dataframe(df, width="stretch")
        png = config.REPORT_DIR / f"confusion_{tipe}.png"
        if png.exists():
            st.image(str(png), caption=f"Confusion matrix {tipe}")

with tab_info:
    st.markdown("""
### Cara kerja sistem
1. **Persepsi (Computer Vision):** MediaPipe mendeteksi 21 titik landmark per tangan.
2. **Pengenalan pola (Machine Learning):** landmark dinormalisasi lalu diklasifikasi
   (alfabet = 1 frame, kata = rangkaian 16 frame).
3. **Basis pengetahuan:** *frame* setiap isyarat (`kb/isyarat.json`) + aturan produksi
   (`kb/aturan.json`, `kb/aturan_kalimat.json`).
4. **Inferensi:** *forward chaining* dengan resolusi konflik berbasis prioritas
   mengubah prediksi menjadi huruf → kata → kalimat, lengkap dengan jejak penalaran.

### Etika & privasi
* Video kamera diproses di perangkat/server yang menjalankan aplikasi, **tidak disimpan**.
* Data latih rekaman sendiri hanya berupa koordinat landmark, bukan wajah.
* BISINDO berbeda antar daerah; sistem ini **alat bantu**, bukan pengganti juru bahasa isyarat.

SDG 4 (Pendidikan Berkualitas) & SDG 10 (Berkurangnya Kesenjangan).
""")