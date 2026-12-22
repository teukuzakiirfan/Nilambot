import base64
import html
import io
import os
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import streamlit as st
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
MODEL_PATH = os.path.join(BASE_DIR, "model_nilam_cnn.keras")
IMG_SIZE = (224, 224)

# Urutan harus sama dengan class_names di notebook (alfabet)
CLASS_NAMES = ["nilam budok", "nilam sehat"]
THRESHOLD = 0.60  # di bawah ini hasil dianggap kurang yakin

INFO = {
    "nilam budok": {
        "judul": "Terindikasi Penyakit Budok",
        "level": "error",
        "penyebab": (
            "Jamur <em>Synchytrium pogostemonis</em> (parasit obligat, tular tanah). "
            "Menyerang daun, tangkai daun, dan batang, terutama bagian pucuk. "
            "Dikenal juga sebagai penyakit <strong>karat palsu</strong> karena gejalanya "
            "mirip karat tetapi tidak berspora."
        ),
        "gejala": [
            "Bintik/bercak mirip karat pada daun, tangkai, dan batang",
            "Pucuk dan daun muda terganggu, pertumbuhan tanaman terhambat",
            "Pada serangan berat produksi terna dan minyak nilam turun",
        ],
        "penanggulangan": [
            (
                "Sanitasi",
                "pangkas atau cabut bagian/tanaman yang bergejala, lalu musnahkan (bakar/kubur), jangan dijadikan bahan setek.",
            ),
            (
                "Benih sehat",
                "gunakan setek dari tanaman yang bebas gejala agar penyakit tidak menyebar ke lahan lain.",
            ),
            (
                "Hayati/nabati",
                "agensia hayati (rizobakteri, Trichoderma) atau pestisida nabati (campuran minyak mimba dan serai wangi ±0,5%).",
            ),
            (
                "Kimia (hanya jika serangan berat)",
                "fungisida seperti benomil atau tembaga oksida sesuai dosis anjuran dan izin edar yang berlaku.",
            ),
            (
                "Budidaya",
                "perbaiki drainase dan jaga kebersihan lahan.",
            ),
        ],
        "langkah": [
            (
                "Segera (hari ini)",
                "Isolasi tanaman bergejala dan hentikan pengambilan setek dari tanaman tersebut.",
            ),
            (
                "Minggu ini",
                "Pangkas dan musnahkan bagian sakit, cek tanaman di sekitarnya, lalu terapkan pengendalian hayati/nabati.",
            ),
            (
                "Jangka panjang",
                "Pakai benih bersertifikat/sehat, pantau lahan rutin tiap minggu, dan jangan memindahkan tanah atau bibit dari lahan terinfeksi.",
            ),
        ],
    },
    "nilam sehat": {
        "judul": "Tanaman Nilam Sehat",
        "level": "success",
        "penyebab": "Tidak terdeteksi tanda penyakit budok pada foto ini.",
        "gejala": [
            "Daun hijau segar, tidak ada bercak atau bintik karat",
            "Tidak ada tanda gangguan pada daun maupun batang",
        ],
        "penanggulangan": [
            (
                "Pantau rutin",
                "periksa daun, pucuk, dan batang minimal seminggu sekali.",
            ),
            (
                "Sanitasi lahan",
                "bersihkan gulma dan sisa tanaman agar tidak jadi sumber penyakit.",
            ),
            (
                "Drainase baik",
                "hindari genangan air di sekitar akar.",
            ),
            (
                "Pemupukan berimbang",
                "agar tanaman tahan terhadap serangan penyakit.",
            ),
        ],
        "langkah": [
            (
                "Rutin",
                "Ulangi pengecekan berkala dan foto ulang jika muncul bercak atau daun mulai layu.",
            ),
            (
                "Pencegahan",
                "Gunakan setek dari tanaman sehat dan hindari membawa tanah/bibit dari lahan yang pernah terserang.",
            ),
        ],
    },
}

GEJALA_SARAN = {
    "Daun menguning": "Bisa karena kekurangan nitrogen atau infeksi virus (PogoPV). Cek pemupukan; bila disertai pola mosaik/keriting, curigai virus dan cabut tanaman.",
    "Bintik-bintik / bercak pada daun": "Periksa indikasi budok atau bercak daun. Cocokkan dengan diagnosis foto.",
    "Daun layu": "Cek akar dan batang serta kelembapan tanah, bedakan layu karena kurang air dengan layu penyakit.",
    "Layu mendadak padahal air cukup": "Indikasi kuat layu bakteri. Cabut dan musnahkan tanaman, sterilkan alat.",
    "Lubang pada daun": "Indikasi hama pemakan daun. Periksa keberadaan ulat pada permukaan bawah daun.",
    "Daun menggulung": "Indikasi ulat penggulung daun. Buang gulungan daun dan pantau populasi hama.",
    "Akar bengkak / berbenjol": "Indikasi nematoda bintil akar (Meloidogyne). Perbaiki pengolahan tanah dan tambahkan bahan organik.",
}

PAGES = [
    ("dashboard", "🏠  Dashboard"),
    ("diagnosis", "📷  Diagnosis Foto"),
    ("checklist", "📋  Checklist Lahan"),
    ("guide", "📖  Panduan Budok"),
]


st.set_page_config(
    page_title="NILAM-BOT — Diagnosis Kesehatan Nilam Aceh",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def img_to_data_uri(filename: str) -> str:
    path = os.path.join(ASSETS_DIR, filename)
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def pil_to_data_uri(img: Image.Image, max_size: int = 560) -> str:
    copy_img = img.copy().convert("RGB")
    copy_img.thumbnail((max_size, max_size))
    buf = io.BytesIO()
    copy_img.save(buf, format="JPEG", quality=82)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


@st.cache_resource(show_spinner=False)
def load_cnn_model():
    import tensorflow as tf  # noqa: PLC0415

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Berkas model_nilam_cnn.keras belum ditemukan di folder yang sama dengan app.py."
        )
    return tf.keras.models.load_model(MODEL_PATH)


def render_html(markup: str) -> None:
    """Render HTML cleanly without CommonMark code-block indentation issues."""
    cleaned = "\n".join(line.lstrip() for line in markup.splitlines())
    st.markdown(cleaned, unsafe_allow_html=True)


def init_state() -> None:
    st.session_state.setdefault("active_page", "dashboard")
    st.session_state.setdefault("last_diagnosis", None)
    st.session_state.setdefault("last_checklist", None)
    st.session_state.setdefault("history_logs", [])
    st.session_state.setdefault("sample_bytes", None)
    st.session_state.setdefault("sample_name", None)
    st.session_state.setdefault("last_scanned_key", None)


def inject_theme_css() -> None:
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp {
  font-family: 'Plus Jakarta Sans', ui-sans-serif, system-ui, sans-serif;
  color: #e6efec;
}

.stApp {
  background:
    radial-gradient(ellipse 900px 500px at 60% -10%, rgba(56, 130, 114, 0.16), transparent 70%),
    radial-gradient(ellipse 700px 450px at 10% 100%, rgba(135, 105, 79, 0.14), transparent 65%),
    linear-gradient(180deg, #10191c 0%, #0d1416 100%);
}

header[data-testid="stHeader"] {
  background: transparent;
}

.block-container {
  padding-top: 1.2rem !important;
  padding-bottom: 2.2rem !important;
  max-width: 1380px;
}

/* Weathered steel sidebar */
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #273235 0%, #1c2629 45%, #23211e 100%);
  border-right: 2px solid rgba(178, 135, 89, 0.36);
}
section[data-testid="stSidebar"] .block-container {
  padding-top: 0.9rem !important;
}

/* Sidebar nav buttons */
section[data-testid="stSidebar"] .stButton > button {
  width: 100%;
  justify-content: flex-start;
  text-align: left;
  border-radius: 10px;
  padding: 0.6rem 0.9rem;
  font-weight: 600;
  font-size: 0.88rem;
  border: 1px solid transparent;
  background: transparent;
  color: #a8bbb5;
  transition: all 0.18s ease;
}
section[data-testid="stSidebar"] .stButton > button:hover {
  background: rgba(255, 255, 255, 0.06);
  border-color: rgba(178, 135, 89, 0.3);
  color: #f0f5f3;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
  background: linear-gradient(90deg, #244a42 0%, #1b3532 60%, #172829 100%) !important;
  border: 1px solid rgba(94, 226, 165, 0.5) !important;
  color: #f2faf7 !important;
  box-shadow: inset 0 1px 0 rgba(94, 226, 165, 0.22);
}

/* Main primary & secondary buttons */
.stButton > button[kind="primary"] {
  background: #1e5c45 !important;
  border: 1px solid rgba(94, 226, 165, 0.55) !important;
  color: #ffffff !important;
  border-radius: 10px;
  font-weight: 700;
  padding: 0.55rem 1.2rem;
}
.stButton > button[kind="primary"]:hover {
  background: #257356 !important;
}
.stButton > button[kind="secondary"] {
  background: #282520 !important;
  border: 1px solid rgba(178, 135, 89, 0.5) !important;
  color: #f0e3cc !important;
  border-radius: 10px;
  font-weight: 600;
}
.stButton > button[kind="secondary"]:hover {
  background: #38332a !important;
}

/* File uploader */
[data-testid="stFileUploaderDropzone"] {
  background: rgba(13, 22, 24, 0.85) !important;
  border: 2px dashed rgba(94, 226, 165, 0.4) !important;
  border-radius: 14px !important;
}

/* Inputs & Selects */
[data-baseweb="select"] > div,
.stNumberInput input,
.stMultiSelect [data-baseweb="select"] > div {
  background: #0d1618 !important;
  border-color: rgba(127, 168, 159, 0.35) !important;
  color: #eef5f2 !important;
  border-radius: 10px !important;
}

/* Tabs */
button[data-baseweb="tab"] {
  color: #9eb4ae !important;
  font-weight: 700 !important;
  font-size: 0.82rem !important;
  border-radius: 8px 8px 0 0;
}
button[data-baseweb="tab"][aria-selected="true"] {
  color: #5ee2a5 !important;
  background: rgba(28, 75, 61, 0.45) !important;
}
[data-baseweb="tab-highlight"] {
  background-color: #5ee2a5 !important;
}

/* Progress bars */
[data-testid="stProgress"] div[role="progressbar"] > div {
  background: linear-gradient(90deg, #2ea872, #5ee2a5) !important;
}

/* Reusable weathered-steel riveted panel */
.nb-steel {
  position: relative;
  border-radius: 14px;
  padding: 6px;
  background: linear-gradient(155deg, rgba(66, 62, 57, 0.94) 0%, rgba(45, 51, 52, 0.96) 52%, rgba(58, 49, 42, 0.95) 100%);
  border: 1px solid rgba(178, 135, 89, 0.38);
  box-shadow: inset 0 1px 0 rgba(255, 232, 200, 0.18), 0 10px 26px rgba(0, 0, 0, 0.42);
  margin-bottom: 14px;
}
.nb-steel-inner {
  position: relative;
  border-radius: 9px;
  background: linear-gradient(160deg, rgba(24, 38, 41, 0.97) 0%, rgba(17, 27, 30, 0.99) 70%);
  border: 1px solid rgba(114, 152, 146, 0.25);
  overflow: hidden;
  padding: 18px;
}
.nb-rivet {
  position: absolute;
  width: 6px;
  height: 6px;
  border-radius: 9999px;
  background: radial-gradient(circle at 35% 35%, #c2af96 0%, #615244 62%, #2a2420 100%);
  box-shadow: 0 1px 2px rgba(0,0,0,0.7);
  z-index: 5;
}
.nb-r-tl { top: 8px; left: 8px; }
.nb-r-tr { top: 8px; right: 8px; }
.nb-r-bl { bottom: 8px; left: 8px; }
.nb-r-br { bottom: 8px; right: 8px; }

.nb-mono {
  font-family: 'JetBrains Mono', ui-monospace, monospace;
  font-variant-numeric: tabular-nums;
}

.nb-topbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 10px 18px;
  border-radius: 12px;
  margin-bottom: 14px;
  background: linear-gradient(90deg, rgba(118, 86, 56, 0.36) 0%, rgba(56, 61, 61, 0.95) 20%, rgba(44, 52, 53, 0.97) 50%, rgba(56, 61, 61, 0.95) 80%, rgba(118, 86, 56, 0.36) 100%);
  border: 1px solid rgba(178, 135, 89, 0.42);
  box-shadow: inset 0 1px 0 rgba(255, 232, 200, 0.16), 0 6px 18px rgba(0, 0, 0, 0.4);
}
.nb-status-pill {
  background: rgba(16, 28, 31, 0.92);
  border: 1px solid rgba(127, 168, 159, 0.32);
  border-radius: 8px;
  padding: 6px 14px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 11px;
  letter-spacing: 0.05em;
}
.nb-directive {
  text-align: center;
  margin: 0 auto 14px auto;
  width: fit-content;
  max-width: 100%;
  padding: 6px 20px;
  border-radius: 8px;
  border: 1px solid rgba(178, 135, 89, 0.48);
  background: rgba(35, 33, 27, 0.95);
  color: #f3bc59;
  font-family: 'JetBrains Mono', monospace;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.11em;
  text-transform: uppercase;
}

.nb-hero {
  position: relative;
  min-height: 250px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  padding: 26px !important;
}
.nb-hero-bg {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  object-fit: cover;
  object-position: right center;
  z-index: 0;
}
.nb-hero-scrim {
  position: absolute;
  inset: 0;
  background: linear-gradient(90deg, #0d191c 0%, rgba(15, 31, 34, 0.88) 46%, rgba(15, 31, 34, 0.22) 100%);
  z-index: 1;
}
.nb-hero-content {
  position: relative;
  z-index: 2;
  max-width: 560px;
}

.nb-kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 14px;
  margin-bottom: 14px;
}
@media (max-width: 1100px) {
  .nb-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 600px) {
  .nb-kpi-grid { grid-template-columns: 1fr; }
}

.nb-bar-track {
  height: 8px;
  width: 100%;
  border-radius: 9999px;
  background: #0d1618;
  overflow: hidden;
  border: 1px solid rgba(255,255,255,0.06);
}
.nb-bar-fill {
  height: 100%;
  border-radius: 9999px;
}

/* WALL-E inspired binocular optic bio-scanner animation */
@keyframes nbScanSweep {
  0%   { top: -18%; opacity: 0.25; }
  12%  { opacity: 1; }
  50%  { top: 96%; opacity: 1; }
  88%  { opacity: 1; }
  100% { top: -18%; opacity: 0.25; }
}
@keyframes nbBracketPulse {
  0%, 100% { transform: scale(1); opacity: 0.85; }
  50% { transform: scale(0.93); opacity: 1; }
}
@keyframes nbLensFocus {
  0%, 100% { transform: translateX(0px) scale(1); }
  25% { transform: translateX(-3px) scale(1.06); }
  65% { transform: translateX(3px) scale(0.97); }
}
@keyframes nbReticleSpin {
  0% { transform: rotate(0deg); }
  100% { transform: rotate(360deg); }
}
@keyframes nbBarFlow {
  0% { background-position: 0% 50%; }
  100% { background-position: 200% 50%; }
}

.nb-scan-stage {
  position: relative;
  width: 100%;
  height: 300px;
  border-radius: 12px;
  overflow: hidden;
  border: 2px solid rgba(94, 226, 165, 0.55);
  background: #071516;
  margin-bottom: 12px;
}
.nb-scan-img {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  object-fit: cover;
  filter: brightness(0.72) contrast(1.06);
}
.nb-scan-overlay {
  position: absolute;
  inset: 0;
  background-color: rgba(7, 21, 22, 0.45);
  background-image:
    linear-gradient(to right, rgba(94, 226, 165, 0.08) 1px, transparent 1px),
    linear-gradient(to bottom, rgba(94, 226, 165, 0.08) 1px, transparent 1px);
  background-size: 26px 26px;
}
.nb-scan-beam {
  position: absolute;
  left: 0;
  right: 0;
  height: 54px;
  background: linear-gradient(180deg, transparent 0%, rgba(94,226,165,0.22) 55%, rgba(94,226,165,0.75) 100%);
  border-bottom: 2.5px solid #7cffc1;
  box-shadow: 0 4px 20px rgba(94, 226, 165, 0.9), 0 0 28px rgba(82, 196, 227, 0.45);
  animation: nbScanSweep 2.2s ease-in-out infinite;
  z-index: 3;
}
.nb-scan-brackets {
  position: absolute;
  inset: 14px;
  animation: nbBracketPulse 1.5s ease-in-out infinite;
  z-index: 4;
}
.nb-brk {
  position: absolute;
  width: 24px;
  height: 24px;
  border-color: #f3bc59;
  border-style: solid;
}
.nb-brk-tl { top: 0; left: 0; border-width: 2.5px 0 0 2.5px; border-top-left-radius: 5px; }
.nb-brk-tr { top: 0; right: 0; border-width: 2.5px 2.5px 0 0; border-top-right-radius: 5px; }
.nb-brk-bl { bottom: 0; left: 0; border-width: 0 0 2.5px 2.5px; border-bottom-left-radius: 5px; }
.nb-brk-br { bottom: 0; right: 0; border-width: 0 2.5px 2.5px 0; border-bottom-right-radius: 5px; }

.nb-scan-center {
  position: relative;
  z-index: 5;
  height: 100%;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  text-align: center;
}
.nb-reticle-wrap {
  position: relative;
  width: 112px;
  height: 112px;
  display: flex;
  align-items: center;
  justify-content: center;
}
.nb-reticle-ring {
  position: absolute;
  inset: 0;
  animation: nbReticleSpin 9s linear infinite;
}
.nb-eyes-box {
  position: relative;
  padding: 7px 9px;
  border-radius: 16px;
  background: rgba(42, 35, 28, 0.94);
  border: 1px solid rgba(178, 135, 89, 0.85);
  box-shadow: 0 0 24px rgba(94, 226, 165, 0.35);
  animation: nbLensFocus 2.1s ease-in-out infinite;
}
.nb-scan-hud {
  margin-top: 10px;
  padding: 8px 14px;
  border-radius: 8px;
  background: rgba(12, 26, 28, 0.92);
  border: 1px solid rgba(94, 226, 165, 0.45);
  font-family: 'JetBrains Mono', monospace;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.06em;
  color: #5ee2a5;
  text-transform: uppercase;
}
.nb-scan-bar {
  margin-top: 6px;
  height: 6px;
  width: 170px;
  border-radius: 9999px;
  background: rgba(255,255,255,0.12);
  overflow: hidden;
}
.nb-scan-bar-inner {
  height: 100%;
  border-radius: 9999px;
  background: linear-gradient(90deg, #2ea872, #7cffc1, #52c4e3, #2ea872);
  background-size: 200% 100%;
  animation: nbBarFlow 1.6s linear infinite;
}
</style>
""",
        unsafe_allow_html=True,
    )


def panel_wrap(inner_html: str, extra_class: str = "") -> str:
    return (
        f'<div class="nb-steel">'
        f'<span class="nb-rivet nb-r-tl"></span><span class="nb-rivet nb-r-tr"></span>'
        f'<span class="nb-rivet nb-r-bl"></span><span class="nb-rivet nb-r-br"></span>'
        f'<div class="nb-steel-inner {extra_class}">{inner_html}</div>'
        f"</div>"
    )


def compute_ideal_pct() -> Optional[int]:
    chk = st.session_state.get("last_checklist")
    if not chk:
        return None
    assessed = [item for item in chk["items"] if item["status"] != "info"]
    if not assessed:
        return None
    ok_cnt = sum(1 for item in assessed if item["status"] == "ok")
    return round((ok_cnt / len(assessed)) * 100)


def render_sidebar() -> None:
    logo_uri = img_to_data_uri("logo.jpg")
    solar_uri = img_to_data_uri("solar_unit.jpg")
    total_scans = len(st.session_state["history_logs"])
    ideal_pct = compute_ideal_pct()
    display_pct = ideal_pct if ideal_pct is not None else 100
    meter_label = "KESESUAIAN LAHAN:" if ideal_pct is not None else "DAYA PEMINDAI:"
    meter_sub = (
        f"{total_scans} riwayat tersimpan"
        if total_scans > 0
        else "Siap memindai daun nilam"
    )

    with st.sidebar:
        render_html(
            f"""
<div style="display:flex;align-items:center;gap:12px;padding:12px;border-radius:12px;border:1px solid rgba(178,135,89,0.35);background:linear-gradient(135deg,#4d4239 0%,#2c3334 55%,#232b2d 100%);margin-bottom:16px;">
<img src="{logo_uri}" style="width:48px;height:48px;border-radius:9px;object-fit:cover;border:1px solid rgba(178,135,89,0.55);" />
<div style="min-width:0;">
<div style="font-size:18px;font-weight:800;letter-spacing:0.04em;color:#f0f4f1;line-height:1.15;">NILAM-BOT</div>
<div class="nb-mono" style="font-size:10px;color:#b7c8c2;text-transform:uppercase;letter-spacing:0.08em;">Monitoring Nilam Aceh</div>
</div>
</div>
"""
        )

        for key, label in PAGES:
            is_active = st.session_state["active_page"] == key
            if st.button(
                label,
                key=f"nav_{key}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state["active_page"] = key
                st.rerun()

        segs_html = ""
        for i in range(5):
            filled = display_pct >= (i + 1) * 20
            color = (
                "#f07b6c"
                if display_pct < 50
                else "#f3bc59"
                if display_pct < 80
                else "#5ee2a5"
            )
            bg = color if filled else "rgba(255,255,255,0.12)"
            segs_html += f'<div style="flex:1;height:11px;border-radius:2px;background:{bg};"></div>'

        render_html(
            f"""
<div style="margin-top:26px;position:relative;border-radius:12px;overflow:hidden;border:1px solid rgba(178,135,89,0.48);background:#1b2426;box-shadow:0 8px 20px rgba(0,0,0,0.4);">
<div style="position:relative;height:110px;width:100%;">
<img src="{solar_uri}" style="position:absolute;inset:0;width:100%;height:100%;object-fit:cover;opacity:0.78;" />
<div style="position:absolute;inset:0;background:linear-gradient(180deg,rgba(19,28,30,0.15) 0%,rgba(19,28,30,0.88) 72%,#131c1e 100%);"></div>
<div style="position:absolute;left:0;right:0;bottom:0;padding:10px 12px;">
<div class="nb-mono" style="font-size:10px;font-weight:700;color:#d9c8ae;letter-spacing:0.06em;">{meter_label}</div>
<div style="display:flex;align-items:center;gap:8px;margin-top:3px;">
<span class="nb-mono" style="font-size:19px;font-weight:700;color:#5ee2a5;">{display_pct}%</span>
<div style="flex:1;display:flex;gap:3px;padding:3px;border-radius:5px;border:1px solid rgba(94,226,165,0.4);background:rgba(13,22,24,0.92);">{segs_html}</div>
</div>
<div class="nb-mono" style="font-size:10px;color:#9eb4ae;margin-top:2px;">{meter_sub}</div>
</div>
</div>
</div>
<p style="margin-top:10px;font-size:10.5px;line-height:1.45;color:#829a94;">
Hasil bersifat indikatif. Untuk keputusan penanganan (terutama fungisida), konsultasikan dengan penyuluh pertanian atau BPTP setempat.
</p>
"""
        )


def render_topbar() -> None:
    op_uri = img_to_data_uri("operator.jpg")
    last_diag = st.session_state["last_diagnosis"]
    total_scans = len(st.session_state["history_logs"])
    today_str = datetime.now().strftime("%d %b %Y")

    if last_diag:
        lbl = last_diag["label"]
        cf = last_diag["confidence"] * 100
        if lbl == "nilam sehat":
            status_text = f"TANAMAN SEHAT ({cf:.1f}%)"
            status_color = "#5ee2a5"
        else:
            status_text = f"INDIKASI BUDOK ({cf:.1f}%)"
            status_color = "#f07b6c"
    else:
        status_text = "SIAP MENGANALISIS FOTO"
        status_color = "#5ee2a5"

    render_html(
        f"""
<div class="nb-topbar">
<div class="nb-status-pill">
<span style="color:#d9c8ae;font-weight:700;">STATUS SISTEM:</span>
<span style="color:{status_color};font-weight:700;margin-left:6px;">{status_text}</span>
<span style="color:#55706b;margin:0 8px;">•</span>
<span style="color:#a9bdb7;">RIWAYAT: {total_scans} CATATAN</span>
</div>
<div style="display:flex;align-items:center;gap:10px;">
<img src="{op_uri}" style="width:38px;height:38px;border-radius:9999px;object-fit:cover;border:2px solid rgba(178,135,89,0.6);" />
<div class="nb-mono" style="text-align:right;">
<div style="font-size:11px;font-weight:700;color:#f0f4f1;">UNIT: NILAM-ACEH</div>
<div style="font-size:10px;color:#a9bdb7;">{today_str}</div>
</div>
</div>
</div>
"""
    )


def render_dashboard() -> None:
    hero_uri = img_to_data_uri("hero_banner.jpg")
    healthy_uri = img_to_data_uri("healthy_leaf.jpg")
    budok_uri = img_to_data_uri("budok_leaf.jpg")

    last_diag = st.session_state["last_diagnosis"]
    last_chk = st.session_state["last_checklist"]
    logs = st.session_state["history_logs"]

    is_budok = bool(last_diag and last_diag["label"] == "nilam budok")
    if last_diag:
        diag_line = f'{last_diag["confidence"]*100:.1f}% ({"Indikasi Budok" if is_budok else "Nilam Sehat"})'
        diag_color = "#f07b6c" if is_budok else "#5ee2a5"
        leaf_desc = (
            "Terdeteksi ciri karat palsu (Synchytrium pogostemonis)"
            if is_budok
            else "Daun hijau segar tanpa bercak karat"
        )
        badge_text = "ARAHAN: TANGANI BUDOK" if is_budok else "KONDISI: HIJAU SEHAT"
        badge_style = (
            "border:1px solid rgba(240,123,108,0.6);background:rgba(58,31,28,0.88);color:#ffaea4;"
            if is_budok
            else "border:1px solid rgba(94,226,165,0.55);background:rgba(18,51,40,0.88);color:#5ee2a5;"
        )
    else:
        diag_line = "Belum ada foto dianalisis"
        diag_color = "#8ad8ec"
        leaf_desc = "Unggah foto daun atau pucuk untuk klasifikasi sehat / budok"
        badge_text = "STATUS: SIAP PINDAI"
        badge_style = "border:1px solid rgba(82,196,227,0.5);background:rgba(18,43,51,0.88);color:#87e0f7;"

    if last_chk:
        chk_text = last_chk["overall_text"].replace("Status keseluruhan: ", "")
        chk_color = (
            "#f07b6c"
            if last_chk["overall_level"] == "bad"
            else "#f3bc59"
            if last_chk["overall_level"] == "warn"
            else "#5ee2a5"
        )
        ph_val = last_chk["input"]["ph"]
        lembap_raw = last_chk["input"]["lembap"]
        lembap_short = (
            "Lembap (Ideal)"
            if lembap_raw.startswith("Lembap")
            else "Kering"
            if lembap_raw.startswith("Kering")
            else "Tergenang"
        )
        naungan_val = last_chk["input"]["naungan"]
        fase_lbl = last_chk["input"]["fase"]
        pa_val = last_chk["input"]["pa"]
        gejala_cnt = len(last_chk["input"]["gejala"])
    else:
        chk_text = "Belum dievaluasi"
        chk_color = "#8ad8ec"
        ph_val = 6.0
        lembap_short = "Belum dicek"
        naungan_val = 40
        fase_lbl = "Fase awal tanam"
        pa_val = 0.0
        gejala_cnt = 0

    render_html('<div class="nb-directive">ARAHAN: LINDUNGI TANAMAN · MONITORING KESEHATAN NILAM ACEH</div>')

    # Hero Banner
    hero_inner = f"""
<img class="nb-hero-bg" src="{hero_uri}" alt="Nilam Aceh" />
<div class="nb-hero-scrim"></div>
<div class="nb-hero-content">
<h1 style="margin:0;font-size:28px;font-weight:800;letter-spacing:-0.02em;color:#f4f8f6;">Pogostemon cablin (Nilam Aceh)</h1>
<div style="margin-top:16px;">
<div style="font-size:12px;color:#b5c9c3;">Hasil Diagnosis Foto:</div>
<div class="nb-mono" style="font-size:19px;font-weight:700;color:{diag_color};">{diag_line}</div>
</div>
<div style="margin-top:10px;">
<div style="font-size:12px;color:#b5c9c3;">Kondisi Daun / Penyebab:</div>
<div style="font-size:14px;font-weight:600;color:#e8f1ee;">{leaf_desc}</div>
</div>
<div style="margin-top:10px;">
<div style="font-size:12px;color:#b5c9c3;">Status Checklist Lahan:</div>
<div class="nb-mono" style="font-size:13.5px;font-weight:700;color:{chk_color};">{html.escape(chk_text)}</div>
</div>
</div>
<div style="position:relative;z-index:2;display:flex;justify-content:flex-end;margin-top:18px;">
<span class="nb-mono" style="border-radius:6px;padding:5px 12px;font-size:11px;font-weight:700;letter-spacing:0.06em;{badge_style}">{badge_text}</span>
</div>
"""
    render_html(panel_wrap(hero_inner, "nb-hero"))

    # Quick Hero Action Buttons
    c_act1, c_act2, _ = st.columns([1.2, 1.2, 3.6])
    with c_act1:
        if st.button("📷 Diagnosis Foto", type="primary", use_container_width=True, key="hero_go_diag"):
            st.session_state["active_page"] = "diagnosis"
            st.rerun()
    with c_act2:
        if st.button("📋 Checklist Lahan", type="secondary", use_container_width=True, key="hero_go_chk"):
            st.session_state["active_page"] = "checklist"
            st.rerun()

    # 4 KPI Cards
    ph_ideal = 5.5 <= ph_val <= 6.5
    ph_prog = max(0.0, min(1.0, (ph_val - 3.0) / 6.0))
    circ = 2 * 3.14159 * 32
    dash = circ * (1 - ph_prog)
    ph_color = "#5ee2a5" if ph_ideal else "#f3bc59"

    if last_diag:
        card2_body = f"""
<div style="display:flex;align-items:center;gap:12px;margin-top:12px;">
<img src="{last_diag['preview']}" style="width:62px;height:62px;border-radius:8px;object-fit:cover;border:1px solid rgba(94,226,165,0.4);" />
<div style="min-width:0;">
<div class="nb-mono" style="font-size:20px;font-weight:700;color:{diag_color};line-height:1.1;">{last_diag['confidence']*100:.1f}%</div>
<div style="font-size:12px;font-weight:700;color:#e6efec;margin-top:2px;">{html.escape(last_diag['label'])}</div>
<div class="nb-mono" style="font-size:10px;color:#8ca39d;">{html.escape(last_diag['time'])} WIB</div>
</div>
</div>
"""
    else:
        card2_body = """
<div style="margin-top:14px;">
<div style="font-size:14px;font-weight:700;color:#c6d6d1;">Belum ada pemindaian</div>
<div style="font-size:12px;color:#8ca39d;margin-top:4px;line-height:1.4;">Uji foto daun nilam untuk memantau risiko penyakit budok.</div>
</div>
"""

    naungan_status = (
        ("Sesuai" if 30 <= naungan_val <= 50 else "Sesuaikan")
        if fase_lbl == "Fase awal tanam"
        else "Info"
    )
    pa_label = f"{pa_val:.1f}%" if pa_val > 0 else "Opsional"
    pa_color = "#8ca39d" if pa_val == 0 else ("#5ee2a5" if pa_val >= 30 else "#f07b6c")
    pa_width = min(100, (pa_val / 45.0) * 100)
    gej_label = f"{gejala_cnt} gejala" if last_chk else "Belum dicek"
    gej_color = "#5ee2a5" if gejala_cnt == 0 else "#f3bc59"
    gej_width = max(12, min(100, (gejala_cnt / 7.0) * 100)) if last_chk else 0
    log_width = min(100, (len(logs) / 10.0) * 100)

    kpi_html = f"""
<div class="nb-kpi-grid" style="margin-top:10px;">
{panel_wrap(f'''
<div style="display:flex;justify-content:space-between;align-items:center;">
<span class="nb-mono" style="font-size:11px;font-weight:700;color:#cfdcd8;text-transform:uppercase;">pH & Kelembapan</span>
<span class="nb-mono" style="font-size:10px;color:#7f9690;">5,5–6,5</span>
</div>
<div style="display:flex;align-items:center;gap:14px;margin-top:10px;">
<div style="position:relative;width:78px;height:78px;flex-shrink:0;">
<svg viewBox="0 0 80 80" style="width:100%;height:100%;transform:rotate(-90deg);">
<circle cx="40" cy="40" r="32" fill="none" stroke="rgba(148,176,170,0.18)" stroke-width="7"></circle>
<circle cx="40" cy="40" r="32" fill="none" stroke="{ph_color}" stroke-width="7" stroke-dasharray="{circ:.1f}" stroke-dashoffset="{dash:.1f}" stroke-linecap="round"></circle>
</svg>
<div style="position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;">
<span class="nb-mono" style="font-size:17px;font-weight:700;color:#f0f5f3;">{ph_val:.1f}</span>
<span class="nb-mono" style="font-size:9px;color:#8ca39d;">pH</span>
</div>
</div>
<div>
<div style="font-size:14px;font-weight:800;color:{ph_color};">{'Ideal' if ph_ideal else 'Perlu cek'}</div>
<div style="font-size:12px;color:#9eb4ae;margin-top:2px;">{lembap_short}</div>
</div>
</div>
''')}
{panel_wrap(f'''
<div style="display:flex;justify-content:space-between;align-items:center;">
<span class="nb-mono" style="font-size:11px;font-weight:700;color:#cfdcd8;text-transform:uppercase;">Diagnosis Terakhir</span>
<span class="nb-mono" style="font-size:10px;color:#5ee2a5;">CNN</span>
</div>
{card2_body}
''')}
{panel_wrap(f'''
<div style="display:flex;justify-content:space-between;align-items:center;">
<span class="nb-mono" style="font-size:11px;font-weight:700;color:#cfdcd8;text-transform:uppercase;">Naungan Lahan</span>
<span class="nb-mono" style="font-size:10px;color:#7f9690;">30–50%</span>
</div>
<div style="display:flex;align-items:baseline;gap:8px;margin-top:14px;">
<span class="nb-mono" style="font-size:24px;font-weight:700;color:#f3bc59;">{naungan_val}%</span>
<span class="nb-mono" style="font-size:11px;color:#9eb4ae;">{naungan_status}</span>
</div>
<div style="position:relative;height:12px;border-radius:9999px;background:#0d1618;border:1px solid rgba(255,255,255,0.1);margin-top:12px;overflow:hidden;">
<div style="position:absolute;top:0;bottom:0;left:30%;width:20%;background:rgba(94,226,165,0.25);border-left:1px solid rgba(94,226,165,0.6);border-right:1px solid rgba(94,226,165,0.6);"></div>
<div style="position:absolute;top:0;bottom:0;left:{naungan_val}%;width:6px;margin-left:-3px;border-radius:9999px;background:#f3bc59;"></div>
</div>
<div class="nb-mono" style="display:flex;justify-content:space-between;font-size:10px;color:#8ca39d;margin-top:6px;">
<span>0%</span><span>{html.escape(fase_lbl)}</span><span>100%</span>
</div>
''')}
{panel_wrap(f'''
<div style="display:flex;justify-content:space-between;align-items:center;">
<span class="nb-mono" style="font-size:11px;font-weight:700;color:#cfdcd8;text-transform:uppercase;">Kondisi & Kadar PA</span>
<span class="nb-mono" style="font-size:10px;color:#7f9690;">≥30%</span>
</div>
<div style="margin-top:10px;display:flex;flex-direction:column;gap:8px;">
<div>
<div class="nb-mono" style="display:flex;justify-content:space-between;font-size:11px;margin-bottom:3px;"><span style="color:#b8cac4;">Kadar PA Minyak</span><span style="font-weight:700;color:{pa_color};">{pa_label}</span></div>
<div class="nb-bar-track"><div class="nb-bar-fill" style="width:{pa_width:.0f}%;background:#5ee2a5;"></div></div>
</div>
<div>
<div class="nb-mono" style="display:flex;justify-content:space-between;font-size:11px;margin-bottom:3px;"><span style="color:#b8cac4;">Gejala Terlapor</span><span style="font-weight:700;color:{gej_color};">{gej_label}</span></div>
<div class="nb-bar-track"><div class="nb-bar-fill" style="width:{gej_width:.0f}%;background:{gej_color};"></div></div>
</div>
<div>
<div class="nb-mono" style="display:flex;justify-content:space-between;font-size:11px;margin-bottom:3px;"><span style="color:#b8cac4;">Total Catatan</span><span style="font-weight:700;color:#8ad8ec;">{len(logs)} log</span></div>
<div class="nb-bar-track"><div class="nb-bar-fill" style="width:{log_width:.0f}%;background:#52c4e3;"></div></div>
</div>
</div>
''')}
</div>
"""
    render_html(kpi_html)

    # Bottom 2-column panels
    col_l, col_r = st.columns(2)
    with col_l:
        if not logs:
            logs_body = """
<div style="padding:36px 12px;text-align:center;">
<div style="font-size:14px;font-weight:700;color:#c0d1cc;">Belum ada aktivitas tersimpan</div>
<div style="font-size:12px;color:#88a09a;margin-top:4px;">Setiap hasil diagnosis foto dan evaluasi checklist lahan akan tercatat di sini.</div>
</div>
"""
        else:
            items_html = []
            for entry in logs[:8]:
                dot_c = (
                    "#f07b6c"
                    if entry["level"] == "bad"
                    else "#f3bc59"
                    if entry["level"] == "warn"
                    else "#5ee2a5"
                )
                items_html.append(
                    f"""
<div style="display:flex;align-items:flex-start;gap:10px;padding:9px 11px;border-radius:8px;border:1px solid rgba(255,255,255,0.06);background:rgba(15,25,28,0.85);margin-bottom:7px;">
<span style="width:8px;height:8px;border-radius:9999px;background:{dot_c};margin-top:5px;flex-shrink:0;"></span>
<div style="flex:1;min-width:0;">
<div style="display:flex;justify-content:space-between;gap:8px;font-size:12px;font-weight:700;color:#e6efec;">
<span>{html.escape(entry['summary'])}</span>
<span class="nb-mono" style="font-size:10px;color:#7f9690;flex-shrink:0;">{html.escape(entry['time'])}</span>
</div>
<div style="font-size:11px;color:#9eb4ae;margin-top:2px;">{html.escape(entry['detail'])}</div>
</div>
</div>
"""
                )
            logs_body = "".join(items_html)

        render_html(
            panel_wrap(
                f"""
<div class="nb-mono" style="font-size:12px;font-weight:700;text-transform:uppercase;color:#dfe9e6;padding-bottom:10px;margin-bottom:10px;border-bottom:1px solid rgba(255,255,255,0.1);">Riwayat Diagnosis & Monitoring</div>
{logs_body}
"""
            )
        )
        if logs and st.button("Hapus Riwayat Sesi", key="clear_logs", type="secondary"):
            st.session_state["history_logs"] = []
            st.session_state["last_diagnosis"] = None
            st.session_state["last_checklist"] = None
            st.rerun()

    with col_r:
        render_html(
            panel_wrap(
                f"""
<div class="nb-mono" style="font-size:12px;font-weight:700;text-transform:uppercase;color:#dfe9e6;padding-bottom:10px;margin-bottom:12px;border-bottom:1px solid rgba(255,255,255,0.1);">Referensi Visual Nilam Aceh</div>
<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">
<div style="border-radius:10px;overflow:hidden;border:1px solid rgba(94,226,165,0.35);background:#0d1618;">
<div style="position:relative;height:120px;">
<img src="{healthy_uri}" style="width:100%;height:100%;object-fit:cover;" />
<div style="position:absolute;inset:0;background:linear-gradient(180deg,transparent 40%,#0d1618 100%);"></div>
<span class="nb-mono" style="position:absolute;bottom:7px;left:8px;font-size:10px;font-weight:700;color:#5ee2a5;background:rgba(16,45,35,0.92);padding:2px 7px;border-radius:4px;">NILAM SEHAT</span>
</div>
<div style="padding:9px;font-size:11px;color:#b9ccc6;line-height:1.4;">Daun hijau segar tanpa bercak atau bintik karat pada permukaan dan pucuk.</div>
</div>
<div style="border-radius:10px;overflow:hidden;border:1px solid rgba(240,123,108,0.35);background:#0d1618;">
<div style="position:relative;height:120px;">
<img src="{budok_uri}" style="width:100%;height:100%;object-fit:cover;" />
<div style="position:absolute;inset:0;background:linear-gradient(180deg,transparent 40%,#0d1618 100%);"></div>
<span class="nb-mono" style="position:absolute;bottom:7px;left:8px;font-size:10px;font-weight:700;color:#ffb1a7;background:rgba(51,24,21,0.92);padding:2px 7px;border-radius:4px;">PENYAKIT BUDOK</span>
</div>
<div style="padding:9px;font-size:11px;color:#b9ccc6;line-height:1.4;">Bintik mirip karat pada daun/tangkai akibat jamur <em>Synchytrium pogostemonis</em>.</div>
</div>
</div>
"""
            )
        )
        if st.button("📖 Buka Panduan Lengkap", key="dash_go_guide", type="secondary"):
            st.session_state["active_page"] = "guide"
            st.rerun()


def render_robot_scanner(preview_uri: str, status_text: str, progress_pct: int) -> str:
    return f"""
<div class="nb-scan-stage">
<img class="nb-scan-img" src="{preview_uri}" />
<div class="nb-scan-overlay"></div>
<div class="nb-scan-beam"></div>
<div class="nb-scan-brackets">
<span class="nb-brk nb-brk-tl"></span><span class="nb-brk nb-brk-tr"></span>
<span class="nb-brk nb-brk-bl"></span><span class="nb-brk nb-brk-br"></span>
</div>
<div class="nb-scan-center">
<div class="nb-reticle-wrap">
<svg class="nb-reticle-ring" viewBox="0 0 120 120">
<circle cx="60" cy="60" r="54" fill="none" stroke="rgba(94,226,165,0.5)" stroke-width="1.5" stroke-dasharray="10 7"></circle>
<circle cx="60" cy="60" r="46" fill="none" stroke="rgba(243,188,89,0.4)" stroke-width="1" stroke-dasharray="4 8"></circle>
</svg>
<div class="nb-eyes-box">
<svg viewBox="0 0 88 42" style="width:74px;height:36px;display:block;">
<rect x="34" y="16" width="20" height="10" rx="3" fill="#594737" stroke="#d9a85b" stroke-width="1.5"></rect>
<rect x="4" y="5" width="34" height="32" rx="13" fill="#172427" stroke="#d9a85b" stroke-width="2.5"></rect>
<rect x="50" y="5" width="34" height="32" rx="13" fill="#172427" stroke="#d9a85b" stroke-width="2.5"></rect>
<circle cx="21" cy="21" r="10.5" fill="#0d2a26" stroke="#5ee2a5" stroke-width="2"></circle>
<circle cx="21" cy="21" r="5" fill="#5ee2a5"></circle>
<circle cx="18" cy="17.5" r="2.1" fill="#e6fff2"></circle>
<circle cx="67" cy="21" r="10.5" fill="#0d2a26" stroke="#5ee2a5" stroke-width="2"></circle>
<circle cx="67" cy="21" r="5" fill="#5ee2a5"></circle>
<circle cx="64" cy="17.5" r="2.1" fill="#e6fff2"></circle>
</svg>
</div>
</div>
<div class="nb-scan-hud">
<div>{html.escape(status_text)} · {progress_pct}%</div>
<div class="nb-scan-bar"><div class="nb-scan-bar-inner" style="width:{progress_pct}%;"></div></div>
</div>
</div>
</div>
"""


def render_diagnosis() -> None:
    render_html(
        panel_wrap(
            """
<h1 style="margin:0;font-size:22px;font-weight:800;color:#f2f7f5;">Diagnosis Foto Tanaman Nilam</h1>
<p style="margin:6px 0 0 0;font-size:13.5px;color:#a6bbb5;">
Klasifikasi citra daun atau batang nilam Aceh ke kelas <strong style="color:#5ee2a5;">nilam sehat</strong> atau <strong style="color:#f07b6c;">nilam budok</strong> menggunakan model CNN (<code>model_nilam_cnn.keras</code>).
</p>
"""
        )
    )

    col_left, col_right = st.columns([5, 7], gap="large")

    with col_left:
        uploaded = st.file_uploader(
            "Upload atau ambil foto tanaman/daun nilam",
            type=["jpg", "jpeg", "png", "webp"],
        )

        st.markdown(
            "<div class='nb-mono' style='font-size:10px;color:#9eb4ae;margin:8px 0 6px 0;text-transform:uppercase;'>Atau uji dengan contoh foto:</div>",
            unsafe_allow_html=True,
        )
        sb1, sb2 = st.columns(2)
        with sb1:
            if st.button("🌿 Contoh Sehat", use_container_width=True, key="btn_sample_sehat"):
                p = os.path.join(ASSETS_DIR, "healthy_leaf.jpg")
                if os.path.exists(p):
                    with open(p, "rb") as f:
                        st.session_state["sample_bytes"] = f.read()
                        st.session_state["sample_name"] = "contoh_nilam_sehat.jpg"
        with sb2:
            if st.button("🍂 Contoh Budok", use_container_width=True, key="btn_sample_budok"):
                p = os.path.join(ASSETS_DIR, "budok_leaf.jpg")
                if os.path.exists(p):
                    with open(p, "rb") as f:
                        st.session_state["sample_bytes"] = f.read()
                        st.session_state["sample_name"] = "contoh_nilam_budok.jpg"

        st.info(
            "**Tips foto:** ambil dekat, cahaya cukup, fokus pada daun atau batang yang bergejala."
        )

    img_bytes: Optional[bytes] = None
    file_name = ""
    if uploaded is not None:
        img_bytes = uploaded.getvalue()
        file_name = uploaded.name
        st.session_state["sample_bytes"] = None
        st.session_state["sample_name"] = None
    elif st.session_state["sample_bytes"] is not None:
        img_bytes = st.session_state["sample_bytes"]
        file_name = st.session_state["sample_name"] or "contoh.jpg"

    with col_right:
        if img_bytes is None:
            render_html(
                panel_wrap(
                    """
<div style="padding:52px 24px;text-align:center;">
<div style="font-size:36px;">🔬</div>
<div style="font-size:16px;font-weight:700;color:#e6efec;margin-top:8px;">Menunggu Foto Tanaman Nilam</div>
<div style="font-size:12.5px;color:#9eb4ae;margin-top:6px;">Unggah foto daun atau pucuk nilam di panel kiri untuk memulai pemindaian optik.</div>
</div>
"""
                )
            )
            return

        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        preview_uri = pil_to_data_uri(img)
        scan_key = f"{file_name}:{len(img_bytes)}"

        # Trigger WALL-E binocular scan animation once per newly chosen image
        if st.session_state["last_scanned_key"] != scan_key:
            scanner_box = st.empty()
            steps = [
                ("Mengkalibrasi lensa optik...", 25),
                ("Memindai tekstur permukaan daun...", 55),
                ("Memeriksa pola bercak budok...", 82),
            ]
            for text_step, pct in steps:
                scanner_box.markdown(
                    "\n".join(
                        l.lstrip()
                        for l in render_robot_scanner(preview_uri, text_step, pct).splitlines()
                    ),
                    unsafe_allow_html=True,
                )
                time.sleep(0.55)

            try:
                model = load_cnn_model()
                arr = np.expand_dims(
                    np.array(img.resize(IMG_SIZE), dtype="float32"), 0
                )
                probs = model.predict(arr, verbose=0)[0]
                scanner_box.markdown(
                    "\n".join(
                        l.lstrip()
                        for l in render_robot_scanner(
                            preview_uri, "Menyusun hasil diagnosis...", 100
                        ).splitlines()
                    ),
                    unsafe_allow_html=True,
                )
                time.sleep(0.35)
                scanner_box.empty()
            except Exception as exc:
                scanner_box.empty()
                st.error(
                    f"Gagal memuat atau menjalankan model CNN: {exc}"
                )
                st.info(
                    "Pastikan berkas **model_nilam_cnn.keras** berada di folder yang sama dengan **app.py**."
                )
                return

            idx = int(np.argmax(probs))
            label = CLASS_NAMES[idx]
            conf = float(probs[idx])
            now_time = datetime.now().strftime("%H:%M")

            result_obj = {
                "label": label,
                "confidence": conf,
                "probs": [float(p) for p in probs],
                "file_name": file_name,
                "preview": preview_uri,
                "time": now_time,
            }
            st.session_state["last_diagnosis"] = result_obj
            st.session_state["last_scanned_key"] = scan_key
            st.session_state["history_logs"].insert(
                0,
                {
                    "summary": (
                        f"Diagnosis: Indikasi Budok ({conf*100:.1f}%)"
                        if label == "nilam budok"
                        else f"Diagnosis: Nilam Sehat ({conf*100:.1f}%)"
                    ),
                    "detail": f"Berkas: {file_name}",
                    "level": "bad" if label == "nilam budok" else "ok",
                    "time": now_time,
                },
            )
            st.session_state["history_logs"] = st.session_state["history_logs"][:30]

        res = st.session_state["last_diagnosis"]
        if not res:
            return

        label = res["label"]
        conf = res["confidence"]
        probs = res["probs"]
        info = INFO[label]
        is_budok = label == "nilam budok"

        with col_left:
            st.image(img, caption=f"Gambar yang dianalisis: {file_name}", use_container_width=True)

        if conf < THRESHOLD:
            st.warning(
                f"Model kurang yakin ({conf * 100:.1f}%). Coba foto ulang dengan pencahayaan lebih baik "
                "dan fokus pada daun/batang. Perkiraan sementara di bawah ini."
            )

        verdict_bg = (
            "border:1px solid rgba(240,123,108,0.58);background:linear-gradient(90deg,#3a1d19,#261614);color:#ffd0c9;"
            if is_budok
            else "border:1px solid rgba(94,226,165,0.55);background:linear-gradient(90deg,#13382b,#11241f);color:#c9fae2;"
        )
        render_html(
            f"""
<div style="border-radius:12px;padding:15px 18px;margin-bottom:12px;{verdict_bg}">
<div style="font-size:18px;font-weight:800;">{html.escape(info['judul'])}</div>
<div class="nb-mono" style="font-size:12px;margin-top:3px;color:#d6e4e0;">Tingkat keyakinan: <strong>{conf*100:.1f}%</strong></div>
</div>
"""
        )

        st.markdown("**Probabilitas tiap kelas**")
        for name, p in zip(CLASS_NAMES, probs):
            color = "#f07b6c" if "budok" in name else "#5ee2a5"
            render_html(
                f'<div style="font-size:13px;margin:8px 0 4px 0;">{name}: {p * 100:.1f}%</div>'
                f'<div class="nb-bar-track"><div class="nb-bar-fill" style="width:{p * 100:.1f}%;background:{color};"></div></div>'
            )

        tab1, tab2, tab3 = st.tabs(
            ["🔍 Diagnosis", "🛠️ Penanggulangan", "✅ Langkah yang disarankan"]
        )
        with tab1:
            st.markdown("**Penyebab**")
            st.markdown(info["penyebab"], unsafe_allow_html=True)
            st.markdown("**Ciri-ciri / gejala**")
            for g in info["gejala"]:
                st.markdown(f"- {g}")

        with tab2:
            for lbl_p, detail_p in info["penanggulangan"]:
                st.markdown(f"- **{lbl_p}:** {detail_p}")

        with tab3:
            for waktu, isi in info["langkah"]:
                st.markdown(f"**{waktu}**")
                st.markdown(f"> {isi}")

        st.caption(
            "Hasil bersifat indikatif dan tidak menggantikan pemeriksaan langsung oleh ahli atau penyuluh pertanian/BPTP setempat."
        )


def render_checklist() -> None:
    render_html(
        panel_wrap(
            """
<h1 style="margin:0;font-size:22px;font-weight:800;color:#f2f7f5;">Checklist Monitoring Budidaya Nilam</h1>
<p style="margin:6px 0 0 0;font-size:13.5px;color:#a6bbb5;">
Isi kondisi lapangan, sistem menilai apakah sudah ideal atau perlu perbaikan.
</p>
"""
        )
    )

    c1, c2 = st.columns(2)
    with c1:
        fase = st.selectbox(
            "Fase tanaman",
            ["Fase awal tanam", "Fase pertumbuhan / dewasa"],
        )
        ph = st.number_input(
            "pH tanah", min_value=3.0, max_value=9.0, value=6.0, step=0.1
        )
        lembap = st.selectbox(
            "Kondisi kelembapan tanah",
            [
                "Kering / pecah-pecah",
                "Lembap (tidak tergenang)",
                "Becek / tergenang",
            ],
            index=1,
        )
    with c2:
        naungan = st.slider("Naungan (%)", 0, 100, 40)
        gejala = st.multiselect(
            "Gejala yang terlihat",
            list(GEJALA_SARAN.keys()),
        )

    with st.expander("Pasca-panen (opsional)"):
        pa = st.number_input(
            "Kadar Patchouli Alcohol / PA minyak (%)",
            min_value=0.0,
            max_value=100.0,
            value=0.0,
            step=0.5,
        )

    if st.button("Evaluasi Kondisi Lahan", type="primary"):
        hasil: List[Dict[str, str]] = []

        if 5.5 <= ph <= 6.5:
            hasil.append(
                {
                    "parameter": "pH tanah",
                    "nilai": f"{ph:.1f}",
                    "status": "ok",
                    "catatan": "Dalam kisaran ideal (5,5 - 6,5).",
                }
            )
        elif ph < 5.5:
            hasil.append(
                {
                    "parameter": "pH tanah",
                    "nilai": f"{ph:.1f}",
                    "status": "warn",
                    "catatan": "Terlalu asam, penyerapan nutrisi terganggu. Pertimbangkan pengapuran sesuai anjuran.",
                }
            )
        else:
            hasil.append(
                {
                    "parameter": "pH tanah",
                    "nilai": f"{ph:.1f}",
                    "status": "warn",
                    "catatan": "Di atas kisaran ideal. Cek ulang pengukuran dan kondisi lahan.",
                }
            )

        if lembap.startswith("Lembap"):
            hasil.append(
                {
                    "parameter": "Kelembapan tanah",
                    "nilai": "Lembap",
                    "status": "ok",
                    "catatan": "Ideal: lembap tetapi tidak tergenang.",
                }
            )
        elif lembap.startswith("Kering"):
            hasil.append(
                {
                    "parameter": "Kelembapan tanah",
                    "nilai": "Kering",
                    "status": "warn",
                    "catatan": "Tanah terlalu kering. Lakukan penyiraman atau mulsa untuk menjaga kelembapan.",
                }
            )
        else:
            hasil.append(
                {
                    "parameter": "Kelembapan tanah",
                    "nilai": "Tergenang",
                    "status": "bad",
                    "catatan": "Risiko busuk akar dan penyakit layu. Perbaiki drainase segera.",
                }
            )

        if fase == "Fase awal tanam":
            if 30 <= naungan <= 50:
                hasil.append(
                    {
                        "parameter": "Naungan",
                        "nilai": f"{naungan}%",
                        "status": "ok",
                        "catatan": "Sesuai kisaran fase awal (30 - 50%).",
                    }
                )
            elif naungan < 30:
                hasil.append(
                    {
                        "parameter": "Naungan",
                        "nilai": f"{naungan}%",
                        "status": "warn",
                        "catatan": "Kurang, daun muda berisiko terbakar sinar matahari langsung. Tambah naungan.",
                    }
                )
            else:
                hasil.append(
                    {
                        "parameter": "Naungan",
                        "nilai": f"{naungan}%",
                        "status": "warn",
                        "catatan": "Terlalu rapat, pertumbuhan bisa terhambat dan lahan jadi lembap. Kurangi naungan.",
                    }
                )
        else:
            hasil.append(
                {
                    "parameter": "Naungan",
                    "nilai": f"{naungan}%",
                    "status": "info",
                    "catatan": "Acuan 30 - 50% berlaku untuk fase awal tanam, tidak dinilai untuk fase ini.",
                }
            )

        if gejala:
            for g in gejala:
                lvl = "bad" if g.startswith("Layu mendadak") else "warn"
                hasil.append(
                    {
                        "parameter": "Gejala",
                        "nilai": g,
                        "status": lvl,
                        "catatan": GEJALA_SARAN[g],
                    }
                )
        else:
            hasil.append(
                {
                    "parameter": "Gejala",
                    "nilai": "Tidak ada",
                    "status": "ok",
                    "catatan": "Tidak ada gejala yang dilaporkan.",
                }
            )

        if pa > 0:
            if pa >= 30:
                hasil.append(
                    {
                        "parameter": "Kadar PA minyak",
                        "nilai": f"{pa:.1f}%",
                        "status": "ok",
                        "catatan": "Memenuhi acuan minimum (sekitar 30% atau lebih).",
                    }
                )
            else:
                hasil.append(
                    {
                        "parameter": "Kadar PA minyak",
                        "nilai": f"{pa:.1f}%",
                        "status": "warn",
                        "catatan": "Di bawah acuan minimum (sekitar 30%). Cek proses panen, pengeringan, dan penyulingan.",
                    }
                )

        n_bad = sum(1 for h in hasil if h["status"] == "bad")
        n_warn = sum(1 for h in hasil if h["status"] == "warn")
        if n_bad:
            overall_lvl = "bad"
            overall_text = f"Status keseluruhan: PERLU TINDAKAN SEGERA ({n_bad} kritis, {n_warn} perlu perbaikan)."
        elif n_warn:
            overall_lvl = "warn"
            overall_text = f"Status keseluruhan: PERLU PERBAIKAN ({n_warn} parameter)."
        else:
            overall_lvl = "ok"
            overall_text = "Status keseluruhan: kondisi budidaya baik."

        now_time = datetime.now().strftime("%H:%M")
        st.session_state["last_checklist"] = {
            "input": {
                "fase": fase,
                "ph": ph,
                "lembap": lembap,
                "naungan": naungan,
                "gejala": gejala,
                "pa": pa,
            },
            "items": hasil,
            "overall_level": overall_lvl,
            "overall_text": overall_text,
            "time": now_time,
        }
        st.session_state["history_logs"].insert(
            0,
            {
                "summary": f"Checklist: pH {ph:.1f}, Naungan {naungan}%",
                "detail": overall_text.replace("Status keseluruhan: ", ""),
                "level": overall_lvl,
                "time": now_time,
            },
        )
        st.session_state["history_logs"] = st.session_state["history_logs"][:30]

    chk = st.session_state["last_checklist"]
    if chk:
        st.divider()
        ikon = {"ok": "🟢", "warn": "🟡", "bad": "🔴", "info": "ℹ️"}
        for item in chk["items"]:
            st.markdown(
                f"{ikon[item['status']]} **{item['parameter']}: {item['nilai']}**  \n{item['catatan']}"
            )
        st.divider()
        if chk["overall_level"] == "bad":
            st.error(chk["overall_text"])
        elif chk["overall_level"] == "warn":
            st.warning(chk["overall_text"])
        else:
            st.success(chk["overall_text"])

        if st.session_state["last_diagnosis"]:
            d = st.session_state["last_diagnosis"]
            st.info(
                f"Diagnosis foto terakhir: **{d['label']}** ({d['confidence'] * 100:.1f}%). "
                "Pertimbangkan bersama hasil checklist di atas."
            )

    st.caption(
        "Rentang acuan: pH 5,5 - 6,5, naungan 30 - 50% (fase awal), kadar PA minimal sekitar 30%. Sesuaikan dengan anjuran penyuluh/BPTP setempat."
    )


def render_guide() -> None:
    healthy_uri = img_to_data_uri("healthy_leaf.jpg")
    budok_uri = img_to_data_uri("budok_leaf.jpg")

    render_html(
        panel_wrap(
            """
<h1 style="margin:0;font-size:22px;font-weight:800;color:#f2f7f5;">Panduan Visual: Nilam Sehat vs Penyakit Budok</h1>
<p style="margin:6px 0 0 0;font-size:13.5px;color:#a6bbb5;">
Referensi lapangan untuk mengenali gejala karat palsu (<em>Synchytrium pogostemonis</em>) dan langkah pencegahan dini.
</p>
"""
        )
    )

    col1, col2 = st.columns(2, gap="large")
    sehat = INFO["nilam sehat"]
    budok = INFO["nilam budok"]

    with col1:
        gejala_li = "".join(f"<li>{html.escape(g)}</li>" for g in sehat["gejala"])
        pen_li = "".join(
            f"<li><strong>{html.escape(k)}:</strong> {html.escape(v)}</li>"
            for k, v in sehat["penanggulangan"]
        )
        render_html(
            panel_wrap(
                f"""
<div style="position:relative;height:210px;margin:-18px -18px 14px -18px;overflow:hidden;">
<img src="{healthy_uri}" style="width:100%;height:100%;object-fit:cover;" />
<div style="position:absolute;inset:0;background:linear-gradient(180deg,transparent 40%,#0f191c 100%);"></div>
<span class="nb-mono" style="position:absolute;bottom:12px;left:16px;padding:4px 10px;border-radius:6px;border:1px solid rgba(94,226,165,0.55);background:rgba(13,43,34,0.92);color:#5ee2a5;font-size:11px;font-weight:700;">NILAM SEHAT</span>
</div>
<div style="font-size:12.5px;color:#d7e5e0;line-height:1.55;">
<div class="nb-mono" style="font-size:11px;font-weight:700;color:#5ee2a5;text-transform:uppercase;margin-bottom:4px;">Ciri-ciri Visual</div>
<ul style="padding-left:18px;margin:0 0 12px 0;">{gejala_li}</ul>
<div class="nb-mono" style="font-size:11px;font-weight:700;color:#5ee2a5;text-transform:uppercase;margin-bottom:4px;">Pemeliharaan & Pencegahan</div>
<ul style="padding-left:18px;margin:0;">{pen_li}</ul>
</div>
"""
            )
        )

    with col2:
        gejala_li = "".join(f"<li>{html.escape(g)}</li>" for g in budok["gejala"])
        pen_li = "".join(
            f"<li><strong style='color:#f3bc59;'>{html.escape(k)}:</strong> {html.escape(v)}</li>"
            for k, v in budok["penanggulangan"]
        )
        render_html(
            panel_wrap(
                f"""
<div style="position:relative;height:210px;margin:-18px -18px 14px -18px;overflow:hidden;">
<img src="{budok_uri}" style="width:100%;height:100%;object-fit:cover;" />
<div style="position:absolute;inset:0;background:linear-gradient(180deg,transparent 40%,#0f191c 100%);"></div>
<span class="nb-mono" style="position:absolute;bottom:12px;left:16px;padding:4px 10px;border-radius:6px;border:1px solid rgba(240,123,108,0.58);background:rgba(51,24,21,0.92);color:#ffb1a7;font-size:11px;font-weight:700;">PENYAKIT BUDOK (KARAT PALSU)</span>
</div>
<div style="font-size:12.5px;color:#d7e5e0;line-height:1.55;">
<div class="nb-mono" style="font-size:11px;font-weight:700;color:#f07b6c;text-transform:uppercase;margin-bottom:4px;">Penyebab</div>
<p style="margin:0 0 12px 0;">{budok['penyebab']}</p>
<div class="nb-mono" style="font-size:11px;font-weight:700;color:#f07b6c;text-transform:uppercase;margin-bottom:4px;">Ciri-ciri / Gejala</div>
<ul style="padding-left:18px;margin:0 0 12px 0;">{gejala_li}</ul>
<div class="nb-mono" style="font-size:11px;font-weight:700;color:#f3bc59;text-transform:uppercase;margin-bottom:4px;">Penanggulangan</div>
<ul style="padding-left:18px;margin:0;">{pen_li}</ul>
</div>
"""
            )
        )

    st.warning(
        "**Tips foto:** ambil dekat, cahaya cukup, fokus pada daun atau batang yang bergejala. "
        "Hasil bersifat indikatif — untuk keputusan penanganan (terutama penggunaan fungisida), "
        "konsultasikan dengan penyuluh pertanian atau BPTP setempat."
    )


def main() -> None:
    init_state()
    inject_theme_css()
    render_sidebar()
    render_topbar()

    page = st.session_state["active_page"]
    if page == "dashboard":
        render_dashboard()
    elif page == "diagnosis":
        render_diagnosis()
    elif page == "checklist":
        render_checklist()
    else:
        render_guide()


if __name__ == "__main__":
    main()
