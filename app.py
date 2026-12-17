import streamlit as st
import pandas as pd
import joblib
import time
from pathlib import Path

# ── 1. PAGE CONFIGURATION ──────────────────────────────────────
st.set_page_config(
    page_title="Fraud Detect AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

ASSETS_DIR = Path(__file__).parent / "assets"

# ── 2. PALETTE (satu tema terang yang bersih) ───────────────────
# Desain disederhanakan dari versi sebelumnya: tanpa Plotly, tanpa
# streamlit-option-menu, tanpa font eksternal, dan tanpa toggle
# malam/terang kustom — semuanya memangkas berat muat halaman di
# Streamlit Community Cloud sekaligus memangkas jumlah baris CSS.
BG = "#F7F9FC"
SURFACE = "#FFFFFF"
TEXT = "#0F172A"
MUTED = "#64748B"
BORDER = "#E2E8F0"
ACCENT = "#1E3A5F"
SAFE = "#15803D"
WARN = "#B45309"
DANGER = "#DC2626"
ROW_FRAUD_BG = "#FEF2F2"
ROW_LEGIT_BG = "#F0FDF4"

st.markdown(f"""
<style>
/* Font sistem (tanpa fetch jaringan ke Google Fonts) — lebih cepat dimuat */
html, body, [class*="css"] {{
    font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}}
[data-testid="stAppViewContainer"], .stApp {{ background: {BG}; }}
[data-testid="stHeader"] {{ background: {BG}; }}
[data-testid="stSidebar"] {{ background: {SURFACE}; border-right: 1px solid {BORDER}; }}

h1, h2, h3 {{ color: {TEXT}; letter-spacing: -0.01em; }}
p, li {{ color: {TEXT}; }}
.stCaption, [data-testid="stCaptionContainer"] {{ color: {MUTED} !important; }}

/* Tombol utama: biru tua + teks putih. Teks Streamlit ada di <p> di dalam tombol,
   jadi warna harus dipaksa di sana (aturan `p {{ color }}` di atas ikut mengenainya). */
.stButton button, [data-testid="stFormSubmitButton"] button {{
    background: {ACCENT}; border: 1px solid {ACCENT}; border-radius: 8px;
    font-weight: 600; min-height: 44px;
}}
.stButton button p, .stButton button span,
[data-testid="stFormSubmitButton"] button p, [data-testid="stFormSubmitButton"] button span {{
    color: #FFFFFF !important;
}}
.stButton button:hover, [data-testid="stFormSubmitButton"] button:hover {{ background: #15293F; border-color: #15293F; }}

/* Tombol sekunder (Hapus Riwayat): putih berborder + teks gelap, terang dan jelas terbaca */
.stButton button[data-testid="stBaseButton-secondary"] {{
    background: {SURFACE}; border: 1px solid {ACCENT};
}}
.stButton button[data-testid="stBaseButton-secondary"] p,
.stButton button[data-testid="stBaseButton-secondary"] span {{
    color: {ACCENT} !important;
}}
.stButton button[data-testid="stBaseButton-secondary"]:hover {{ background: #EEF3F9; border-color: {ACCENT}; }}

[data-testid="stMetric"] {{
    background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 10px; padding: 12px;
}}

/* Meter risiko ringan — pengganti gauge Plotly, murni HTML/CSS tanpa JS */
.risk-meter-track {{ position: relative; height: 10px; border-radius: 999px; background: {BORDER}; overflow: hidden; }}
.risk-meter-fill {{ height: 100%; border-radius: 999px; }}
.risk-meter-threshold {{ position: absolute; top: -3px; bottom: -3px; width: 2px; background: {TEXT}; opacity: .35; }}
.risk-meter-caption {{ margin-top: 6px; font-size: 12.5px; color: {MUTED}; }}

/* Lencana status sistem di sidebar */
.status-line {{ font-size: 12.5px; color: {MUTED}; line-height: 1.7; }}
.status-line b {{ color: {TEXT}; }}

@media (max-width: 640px) {{
    .block-container {{ padding-left: 1rem; padding-right: 1rem; }}
}}
</style>
""", unsafe_allow_html=True)


def render_svg(filename: str):
    svg_path = ASSETS_DIR / filename
    if svg_path.exists():
        st.markdown(f'<div>{svg_path.read_text()}</div>', unsafe_allow_html=True)


# ── 3. SESSION STATE ─────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []


# ── 4. LOAD ML ARTIFACTS ─────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model = joblib.load("fraud_model.pkl")
    scaler = joblib.load("scaler.pkl")
    encoders = joblib.load("encoders.pkl")
    feature_names = joblib.load("feature_names.pkl")
    return model, scaler, encoders, feature_names


model_loaded_ok = True
try:
    model, scaler, encoders, feature_names = load_artifacts()
except Exception as e:
    model_loaded_ok = False
    st.error(f"Gagal memuat model. Pastikan file .pkl berada di folder yang sama. Error: {e}")


def get_global_feature_importance(top_n=5):
    if not model_loaded_ok or not hasattr(model, "feature_importances_"):
        return None
    importances = pd.Series(model.feature_importances_, index=feature_names)
    return importances.sort_values(ascending=False).head(top_n)


def get_heuristic_flags(amt, distance_km, hour, category):
    flags = []
    if amt > 500:
        flags.append("Nominal transaksi tergolong tinggi (di atas $500)")
    if distance_km > 50:
        flags.append("Jarak ke merchant cukup jauh dari lokasi biasa (di atas 50 km)")
    if hour in [0, 1, 2, 3, 4, 5]:
        flags.append("Transaksi terjadi pada jam rawan (dini hari)")
    if category in ["shopping_net", "misc_net"]:
        flags.append("Kategori transaksi daring cenderung berisiko lebih tinggi")
    return flags


def render_risk_meter(probability: float, threshold: float = 0.15):
    pct = probability * 100
    color = SAFE if probability < threshold else (WARN if probability < 0.5 else DANGER)
    st.markdown(f"""
        <div class="risk-meter-track">
            <div class="risk-meter-fill" style="width:{pct:.1f}%; background:{color};"></div>
            <div class="risk-meter-threshold" style="left:{threshold*100:.0f}%;"></div>
        </div>
        <div class="risk-meter-caption">Probabilitas risiko: {pct:.1f}% &nbsp;•&nbsp; Ambang keputusan: {threshold*100:.0f}%</div>
    """, unsafe_allow_html=True)


# ── 5. SIDEBAR ────────────────────────────────────────────────────
with st.sidebar:
    col_logo, col_text = st.columns([1, 3])
    with col_logo:
        render_svg("logo.svg")
    with col_text:
        st.markdown("<h3 style='margin-bottom:0;'>Fraud Detect AI</h3>", unsafe_allow_html=True)

    st.divider()
    st.markdown(f"""
    <div class="status-line">
        Model &nbsp;<b>{'Random Forest · Aktif' if model_loaded_ok else 'Gagal dimuat'}</b><br>
        Ambang keputusan &nbsp;<b>15%</b>
    </div>
    """, unsafe_allow_html=True)
    st.caption("Sistem penyaring awal indikasi fraud transaksi kartu — bukan keputusan akhir.")

# ── 6. NAVIGASI (tab native, tanpa dependensi tambahan) ──────────
tab_dashboard, tab_how, tab_about = st.tabs(["📋 Dashboard", "⚙️ Cara Kerja", "ℹ️ Tentang"])

# ═══════════════════════════════════════════════════════════════
# TAB 1: DASHBOARD
# ═══════════════════════════════════════════════════════════════
with tab_dashboard:
    st.title("Pemeriksaan Transaksi")
    st.caption("Masukkan detail transaksi untuk mendapatkan estimasi risiko fraud secara real-time.")

    CATEGORIES = ['shopping_net', 'shopping_pos', 'grocery_pos', 'grocery_net', 'gas_transport', 'travel', 'misc_net', 'misc_pos', 'food_dining', 'health_fitness', 'home', 'kids_pets', 'personal_care', 'entertainment']
    STATES = ['NY','CA','TX','FL','IL','PA','OH','GA','AL','AK','AZ','AR','CO','CT','DE','HI','ID','IN','IA','KS','KY','LA','ME','MD','MA','MI','MN','MS','MO','MT','NE','NV','NH','NJ','NM','NC','ND','OK','OR','RI','SC','SD','TN','UT','VT','VA','WA','WV','WI','WY']

    CITY_POP_OPTIONS = {
        "Desa kecil (< 5 ribu)": 2500,
        "Kota kecil (5 ribu - 50 ribu)": 25000,
        "Kota menengah (50 ribu - 200 ribu)": 100000,
        "Kota besar (200 ribu - 1 juta)": 500000,
        "Metropolitan (> 1 juta)": 1500000,
    }

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Finansial & Merchant**")
            amt = st.number_input(
                "Nominal Transaksi ($)", min_value=0.0, value=50.0, step=10.0,
                help="Nominal transaksi yang besar dan tidak biasa sering menjadi indikator awal fraud."
            )
            category = st.selectbox(
                "Kategori Transaksi", CATEGORIES,
                help="Kategori transaksi daring (net) umumnya berisiko lebih tinggi dibanding luring (pos)."
            )
            distance_km = st.number_input(
                "Jarak ke Merchant (km)", min_value=0.0, value=5.0, step=1.0,
                help="Jarak fisik antara lokasi kartu terdaftar dan lokasi merchant saat transaksi terjadi."
            )

            st.markdown("**Waktu Transaksi**")
            month = st.selectbox(
                "Bulan", ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"], index=11
            )
            day_of_week = st.selectbox(
                "Hari", ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"], index=6
            )
            hour = st.slider(
                "Jam (0-23)", 0, 23, 12,
                help="Transaksi pada dini hari (00.00-05.00) secara statistik lebih berisiko."
            )

        with col2:
            st.markdown("**Profil Pemegang Kartu**")
            age = st.number_input("Usia", min_value=18, max_value=100, value=35)
            gender = st.selectbox("Jenis Kelamin", ["M", "F"])

            st.markdown("**Informasi Lokasi**")
            state = st.selectbox("Negara Bagian", STATES)
            city_pop_label = st.selectbox(
                "Populasi Kota", list(CITY_POP_OPTIONS.keys()), index=2
            )
            city_pop = CITY_POP_OPTIONS[city_pop_label]

        submit_btn = st.form_submit_button("Proses Pemeriksaan Transaksi", width="stretch", type="primary")

    # ── Prediction Logic ──
    if submit_btn:
        with st.spinner("Memeriksa pola transaksi..."):
            start_time = time.time()

            try:
                day_map = {"Monday":0, "Tuesday":1, "Wednesday":2, "Thursday":3, "Friday":4, "Saturday":5, "Sunday":6}
                month_map = {"Jan":1, "Feb":2, "Mar":3, "Apr":4, "May":5, "Jun":6, "Jul":7, "Aug":8, "Sep":9, "Oct":10, "Nov":11, "Dec":12}

                def safe_encode(enc_name, val):
                    if val in encoders[enc_name].classes_:
                        return encoders[enc_name].transform([val])[0]
                    return 0

                raw = {
                    'category': safe_encode('category', category),
                    'amt': amt,
                    'age': age,
                    'distance_km': distance_km,
                    'city_pop': city_pop,
                    'gender': safe_encode('gender', gender),
                    'state': safe_encode('state', state),
                    'hour': hour,
                    'day_of_week': day_map.get(day_of_week, 0),
                    'month': month_map.get(month, 1),
                    'zip': 10000,
                    'merchant': safe_encode('merchant', 'Unknown'),
                    'city': safe_encode('city', 'Unknown'),
                    'job': safe_encode('job', 'Unknown')
                }

                df_input = pd.DataFrame([raw])
                for col in feature_names:
                    if col not in df_input.columns:
                        df_input[col] = 0
                df_input = df_input[feature_names]

                scale_cols = ['amt', 'city_pop', 'age', 'distance_km', 'zip']
                df_input[scale_cols] = scaler.transform(df_input[scale_cols])

                probability = model.predict_proba(df_input)[0][1]
                is_fraud = 1 if probability > 0.15 else 0
                latency = (time.time() - start_time) * 1000

                st.divider()
                st.subheader("Hasil Pemeriksaan")

                with st.container(border=True):
                    if is_fraud:
                        st.error("🚨 Terindikasi fraud — transaksi perlu ditinjau ulang.")
                    else:
                        st.success("✅ Dinyatakan sah — risiko rendah.")

                    render_risk_meter(probability)

                    met1, met2, met3 = st.columns(3)
                    met1.metric("Keputusan Sistem", "Tinjau / Blokir" if is_fraud else "Setujui")
                    met2.metric("Probabilitas", f"{probability:.1%}")
                    met3.metric("Waktu Inferensi", f"{latency:.1f} ms")

                    flags = get_heuristic_flags(amt, distance_km, hour, category)
                    if flags:
                        with st.expander("Indikator umum pada input Anda (heuristik)"):
                            for f in flags:
                                st.markdown(f"- {f}")

                    global_importance = get_global_feature_importance()
                    if global_importance is not None:
                        with st.expander("Fitur yang paling berpengaruh secara umum pada model ini"):
                            st.caption("Feature importance global dari Random Forest, bukan penjelasan spesifik untuk transaksi ini.")
                            st.bar_chart(global_importance, color=ACCENT)

                record = {
                    "Hasil": "Fraud" if is_fraud else "Sah",
                    "Risiko": f"{probability:.1%}",
                    "Nominal": f"${amt:.2f}",
                    "Kategori": category,
                    "Usia": age,
                    "Jarak": f"{distance_km} km",
                    "Latensi": f"{latency:.1f} ms"
                }
                st.session_state.history.append(record)

            except Exception as e:
                st.error(f"Terjadi kesalahan saat memproses data: {str(e)}")

    # ── Riwayat Sesi ──
    st.divider()
    st.subheader("Riwayat Sesi Ini")

    if len(st.session_state.history) == 0:
        st.caption("Belum ada transaksi yang diperiksa pada sesi ini.")
    else:
        df_history = pd.DataFrame(st.session_state.history)
        df_history.index = range(1, len(df_history) + 1)

        total_tx = len(df_history)
        fraud_count = int(df_history["Hasil"].str.contains("Fraud").sum())
        avg_risk = df_history["Risiko"].str.rstrip("%").astype(float).mean()

        sum1, sum2, sum3 = st.columns(3)
        sum1.metric("Total Diperiksa", total_tx)
        sum2.metric("Terindikasi Fraud", fraud_count)
        sum3.metric("Rata-rata Risiko", f"{avg_risk:.1f}%")

        def highlight_result(row):
            bg = ROW_FRAUD_BG if "Fraud" in row["Hasil"] else ROW_LEGIT_BG
            return [f"background-color: {bg}; color: {TEXT};"] * len(row)

        st.dataframe(df_history.style.apply(highlight_result, axis=1), width="stretch")

        if st.button("Hapus Riwayat", type="secondary"):
            st.session_state.history = []
            st.rerun()

# ═══════════════════════════════════════════════════════════════
# TAB 2: CARA KERJA
# ═══════════════════════════════════════════════════════════════
with tab_how:
    st.title("Cara Kerja Sistem")
    st.caption("Ringkasan singkat metodologi dan alur pengambilan keputusan.")

    st.markdown("""
    **Latar belakang.** Penipuan kartu kredit menyebabkan kerugian besar setiap tahun. Sistem *machine learning* mampu meninjau ribuan transaksi per detik — jauh lebih cepat daripada investigator manusia.

    **Tantangan data tidak seimbang.** Kasus fraud nyata biasanya kurang dari 1% dari seluruh transaksi harian, sehingga model konvensional kesulitan mendeteksinya. Sistem ini memakai **Random Forest Classifier** dengan ambang keputusan (*threshold*) diturunkan ke 15% agar lebih sensitif terhadap anomali.

    **Rekayasa fitur.** Selain nominal transaksi, sistem turut mempertimbangkan jarak geografis ke merchant, pola waktu transaksi (jam/hari/bulan), dan profil usia pengguna.
    """)

    with st.container(border=True):
        st.markdown("**Alur pemrosesan**")
        st.markdown("""
1. **Input** — sistem menangkap parameter transaksi dari formulir.
2. **Preprocessing** — data teks (kategori, negara bagian) dikonversi menjadi angka.
3. **Standardisasi** — skala nilai disetarakan menggunakan StandardScaler.
4. **Inferensi** — model Random Forest mengambil voting dari seluruh pohon keputusan.
5. **Keputusan** — jika probabilitas risiko di atas 15%, status transaksi ditandai waspada.
        """)

    global_importance = get_global_feature_importance(top_n=8)
    if global_importance is not None:
        st.subheader("Fitur Paling Berpengaruh (Global)")
        st.caption("Diambil dari `feature_importances_` Random Forest — menunjukkan fitur yang paling sering dipakai model secara keseluruhan, bukan untuk satu transaksi tertentu.")
        st.bar_chart(global_importance, color=ACCENT)

# ═══════════════════════════════════════════════════════════════
# TAB 3: TENTANG
# ═══════════════════════════════════════════════════════════════
with tab_about:
    st.title("Tentang Proyek")
    st.caption("Proof of concept untuk tugas proyek akhir penerapan machine learning di industri finansial.")

    team = [
        "Felix Zonattan",
        "Jason Benoit Adianto",
        "Keivan Aliegery Indriartho",
        "Ivander Sanusi",
        "Haposan Emmanuel Tobias",
    ]
    st.markdown("**Tim Pengembang**")
    for i, name in enumerate(team, start=1):
        st.markdown(f"{i}. {name}")

    st.caption("Hak Cipta © 2026")
