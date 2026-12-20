import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# Wajib diimpor agar joblib.load dapat menemukan kelas IQRCapper
from custom_transformers import IQRCapper  # noqa: F401

# ==============================================================================
# KONFIGURASI HALAMAN & GAYA VISUAL
# ==============================================================================
st.set_page_config(
    page_title="Prediksi Keinginan Pindah Kerja",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .result-card {
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        border: 1px solid rgba(128, 128, 128, 0.25);
        margin-top: 0.75rem;
        margin-bottom: 1rem;
    }
    .risk-high {
        background-color: #fff4ed;
        border-left: 6px solid #d95f02;
        color: #5c2400;
    }
    .risk-low {
        background-color: #eef6ff;
        border-left: 6px solid #2b5c8f;
        color: #102a43;
    }
    .metric-pill {
        font-size: 0.85rem;
        font-weight: 600;
        opacity: 0.85;
        margin-bottom: 0.25rem;
    }
    .status-title {
        font-size: 1.55rem;
        font-weight: 700;
        margin: 0.1rem 0 0.4rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_pindah_kerja.joblib"
METADATA_PATH = BASE_DIR / "feature_metadata.json"


# ==============================================================================
# PEMUATAN MODEL & METADATA (CACHED)
# ==============================================================================
@st.cache_resource(show_spinner="Memuat model machine learning...")
def load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"File model tidak ditemukan di: {MODEL_PATH}. "
            "Pastikan 'model_pindah_kerja.joblib' berada satu folder dengan 'app.py'."
        )
    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"File metadata tidak ditemukan di: {METADATA_PATH}. "
            "Pastikan 'feature_metadata.json' berada satu folder dengan 'app.py'."
        )
    model = joblib.load(MODEL_PATH)
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return model, metadata


def format_category_label(col: str, value: str) -> str:
    """Merapikan label dropdown tanpa mengubah nilai internal lowercase."""
    if value is None:
        return "-"
    s = str(value)
    upper_tokens = {
        "s1", "s2", "s3", "sd", "sma", "stem",
        "lsm", "it", "hr", "fin", "mkt", "ops",
    }
    if col == "kode_kota":
        return s.upper()
    if s in upper_tokens:
        return s.upper()
    if col == "tipe_perusahaan":
        return s.title().replace("(Pt)", "(PT)")
    if col == "sumber_info" and s == "linkedin":
        return "LinkedIn"
    if col == "sertifikasi_it":
        return (
            s.title()
            .replace("Bi ", "BI ")
            .replace("Ml ", "ML ")
            .replace("Nlp ", "NLP ")
            .replace("Sql ", "SQL ")
            .replace("Etl ", "ETL ")
            .replace("Automl", "AutoML")
        )
    return s.title()


# ==============================================================================
# INISIALISASI & SIDEBAR
# ==============================================================================
try:
    pipeline, metadata = load_artifacts()
except Exception as exc:
    st.error(f"Gagal memuat model atau metadata: {exc}")
    st.stop()

all_cols = metadata["all_columns"]
num_stats = metadata["numeric_stats"]
cat_opts = metadata["categorical_options"]
cat_defaults = metadata["categorical_defaults"]
metrics_info = metadata.get("metrics", {})
lib_versions = metadata.get("library_versions", {})

with st.sidebar:
    st.markdown("## 📊 Info Model")
    st.caption("Capstone Project UAS Bengkel Koding Data Science — UDINUS")
    st.markdown(f"**Model Aktif:** {metadata.get('model_name', 'Random Forest Tuned')}")
    st.markdown(f"**Jumlah Fitur Input:** {len(all_cols)} fitur")
    st.divider()

    st.markdown("### Performa Data Uji")
    c_m1, c_m2 = st.columns(2)
    c_m1.metric("F1-Score", f"{metrics_info.get('f1_score', 0):.4f}")
    c_m2.metric("Recall", f"{metrics_info.get('recall', 0):.4f}")
    c_m3, c_m4 = st.columns(2)
    c_m3.metric("Accuracy", f"{metrics_info.get('accuracy', 0):.4f}")
    c_m4.metric("Precision", f"{metrics_info.get('precision', 0):.4f}")
    st.divider()

    st.markdown("### Panduan Cepat")
    st.markdown(
        "1. Isi profil peserta pada Tab **Prediksi Keinginan Pindah Kerja**.\n"
        "2. Klik tombol **Prediksi Sekarang**.\n"
        "3. Periksa label prediksi, probabilitas pindah kerja, dan rekomendasi tindak lanjut."
    )
    if lib_versions:
        with st.expander("Versi Environment Model"):
            for k, v in lib_versions.items():
                st.text(f"{k}: {v}")


# ==============================================================================
# HEADER & NAVIGASI TAB
# ==============================================================================
st.title("Prediksi Keinginan Pindah Kerja Peserta Pelatihan")
st.markdown(
    "Aplikasi pendukung keputusan bagi tim rekrutmen pelatihan Data Science untuk "
    "mengidentifikasi potensi peserta yang ingin berpindah kerja setelah program selesai."
)

tab_prediksi, tab_insight = st.tabs(
    ["Prediksi Keinginan Pindah Kerja", "Penjelasan Fitur & Insight Model"]
)


# ==============================================================================
# TAB 1: PREDIKSI KEINGINAN PINDAH KERJA
# ==============================================================================
with tab_prediksi:
    st.subheader("Formulir Profil Peserta Pelatihan")
    st.caption(
        "Seluruh nilai default diisi menggunakan median (numerik) dan modus (kategorikal) "
        "dari data bersih `UAS_DS_BENGKOD.csv` agar form langsung siap diuji."
    )

    def get_default_idx(col: str) -> int:
        opts = cat_opts[col]
        default_val = cat_defaults.get(col)
        return opts.index(default_val) if default_val in opts else 0

    with st.form("form_prediksi_pindah_kerja"):
        st.markdown("#### 1. Demografi & Pendidikan")
        col1, col2, col3 = st.columns(3)

        with col1:
            jenis_kelamin = st.selectbox(
                "Jenis Kelamin",
                options=cat_opts["jenis_kelamin"],
                index=get_default_idx("jenis_kelamin"),
                format_func=lambda x: format_category_label("jenis_kelamin", x),
            )
            pendidikan = st.selectbox(
                "Jenjang Pendidikan",
                options=cat_opts["pendidikan"],
                index=get_default_idx("pendidikan"),
                format_func=lambda x: format_category_label("pendidikan", x),
            )
            status_kuliah = st.selectbox(
                "Status Perkuliahan",
                options=cat_opts["status_kuliah"],
                index=get_default_idx("status_kuliah"),
                format_func=lambda x: format_category_label("status_kuliah", x),
            )

        with col2:
            jurusan = st.selectbox(
                "Bidang Jurusan",
                options=cat_opts["jurusan"],
                index=get_default_idx("jurusan"),
                format_func=lambda x: format_category_label("jurusan", x),
            )
            kode_kota = st.selectbox(
                "Kode Kota Peserta",
                options=cat_opts["kode_kota"],
                index=get_default_idx("kode_kota"),
                format_func=lambda x: format_category_label("kode_kota", x),
            )
            indeks_pembangunan_kota = st.slider(
                "Indeks Pembangunan Kota (0–1)",
                min_value=float(round(num_stats["indeks_pembangunan_kota"]["min"], 3)),
                max_value=1.0,
                value=float(round(num_stats["indeks_pembangunan_kota"]["median"], 3)),
                step=0.001,
                help="Indeks pembangunan kota tempat tinggal peserta (skala 0–1).",
            )

        with col3:
            kegiatan_ekstrakurikuler = st.selectbox(
                "Kegiatan Ekstrakurikuler",
                options=cat_opts["kegiatan_ekstrakurikuler"],
                index=get_default_idx("kegiatan_ekstrakurikuler"),
                format_func=lambda x: format_category_label("kegiatan_ekstrakurikuler", x),
            )
            sertifikasi_it = st.selectbox(
                "Sertifikasi IT",
                options=cat_opts["sertifikasi_it"],
                index=get_default_idx("sertifikasi_it"),
                format_func=lambda x: format_category_label("sertifikasi_it", x),
            )
            jarak_rumah_ke_kantor_km = st.slider(
                "Jarak Rumah ke Kantor (km)",
                min_value=float(num_stats["jarak_rumah_ke_kantor_km"]["min"]),
                max_value=float(num_stats["jarak_rumah_ke_kantor_km"]["max"]),
                value=float(num_stats["jarak_rumah_ke_kantor_km"]["median"]),
                step=1.0,
            )

        st.divider()
        st.markdown("#### 2. Kondisi Pekerjaan Saat Ini & Pencarian Kerja")
        col4, col5, col6 = st.columns(3)

        with col4:
            pengalaman_relevan = st.selectbox(
                "Pengalaman Relevan",
                options=cat_opts["pengalaman_relevan"],
                index=get_default_idx("pengalaman_relevan"),
                format_func=lambda x: format_category_label("pengalaman_relevan", x),
            )
            lama_pengalaman_thn = st.slider(
                "Lama Pengalaman Kerja (tahun)",
                min_value=0,
                max_value=21,
                value=int(round(num_stats["lama_pengalaman_thn"]["median"])),
                step=1,
                help="0 mewakili '<1 tahun', 21 mewakili '>20 tahun'.",
            )
            jeda_pindah_kerja_thn = st.selectbox(
                "Jeda Pindah Kerja Terakhir (tahun)",
                options=cat_opts["jeda_pindah_kerja_thn"],
                index=get_default_idx("jeda_pindah_kerja_thn"),
                format_func=lambda x: format_category_label("jeda_pindah_kerja_thn", x),
            )
            departemen_asal = st.selectbox(
                "Departemen Asal",
                options=cat_opts["departemen_asal"],
                index=get_default_idx("departemen_asal"),
                format_func=lambda x: format_category_label("departemen_asal", x),
            )

        with col5:
            tipe_perusahaan = st.selectbox(
                "Tipe Perusahaan Saat Ini",
                options=cat_opts["tipe_perusahaan"],
                index=get_default_idx("tipe_perusahaan"),
                format_func=lambda x: format_category_label("tipe_perusahaan", x),
            )
            ukuran_perusahaan = st.selectbox(
                "Ukuran Perusahaan (Jumlah Karyawan)",
                options=cat_opts["ukuran_perusahaan"],
                index=get_default_idx("ukuran_perusahaan"),
            )
            akses_lamaran_linkedin = st.selectbox(
                "Frekuensi Akses Lamaran LinkedIn",
                options=cat_opts["akses_lamaran_linkedin"],
                index=get_default_idx("akses_lamaran_linkedin"),
                format_func=lambda x: format_category_label("akses_lamaran_linkedin", x),
                help="Faktor paling berpengaruh menurut analisis Feature Importance.",
            )

        with col6:
            skor_kepuasan_kerja = st.slider(
                "Skor Kepuasan Kerja",
                min_value=0.0,
                max_value=100.0,
                value=float(round(num_stats["skor_kepuasan_kerja"]["median"], 1)),
                step=0.5,
                help="Rentang data historis: 30.0 – 90.0.",
            )
            persentase_kenaikan_gaji = st.slider(
                "Persentase Kenaikan Gaji (%)",
                min_value=0.0,
                max_value=30.0,
                value=float(round(num_stats["persentase_kenaikan_gaji"]["median"], 2)),
                step=0.1,
                help="Rentang data historis: 0.0% – 20.0%.",
            )
            estimasi_gaji_bulanan_juta = st.number_input(
                "Estimasi Gaji Bulanan (Juta Rp)",
                min_value=0.1,
                max_value=100.0,
                value=float(round(num_stats["estimasi_gaji_bulanan_juta"]["median"], 2)),
                step=0.5,
            )

        st.divider()
        st.markdown("#### 3. Aktivitas & Informasi Pendaftaran Pelatihan")
        col7, col8, col9 = st.columns(3)

        with col7:
            jam_pelatihan = st.number_input(
                "Jumlah Jam Pelatihan",
                min_value=float(num_stats["jam_pelatihan"]["min"]),
                max_value=float(num_stats["jam_pelatihan"]["max"]),
                value=float(round(num_stats["jam_pelatihan"]["median"], 0)),
                step=1.0,
            )
            jumlah_modul_selesai = st.slider(
                "Jumlah Modul Selesai",
                min_value=int(num_stats["jumlah_modul_selesai"]["min"]),
                max_value=int(num_stats["jumlah_modul_selesai"]["max"]),
                value=int(round(num_stats["jumlah_modul_selesai"]["median"])),
                step=1,
            )

        with col8:
            skor_tes_awal = st.slider(
                "Skor Tes Awal (0–100)",
                min_value=0.0,
                max_value=100.0,
                value=float(round(num_stats["skor_tes_awal"]["median"], 1)),
                step=0.1,
            )
            sumber_info = st.selectbox(
                "Sumber Informasi Program",
                options=cat_opts["sumber_info"],
                index=get_default_idx("sumber_info"),
                format_func=lambda x: format_category_label("sumber_info", x),
            )

        with col9:
            bulan_daftar = st.selectbox(
                "Bulan Pendaftaran",
                options=list(range(1, 13)),
                index=int(num_stats["bulan_daftar"]["median"]) - 1,
                format_func=lambda m: [
                    "Januari", "Februari", "Maret", "April", "Mei", "Juni",
                    "Juli", "Agustus", "September", "Oktober", "November", "Desember",
                ][m - 1],
            )
            tahun_daftar = st.selectbox(
                "Tahun Pendaftaran",
                options=[2023, 2024, 2025, 2026],
                index=0,
            )

        submitted = st.form_submit_button(
            "Prediksi Sekarang", type="primary", use_container_width=True
        )

    if submitted:
        input_payload = {
            "kode_kota": kode_kota,
            "indeks_pembangunan_kota": float(indeks_pembangunan_kota),
            "jenis_kelamin": jenis_kelamin,
            "pengalaman_relevan": pengalaman_relevan,
            "status_kuliah": status_kuliah,
            "pendidikan": pendidikan,
            "jurusan": jurusan,
            "lama_pengalaman_thn": float(lama_pengalaman_thn),
            "ukuran_perusahaan": ukuran_perusahaan,
            "tipe_perusahaan": tipe_perusahaan,
            "jeda_pindah_kerja_thn": jeda_pindah_kerja_thn,
            "jam_pelatihan": float(jam_pelatihan),
            "sumber_info": sumber_info,
            "skor_tes_awal": float(skor_tes_awal),
            "jumlah_modul_selesai": int(jumlah_modul_selesai),
            "skor_kepuasan_kerja": float(skor_kepuasan_kerja),
            "persentase_kenaikan_gaji": float(persentase_kenaikan_gaji),
            "jarak_rumah_ke_kantor_km": float(jarak_rumah_ke_kantor_km),
            "kegiatan_ekstrakurikuler": kegiatan_ekstrakurikuler,
            "akses_lamaran_linkedin": akses_lamaran_linkedin,
            "estimasi_gaji_bulanan_juta": float(estimasi_gaji_bulanan_juta),
            "sertifikasi_it": sertifikasi_it,
            "departemen_asal": departemen_asal,
            "bulan_daftar": int(bulan_daftar),
            "tahun_daftar": int(tahun_daftar),
        }

        # Susun urutan kolom persis seperti saat pelatihan
        input_df = pd.DataFrame([input_payload])[all_cols]

        pred_class = int(pipeline.predict(input_df)[0])
        proba = pipeline.predict_proba(input_df)[0]
        prob_stay = float(proba[0])
        prob_leave = float(proba[1])
        confidence = max(prob_stay, prob_leave)

        st.divider()
        st.subheader("Hasil Prediksi Model")

        if pred_class == 1:
            st.markdown(
                f"""
                <div class="result-card risk-high">
                    <div class="metric-pill">STATUS PREDIKSI (KELAS 1)</div>
                    <div class="status-title">⚠️ Berpotensi Pindah Kerja</div>
                    <div>Model memprediksi peserta ini <strong>cenderung sedang mencari pekerjaan baru</strong>
                    dengan probabilitas <strong>{prob_leave * 100:.2f}%</strong>.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="result-card risk-low">
                    <div class="metric-pill">STATUS PREDIKSI (KELAS 0)</div>
                    <div class="status-title">✅ Bertahan</div>
                    <div>Model memprediksi peserta ini <strong>cenderung tidak mencari pekerjaan baru</strong>
                    dengan probabilitas bertahan <strong>{prob_stay * 100:.2f}%</strong>.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        res_col1, res_col2, res_col3 = st.columns(3)
        res_col1.metric("Probabilitas Pindah Kerja", f"{prob_leave * 100:.2f}%")
        res_col2.metric("Probabilitas Bertahan", f"{prob_stay * 100:.2f}%")
        res_col3.metric("Tingkat Keyakinan Model", f"{confidence * 100:.2f}%")

        st.markdown("**Bar Probabilitas Pindah Kerja (Risiko Turnover):**")
        st.progress(
            min(max(prob_leave, 0.0), 1.0),
            text=f"Risiko Pindah Kerja: {prob_leave * 100:.2f}%",
        )

        st.markdown("**Bar Keyakinan Kelas Terpilih:**")
        st.progress(
            min(max(confidence, 0.0), 1.0),
            text=f"Confidence Prediksi: {confidence * 100:.2f}%",
        )

        if pred_class == 1:
            st.info(
                "**Saran untuk Tim Rekrutmen:** Prioritaskan sesi *career check-in*, klarifikasi ekspektasi "
                "kompensasi/jenjang karier, atau pertimbangkan skema komitmen penempatan sebelum penawaran penuh."
            )
        else:
            st.success(
                "**Saran untuk Tim Rekrutmen:** Peserta menunjukkan indikasi retensi yang baik dan cocok "
                "diprioritaskan dalam jalur rekrutmen reguler maupun proyek lanjutan."
            )

        with st.expander("Lihat Data Input Mentah yang Dikirim ke Pipeline"):
            st.dataframe(input_df, use_container_width=True)


# ==============================================================================
# TAB 2: PENJELASAN FITUR & INSIGHT MODEL
# ==============================================================================
with tab_insight:
    st.subheader("10 Faktor Paling Dominan (Feature Importance)")
    top_features = metadata.get("top_10_features", [])

    if top_features:
        fi_df = pd.DataFrame(top_features)
        fi_plot = fi_df.sort_values(by="importance", ascending=True)

        fig, ax = plt.subplots(figsize=(9.5, 5.2))
        colors = plt.cm.viridis(np.linspace(0.25, 0.9, len(fi_plot)))
        bars = ax.barh(
            fi_plot["fitur"], fi_plot["importance"], color=colors, edgecolor="#222222"
        )

        for bar in bars:
            w = bar.get_width()
            ax.text(
                w + 0.0025,
                bar.get_y() + bar.get_height() / 2,
                f"{w * 100:.2f}%",
                va="center",
                ha="left",
                fontsize=9,
                fontweight="bold",
            )

        ax.set_title(
            "Top 10 Kontribusi Fitur — Random Forest (Skenario 3 Tuned)",
            fontweight="bold",
            pad=12,
        )
        ax.set_xlabel("Nilai Gini Feature Importance")
        ax.set_ylabel("Fitur")
        ax.set_xlim(0, fi_plot["importance"].max() * 1.2)
        ax.grid(axis="x", linestyle="--", alpha=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        fi_display = fi_df.copy()
        fi_display["Kontribusi (%)"] = (fi_display["importance"] * 100).round(2)
        fi_display = fi_display.rename(
            columns={"fitur": "Nama Fitur", "importance": "Gini Importance"}
        )
        st.dataframe(fi_display, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Panduan Membaca Hasil Prediksi untuk Tim Rekrutmen")
    g_col1, g_col2 = st.columns(2)

    with g_col1:
        st.markdown(
            """
            **Interpretasi Probabilitas Risiko:**
            - **< 35% (Rendah — Bertahan):** Peserta cenderung stabil dan berniat melanjutkan komitmen.
            - **35% – 50% (Waspada — Bertahan Marginal):** Dekat batas keputusan; pantau kepuasan belajar dan ekspektasi karier.
            - **50% – 75% (Tinggi — Berpotensi Pindah Kerja):** Ada sinyal aktif mencari peluang baru (mis. intensitas akses LinkedIn tinggi atau kepuasan kerja rendah).
            - **> 75% (Sangat Tinggi):** Prioritas diskusi retensi sebelum penempatan atau rekrutmen akhir.
            """
        )

    with g_col2:
        st.markdown(
            """
            **Catatan Metodologis Penting:**
            - Fitur `sudah_ajukan_resign` **sengaja tidak digunakan** karena termasuk *data leakage* (status resign muncul setelah peserta memutuskan pindah kerja, sehingga tidak valid untuk deteksi dini).
            - Pipeline otomatis melakukan **imputasi**, **IQR capping**, **scaling** (`RobustScaler` / `StandardScaler`), serta **encoding** (`OrdinalEncoder` / `OneHotEncoder`) persis seperti pada data latih.
            - Gunakan hasil prediksi sebagai **alat bantu keputusan (decision support)**, bukan satu-satunya dasar penolakan kandidat.
            """
        )
