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

BULAN_LABELS = [
    "Januari", "Februari", "Maret", "April", "Mei", "Juni",
    "Juli", "Agustus", "September", "Oktober", "November", "Desember",
]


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
    if col in ("kode_kota", "provinsi_asal"):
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


def clamp(val, min_val, max_val):
    return min(max(val, min_val), max_val)


# ==============================================================================
# INISIALISASI & SIDEBAR
# ==============================================================================
try:
    pipeline, metadata = load_artifacts()
except Exception as exc:
    st.error(f"Gagal memuat model atau metadata: {exc}")
    st.stop()

all_cols = metadata["all_columns"]
active_cols = set(all_cols)
num_stats = metadata["numeric_stats"]
cat_opts = metadata["categorical_options"]
cat_defaults = metadata["categorical_defaults"]
metrics_info = metadata.get("metrics", {})
lib_versions = metadata.get("library_versions", {})
dropped_cols = metadata.get("dropped_columns", [])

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
    if dropped_cols:
        with st.expander(f"Fitur yang Tidak Digunakan ({len(dropped_cols)})"):
            st.caption("Fitur ini tidak masuk dalam model terpilih:")
            st.write(", ".join(f"`{c}`" for c in dropped_cols))
    if lib_versions:
        with st.expander("Versi Environment Model"):
            for k, v in lib_versions.items():
                st.text(f"{k}: {v}")


# ==============================================================================
# HELPER WIDGET DINAMIS (HANYA MERENDER FITUR AKTIF DI METADATA)
# ==============================================================================
def get_default_idx(col: str) -> int:
    opts = cat_opts[col]
    default_val = cat_defaults.get(col)
    return opts.index(default_val) if default_val in opts else 0


def render_selectbox(col: str, label: str, help_text: str | None = None, format_label: bool = True):
    kwargs = {
        "options": cat_opts[col],
        "index": get_default_idx(col),
        "key": f"inp_{col}",
    }
    if help_text:
        kwargs["help"] = help_text
    if format_label:
        kwargs["format_func"] = lambda x, c=col: format_category_label(c, x)
    return st.selectbox(label, **kwargs)


def render_feature_widget(col: str):
    """Merender widget sesuai nama kolom dengan rentang aman berdasarkan metadata."""
    # --- Kategorikal / Ordinal ---
    if col in cat_opts:
        cat_configs = {
            "jenis_kelamin": ("Jenis Kelamin", None, True),
            "pendidikan": ("Jenjang Pendidikan", None, True),
            "status_kuliah": ("Status Perkuliahan", None, True),
            "jurusan": ("Bidang Jurusan", None, True),
            "kode_kota": ("Kode Kota Peserta", None, True),
            "kegiatan_ekstrakurikuler": ("Kegiatan Ekstrakurikuler", None, True),
            "sertifikasi_it": ("Sertifikasi IT", None, True),
            "pengalaman_relevan": ("Pengalaman Relevan", None, True),
            "jeda_pindah_kerja_thn": ("Jeda Pindah Kerja Terakhir (tahun)", None, True),
            "departemen_asal": ("Departemen Asal", None, True),
            "provinsi_asal": ("Provinsi Asal", None, True),
            "tipe_perusahaan": ("Tipe Perusahaan Saat Ini", None, True),
            "ukuran_perusahaan": ("Ukuran Perusahaan (Jumlah Karyawan)", None, False),
            "akses_lamaran_linkedin": (
                "Frekuensi Akses Lamaran LinkedIn",
                "Faktor paling berpengaruh menurut analisis Feature Importance.",
                True,
            ),
            "sumber_info": ("Sumber Informasi Program", None, True),
        }
        label, help_text, fmt = cat_configs.get(col, (col.replace("_", " ").title(), None, True))
        return render_selectbox(col, label, help_text=help_text, format_label=fmt)

    # --- Numerik ---
    s = num_stats[col]
    stat_min = float(s["min"])
    stat_max = float(s["max"])
    stat_med = float(s["median"])

    if col == "indeks_pembangunan_kota":
        mn = float(round(stat_min, 3))
        mx = max(1.0, float(round(stat_max, 3)), mn + 0.001)
        val = clamp(float(round(stat_med, 3)), mn, mx)
        return float(
            st.slider(
                "Indeks Pembangunan Kota (0–1)",
                min_value=mn,
                max_value=mx,
                value=val,
                step=0.001,
                help="Indeks pembangunan kota tempat tinggal peserta (skala 0–1).",
                key=f"inp_{col}",
            )
        )

    if col == "jarak_rumah_ke_kantor_km":
        mn = stat_min
        mx = max(stat_max, mn + 1.0)
        val = clamp(stat_med, mn, mx)
        return float(
            st.slider(
                "Jarak Rumah ke Kantor (km)",
                min_value=mn,
                max_value=mx,
                value=val,
                step=1.0,
                key=f"inp_{col}",
            )
        )

    if col == "lama_pengalaman_thn":
        mn, mx = int(min(0, stat_min)), int(max(21, stat_max))
        val = clamp(int(round(stat_med)), mn, mx)
        return float(
            st.slider(
                "Lama Pengalaman Kerja (tahun)",
                min_value=mn,
                max_value=mx,
                value=val,
                step=1,
                help="0 mewakili '<1 tahun', 21 mewakili '>20 tahun'.",
                key=f"inp_{col}",
            )
        )

    if col == "skor_kepuasan_kerja":
        mn, mx = min(0.0, stat_min), max(100.0, stat_max)
        val = clamp(float(round(stat_med, 1)), mn, mx)
        return float(
            st.slider(
                "Skor Kepuasan Kerja",
                min_value=mn,
                max_value=mx,
                value=val,
                step=0.5,
                help="Rentang data historis: 30.0 – 90.0.",
                key=f"inp_{col}",
            )
        )

    if col == "persentase_kenaikan_gaji":
        mn, mx = min(0.0, stat_min), max(30.0, stat_max)
        val = clamp(float(round(stat_med, 2)), mn, mx)
        return float(
            st.slider(
                "Persentase Kenaikan Gaji (%)",
                min_value=mn,
                max_value=mx,
                value=val,
                step=0.1,
                help="Rentang data historis: 0.0% – 20.0%.",
                key=f"inp_{col}",
            )
        )

    if col == "estimasi_gaji_bulanan_juta":
        mn = 0.1
        mx = max(100.0, stat_max)
        val = clamp(float(round(stat_med, 2)), mn, mx)
        return float(
            st.number_input(
                "Estimasi Gaji Bulanan (Juta Rp)",
                min_value=mn,
                max_value=mx,
                value=val,
                step=0.5,
                key=f"inp_{col}",
            )
        )

    if col == "jam_pelatihan":
        mn = stat_min
        mx = max(stat_max, mn + 1.0)
        val = clamp(float(round(stat_med, 0)), mn, mx)
        return float(
            st.number_input(
                "Jumlah Jam Pelatihan",
                min_value=mn,
                max_value=mx,
                value=val,
                step=1.0,
                key=f"inp_{col}",
            )
        )

    if col == "jumlah_modul_selesai":
        mn = int(stat_min)
        mx = max(int(stat_max), mn + 1)
        val = clamp(int(round(stat_med)), mn, mx)
        return int(
            st.slider(
                "Jumlah Modul Selesai",
                min_value=mn,
                max_value=mx,
                value=val,
                step=1,
                key=f"inp_{col}",
            )
        )

    if col == "skor_tes_awal":
        mn, mx = min(0.0, stat_min), max(100.0, stat_max)
        val = clamp(float(round(stat_med, 1)), mn, mx)
        return float(
            st.slider(
                "Skor Tes Awal (0–100)",
                min_value=mn,
                max_value=mx,
                value=val,
                step=0.1,
                key=f"inp_{col}",
            )
        )

    if col == "bulan_daftar":
        default_bulan = clamp(int(round(stat_med)), 1, 12)
        return int(
            st.selectbox(
                "Bulan Pendaftaran",
                options=list(range(1, 13)),
                index=default_bulan - 1,
                format_func=lambda m: BULAN_LABELS[m - 1],
                key=f"inp_{col}",
            )
        )

    if col == "tahun_daftar":
        year_min = min(2023, int(round(stat_min)))
        year_max = max(2026, int(round(stat_max)))
        year_opts = list(range(year_min, year_max + 1))
        default_year = clamp(int(round(stat_med)), year_min, year_max)
        return int(
            st.selectbox(
                "Tahun Pendaftaran",
                options=year_opts,
                index=year_opts.index(default_year),
                key=f"inp_{col}",
            )
        )

    # Fallback generik jika ada fitur numerik lain di metadata
    label = col.replace("_", " ").title()
    if s.get("is_int", False):
        mn, mx = int(stat_min), max(int(stat_max), int(stat_min) + 1)
        val = clamp(int(round(stat_med)), mn, mx)
        return int(st.number_input(label, min_value=mn, max_value=mx, value=val, step=1, key=f"inp_{col}"))
    mx = max(stat_max, stat_min + 1.0)
    val = clamp(stat_med, stat_min, mx)
    return float(st.number_input(label, min_value=stat_min, max_value=mx, value=val, key=f"inp_{col}"))


# Pengelompokan bagian form (hanya kolom di metadata["all_columns"] yang ditampilkan)
SECTION_DEFS = [
    (
        "Demografi & Pendidikan",
        [
            "jenis_kelamin",
            "pendidikan",
            "status_kuliah",
            "jurusan",
            "kode_kota",
            "indeks_pembangunan_kota",
            "kegiatan_ekstrakurikuler",
            "sertifikasi_it",
            "jarak_rumah_ke_kantor_km",
        ],
    ),
    (
        "Kondisi Pekerjaan Saat Ini & Pencarian Kerja",
        [
            "pengalaman_relevan",
            "lama_pengalaman_thn",
            "jeda_pindah_kerja_thn",
            "departemen_asal",
            "provinsi_asal",
            "tipe_perusahaan",
            "ukuran_perusahaan",
            "akses_lamaran_linkedin",
            "skor_kepuasan_kerja",
            "persentase_kenaikan_gaji",
            "estimasi_gaji_bulanan_juta",
        ],
    ),
    (
        "Aktivitas & Informasi Pendaftaran Pelatihan",
        [
            "jam_pelatihan",
            "jumlah_modul_selesai",
            "skor_tes_awal",
            "sumber_info",
            "bulan_daftar",
            "tahun_daftar",
        ],
    ),
]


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
        f"Menampilkan **{len(all_cols)} fitur terpilih** sesuai model aktif. "
        "Seluruh nilai default diisi menggunakan median (numerik) dan modus (kategorikal) "
        "dari data latih bersih agar form langsung siap diuji."
    )

    listed_cols = {c for _, cols in SECTION_DEFS for c in cols}
    extra_cols = [c for c in all_cols if c not in listed_cols]

    active_sections = []
    for title, cols in SECTION_DEFS:
        visible = [c for c in cols if c in active_cols]
        if visible:
            active_sections.append((title, visible))
    if extra_cols:
        active_sections.append(("Fitur Tambahan Lainnya", extra_cols))

    input_payload = {}

    with st.form("form_prediksi_pindah_kerja"):
        for sec_idx, (sec_title, visible_cols) in enumerate(active_sections, start=1):
            if sec_idx > 1:
                st.divider()
            st.markdown(f"#### {sec_idx}. {sec_title}")
            ui_cols = st.columns(3)
            for i, col_name in enumerate(visible_cols):
                with ui_cols[i % 3]:
                    input_payload[col_name] = render_feature_widget(col_name)

        submitted = st.form_submit_button(
            "Prediksi Sekarang", type="primary", use_container_width=True
        )

    if submitted:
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
   def get_aggregated_feature_importance(pipeline_obj, metadata_obj) -> pd.DataFrame:
    """Menghitung total Gini importance per fitur asli langsung dari model aktif."""
    from sklearn.preprocessing import OneHotEncoder

    if (
        hasattr(pipeline_obj, "named_steps")
        and "prep" in pipeline_obj.named_steps
        and "model" in pipeline_obj.named_steps
    ):
        fitted_prep = pipeline_obj.named_steps["prep"]
        fitted_model = pipeline_obj.named_steps["model"]
        if hasattr(fitted_model, "feature_importances_"):
            raw_imp = fitted_model.feature_importances_
            rows = []
            idx = 0
            for name, trans, cols in fitted_prep.transformers_:
                if name == "remainder" or len(cols) == 0:
                    continue
                if name in ("num", "ord"):
                    for col in cols:
                        rows.append({
                            "fitur": col,
                            "importance": float(raw_imp[idx]),
                        })
                        idx += 1
                elif name == "nom":
                    ohe = None
                    if hasattr(trans, "named_steps"):
                        for step in trans.named_steps.values():
                            if isinstance(step, OneHotEncoder):
                                ohe = step
                                break
                    elif isinstance(trans, OneHotEncoder):
                        ohe = trans
                    if ohe is None:
                        idx = -1
                        break
                    for col, cats in zip(cols, ohe.categories_):
                        n_cats = len(cats)
                        rows.append({
                            "fitur": col,
                            "importance": float(raw_imp[idx : idx + n_cats].sum()),
                        })
                        idx += n_cats
                else:
                    idx = -1
                    break

            if idx == len(raw_imp) and rows:
                return (
                    pd.DataFrame(rows)
                    .sort_values("importance", ascending=False)
                    .reset_index(drop=True)
                )

    # Fallback ke metadata jika ekstraksi langsung dari pipeline tidak tersedia
    fallback = metadata_obj.get("top_15_original_features") or metadata_obj.get("top_10_features", [])
    if fallback:
        return pd.DataFrame(fallback).sort_values("importance", ascending=False).reset_index(drop=True)
    return pd.DataFrame(columns=["fitur", "importance"])


with tab_insight:
    st.subheader(f"{len(all_cols)} Faktor Paling Dominan (Feature Importance)")
    st.caption(
        "Nilai kontribusi di bawah ini diagregasi per kolom asli langsung dari model aktif "
        "(jumlah seluruh nilai kontribusi = 100%)."
    )

    fi_df = get_aggregated_feature_importance(pipeline, metadata)

    if not fi_df.empty:
        fi_plot = fi_df.sort_values(by="importance", ascending=True)

        fig, ax = plt.subplots(figsize=(9.5, max(5.2, len(fi_plot) * 0.42)))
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
            f"Kontribusi {len(fi_df)} Fitur Asli — {metadata.get('model_name', 'Random Forest')}",
            fontweight="bold",
            pad=12,
        )
        ax.set_xlabel("Total Gini Feature Importance")
        ax.set_ylabel("Fitur Asli")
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
            columns={"fitur": "Nama Fitur Asli", "importance": "Gini Importance"}
        )
        fi_display.insert(0, "Peringkat", range(1, len(fi_display) + 1))

        st.dataframe(
            fi_display,
            use_container_width=True,
            hide_index=True,
            height=min(35 * (len(fi_display) + 1) + 4, 620),
            column_config={
                "Gini Importance": st.column_config.NumberColumn(format="%.4f"),
                "Kontribusi (%)": st.column_config.NumberColumn(format="%.2f%%"),
            },
        )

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
