import json
import os
import subprocess
import sys

import joblib
import pandas as pd
import streamlit as st

from fitur import FITUR  # fitur.py wajib satu folder dengan model (dipakai pipeline saat prediksi)

st.set_page_config(page_title="GinjalCheck", page_icon="🩺", layout="centered")
BASE = os.path.dirname(os.path.abspath(__file__))


@st.cache_resource
def muat_model():
    path = os.path.join(BASE, "model_batu_ginjal.pkl")
    try:
        return joblib.load(path)
    except Exception:
        # file .pkl tidak cocok dengan versi scikit-learn di server -> latih ulang otomatis (beberapa detik)
        subprocess.run([sys.executable, os.path.join(BASE, "train.py")], cwd=BASE, check=True,
                       capture_output=True)
        return joblib.load(path)


@st.cache_data
def muat_metrik():
    with open(os.path.join(BASE, "metrik.json"), encoding="utf-8") as f:
        return json.load(f)


model, metrik = muat_model(), muat_metrik()
rentang, median = metrik["rentang_data"], metrik["median_data"]
info = metrik["model"][metrik["terbaik"]]

st.title("🩺 GinjalCheck")
st.caption("Skrining risiko pembentukan batu ginjal dari hasil analisis urine "
           "(Machine Learning, Praktikum Bab 14)")
st.warning("Aplikasi ini **alat belajar**, bukan alat diagnosis. Hasilnya tidak menggantikan "
           "pemeriksaan dokter, USG, atau CT scan.")

tab_prediksi, tab_model, tab_panduan = st.tabs(["Prediksi", "Tentang Model", "Panduan Input"])

with tab_prediksi:
    with st.form("form_urine"):
        c1, c2 = st.columns(2)
        gravity = c1.number_input("Specific gravity", 1.000, 1.060, round(median["gravity"], 3),
                                  0.001, format="%.3f")
        ph = c2.number_input("pH urine", 4.0, 9.0, round(median["ph"], 2), 0.01)
        osmo = c1.number_input("Osmolaritas (mOsm/kg)", 50, 1500, int(median["osmo"]), 1)
        cond = c2.number_input("Konduktivitas (mMho)", 1.0, 50.0, round(median["cond"], 1), 0.1)
        urea = c1.number_input("Urea (mmol/L)", 10, 800, int(median["urea"]), 1)
        calc = c2.number_input("Kalsium (mmol/L)", 0.1, 20.0, round(median["calc"], 2), 0.01)
        kirim = st.form_submit_button("Prediksi", type="primary", width="stretch")

    if kirim:
        data = pd.DataFrame([[gravity, ph, osmo, cond, urea, calc]], columns=FITUR)
        prob = float(model.predict_proba(data)[0, 1])

        luar = [k for k, v in zip(FITUR, data.iloc[0]) if not rentang[k][0] <= v <= rentang[k][1]]
        if luar:
            st.info("Nilai di luar rentang data latih untuk: **" + ", ".join(luar) +
                    "**. Prediksi untuk nilai di luar rentang kurang bisa diandalkan.")

        if prob >= 0.65:
            st.error(f"Risiko **TINGGI** ({prob:.0%})")
            saran = "Pola urine mirip sampel dengan kristal kalsium oksalat. Disarankan konsultasi ke dokter."
        elif prob >= 0.35:
            st.warning(f"Risiko **SEDANG** ({prob:.0%})")
            saran = "Hasil belum tegas. Perbanyak minum air putih dan pertimbangkan pemeriksaan lanjutan."
        else:
            st.success(f"Risiko **RENDAH** ({prob:.0%})")
            saran = "Pola urine lebih mirip sampel tanpa kristal. Tetap jaga asupan cairan."
        st.progress(min(max(prob, 0.0), 1.0))
        st.write(saran)
        st.caption("Probabilitas = peluang sampel termasuk kelas 'ada kristal kalsium oksalat'. "
                   "Batas kategori (35% dan 65%) hanya untuk tampilan.")

with tab_model:
    st.subheader(f"Model terpilih: {metrik['terbaik']}")
    st.write(f"Dilatih pada **{metrik['n_data']} sampel urine** "
             f"({metrik['n_positif']} ada kristal, {metrik['n_data'] - metrik['n_positif']} tidak).")
    cv = info["cv"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Recall", f"{cv['recall']:.2f}")
    k2.metric("Precision", f"{cv['precision']:.2f}")
    k3.metric("F1", f"{cv['f1']:.2f}")
    k4.metric("ROC-AUC", f"{cv['roc_auc']:.2f}")
    st.caption("Rata-rata 5-fold cross-validation diulang 10 kali. Karena datanya hanya 79 sampel, "
               "angka ini cukup bervariasi dan model belum layak dipakai klinis.")
    tabel = pd.DataFrame({n: m["cv"] for n, m in metrik["model"].items()}).T.round(3)
    st.dataframe(tabel, width="stretch")
    st.markdown("**Sumber data:** *urine* dataset (Andrews & Herzberg, 1985; Davison & Hinkley, 1997), "
                "target = ada tidaknya kristal kalsium oksalat pada urine.")

with tab_panduan:
    st.markdown("""
| Input | Arti | Satuan |
|---|---|---|
| Specific gravity | Kepekatan urine dibanding air | tanpa satuan |
| pH | Tingkat keasaman urine | - |
| Osmolaritas | Banyaknya partikel terlarut | mOsm/kg |
| Konduktivitas | Banyaknya ion bermuatan | mMho |
| Urea | Kadar urea | mmol/L |
| Kalsium | Kadar kalsium | mmol/L |

Fitur turunan `log_calc` dan `rasio_calc_urea` dihitung otomatis oleh model.
""")
