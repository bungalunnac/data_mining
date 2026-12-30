import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="CardioCheck | Fitur A", layout="wide")
ROOT = Path(__file__).resolve().parents[2]

def cari(nama):
    hasil = [p for p in ROOT.rglob(nama) if "arsip" not in str(p).lower()]
    hasil.sort(key=lambda p: "fitur_a" not in str(p).lower())
    return hasil[0] if hasil else None

def wajib(nama):
    p = cari(nama)
    if p is None:
        st.error(f"File {nama} tidak ditemukan di repo.")
        st.stop()
    return p

@st.cache_resource
def muat_model():
    sys.path.insert(0, str(wajib("data_preprocessing.py").parent))
    return joblib.load(wajib("best_model.pkl"))

@st.cache_data
def muat_data():
    return pd.read_csv(wajib("heart_2020_cleaned.csv")).drop_duplicates()

def gambar(nama):
    p = cari(nama)
    if p:
        st.image(str(p))
    else:
        st.info(f"{nama} belum ada di repo.")

st.title("Fitur A: Skrining Penyakit Jantung")
tab_eda, tab_demo, tab_eval, tab_int, tab_dok = st.tabs(
    ["Dashboard EDA", "Demo Model", "Evaluasi", "Interpretasi", "Dokumentasi"])

df = muat_data()
AGE = ["18-24","25-29","30-34","35-39","40-44","45-49","50-54","55-59","60-64","65-69","70-74","75-79","80 or older"]
GEN = ["Poor","Fair","Good","Very good","Excellent"]

with tab_eda:
    a, b, c = st.columns(3)
    a.metric("Baris (tanpa duplikat)", f"{len(df):,}")
    b.metric("Atribut", df.shape[1] - 1)
    c.metric("Proporsi penyakit jantung", f"{(df.HeartDisease == 'Yes').mean():.2%}")
    kat = st.selectbox("Persentase penyakit jantung menurut",
                       [k for k in df.select_dtypes(exclude="number").columns if k != "HeartDisease"],
                       index=0)
    urut = {"AgeCategory": AGE, "GenHealth": GEN}.get(kat)
    t = df.assign(persen=(df.HeartDisease == "Yes") * 100).groupby(kat)["persen"].mean().reset_index()
    st.plotly_chart(px.bar(t, x=kat, y="persen", category_orders={kat: urut} if urut else None))
    num = st.selectbox("Distribusi atribut numerik", ["BMI", "PhysicalHealth", "MentalHealth", "SleepTime"])
    h = df.groupby(["HeartDisease", num]).size().rename("jumlah").reset_index()
    h["persen"] = h["jumlah"] / h.groupby("HeartDisease")["jumlah"].transform("sum") * 100
    st.plotly_chart(px.histogram(h, x=num, y="persen", color="HeartDisease", nbins=40,
                                 histfunc="sum", barmode="overlay"))
    st.caption("Persentase dihitung di dalam tiap kelas. Hubungan bersifat asosiasi, bukan sebab-akibat.")

with tab_demo:
    model = muat_model()
    ya = {"No": "Tidak", "Yes": "Ya"}
    with st.form("isian"):
        k1, k2, k3 = st.columns(3)
        x = {}
        x["Sex"] = k1.selectbox("Jenis kelamin", ["Female", "Male"],
                                format_func={"Female": "Perempuan", "Male": "Laki-laki"}.get)
        x["AgeCategory"] = k1.selectbox("Kelompok usia", AGE, index=5)
        x["Race"] = k1.selectbox("Ras (kategori dataset)", sorted(df.Race.unique()))
        tinggi = k1.number_input("Tinggi badan (cm)", 100, 230, 165)
        berat = k1.number_input("Berat badan (kg)", 30, 250, 65)
        x["GenHealth"] = k2.selectbox("Kesehatan umum (penilaian sendiri)", GEN, index=2)
        x["PhysicalHealth"] = k2.slider("Hari kesehatan fisik terganggu (30 hari terakhir)", 0, 30, 0)
        x["MentalHealth"] = k2.slider("Hari kesehatan mental terganggu (30 hari terakhir)", 0, 30, 0)
        x["SleepTime"] = k2.slider("Jam tidur per hari", 1, 24, 7)
        x["Diabetic"] = k2.selectbox("Diabetes", ["No", "No, borderline diabetes", "Yes", "Yes (during pregnancy)"],
                                     format_func={"No": "Tidak", "No, borderline diabetes": "Ambang diabetes",
                                                  "Yes": "Ya", "Yes (during pregnancy)": "Ya, saat hamil"}.get)
        for kolom, label in [("Smoking", "Pernah merokok minimal 100 batang"), ("AlcoholDrinking", "Peminum alkohol berat"),
                             ("Stroke", "Pernah stroke"), ("DiffWalking", "Sulit berjalan atau naik tangga"),
                             ("PhysicalActivity", "Aktif fisik 30 hari terakhir"), ("Asthma", "Asma"),
                             ("KidneyDisease", "Penyakit ginjal"), ("SkinCancer", "Kanker kulit")]:
            x[kolom] = k3.radio(label, ["No", "Yes"], format_func=ya.get, horizontal=True)
        kirim = st.form_submit_button("Periksa")
    if kirim:
        x["BMI"] = berat / (tinggi / 100) ** 2
        data = pd.DataFrame([x])[[c for c in df.columns if c != "HeartDisease"]]
        skor = model.predict_proba(data)[0, 1]
        st.write(f"BMI: **{x['BMI']:.1f}**")
        if skor >= 0.5:
            st.error("Terindikasi berisiko. Sebaiknya periksakan diri ke tenaga kesehatan.")
        else:
            st.success("Tidak terindikasi oleh model. Ini tidak berarti pasti bebas penyakit.")
        st.caption("Pada data uji, model menemukan sekitar 81% kasus, dan sekitar 22% yang ditandai memang tercatat sakit.")

        # nilai SHAP dihitung dengan TreeSHAP bawaan LightGBM
        B = model[:-1].transform(data)
        kontrib = model[-1].booster_.predict(B, pred_contrib=True)[0][:-1]
        nama = [n.split("__", 1)[1] for n in model.named_steps["pre"].get_feature_names_out()]
        asal = [n.split("_")[0] if n.startswith(("Sex_", "Race_", "Diabetic_")) else n for n in nama]
        s = pd.Series(kontrib, index=asal).groupby(level=0).sum()
        s = s.reindex(s.abs().sort_values().index).tail(8)
        st.subheader("Atribut yang paling memengaruhi hasil ini")
        st.plotly_chart(px.bar(x=s.values, y=s.index, orientation="h",
                               labels={"x": "kontribusi (positif menaikkan risiko)", "y": ""}))

with tab_eval:
    st.write("Model final: **LightGBM + undersampling**, dipilih untuk mengutamakan recall.")
    uji = pd.read_csv(cari("hasil_uji_balanced.csv") or wajib("hasil_uji.csv"))
    st.subheader("Data uji")
    st.dataframe(uji, hide_index=True)
    m = st.selectbox("Bandingkan metrik", [c for c in ["recall", "precision", "f1", "pr_auc", "roc_auc", "balanced_acc", "akurasi"] if c in uji])
    st.plotly_chart(px.bar(uji, x="model", y=m, color="skenario", barmode="group"))
    gambar("kurva_roc_pr.png")
    gambar("confusion_matrix.png")
    st.subheader("Validasi silang")
    st.dataframe(pd.read_csv(wajib("hasil_cv.csv")), hide_index=True)
    st.subheader("Tanpa GenHealth")
    st.dataframe(pd.read_csv(wajib("hasil_ablasi_genhealth.csv")), hide_index=True)

with tab_int:
    imp = pd.read_csv(wajib("shap_importance.csv"))
    st.plotly_chart(px.bar(imp.iloc[::-1], x="rata_rata_abs_shap", y="atribut", orientation="h", height=550))
    st.markdown("""
- **Usia** paling berpengaruh, disusul penilaian kesehatan umum, jenis kelamin, merokok, dan diabetes.
- GenHealth dinilai sendiri oleh responden dan bisa mencerminkan penyakit yang sudah ada.
- Pengaruh ini menggambarkan cara model mengambil keputusan, bukan sebab-akibat.
""")
    gambar("shap_beeswarm.png")
    gambar("shap_waterfall.png")

    st.subheader("Perbandingan interpretabilitas")
    st.markdown("**Decision Tree:** aturan if-then yang bisa dibaca langsung.")
    gambar("dt_pohon.png")
    if cari("dt_aturan.txt"):
        with st.expander("Lihat aturan dalam bentuk teks"):
            st.code(cari("dt_aturan.txt").read_text(), language=None)
    st.markdown("**Naive Bayes:** rasio peluang tiap nilai atribut antara kelompok sakit dan tidak sakit.")
    gambar("nb_rasio.png")
    st.markdown("**KNN:** tidak punya model eksplisit, penjelasannya hanya per orang lewat tetangga terdekat.")
    if cari("knn_contoh.txt"):
        st.code(cari("knn_contoh.txt").read_text(), language=None)

with tab_dok:
    st.markdown("""
**Dataset:** Personal Key Indicators of Heart Disease (Pytlak, Kaggle), turunan survei BRFSS 2020 CDC.

**Metode:** hapus duplikat, clipping BMI dan SleepTime (persentil 1 dan 99 data latih), encoding, standardisasi,
split 80/20 stratified, tuning, lalu perbandingan KNN, Decision Tree, Naive Bayes, dan LightGBM.

**Cara pakai:** buka tab *Demo Model*, isi kuesioner, lalu tekan *Periksa*.

**Keterbatasan:** data berasal dari laporan responden sendiri, targetnya penyakit yang sudah ada (bukan prediksi
masa depan), precision rendah, dan model belum divalidasi secara klinis maupun pada populasi Indonesia.
""")
