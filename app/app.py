import streamlit as st

st.set_page_config(page_title="CardioCheck", layout="wide")
st.title("CardioCheck")
st.write("Alat bantu skrining awal penyakit jantung dari indikator kesehatan berbasis kuesioner.")
st.warning("Ini bukan alat diagnosis. Hasilnya tidak menggantikan pemeriksaan tenaga kesehatan.")
st.subheader("Fitur")
st.markdown("""
- **Fitur A:** klasifikasi status penyakit jantung (pilih di menu samping).
- **Fitur B:** pengelompokan profil faktor risiko (dalam pengerjaan).
""")
