import streamlit as st
import pandas as pd
import joblib
import numpy as np

# --- 1. KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="Prediksi Angka Harapan Hidup",
    page_icon="🌍",
    layout="centered"
)

# --- 2. FUNGSI LOAD ASSETS ---
@st.cache_resource
def load_assets():
    # Load semua file pkl
    model = joblib.load('model_final_xgboost.pkl')
    scaler = joblib.load('scaler (2).pkl')
    features = joblib.load('feature_columns.pkl')
    le_country = joblib.load('label_encoder_2.pkl')
    
    # Mengambil daftar negara langsung dari LabelEncoder agar sinkron 100%
    list_negara = le_country.classes_.tolist()
    
    return model, scaler, features, le_country, list_negara

# Eksekusi Load
try:
    model, scaler, features, le_country, list_negara = load_assets()
except Exception as e:
    st.error(f"Error loading assets: {e}")
    st.stop()

# --- 3. HEADER ---
st.title("📊 AI Life Expectancy Predictor")
st.markdown("Aplikasi ini memprediksi angka harapan hidup berdasarkan faktor sosio-ekonomi menggunakan model **XGBoost**.")
st.divider()

# --- 4. INPUT FORM ---
with st.form("prediction_form"):
    st.subheader("📝 Masukkan Data")
    
    col1, col2 = st.columns(2)
    
    inputs = {}
    
    with col1:
        # Dropdown Negara (Otomatis Tulisan)
        selected_country = st.selectbox("Pilih Negara", options=list_negara)
        # Konversi Tulisan -> Angka secara internal
        country_encoded = le_country.transform([selected_country])[0]
        
        # Input Gender
        gender_display = st.selectbox("Jenis Kelamin", options=["Laki-laki", "Perempuan"])
        gender_encoded = 1 if gender_display == "Laki-laki" else 0

    with col2:
        # Input Tahun
        year_input = st.number_input("Tahun", min_value=2000, max_value=2026, value=2024)

    st.write("---")
    
    # Input fitur lainnya secara dinamis sesuai daftar 'features'
    # Kita buat 2 kolom lagi untuk fitur numerik sisanya
    num_cols = st.columns(2)
    
    # Filter fitur yang belum diinput secara manual di atas
    manual_features = ['Country', 'Gender', 'Year']
    other_features = [f for f in features if f not in manual_features]
    
    for i, col_name in enumerate(other_features):
        with num_cols[i % 2]:
            inputs[col_name] = st.number_input(f"{col_name}", value=0.0, format="%.2f")

    # Masukkan data manual ke dictionary inputs
    inputs['Country'] = country_encoded
    inputs['Gender'] = gender_encoded
    inputs['Year'] = year_input

    # Tombol Submit
    submit_button = st.form_submit_button("💡 Hitung Prediksi")

# --- 5. LOGIKA PREDIKSI ---
if submit_button:
    # Mengubah dictionary ke DataFrame dengan urutan kolom yang benar (sesuai 'features')
    df_input = pd.DataFrame([inputs])[features]
    
    # Scaling data
    df_scaled = scaler.transform(df_input)
    
    # Predict
    prediction = model.predict(df_scaled)
    
    # Tampilkan Hasil
    st.success("✅ Analisis Berhasil")
    
    # Gunakan Container untuk hasil yang cantik
    res_box = st.container()
    res_box.metric(
        label=f"Estimasi Angka Harapan Hidup di {selected_country}", 
        value=f"{prediction[0]:.2f} Tahun"
    )
    
    # Visualisasi Tambahan
    st.info(f"Model menggunakan data {selected_country} (Internal Code: {country_encoded})")

# --- 6. FOOTER ---
st.divider()
st.caption("Dibuat untuk Tugas Akhir / Research | 2026")