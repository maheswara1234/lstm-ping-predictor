import streamlit as st
import numpy as np
import time
import psutil
from ping3 import ping
import joblib
from tensorflow.keras.models import load_model
from collections import deque
import pandas as pd

# ==========================================
# 1. KONFIGURASI SISTEM
# ==========================================
st.set_page_config(page_title="Radar Ping LSTM", page_icon="📡", layout="wide")
st.title("📡 Sistem Peringatan Dini Fluktuasi Jaringan (LSTM)")
st.markdown("Dasbor inferensi *real-time* memprediksi anomali latensi 5 detik sebelum terjadi.")

TARGET_IP = "8.8.8.8"
INTERVAL = 0.5
LOOK_BACK = 10
THRESHOLD_LAG = 100.0 # Batas toleransi ping (ms)

# ==========================================
# 2. MEMUAT OTAK AI (CACHING)
# ==========================================
@st.cache_resource
def load_system():
    try:
        model = load_model('model_lstm_jaringan.keras')
        scaler = joblib.load('scaler_jaringan.pkl')
        return model, scaler
    except Exception as e:
        st.error(f"Gagal memuat model/scaler. Pastikan file ada di folder yang sama. Error: {e}")
        st.stop()

model, scaler = load_system()

# ==========================================
# 3. ANTARMUKA PENGGUNA (UI PLACEHOLDERS)
# ==========================================
col1, col2, col3 = st.columns(3)
ui_aktual = col1.empty()
ui_prediksi = col2.empty()
ui_status = col3.empty()

st.subheader("Grafik Latensi Real-Time")
ui_chart = st.empty()

# Tombol kontrol
if 'run_inference' not in st.session_state:
    st.session_state.run_inference = False

def toggle_run():
    st.session_state.run_inference = not st.session_state.run_inference

st.button("Mulai / Hentikan Radar", on_click=toggle_run)

# ==========================================
# 4. LOGIK INFERENSI BERKELANJUTAN
# ==========================================
def get_net_io():
    io = psutil.net_io_counters()
    return io.bytes_sent, io.bytes_recv

if st.session_state.run_inference:
    # Buffer memori untuk menyimpan 10 baris terakhir (Sliding Window)
    window_data = deque(maxlen=LOOK_BACK)
    chart_data = deque(maxlen=50) # Untuk visualisasi 25 detik terakhir
    
    prev_sent, prev_recv = get_net_io()
    prev_ping = 0.0
    
    with st.spinner("Mengumpulkan 10 matriks awal (5 detik)..."):
        while st.session_state.run_inference:
            start_time = time.time()
            
            # Ekstraksi Sensor Lokal
            cpu_usage = psutil.cpu_percent(interval=None)
            ram_usage = psutil.virtual_memory().percent
            
            curr_sent, curr_recv = get_net_io()
            bytes_sent_ps = (curr_sent - prev_sent) / INTERVAL
            bytes_recv_ps = (curr_recv - prev_recv) / INTERVAL
            prev_sent, prev_recv = curr_sent, curr_recv
            
            ping_sec = ping(TARGET_IP, timeout=INTERVAL)
            current_ping = round(ping_sec * 1000, 2) if ping_sec else (prev_ping + 50.0) # Penalti RTO
            
            jitter = round(abs(current_ping - prev_ping), 2)
            prev_ping = current_ping
            
            # Susun Array (Urutan harus persis sama dengan saat training!)
            # ['Ping_ms', 'Jitter_ms', 'Bytes_Sent_ps', 'Bytes_Recv_ps', 'CPU_Usage', 'RAM_Usage']
            current_row = [current_ping, jitter, bytes_sent_ps, bytes_recv_ps, cpu_usage, ram_usage]
            window_data.append(current_row)
            
            # Jika buffer memori sudah penuh (10 baris), jalankan tebakan AI
            if len(window_data) == LOOK_BACK:
                # Normalisasi (Min-Max)
                data_array = np.array(window_data)
                data_scaled = scaler.transform(data_array)
                
                # Bentuk matriks 3D (1, 10, 6)
                X_input = np.expand_dims(data_scaled, axis=0)
                
                # Inferensi LSTM
                pred_scaled = model.predict(X_input, verbose=0)
                
                # Denormalisasi (Mengembalikan nilai dari 0-1 menjadi milidetik riil)
                dummy_array = np.zeros((1, 6))
                dummy_array[0, 0] = pred_scaled[0, 0]
                pred_real = round(scaler.inverse_transform(dummy_array)[0, 0], 2)
                
                # Update Antarmuka
                ui_aktual.metric("Ping Aktual Saat Ini", f"{current_ping} ms", f"CPU: {cpu_usage}%")
                ui_prediksi.metric("Prediksi AI (Detik Depan)", f"{pred_real} ms")
                
                if pred_real >= THRESHOLD_LAG:
                    ui_status.error("⚠️ PERINGATAN: POTENSI LAG TERDETEKSI!")
                else:
                    ui_status.success("✅ Jaringan Diprediksi Stabil.")
                
                # Update Grafik
                chart_data.append({"Waktu": time.strftime("%H:%M:%S"), "Aktual": current_ping, "Prediksi": pred_real})
                df_chart = pd.DataFrame(chart_data).set_index("Waktu")
                ui_chart.line_chart(df_chart, color=["#0000FF", "#FF0000"])
            
            # Kompensasi jeda interval
            elapsed = time.time() - start_time
            time.sleep(max(0.0, INTERVAL - elapsed))