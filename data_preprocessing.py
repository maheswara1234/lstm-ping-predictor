import pandas as pd
import numpy as np
import glob
from sklearn.preprocessing import MinMaxScaler
import joblib # Untuk menyimpan model scaler

# ==========================================
# 1. MENGGABUNGKAN SEMUA DATASET
# ==========================================
print("[*] Mencari dan menggabungkan file CSV...")
csv_files = glob.glob("*.csv") # Mengambil semua file CSV di folder ini

df_list = []
for file in csv_files:
    df_temp = pd.read_csv(file)
    df_list.append(df_temp)

# Gabungkan menjadi satu tabel raksasa
df = pd.concat(df_list, ignore_index=True)

# Urutkan berdasarkan waktu agar sekuensialnya tidak rusak
df['Timestamp'] = pd.to_datetime(df['Timestamp'])
df = df.sort_values('Timestamp').reset_index(drop=True)
print(f"[*] Total data berhasil digabung: {df.shape[0]} baris.")

# ==========================================
# 2. SELEKSI FITUR & NORMALISASI (SCALING)
# ==========================================
print("[*] Melakukan normalisasi skala (Min-Max Scaling)...")
# Kita drop Timestamp karena tidak bisa dimasukkan ke hitungan neural network
features = ['Ping_ms', 'Jitter_ms', 'Bytes_Sent_ps', 'Bytes_Recv_ps', 'CPU_Usage', 'RAM_Usage']
data_numeric = df[features].values

# Inisialisasi dan fit scaler
scaler = MinMaxScaler(feature_range=(0, 1))
data_scaled = scaler.fit_transform(data_numeric)

# Simpan scaler untuk dipakai saat deployment nanti! (Sangat Penting)
joblib.dump(scaler, 'scaler_jaringan.pkl')

# ==========================================
# 3. FEATURE ENGINEERING: SLIDING WINDOW
# ==========================================
# look_back = berapa banyak baris (waktu) ke belakang untuk melihat pola
# Karena 1 baris = 0.5 detik. Maka 10 baris = 5 detik ke belakang.
def create_sequences(data, look_back=10):
    X, y = [], []
    for i in range(len(data) - look_back):
        # Ambil data dari i sampai i+look_back (Semua fitur)
        X.append(data[i:(i + look_back)])
        
        # Target (y) adalah Ping_ms (kolom indeks ke-0) pada baris selanjutnya
        y.append(data[i + look_back, 0]) 
    return np.array(X), np.array(y)

print("[*] Membuat format 3D Sliding Window...")
X, y = create_sequences(data_scaled, look_back=10)

print("\n=== HASIL AKHIR PREPROCESSING ===")
print(f"Bentuk Input (X)  : {X.shape} -> (Samples, Time Steps, Features)")
print(f"Bentuk Target (y) : {y.shape} -> (Samples,)")