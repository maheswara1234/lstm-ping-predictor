import pandas as pd
import numpy as np
import glob
import joblib
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# ==========================================
# 1. PREPROCESSING (Re-run Otomatis)
# ==========================================
print("[1/4] Memuat dan memproses data...")
csv_files = glob.glob("*.csv")
df_list = [pd.read_csv(f) for f in csv_files]
df = pd.concat(df_list, ignore_index=True)

df['Timestamp'] = pd.to_datetime(df['Timestamp'])
df = df.sort_values('Timestamp').reset_index(drop=True)

# ---> SOLUSI PENAMBALAN DATA BOLONG (RTO) <---
# Menggunakan interpolasi linear untuk mengisi nilai NaN
# limit_direction='both' memastikan jika ada RTO di baris paling awal/akhir, tetap terisi
df = df.interpolate(method='linear', limit_direction='both')

features = ['Ping_ms', 'Jitter_ms', 'Bytes_Sent_ps', 'Bytes_Recv_ps', 'CPU_Usage', 'RAM_Usage']
data_numeric = df[features].values

scaler = MinMaxScaler(feature_range=(0, 1))
data_scaled = scaler.fit_transform(data_numeric)
joblib.dump(scaler, 'scaler_jaringan.pkl') # Update scaler terbaru

# Membuat Sliding Window 3D
def create_sequences(data, look_back=10):
    X, y = [], []
    for i in range(len(data) - look_back):
        X.append(data[i:(i + look_back)])
        y.append(data[i + look_back, 0]) # Index 0 adalah Ping_ms
    return np.array(X), np.array(y)

X, y = create_sequences(data_scaled, look_back=10)

# ==========================================
# 2. DATA SPLITTING (Temporal Split)
# ==========================================
# Kita tidak boleh mengacak data (train_test_split biasa) agar urutan waktu tidak rusak.
print("[2/4] Membagi data menjadi Train, Validation, dan Test...")
train_size = int(len(X) * 0.70)
val_size = int(len(X) * 0.15)

X_train, y_train = X[:train_size], y[:train_size]
X_val, y_val = X[train_size:train_size+val_size], y[train_size:train_size+val_size]
X_test, y_test = X[train_size+val_size:], y[train_size+val_size:]

# ==========================================
# 3. TRAINING: RANDOM FOREST (Baseline)
# ==========================================
print("\n[3/4] Melatih Random Forest (Model Baseline)...")
# Random Forest tidak bisa menerima matriks 3D, jadi kita ratakan (flatten) menjadi 2D
X_train_rf = X_train.reshape(X_train.shape[0], -1)
X_test_rf = X_test.reshape(X_test.shape[0], -1)

rf_model = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
rf_model.fit(X_train_rf, y_train)

# Evaluasi RF
rf_predictions = rf_model.predict(X_test_rf)
rf_mae = mean_absolute_error(y_test, rf_predictions)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_predictions))
print(f"-> Metrik RF | MAE: {rf_mae:.5f} | RMSE: {rf_rmse:.5f}")

# ==========================================
# 4. TRAINING: LSTM (Model Utama)
# ==========================================
print("\n[4/4] Melatih LSTM Neural Network...")
lstm_model = Sequential()
# Layer Input & LSTM Pertama
lstm_model.add(LSTM(64, input_shape=(X_train.shape[1], X_train.shape[2]), return_sequences=False))
# Layer Dropout untuk mencegah Overfitting (menghafal data)
lstm_model.add(Dropout(0.2))
# Layer Output (Menebak 1 nilai latensi)
lstm_model.add(Dense(1))

lstm_model.compile(optimizer='adam', loss='mse', metrics=['mae'])

# Proses pelatihan (Epochs=10 sudah cukup untuk dataset sebesar ini sebagai permulaan)
history = lstm_model.fit(
    X_train, y_train, 
    validation_data=(X_val, y_val), 
    epochs=10, 
    batch_size=64, 
    verbose=1
)

# Evaluasi LSTM di Data Test (Data masa depan yang belum pernah dilihat model)
lstm_predictions = lstm_model.predict(X_test)
lstm_mae = mean_absolute_error(y_test, lstm_predictions)
lstm_rmse = np.sqrt(mean_squared_error(y_test, lstm_predictions))

print("\n=== KESIMPULAN EVALUASI AKHIR ===")
print(f"Random Forest MAE : {rf_mae:.5f} | RMSE: {rf_rmse:.5f}")
print(f"Model LSTM    MAE : {lstm_mae:.5f} | RMSE: {lstm_rmse:.5f}")

# Simpan model untuk dipakai di UI/Dashboard nanti
lstm_model.save('model_lstm_jaringan.keras')
print("\n[*] Model berhasil dilatih dan disimpan sebagai 'model_lstm_jaringan.keras'!")