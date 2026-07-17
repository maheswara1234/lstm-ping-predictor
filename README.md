# Sistem Prediksi Dini Fluktuasi Jaringan (Ping Spikes) dengan LSTM

Proyek ini adalah implementasi _End-to-End Machine Learning Pipeline_ untuk memprediksi lonjakan latensi jaringan (_ping spikes_) pada sesi _game multiplayer_ P2P. Sistem memanfaatkan analisis deret waktu (_time-series_) menggunakan arsitektur **Long Short-Term Memory (LSTM)**.

Dikembangkan sebagai pemenuhan Proyek Akhir / UAS mata kuliah Pembelajaran Mesin.

---

## Ringkasan Proyek

Sistem ini secara aktif merekam metrik telemetri lokal (Ping, Jitter, utilitas CPU/RAM, dan kecepatan paket data), memprosesnya menjadi format _sliding window_ 3D, dan menggunakan model Deep Learning untuk memprediksi latensi jaringan 5 detik ke depan. Jika terdeteksi anomali, sistem akan memberikan peringatan dini (_early warning_) melalui dasbor interaktif.

- **Metode:** Time-Series Forecasting (Supervised Learning)
- **Model Utama:** LSTM Neural Network
- **Model Baseline:** Random Forest Regressor
- **Dataset:** Kustom (Data telemetri jaringan lokal, ~47.000 baris observasi)

## Arsitektur Sistem

Proyek ini terdiri dari 3 modul utama:

1. `telemetry_collector.py`: Skrip _background process_ untuk mengakuisisi data jaringan secara _live_ menggunakan paket `psutil` dan `ping3`.
2. `train_model.py`: _Pipeline preprocessing_ (Interpolasi, Min-Max Scaling, Sliding Window) dan pelatihan model evaluasi (MAE & RMSE).
3. `app_dashboard.py`: Dasbor inferensi _real-time_ menggunakan Streamlit untuk memvisualisasikan prediksi AI secara langsung.

## Panduan Instalasi & Eksekusi

### 1. Kebutuhan Sistem (Prerequisites)

Pastikan Python 3.11 atau lebih baru telah terinstal. Instal seluruh dependensi pustaka dengan menjalankan:

```bash
pip install pandas numpy scikit-learn tensorflow joblib psutil ping3 streamlit
```

### 2. Akuisisi Data (Opsional)

Jika ingin mengumpulkan dataset jaringanmu sendiri:
`python telemetry_collector.py`
_(Tekan CTRL+C untuk menghentikan rekaman. Hasil akan disimpan sebagai .csv)_

### 3. Pelatihan Model (Training)

Untuk melatih ulang model LSTM dan Random Forest berdasarkan file CSV yang ada di direktori:
`python train_model.py`
_(Akan menghasilkan file model_lstm_jaringan.keras dan scaler_jaringan.pkl)_

### 4. Menjalankan Radar Inferensi (Deployment)

Untuk membuka dasbor peringatan dini secara _real-time_ di peramban web:
`streamlit run app_dashboard.py`

## Hasil Evaluasi Model

Berdasarkan uji coba temporal _(Train-Val-Test Split)_, model LSTM terbukti mengungguli algoritma konvensional dalam menangkap pola sekuensial latensi:

- **Random Forest Baseline** -> MAE: 0.00619 | RMSE: 0.03113

- **LSTM Neural Network** -> MAE: 0.00561 | RMSE: 0.02936
  _(Tingkat kesalahan rata-rata prediksi LSTM di dunia nyata hanya berkisar ~1.5 milidetik)_

# Penulis

Nama: Muhammad Maheswara Syihab Iskandar

NIM: A11.2024.15716

Program Studi: Teknik Informatika

Universitas: Universitas Dian Nuswantoro
