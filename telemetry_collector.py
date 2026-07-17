import time
import csv
import psutil
from ping3 import ping
from datetime import datetime

# ==========================================
# KONFIGURASI
# ==========================================
TARGET_IP = "8.8.8.8"  # IP Google DNS sebagai default. Bisa diganti IP server game.
INTERVAL = 0.5         # Waktu jeda perekaman (0.5 detik = 500ms)
CSV_FILENAME = "Telemetri_Jaringan.csv"

def get_network_io():
    """Mengambil total bytes sent & recv saat ini"""
    net_io = psutil.net_io_counters()
    return net_io.bytes_sent, net_io.bytes_recv

def main():
    # Menyiapkan file CSV dan Header
    headers = [
        "Timestamp", "Ping_ms", "Jitter_ms", 
        "Bytes_Sent_ps", "Bytes_Recv_ps", 
        "CPU_Usage", "RAM_Usage"
    ]
    
    with open(CSV_FILENAME, mode='a', newline='') as file:
        writer = csv.writer(file)
        # Tulis header jika file masih baru (kosong)
        if file.tell() == 0:
            writer.writerow(headers)
            
        print(f"[*] Mulai merekam telemetri ke {CSV_FILENAME}...")
        print("[*] Tekan CTRL+C untuk berhenti.\n")
        
        # Variabel untuk kalkulasi selisih waktu/data
        prev_sent, prev_recv = get_network_io()
        prev_ping = None
        
        try:
            while True:
                start_time = time.time()
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                
                # 1. Ambil Metrik Sistem
                cpu_usage = psutil.cpu_percent(interval=None)
                ram_usage = psutil.virtual_memory().percent
                
                # 2. Kalkulasi Kecepatan Jaringan (Bytes per interval)
                curr_sent, curr_recv = get_network_io()
                bytes_sent_ps = (curr_sent - prev_sent) / INTERVAL
                bytes_recv_ps = (curr_recv - prev_recv) / INTERVAL
                prev_sent, prev_recv = curr_sent, curr_recv
                
                # 3. Ambil Latensi (Ping)
                ping_sec = ping(TARGET_IP, timeout=INTERVAL)
                
                if ping_sec is not None and ping_sec is not False:
                    current_ping = round(ping_sec * 1000, 2) # Ubah ke milidetik
                    
                    # Kalkulasi Jitter (Selisih ping absolut)
                    if prev_ping is not None:
                        jitter = round(abs(current_ping - prev_ping), 2)
                    else:
                        jitter = 0.0
                    
                    prev_ping = current_ping
                else:
                    # Request Timed Out (RTO) / Disconnect
                    current_ping = None
                    jitter = None
                    prev_ping = None
                
                # 4. Simpan ke CSV
                row = [
                    timestamp, current_ping, jitter, 
                    round(bytes_sent_ps, 2), round(bytes_recv_ps, 2), 
                    cpu_usage, ram_usage
                ]
                writer.writerow(row)
                
                # Paksa tulis ke disk agar data tidak hilang jika program tertutup paksa
                file.flush() 
                
                # 5. Kontrol Interval (Kompensasi waktu eksekusi kode)
                elapsed_time = time.time() - start_time
                sleep_time = max(0.0, INTERVAL - elapsed_time)
                time.sleep(sleep_time)
                
        except KeyboardInterrupt:
            print("\n[*] Perekaman dihentikan oleh pengguna. Data aman di CSV.")

if __name__ == "__main__":
    main()