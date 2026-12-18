<h1 align="center">Fraud Detection AI</h1>

<p align="center">
  <b>Penyaring awal indikasi fraud pada transaksi kartu kredit.</b><br>
  Masukkan detail transaksi, dan model Random Forest memberi probabilitas risiko beserta keputusan berdasarkan ambang 15%.
</p>

<p align="center">
  <a href="https://fraud-detection-app-oz629kbvyj8qzc7833krcn.streamlit.app/"><img alt="Buka aplikasi" src="https://img.shields.io/badge/Buka%20aplikasi-streamlit.app-1e3a5f?style=for-the-badge"></a>
</p>

<p align="center">
  <img alt="Bahasa: Python" src="https://img.shields.io/badge/bahasa-Python-1e3a5f?style=flat-square">
  <img alt="Antarmuka: Streamlit" src="https://img.shields.io/badge/antarmuka-Streamlit-ff4b4b?style=flat-square">
  <img alt="Model: Random Forest" src="https://img.shields.io/badge/model-Random%20Forest-f7931e?style=flat-square">
  <img alt="Dependensi: 5" src="https://img.shields.io/badge/dependensi-5-64748b?style=flat-square">
  <a href="LICENSE"><img alt="Lisensi: MIT" src="https://img.shields.io/badge/lisensi-MIT-2f9e6b?style=flat-square"></a>
</p>

<p align="center">
  <img src="docs/preview.png" alt="Tampilan Fraud Detection AI: formulir transaksi, hasil pemeriksaan dengan meter risiko dan ambang 15%, serta riwayat sesi" width="720">
</p>

---

> [!IMPORTANT]
> Proyek ini adalah proof of concept untuk tujuan pembelajaran. Jangan dipakai sebagai sistem keputusan fraud di lingkungan perbankan sungguhan.

## Apa ini?

Penipuan kartu kredit biasanya kurang dari 1% dari seluruh transaksi, sehingga model konvensional cenderung melewatkannya. Aplikasi ini memakai **Random Forest Classifier** dengan ambang keputusan yang diturunkan ke **15%**, supaya lebih peka terhadap transaksi yang janggal.

Aplikasi menerima 10 atribut transaksi dan pemegang kartu, memprosesnya dengan artefak model yang sudah ada di repositori, lalu menampilkan probabilitas fraud dan keputusannya. Hasilnya adalah **saringan awal**, bukan keputusan akhir: transaksi yang ditandai tetap perlu ditinjau manusia.

Notebook eksperimen machine learning-nya ada di [Google Colab](https://colab.research.google.com/drive/1tJOP2ZK9rriLeWPyMgowvBNkodpJVxQg?usp=sharing).

## Cara memakai

1. Buka [aplikasi](https://fraud-detection-app-oz629kbvyj8qzc7833krcn.streamlit.app/). Kalau lama tidak dibuka, Streamlit Community Cloud butuh beberapa detik untuk menyalakannya kembali.
2. Isi formulir di tab **Dashboard**, lalu tekan **Proses Pemeriksaan Transaksi**.
3. Baca hasilnya: meter risiko, keputusan sistem, probabilitas, dan waktu inferensi.
4. Buka panel **Indikator umum** dan **Fitur yang paling berpengaruh** untuk konteks tambahan.
5. Pantau semua pemeriksaan di **Riwayat Sesi Ini**. Tekan **Hapus Riwayat** untuk mengosongkannya.

## Masukan

| Kelompok | Isian |
|---|---|
| Finansial dan merchant | Nominal transaksi (USD), kategori transaksi, jarak ke merchant (km) |
| Waktu transaksi | Bulan, hari, jam (0 sampai 23) |
| Profil pemegang kartu | Usia, jenis kelamin |
| Lokasi | Negara bagian, kelas populasi kota |

## Membaca hasil

| Elemen | Artinya |
|---|---|
| **Meter risiko** | Batang probabilitas fraud. Garis tipis menandai ambang 15%. Hijau di bawah ambang, kuning di atasnya, merah di atas 50%. |
| **Keputusan Sistem** | `Tinjau / Blokir` jika probabilitas lebih dari 0,15, selain itu `Setujui`. |
| **Probabilitas** | Keluaran `predict_proba()` untuk kelas fraud. |
| **Waktu Inferensi** | Lama pemrosesan satu transaksi di server, dalam milidetik. |
| **Indikator umum** | Aturan sederhana yang aktif jika nominal di atas $500, jarak merchant di atas 50 km, transaksi dini hari (00.00 sampai 05.59), atau kategori online tertentu. Ini pelengkap, bukan penjelasan prediksi. |
| **Fitur berpengaruh** | `feature_importances_` global dari Random Forest. Berlaku untuk model secara umum, bukan untuk satu transaksi. |

## Fitur

- **Skor risiko per transaksi** dengan ambang keputusan 15%.
- **Meter risiko ringan**: murni HTML dan CSS, tanpa library grafik tambahan.
- **Riwayat sesi** dengan ringkasan total diperiksa, jumlah terindikasi fraud, dan rata-rata risiko. Baris fraud dan sah diberi warna berbeda.
- **Ringan**: hanya 5 dependensi, memakai font sistem, dan navigasi memakai tab bawaan Streamlit.
- **Responsif**: formulir otomatis menjadi satu kolom di layar sempit.
- **Artefak model sudah disertakan**: model, scaler, encoder, dan urutan fitur ada di repositori, jadi tidak perlu melatih ulang untuk menjalankan aplikasi.

## Cara kerja singkat

<details>
<summary><b>Alur satu prediksi</b></summary>

1. **Input**: 10 isian dari formulir dikumpulkan menjadi satu record.
2. **Encoding**: nilai kategorikal diubah menjadi angka dengan encoder bawaan. Nilai yang tidak dikenal dipetakan ke `Unknown`.
3. **Penyusunan fitur**: record disusun sesuai urutan di `feature_names.pkl`.
4. **Standardisasi**: kolom `amt`, `city_pop`, `age`, `distance_km`, dan `zip` diskalakan dengan `StandardScaler`.
5. **Inferensi**: `predict_proba()` menghasilkan probabilitas fraud.
6. **Keputusan**: probabilitas di atas 0,15 ditandai fraud, selain itu sah.
7. **Pencatatan**: hasil ditambahkan ke riwayat sesi.

Beberapa fitur model tidak ditanyakan ke pengguna dan diisi nilai bawaan: `zip` diisi 10000, sedangkan `merchant`, `city`, dan `job` diisi `Unknown`.
</details>

<details>
<summary><b>Artefak model</b></summary>

| File | Isi |
|---|---|
| `fraud_model.pkl` | Model klasifikasi Random Forest. |
| `scaler.pkl` | `StandardScaler` yang sudah di-fit. |
| `encoders.pkl` | Label encoder untuk fitur kategorikal. |
| `feature_names.pkl` | Urutan fitur yang diharapkan model. |

Keempatnya dimuat sekali lewat `st.cache_resource`, jadi tidak dibaca ulang di setiap interaksi.
</details>

<details>
<summary><b>Hasil eksperimen model</b></summary>

Angka berikut berasal dari dokumentasi eksperimen proyek (lihat notebook Colab di atas). Aplikasi tidak menghitungnya ulang, dan ambang evaluasi yang dipakai pada tabel ini tidak tercatat di repositori.

| Metrik | RF (baseline) | RF (tuned) | XGBoost | Logistic Regression |
|---|---:|---:|---:|---:|
| Accuracy | 0,9978 | 0,9981 | 0,9979 | 0,9587 |
| Precision | **0,9832** | 0,9197 | 0,8215 | 0,0713 |
| Recall | 0,4966 | 0,6037 | 0,6497 | **0,7109** |
| ROC-AUC | 0,9714 | 0,9816 | **0,9874** | 0,8320 |
| PR-AUC | **0,7922** | 0,7777 | 0,7805 | 0,1374 |

Pada data yang sangat tidak seimbang, accuracy hampir tidak informatif. Lihat precision, recall, dan PR-AUC.
</details>

## Sumber data

Model dilatih dari dataset Kaggle [Credit Card Transactions Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection) oleh `kartik2112`. Data ini **simulasi**, bukan transaksi nyata: dibuat dengan alat Sparkov Data Generation karya Brandon Harris untuk periode 1 Januari 2019 sampai 31 Desember 2020, mencakup 1.000 pelanggan dan 800 merchant.

Dataset tersedia sebagai dua file, `fraudTrain.csv` dan `fraudTest.csv`, yang dipakai sebagai pembagian data latih dan uji. Kolom identitas seperti nomor kartu, nama, alamat jalan, dan nomor transaksi dibuang. Jam, hari, dan bulan diambil dari stempel waktu transaksi. Dataset tidak disertakan di repositori ini.

## Struktur proyek

```
├── app.py                   # aplikasi Streamlit (UI, preprocessing, inferensi)
├── fraud_model.pkl          # model Random Forest
├── scaler.pkl               # StandardScaler
├── encoders.pkl             # label encoder kategorikal
├── feature_names.pkl        # urutan fitur model
├── requirements.txt         # 5 dependensi
├── assets/logo.svg          # logo di sidebar
├── docs/preview.png         # screenshot untuk README
├── .streamlit/config.toml   # tema dan batas unggah
└── .devcontainer/           # konfigurasi Codespaces
```

File `.pkl` memang ikut di repositori karena dimuat langsung saat aplikasi mulai.

## Pengembangan

Yang dibutuhkan hanya Python dan `pip`. Dev container memakai Python 3.11.

```bash
git clone https://github.com/IchigoSky21/fraud-detection-app.git
cd fraud-detection-app
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py             # buka http://localhost:8501
```

Repositori ini juga punya `.devcontainer/devcontainer.json`, sehingga bisa dibuka langsung di GitHub Codespaces. Port 8501 diteruskan otomatis.

> [!NOTE]
> Tema ada di dua tempat: variabel warna di bagian atas `app.py` dan `.streamlit/config.toml`. Jika mengganti palet, ubah keduanya agar komponen bawaan Streamlit (input, dropdown, slider) tetap serasi.

## Keterbatasan

- Ini proof of concept, bukan layanan deteksi fraud siap produksi.
- Dataset dan kode pelatihan tidak ada di repositori ini. Eksperimen model dilakukan di notebook Colab.
- Data latihnya hasil simulasi, jadi pola yang dipelajari model mengikuti generator data tersebut dan belum tentu mewakili perilaku fraud di dunia nyata.
- Ambang 15% adalah aturan keputusan aplikasi ini, bukan standar umum perbankan.
- Beberapa fitur model diisi nilai bawaan, bukan dari pengguna (lihat alur prediksi).
- Riwayat hanya tersimpan di sesi Streamlit dan hilang saat halaman dimuat ulang.
- Indikator heuristik adalah aturan tambahan, bukan penjelasan mengapa model memberi skor tertentu.
- Jangan memasukkan data kartu atau data pribadi yang sebenarnya ke aplikasi publik ini.

## Referensi

- `kartik2112`, "Credit Card Transactions Fraud Detection Dataset," Kaggle. https://www.kaggle.com/datasets/kartik2112/fraud-detection
- B. Harris, Sparkov Data Generation, alat pembangkit data transaksi kartu kredit sintetis yang dipakai untuk membuat dataset di atas.
- L. Breiman, "Random Forests," *Machine Learning*, vol. 45, no. 1, hlm. 5-32, 2001.
- F. Pedregosa dkk., "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research*, vol. 12, hlm. 2825-2830, 2011.

## Tim

Dikembangkan sebagai proyek akhir penerapan machine learning di industri finansial:

1. Felix Zonattan
2. Jason Benoit Adianto
3. Keivan Aliegery Indriartho
4. Ivander Sanusi
5. Haposan Emmanuel Tobias

## Lisensi

**Kode**: [MIT](LICENSE) © 2026 Felix Zonattan, Jason Benoit Adianto, Keivan Aliegery Indriartho, Ivander Sanusi, dan Haposan Emmanuel Tobias.

Lisensi ini hanya mencakup kode. Dataset [kartik2112/fraud-detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection) bukan milik proyek ini dan memiliki syarat penggunaan sendiri di halaman Kaggle-nya. Model terlatih (`*.pkl`) diturunkan dari dataset itu, jadi periksa syaratnya sebelum memakai ulang model.
