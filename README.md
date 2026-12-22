# NILAM-BOT — Versi Streamlit (Diagnosis Kesehatan Nilam Aceh)

Versi **Python / Streamlit** dari dasbor **NILAM-BOT** bergaya baja berkarat dan panel teal gelap, lengkap dengan:
- **Dashboard** (hero banner *Pogostemon cablin*, 4 kartu indikator, riwayat pemindaian & monitoring, referensi visual daun)
- **Diagnosis Foto** (pakai model `model_nilam_cnn.keras` + animasi pemindai optik binokular bergaya robot + 3 tab hasil: Diagnosis, Penanggulangan, Langkah yang disarankan)
- **Checklist Lahan** (fase tanaman, pH tanah, kelembapan, naungan, gejala, kadar PA minyak opsional, serta keterkaitan dengan diagnosis foto terakhir)
- **Panduan Budok** (perbandingan visual nilam sehat vs penyakit budok dan tips foto)

## Struktur Folder
```text
streamlit_app/
├── app.py
├── model_nilam_cnn.keras   <-- taruh file model CNN kamu di sini
├── requirements.txt
├── .streamlit/
│   └── config.toml
└── assets/
    ├── logo.jpg
    ├── operator.jpg
    ├── hero_banner.jpg
    ├── solar_unit.jpg
    ├── healthy_leaf.jpg
    └── budok_leaf.jpg
```

## Cara Menjalankan di Lokal
```bash
cd streamlit_app
pip install -r requirements.txt
streamlit run app.py
```

## Cara Hosting di Streamlit Community Cloud
1. Upload isi folder `streamlit_app/` (termasuk `app.py`, `requirements.txt`, folder `assets/`, folder `.streamlit/`, dan file `model_nilam_cnn.keras`) ke repository GitHub kamu.
2. Buka [share.streamlit.io](https://share.streamlit.io) dan login dengan GitHub.
3. Klik **New app**, pilih repository & branch kamu, lalu isi **Main file path** dengan `app.py` (atau `streamlit_app/app.py` jika di dalam subfolder).
4. Klik **Deploy**.

> **Catatan:** Jika file `model_nilam_cnn.keras` belum ditaruh di folder yang sama dengan `app.py`, halaman **Diagnosis Foto** akan menampilkan petunjuk untuk mengunggah berkas model tersebut.
