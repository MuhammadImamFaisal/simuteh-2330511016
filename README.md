# SIMUTEH - Pemeriksaan Mutu Daun Teh (Portofolio P1-P12)

Sistem Pemeriksaan Mutu Daun Teh berbasis citra untuk kelompok tani teh rakyat di Kabupaten Sukabumi.
Repository ini memuat seluruh praktikum Computer Vision: akuisisi dan praproses (P1-P4), deteksi tepi dan morfologi (P5-P6),
segmentasi (P7), ekstraksi fitur (P9), transformasi geometri (P10), klasifikasi KNN/SVM (P11), serta CNN dan transfer learning (P12).

- **Nama / NIM:** Muhammad Imam Faisal / 2330511016
- **SEED dataset:** `1016` (4 digit terakhir NIM)
- **Python:** 3.13 (P1-P6, lokal) dan Google Colab (P7-P12)
- **Tag terbaru:** `v0.8-cnn`

## Struktur

```
data/sintetis/          dataset sintetis hasil skrip (jangan diubah manual)
notebook/               B1..B5 (P1-P4), P5_tepi, P6_morfologi
Tugas_SIMUTEH_P7-P12/   notebook template dosen P7, P9, P10, P11, P12 (sudah diisi dan dijalankan di Google Colab)
src/                    buat_dataset_sintetis.py, utils_cv.py, praproses.py, utils_tepi.py, bercak.py
hasil/                  gambar, tabel .csv, dan parameter (.json) P1-P6
laporan/                laporan PDF dan slide PPTX
```

## Cara Menjalankan

### P1-P6 (lokal)

1. Pasang pustaka (dari folder utama repository):
   ```
   pip install -r requirements.txt
   ```
2. Bangkitkan dataset sintetis (SEED = 1016):
   ```
   python src/buat_dataset_sintetis.py
   ```
   Hasilnya 60 citra di `data/sintetis/`.
3. Buka notebook di folder `notebook/` dan jalankan berurutan (Restart & Run All): B1-B5, P5, P6.

### P7-P12 (Google Colab)

Notebook di folder `Tugas_SIMUTEH_P7-P12/` adalah template praktikum dari dosen. Setiap notebook berdiri sendiri:
sel Bagian 0 menulis semua modul acuan ke `src/`, membangkitkan dataset dengan SEED 1016, dan membuat folder kerja
`simuteh-2330511016`. Karena itu notebook ini dijalankan di Google Colab (atau di folder kosong), **bukan** di dalam repository ini.

1. Di Colab: File > Upload notebook.
2. Khusus P12: Runtime > Change runtime type > T4 GPU.
3. Runtime > Run all. Sel terakhir mengunduh `Kode_Pxx_2330511016.zip` (isi folder kerja tanpa data).

Notebook di repository ini sudah berisi keluaran hasil Run all, jadi dapat dibaca langsung tanpa dijalankan ulang.

## Rangkaian Praproses (src/praproses.py)

Urutan: ubah ukuran -> koreksi gamma -> CLAHE kanal V -> redam derau -> tajamkan.
Parameter final (`hasil/param_praproses.json`):

| Langkah | Parameter |
|---|---|
| Ubah ukuran | lebar 640 px, INTER_AREA |
| Koreksi gamma | 1.0 (tidak aktif) |
| CLAHE kanal V | clip 2.0, tile 8x8 |
| Redam derau | median 3x3 |
| Tajamkan | tajam_k 0 (tidak aktif) |

Pemakaian:
```python
from praproses import praproses
hasil = praproses(img_bgr)          # parameter bawaan
hasil = praproses(img_bgr, {"clahe_clip": 1.0})   # ubah sebagian parameter
```

## Ringkasan Hasil P1-P4

- Kanal terbaik untuk memisahkan bercak dari daun: **R** (KB tertinggi di semua kondisi cahaya).
- Kontras Bercak (KB) kanal R sebelum -> sesudah praproses, 40 citra berbercak:

| Kondisi | KB sebelum | KB sesudah | Perubahan |
|---|---|---|---|
| normal | 8.84 | 10.15 | +14.88% |
| gelap | 9.52 | 15.89 | +66.88% |
| terang | 6.53 | 5.83 | -10.78% |
| kontras_rendah | 3.97 | 4.98 | +25.34% |
| bayangan | 4.09 | 7.50 | +83.22% |

- Uji bercak palsu pada 20 citra sehat: keragaman intensitas daun sehat turun pada empat kondisi
  dan hanya naik pada kondisi terang (+7,61%), sehingga kondisi terang paling berisiko memunculkan bercak palsu.
- Rencana perbaikan: gamma otomatis berdasarkan rerata intensitas dan pengujian clip CLAHE yang lebih rendah.

## P5-P6: Deteksi Tepi, Morfologi, dan Analisis Bercak (tag v0.2-tepi, v0.3-morfologi)

Notebook: `notebook/P5_tepi.ipynb` (Bagian 1-2) dan `notebook/P6_morfologi.ipynb` (Bagian 3-5).
Praproses memakai `src/praproses.py` milik sendiri dengan `hasil/param_praproses.json`.

### Ringkasan hasil

| Temuan | Angka |
|---|---|
| Operator tepi terbaik | Canny kanal R: F1 0,981 (mentah), 0,964 (praproses) |
| Ambang Canny otomatis | Persentil q = 99 magnitudo gradien, kanal R: F1 0,980-0,987 di 5 kondisi (ambang median: 0,308-0,946) |
| Batas daun | Gradien morfologi mask daun F1 0,97-0,98 (normal, gelap), tetapi 0,29 pada kontras rendah |
| Penyaringan bercak | luas + kebulatan + rasio: galat jumlah daun sehat 2,40 -> 0,55 |
| Modul bercak.py | akurasi kelas 95%, galat persen 0,689, korelasi 0,925; 0 daun sehat dinilai berbercak |

Keputusan: deteksi tepi dipakai untuk tampilan batas bercak dan fitur bentuk, bukan untuk mengukur luas.

### Memakai analisis_daun

```python
import json
from praproses import praproses
from bercak import analisis_daun
PB = json.load(open("../hasil/param_bercak.json"))
h = analisis_daun(praproses(img_bgr), PB)
print(h["kelas"], h["persen_bercak"], h["jumlah_bercak"])   # juga: mask_daun, mask_bercak, bercak (ukuran tiap bercak)
```

Parameter final (`hasil/param_bercak.json`): kanal R, k = 4, SE elips 5 (opening dan closing), luas_min 40 px,
bulat_min 0,5, rasio_maks 1,8, batas kelas 0,1% (ringan) dan 1,2% (berat), 0,4375 mm/piksel.

## P7-P12: Notebook Template Dosen (folder `Tugas_SIMUTEH_P7-P12/`)

Notebook ada langsung di folder `Tugas_SIMUTEH_P7-P12/`, sedangkan tabel, gambar, dan parameter keluarannya ada di
`Tugas_SIMUTEH_P7-P12/hasil/<pertemuan>/` (diambil dari `Kode_Pxx_2330511016.zip` hasil Colab).

| Pertemuan | Notebook | Hasil | Temuan utama |
|---|---|---|---|
| P7 Segmentasi | `Praktikum_P7_Segmentasi_SIMUTEH.ipynb` | `hasil/P7/` | Mask daun terbaik: Otsu kanal S + dirapikan, IoU 0,995 (kondisi terburuk kontras rendah 0,989). Watershed berbasis jarak (jarak_min 5) menurunkan galat jumlah bercak (MAE 0,75 -> 0,35). Rangkaian P7 vs P6: galat jumlah 0,517 -> 0,233, galat persen 0,253 -> 0,191, IoU bercak 0,736 -> 0,771; akurasi kelas tetap 0,917. |
| P9 Ekstraksi fitur | `Praktikum_P9_Fitur_SIMUTEH.ipynb` | `hasil/P9/` | 54 fitur. F_kelas tertinggi: jumlah_bercak (7,11). Rerata warna dikuasai cahaya (rerata_S: F_kondisi 23,1, F_kelas 0,001). HOG lebih mengikuti arah daun daripada kelas (korelasi 0,82 vs 0,03). Fitur terpilih saya: jumlah_bercak, rerata_luas_bercak, persen_kuning, hue01, simpang_H, simpang_R. |
| P10 Geometri | `Praktikum_P10_Geometri_SIMUTEH.ipynb` | `hasil/P10/` | Pelurusan nampan: galat sudut sekitar 2,7 px, IoU daun 0,99; perbaikan kanal S untuk kondisi bayangan: 12/12 berhasil. Penjajaran SIFT 82% -> 100% dengan pola acuan (ORB 60% -> 98%). Syarat mutu tanpa lolos gagal: inlier >= 50 dan rasio >= 0,98. Foto berkala: 3 dari 3 bercak baru terdeteksi. |
| P11 KNN dan SVM | `Praktikum_P11_Klasifikasi_SIMUTEH.ipynb` | `hasil/P11/` | SVM linear C = 1 dengan 6 fitur terpilih: F1 makro CV 0,987, uji tahap 2 0,967, 60 citra P1-P10 0,967. Kebocoran foto ulang: semua fitur + KNN k=1 selisih palsu 0,300. Kekeliruan: bercak palsu kecil di tulang daun pada daun sehat. |
| P12 CNN | `Praktikum_P12_CNN_SIMUTEH.ipynb` | `hasil/P12/` | F1 makro uji: SVM P11 0,967, TL MobileNetV2 fine-tuning 0,917, TL kepala saja 0,901, CNN + augmentasi 0,728, CNN dari awal 0,677. Keputusan: SVM fitur rekayasa sebagai pengklasifikasi utama, TL sebagai pembanding. |

Tag `v0.4-segmentasi` sampai `v0.7-klasifikasi` menyimpan versi latihan awal P7-P11 (sebelum template dosen tersedia).
Tag `v0.8-cnn` memuat versi akhir dengan notebook template dosen dan hasilnya.

## Status Portofolio

| Pertemuan | Status |
|---|---|
| P1-P4 | Selesai (laporan, slide, notebook B1-B5) |
| P5-P6 | Selesai (laporan, slide, notebook P5-P6) |
| P7, P9, P10, P11, P12 | Selesai. Notebook template dosen dijalankan dari awal (Runtime > Run all) di Google Colab tanpa galat; semua TUGAS dan Jawaban Analisis terisi; hasil keluaran ada di `Tugas_SIMUTEH_P7-P12/hasil/` |

Catatan:
- Folder `hasil/` di folder utama berisi hasil P1-P6 saja. Hasil P7-P12 sengaja dipisah karena template dosen memakai nama berkas parameter yang sama (`param_praproses.json`, `param_bercak.json`) dengan isi berbeda.
- P7, sel persiapan (Bagian 0): baris penulisan SEED ke `buat_dataset_sintetis.py` dipindahkan ke luar blok `if`, karena tanpa itu `bercak_asli()` pada Langkah 4.3 memakai SEED 1234 bila notebook dijalankan untuk kedua kalinya.
- Berkas `model_tl_p12.keras` (sekitar 22 MB) tidak disimpan di repository (diabaikan `.gitignore`); berkas itu dibuat ulang bila notebook P12 dijalankan.
- Hasil CNN dan transfer learning (P12) dapat sedikit berbeda bila dijalankan ulang, karena pelatihan TensorFlow tidak sepenuhnya deterministik.
- Dataset bersifat sintetis dan tidak dimaksudkan sebagai acuan diagnosis penyakit tanaman.

# # Pemakaian Bantuan AI

Dalam pengerjaan praktikum ini, saya memanfaatkan AI (Claude - Anthropic) sebagai alat bantu diskusi, debugging, dan referensi tambahan dalam menyusun struktur kode maupun merapikan tata bahasa analisis. Pada pengerjaan P7–P12, saya menggunakan AI untuk berdiskusi mengenai pendekatan solusi pada sel TUGAS serta memvalidasi pemahaman saya terhadap keluaran notebook. Sementara pada P1–P6, AI dimanfaatkan sebagai sarana brainstorming dalam merancang kerangka modul src/, struktur laporan, dan materi presentasi (rincian penggunaan turut dicantumkan pada bagian refleksi laporan).

Seluruh kode pada notebook dieksekusi, diuji, dan disesuaikan secara mandiri menggunakan SEED 1016 (P7–P12 dijalankan pada lingkungan Google Colab). Saya memastikan seluruh angka dan interpretasi pada jawaban analisis sesuai dengan hasil eksekusi aktual di notebook saya, serta mempelajari alur logika setiap baris kode agar memahami konsep Computer Vision yang diterapkan.

Referensi utama pengerjaan praktikum ini tetap mengacu pada bahan ajar, slide perkuliahan, dan template notebook Computer Vision dari Ibu Asriyanik, M.T., yang dilengkapi dengan dokumentasi resmi OpenCV, scikit-image, scikit-learn, TensorFlow, dan Keras.