# SIMUTEH - Pemeriksaan Mutu Daun Teh (Portofolio P1-P12)

Sistem Pemeriksaan Mutu Daun Teh berbasis citra untuk kelompok tani teh rakyat di Kabupaten Sukabumi.
Repository ini memuat seluruh praktikum Computer Vision: akuisisi dan praproses (P1-P4), deteksi tepi dan morfologi (P5-P6),
segmentasi (P7), ekstraksi fitur (P9), transformasi geometri (P10), klasifikasi KNN/SVM (P11), serta CNN dan transfer learning (P12).

- **Nama / NIM:** Muhammad Imam Faisal / 2330511016
- **SEED dataset:** `1016` (4 digit terakhir NIM)
- **Python:** 3.13

## Struktur

```
data/sintetis/   dataset sintetis hasil skrip (jangan diubah manual)
data/tahap2/      dataset tahap 2 (300 daun) dan tahap2_ulang/ (144 foto ulang), dibangkitkan ulang dari SEED, tidak di-commit
notebook/        B1..B5 (P1-P4), P5_tepi, P6_morfologi, P7_segmentasi, P9_ekstraksi_fitur,
                 P10_transformasi_geometri, P11_klasifikasi_knn_svm, P12_cnn_transfer_learning
src/             buat_dataset_sintetis.py, buat_dataset_tahap2.py, utils_cv.py, praproses.py, utils_tepi.py,
                 bercak.py, segmentasi.py, fitur.py, geometri.py
hasil/           gambar, tabel .csv, parameter (.json), model P11 (.joblib), Kode_Pxx_NIM.zip tiap notebook
laporan/         laporan PDF dan slide PPTX  
```

## Cara Menjalankan

1. Pasang pustaka (dari folder utama repository):
   ```
   pip install -r requirements.txt
   ```
2. Bangkitkan dataset sintetis (SEED = 1016):
   ```
   python src/buat_dataset_sintetis.py
   ```
   Hasilnya 60 citra di `data/sintetis/`.
3. Buka notebook di folder `notebook/` dan jalankan berurutan (Restart & Run All):
   B1-B5, P5, P6, P7, P9, P10, P11, P12. Urutan penting: P11 memakai fitur terpilih P9,
   dan P12 memakai pembagian data serta model P11. Dataset tahap 2 dibuat otomatis oleh P11.
   P12 membutuhkan TensorFlow (`pip install tensorflow`) atau dapat dijalankan di Google Colab.
   Semua hasil tersimpan di `hasil/`, dan sel terakhir tiap notebook membuat `hasil/Kode_Pxx_2330511016.zip`.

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

## Ringkasan Hasil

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

## Catatan

Dataset bersifat sintetis dan tidak dimaksudkan sebagai acuan diagnosis penyakit tanaman.
Sebagian kode dibantu alat AI generatif; rinciannya dicantumkan pada bagian refleksi laporan.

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


## P7-P12 (tag v0.4-segmentasi, v0.5-fitur, v0.6-geometri, v0.7-klasifikasi, v0.8-cnn)

| Pertemuan | Notebook | Modul | Temuan utama |
|---|---|---|---|
| P7 Segmentasi | `P7_segmentasi.ipynb` | `segmentasi.py` | Daun: Otsu kanal a* dirapikan, IoU 0,995 (P6: 0,974; kontras rendah 0,894 -> 0,989). Bercak: top-hat + MAD 4, Dice 0,712. Galat persen bercak 0,689 -> 0,593. Watershed menggeser bias jumlah bercak berat -1,3 -> -0,6 tetapi memecah berlebih, tidak dipakai bawaan. |
| P9 Ekstraksi fitur | `P9_ekstraksi_fitur.ipynb` | `fitur.py` | 54 fitur (bentuk 12, warna 24, tekstur 14, bercak 4). Fitur terpilih (rasio Fisher minimum + korelasi): rerata_luas_bercak, jumlah_bercak, persen_bercak, persen_kuning, hue_b01, simpang_R. Bentuk, tekstur, dan rerata warna tidak membedakan mutu. |
| P10 Geometri | `P10_transformasi_geometri.ipynb` | `geometri.py` | Uji rasio 0,75 + RANSAC: pasangan salah 19,9% -> 0%, galat reproyeksi 0,96 px. Penjajaran dipakai hanya bila inlier >= 30 dan rasio >= 50%. Normalisasi daun potong-putar-128x128 untuk CNN. |
| P11 KNN dan SVM | `P11_klasifikasi_knn_svm.ipynb` | `buat_dataset_tahap2.py` | Dataset tahap 2: 300 daun, bagi 180/60/60. SVM RBF (C=10, gamma=1), 6 fitur terpilih: F1 makro uji 0,899, P1-P10 0,917. Kekeliruan: bercak palsu pada daun sehat gelap/kontras rendah. |
| P12 CNN | `P12_cnn_transfer_learning.ipynb` | - | F1 makro uji: CNN dari awal 0,616 (overfitting), CNN + augmentasi 0,719, TL MobileNetV2 kepala saja (3.843 parameter) 0,932, fine-tuning 0,932, SVM P11 0,899. Pilihan akhir: TL MobileNetV2 kepala saja, didampingi persen dan mask bercak P7 sebagai penjelasan. |

## Status Portofolio

| Pertemuan | Status |
|---|---|
| P1-P4 | Selesai (laporan, slide, notebook B1-B5) |
| P5-P6 | Selesai (laporan, slide, notebook P5-P6) |
| P7, P9, P10, P11, P12 | Selesai, notebook dijalankan dari awal (Restart & Run All) tanpa galat, semua TUGAS dan Jawaban Analisis terisi |

Catatan: notebook dijalankan di Windows dengan OpenCV 4.12, scikit-learn 1.9, dan TensorFlow 2.22 (CPU). Hasil CNN dapat sedikit berbeda bila dijalankan ulang di mesin lain (pelatihan TensorFlow tidak sepenuhnya deterministik).

## Pemakaian Bantuan AI

Dalam pengerjaan P7–P12, saya sesekali menggunakan bantuan AI (Claude, Anthropic) untuk mencari referensi, memahami beberapa konsep, serta membantu ketika menemukan kendala dalam penulisan atau perbaikan kode.

Proses pengerjaan praktikum, mulai dari menjalankan notebook, menguji setiap tahapan, memeriksa hasil, hingga menganalisis keluaran, saya lakukan sendiri menggunakan SEED 1016. Saran dari AI saya gunakan sebagai bahan pertimbangan dan saya sesuaikan kembali dengan kebutuhan serta hasil pengujian.

Referensi utama yang digunakan adalah bahan ajar dan slide Computer Vision dari Asriyanik, M.T., serta dokumentasi OpenCV, scikit-image, scikit-learn, dan Keras.