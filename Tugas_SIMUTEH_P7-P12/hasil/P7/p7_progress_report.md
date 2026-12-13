# Progress Report Pra-UTS SIMUTEH | Muhammad Imam Faisal (2330511016)

1. Masalah dan pengguna: penilaian mutu daun teh oleh petugas sortir kelompok tani; keluaran kelas mutu, persen bercak, dan jumlah bercak.
2. Data citra dan izinnya: 60 citra sintetis (SEED 1016), 3 kelas x 5 kondisi cahaya; rencana akuisisi foto nyata dan izin: belum dilakukan; rencananya daun teh difoto di atas nampan pada beberapa kondisi cahaya, dengan izin tertulis kelompok tani sebelum foto dipakai atau dipresentasikan
3. Rangkaian praproses: {"lebar": 640, "gamma": "auto", "clahe_clip": 1.0, "clahe_tile": 4, "clahe_otomatis": true, "batas_tidak_rata": 0.65, "penapis": "median", "kernel": 3, "sigma": 1.0, "tajam_k": 0.0}
4. Hasil segmentasi: metode mask daun terbaik = Otsu S + dirapikan (rerata IoU 0.995,
   kondisi terburuk kontras_rendah = 0.989);
   rangkaian P7: akurasi kelas 0.917, galat persen bercak 0.191,
   galat jumlah bercak 0.23, IoU bercak 0.771.
5. Umpan balik mitra atas overlay (hasil/p7_overlay_panel.png): belum ada, karena data masih sintetis; overlay akan ditunjukkan kepada petugas sortir untuk menanyakan aturan bercak yang menyatu dan batas kelas berat
6. Risiko dan rencana sesudah UTS: bercak ringan yang kecil terlewat pada kondisi bayangan dan terang; aturan kelas berbasis persen tidak selalu sesuai label (teh_047); foto nyata berbeda dari data sintetis. Rencana: ekstraksi fitur (P9) dan klasifikasi (P11-P12), lalu uji pada foto nyata
