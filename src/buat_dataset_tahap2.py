"""
buat_dataset_tahap2.py
Dataset tahap 2 SIMUTEH (mulai P11): 300 daun baru (100 per kelas) untuk pembagian latih/validasi/uji,
ditambah 36 daun yang difoto ulang 4 kali (144 foto) untuk percobaan kebocoran data.
Daun digambar dengan fungsi yang sama seperti buat_dataset_sintetis.py, tetapi setiap daun memakai
generator acak sendiri (SEED, 2, nomor) sehingga daun yang sama dapat "difoto ulang".

Keluaran:
  data/tahap2/        citra/, mask_daun/, mask_bercak/, label.csv   (teh_101 ... teh_400)
  data/tahap2_ulang/  citra/, mask_daun/, mask_bercak/, label.csv   (ulang_01_a ... ulang_36_d, kolom daun)
"""
import os
import csv
import cv2
import numpy as np
import buat_dataset_sintetis as gen

SEED = gen.SEED
N_PER_KELAS = 100
N_ULANG_PER_KELAS = 12
FOTO_ULANG = 4


def _daun(kelas, rng):
    """Menggambar satu daun bersih beserta mask-nya memakai generator rng."""
    gen.rng = rng
    latar = np.array([rng.integers(150, 190), rng.integers(170, 205), rng.integers(185, 215)])
    img = np.ones((gen.H, gen.W, 3), np.uint8) * latar.astype(np.uint8)
    img = cv2.add(img, rng.integers(0, 12, (gen.H, gen.W, 3)).astype(np.uint8))
    m_daun = np.zeros((gen.H, gen.W), np.uint8)
    m_bercak = np.zeros((gen.H, gen.W), np.uint8)
    gen.gambar_daun(img, m_daun)
    gen.gambar_bercak(img, m_daun, m_bercak, kelas)
    return cv2.GaussianBlur(img, (3, 3), 0.8), m_daun, m_bercak


def _simpan(folder, nama, citra, md, mb):
    for sub, x in [("citra", citra), ("mask_daun", md), ("mask_bercak", mb)]:
        cv2.imwrite(os.path.join(folder, sub, nama), x)


def _siapkan(folder):
    for sub in ["citra", "mask_daun", "mask_bercak"]:
        os.makedirs(os.path.join(folder, sub), exist_ok=True)


def buat(akar="../data", paksa=False):
    out = os.path.join(akar, "tahap2")
    out_u = os.path.join(akar, "tahap2_ulang")
    if not paksa and os.path.exists(os.path.join(out, "label.csv")) and os.path.exists(os.path.join(out_u, "label.csv")):
        return out, out_u
    _siapkan(out); _siapkan(out_u)
    rng_kondisi = np.random.default_rng([SEED, 2, 0])
    baris, nomor = [], 100
    for kelas in gen.KELAS:
        kondisi = rng_kondisi.permutation(np.repeat(gen.KONDISI, N_PER_KELAS // len(gen.KONDISI)))
        for j in range(N_PER_KELAS):
            nomor += 1
            rng = np.random.default_rng([SEED, 2, nomor])
            bersih, md, mb = _daun(kelas, rng)
            citra = gen.ganggu_cahaya(bersih, kondisi[j])
            nama = f"teh_{nomor:03d}.png"
            _simpan(out, nama, citra, md, mb)
            baris.append([nama, kelas, kondisi[j], round(100 * (mb > 0).sum() / max((md > 0).sum(), 1), 2)])
    with open(os.path.join(out, "label.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["nama_file", "kelas", "kondisi_cahaya", "persen_bercak"]); w.writerows(baris)

    # daun yang difoto ulang: posisi, sudut, dan cahaya berbeda pada setiap foto
    baris, d = [], 0
    for kelas in gen.KELAS:
        for _ in range(N_ULANG_PER_KELAS):
            d += 1
            rng = np.random.default_rng([SEED, 3, d])
            bersih, md, mb = _daun(kelas, rng)
            for k, huruf in enumerate("abcd"[:FOTO_ULANG]):
                M = cv2.getRotationMatrix2D((gen.W / 2, gen.H / 2), float(rng.uniform(-20, 20)), float(rng.uniform(0.92, 1.08)))
                M[:, 2] += rng.uniform(-30, 30, 2)
                b = cv2.warpAffine(bersih, M, (gen.W, gen.H), borderMode=cv2.BORDER_REFLECT)
                md2 = cv2.warpAffine(md, M, (gen.W, gen.H), flags=cv2.INTER_NEAREST)
                mb2 = cv2.warpAffine(mb, M, (gen.W, gen.H), flags=cv2.INTER_NEAREST)
                kondisi = gen.KONDISI[(d + k) % len(gen.KONDISI)]
                citra = gen.ganggu_cahaya(b, kondisi)
                nama = f"ulang_{d:02d}_{huruf}.png"
                _simpan(out_u, nama, citra, md2, mb2)
                baris.append([nama, f"daun_{d:02d}", kelas, kondisi, round(100 * (mb2 > 0).sum() / max((md2 > 0).sum(), 1), 2)])
    with open(os.path.join(out_u, "label.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["nama_file", "daun", "kelas", "kondisi_cahaya", "persen_bercak"]); w.writerows(baris)
    return out, out_u


if __name__ == "__main__":
    print(buat("data"))
