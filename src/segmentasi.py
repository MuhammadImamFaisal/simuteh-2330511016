"""segmentasi.py: segmentasi daun dan bercak SIMUTEH (P7, dipakai ulang mulai P9)."""
import cv2
import numpy as np
from utils_tepi import bercak_awal
import bercak

PARAM_SEGMENTASI = {
    "closing_daun": 41,   # SE elips untuk menutup lekukan tepi daun akibat bercak di tepi
    "metode_bercak": "tophat",  # "tophat" (P7) atau "mad" (P6)
    "tophat_se": 41,      # SE top-hat: lebih besar dari bercak terbesar (diameter +/- 32 px)
    "luas_min": 40,       # parameter bercak.py hasil P6
    "batas_berat": 1.2,
}


def iou(a, b):
    a, b = a > 0, b > 0
    gabung = (a | b).sum()
    return 1.0 if gabung == 0 else float((a & b).sum() / gabung)


def dice(a, b):
    a, b = a > 0, b > 0
    total = a.sum() + b.sum()
    return 1.0 if total == 0 else float(2 * (a & b).sum() / total)


def segmentasi_daun(img_bgr, closing=41):
    """Mask daun: Otsu pada kanal a* (Lab), komponen terbesar, closing, isi lubang.
    Kanal a* bernilai rendah untuk hijau dan hampir tidak dipengaruhi kecerahan,
    sehingga tetap memisahkan daun dari nampan pada kondisi kontras rendah."""
    a = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)[:, :, 1]
    _, m = cv2.threshold(a, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        m = ((lbl == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])) * 255).astype(np.uint8)
    if closing > 0:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (closing, closing)))
    kontur, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    isi = np.zeros_like(m)
    cv2.drawContours(isi, kontur, -1, 255, -1)
    return isi


def watershed_pisah(mask, jendela=7, jarak_min=3):
    """Memisahkan bercak yang menempel dengan watershed.
    Marker = puncak lokal distance transform (jendela x jendela) yang berjarak >= jarak_min
    dari latar. Komponen kecil tanpa marker tetap dihitung sebagai satu bercak."""
    biner = (mask > 0).astype(np.uint8) * 255
    if biner.max() == 0:
        return np.zeros(mask.shape, np.int32), 0
    jarak = cv2.distanceTransform(biner, cv2.DIST_L2, 5)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (jendela, jendela))
    puncak = ((jarak == cv2.dilate(jarak, se)) & (jarak >= jarak_min)).astype(np.uint8) * 255
    puncak = cv2.dilate(puncak, np.ones((3, 3), np.uint8))
    _, marker = cv2.connectedComponents(puncak)
    marker = marker + 1                      # 1 = latar
    marker[(biner > 0) & (puncak == 0)] = 0  # wilayah yang akan dibanjiri
    marker = cv2.watershed(cv2.cvtColor(biner, cv2.COLOR_GRAY2BGR), marker)
    label = np.where(marker > 1, marker - 1, 0).astype(np.int32)
    label[biner == 0] = 0
    n, komp = cv2.connectedComponents(biner)
    for i in range(1, n):                    # komponen tanpa marker
        if label[komp == i].max() == 0:
            label[komp == i] = label.max() + 1
    jumlah = len(np.unique(label)) - 1
    return label, jumlah


def bercak_tophat(img_bgr, mask_daun, kanal=2, k=4.0, se=41):
    """Top-hat putih kanal R (membuang variasi cahaya lambat), lalu ambang median + k x MAD di dalam daun."""
    dalam = mask_daun > 0
    c = img_bgr[:, :, kanal].copy()
    c[~dalam] = int(np.median(c[dalam]))            # isi luar daun agar tepi daun tidak menjadi "bercak"
    th = cv2.morphologyEx(c, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (se, se)))
    v = th[dalam].astype(np.float32)
    med = np.median(v)
    mad = 1.4826 * np.median(np.abs(v - med))
    return ((th > med + k * mad) & dalam).astype(np.uint8) * 255


def segmentasi_bercak(img_bgr, mask_daun, p=None):
    """Bercak: citra biner awal (top-hat + MAD atau MAD P6), lalu bersihkan dan saring (P6)."""
    p = {**bercak.PARAM_BERCAK, **PARAM_SEGMENTASI, **(p or {})}
    if p["metode_bercak"] == "tophat":
        biner = bercak_tophat(img_bgr, mask_daun, p["kanal"], p["k"], p["tophat_se"])
    else:
        biner = bercak_awal(img_bgr, mask_daun, kanal=p["kanal"], k=p["k"])
    m_bercak, daftar = bercak.ukur_dan_saring(bercak.bersihkan(biner, p), p)
    return m_bercak, daftar


def analisis(img_bgr, p=None):
    """Pipeline P7: mask daun a* lalu bercak; keluaran seperti bercak.analisis_daun."""
    p = {**bercak.PARAM_BERCAK, **PARAM_SEGMENTASI, **(p or {})}
    m_daun = segmentasi_daun(img_bgr, p["closing_daun"])
    m_bercak, daftar = segmentasi_bercak(img_bgr, m_daun, p)
    luas_daun = int((m_daun > 0).sum())
    persen = 0.0 if luas_daun == 0 else 100.0 * int((m_bercak > 0).sum()) / luas_daun
    return {"mask_daun": m_daun, "mask_bercak": m_bercak, "jumlah_bercak": len(daftar),
            "persen_bercak": round(persen, 3), "kelas": bercak.kelas_mutu(persen, p), "bercak": daftar}
