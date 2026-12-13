"""fitur.py: ekstraksi fitur daun SIMUTEH (P9, dipakai ulang di P11)."""
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
import segmentasi

KELOMPOK = {}   # nama kelompok -> daftar nama fitur (diisi saat modul dimuat)
HUE_KUNING = (10, 35)   # rentang hue OpenCV (0-179) untuk warna kekuningan/kecokelatan


def _daftar(kelompok, nama):
    KELOMPOK.setdefault(kelompok, []).extend(n for n in nama if n not in KELOMPOK.get(kelompok, []))


def fitur_bentuk(mask):
    kontur, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(kontur, key=cv2.contourArea)
    A, P = cv2.contourArea(c), cv2.arcLength(c, True)
    x, y, w, h = cv2.boundingRect(c)
    hull = cv2.contourArea(cv2.convexHull(c))
    hu = cv2.HuMoments(cv2.moments(c)).flatten()
    hu_log = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    f = {"luas": A, "keliling": P, "rasio_aspek": w / h, "kebulatan": 4 * np.pi * A / P ** 2,
         "soliditas": A / hull if hull > 0 else 0.0}
    f.update({f"hu{i + 1}": float(v) for i, v in enumerate(hu_log)})
    return f


def fitur_warna(img, mask):
    m = mask > 0
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    H, S, V, R = hsv[:, :, 0][m], hsv[:, :, 1][m], hsv[:, :, 2][m], img[:, :, 2][m]
    f = {"rerata_H": H.mean(), "rerata_S": S.mean(), "rerata_V": V.mean(), "rerata_R": R.mean(),
         "simpang_H": H.std(), "simpang_S": S.std(), "simpang_V": V.std(), "simpang_R": R.std()}
    hist = cv2.calcHist([hsv], [0], mask, [16], [0, 180]).ravel()
    hist = hist / max(hist.sum(), 1)
    f.update({f"hue_b{i:02d}": float(v) for i, v in enumerate(hist)})
    return f


def fitur_tekstur(img, mask, level=32):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    x, y, w, h = cv2.boundingRect(mask)
    g = (gray[y:y + h, x:x + w].astype(np.int32) * level // 256).astype(np.uint8)
    glcm = graycomatrix(g, [1], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=level, symmetric=True, normed=True)
    f = {f"glcm_{p}": float(graycoprops(glcm, p).mean()) for p in ["contrast", "homogeneity", "energy", "correlation"]}
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp[mask > 0], bins=10, range=(0, 10))
    hist = hist / max(hist.sum(), 1)
    f.update({f"lbp_b{i}": float(v) for i, v in enumerate(hist)})
    return f


def fitur_bercak(img, mask_daun, mask_bercak, daftar):
    m = mask_daun > 0
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    kuning = (hsv[:, :, 0] >= HUE_KUNING[0]) & (hsv[:, :, 0] <= HUE_KUNING[1]) & (hsv[:, :, 1] > 60) & m
    luas_daun = max(int(m.sum()), 1)
    return {"persen_bercak": 100.0 * int((mask_bercak > 0).sum()) / luas_daun,
            "jumlah_bercak": len(daftar),
            "persen_kuning": 100.0 * int(kuning.sum()) / luas_daun,
            "rerata_luas_bercak": float(np.mean([b["luas_px"] for b in daftar])) if daftar else 0.0}


def ekstrak(img_praproses, p=None):
    """Mengembalikan (dict 54 fitur, hasil segmentasi) untuk satu citra hasil praproses."""
    seg = segmentasi.analisis(img_praproses, p)
    md, mb = seg["mask_daun"], seg["mask_bercak"]
    f = {}
    for nama, isi in [("bentuk", fitur_bentuk(md)), ("warna", fitur_warna(img_praproses, md)),
                      ("tekstur", fitur_tekstur(img_praproses, md)),
                      ("bercak", fitur_bercak(img_praproses, md, mb, seg["bercak"]))]:
        _daftar(nama, list(isi))
        f.update(isi)
    return {k: float(v) for k, v in f.items()}, seg


def rasio_fisher(x1, x2):
    """F = (mu1 - mu2)^2 / (var1 + var2), varians sampel."""
    v = np.var(x1, ddof=1) + np.var(x2, ddof=1)
    return float((np.mean(x1) - np.mean(x2)) ** 2 / v) if v > 0 else float("inf")
