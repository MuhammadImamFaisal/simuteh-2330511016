"""geometri.py: penjajaran dan normalisasi geometri daun SIMUTEH (P10, dipakai ulang di P12)."""
import cv2
import numpy as np


def jajarkan(img1, img2, n_fitur=2000, rasio=0.75, ambang=5.0):
    """ORB + uji rasio Lowe + RANSAC. Mengembalikan H (img1 -> img2) dan ringkasan mutu."""
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY) if img1.ndim == 3 else img1
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY) if img2.ndim == 3 else img2
    orb = cv2.ORB_create(n_fitur)
    k1, d1 = orb.detectAndCompute(g1, None)
    k2, d2 = orb.detectAndCompute(g2, None)
    info = {"titik1": len(k1), "titik2": len(k2), "pasangan_baik": 0, "inlier": 0,
            "rasio_inlier": 0.0, "galat_reproyeksi": float("nan")}
    if d1 is None or d2 is None:
        return None, info, None
    pasang = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    baik = [p[0] for p in pasang if len(p) == 2 and p[0].distance < rasio * p[1].distance]
    info["pasangan_baik"] = len(baik)
    if len(baik) < 4:
        return None, info, (k1, k2, baik, None)
    p1 = np.float32([k1[m.queryIdx].pt for m in baik])
    p2 = np.float32([k2[m.trainIdx].pt for m in baik])
    H, mask = cv2.findHomography(p1, p2, cv2.RANSAC, ambang)
    if H is None:
        return None, info, (k1, k2, baik, None)
    inl = mask.ravel().astype(bool)
    proj = cv2.perspectiveTransform(p1[inl].reshape(-1, 1, 2), H).reshape(-1, 2)
    info.update(inlier=int(inl.sum()), rasio_inlier=float(inl.mean()),
                galat_reproyeksi=float(np.linalg.norm(proj - p2[inl], axis=1).mean()))
    return H, info, (k1, k2, baik, inl)


def layak(info, inlier_min=30, rasio_min=0.5):
    """Syarat minimum sebelum hasil penjajaran dipakai otomatis."""
    return info["inlier"] >= inlier_min and info["rasio_inlier"] >= rasio_min


def normalisasi_daun(img, mask_daun, ukuran=128, mask_lain=None, tepi=4):
    """Potong daun memakai mask, putar agar sumbu panjang mendatar, jadikan persegi, ubah ke ukuran x ukuran.
    Citra memakai interpolasi bilinear; mask (daun dan mask_lain) memakai nearest neighbor."""
    pts = cv2.findNonZero(mask_daun)
    (cx, cy), (w, h), sudut = cv2.minAreaRect(pts)
    if w < h:                        # jadikan sisi panjang mendatar
        sudut += 90
        w, h = h, w
    M = cv2.getRotationMatrix2D((cx, cy), sudut, 1.0)
    H_, W_ = mask_daun.shape
    # kanvas cukup besar agar daun tidak terpotong saat diputar
    sisi = int(np.ceil(np.hypot(H_, W_)))
    M[0, 2] += sisi / 2 - cx
    M[1, 2] += sisi / 2 - cy
    putar = lambda x, f: cv2.warpAffine(x, M, (sisi, sisi), flags=f, borderMode=cv2.BORDER_REPLICATE if f == cv2.INTER_LINEAR else cv2.BORDER_CONSTANT)
    img_r = putar(img, cv2.INTER_LINEAR)
    md_r = putar(mask_daun, cv2.INTER_NEAREST)
    lain_r = [putar(m, cv2.INTER_NEAREST) for m in (mask_lain or [])]
    x, y, bw, bh = cv2.boundingRect(md_r)
    s = max(bw, bh) + 2 * tepi
    x0, y0 = int(x + bw / 2 - s / 2), int(y + bh / 2 - s / 2)
    potong = lambda a: a[max(y0, 0):y0 + s, max(x0, 0):x0 + s]
    def kotak(a, interp):
        p = potong(a)
        hh, ww = p.shape[:2]
        if hh != ww:                 # isi sisi yang kurang
            n = max(hh, ww)
            pad = [(0, n - hh), (0, n - ww)] + ([(0, 0)] if a.ndim == 3 else [])
            p = np.pad(p, pad, mode="edge" if a.ndim == 3 else "constant")
        return cv2.resize(p, (ukuran, ukuran), interpolation=interp)
    hasil = {"citra": kotak(img_r, cv2.INTER_AREA), "mask_daun": kotak(md_r, cv2.INTER_NEAREST),
             "sudut": float(sudut), "skala": ukuran / s}
    hasil["mask_lain"] = [kotak(m, cv2.INTER_NEAREST) for m in lain_r]
    return hasil
