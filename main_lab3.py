"""Лабораторна робота №3. Фільтрація та покращення якості цифрових зображень.

Рівень I (група вимог 1): розвиток ЛР2 (ідентифікація НСК «Олімпійський»).

Етапи:
  1. Аналіз якості, гістограми яскравості та кольорових каналів (до/після
     корекції кольору).
  2. R&D: 7 комбінацій фільтрації та корекції (у т.ч. корекція кольору:
     баланс білого "сірий світ" + CLAHE по L-каналу Lab). Оцінка контуру
     за двома режимами порогу: фіксований (T=210) та адаптивний (відносний:
     медіана + 0,8·(P99,5 − медіана)). Еталон контуру -- консенсус (більшість голосів) усіх комбінацій
     або ручна маска (--ref1, --ref2); еталон НЕ збігається з жодною
     окремою комбінацією, тому IoU не є круговим.
  3. Негативний контроль: стадіон НЕ повинен «впізнаватися» у сторонніх
     об'єктах (фон знімка 2, інші контури, опційно інші зображення --neg).
  4. Верифікація на спотворених знімках (сіль-перець, гаусів шум, низький
     контраст, JPEG) для КОЖНОЇ комбінації й обох режимів порогу, багато
     повторів (seed), частка успішних ідентифікацій.

Правило ідентифікації: D_Hu < HU_LIMIT  і  inliers >= MIN_INLIERS.
Запуск: python main_lab3.py olympiyskiy_1.jpg olympiyskiy_2.jpg --no-show
"""

import argparse
import csv
import os

import cv2
import matplotlib

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import fourier_gaussian

# ----------------------------- Параметри -----------------------------------
ROOF_THRESHOLD = 210      # фіксований поріг білого даху
HU_LIMIT = 0.1            # поріг відстані Ху
MIN_INLIERS = 15          # мінімум inliers RANSAC
RATIO = 0.8               # ratio-тест Лоу
RANSAC_PX = 4.0           # допуск RANSAC, px
ROI_GROW = 25             # розширення маски ROI навколо контуру, px
N_SEEDS = 10              # кількість повторів для випадкових спотворень
THR_MODES = ("fixed", "rel")


# ------------------- 1. Аналіз якості, гістограми, колір --------------------
def image_quality_metrics(gray):
    """Статистики яскравості, контраст Мікельсона, шум за Іммеркером."""
    g = gray.astype(np.float64)
    p1, p99 = np.percentile(g, [1, 99])
    h, w = gray.shape
    m = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    conv = cv2.filter2D(g, cv2.CV_64F, m)[1:-1, 1:-1]   # без крайових пікселів
    sigma_n = np.sum(np.abs(conv)) * np.sqrt(0.5 * np.pi) / (
        6.0 * (w - 2) * (h - 2))
    return {
        "mean": round(float(g.mean()), 2),
        "std": round(float(g.std()), 2),
        "p1": round(float(p1), 1),
        "p99": round(float(p99), 1),
        "michelson": round(float((p99 - p1) / max(p99 + p1, 1.0)), 3),
        "noise_sigma": round(float(sigma_n), 2),
        "frac_ge_T": round(float(100.0 * np.mean(gray >= ROOF_THRESHOLD)), 1),
    }


def channel_means(bgr):
    """Середні значення каналів B, G, R."""
    return [round(float(bgr[:, :, i].mean()), 1) for i in range(3)]


def psnr(ref, test):
    mse = np.mean((ref.astype(np.float64) - test.astype(np.float64)) ** 2)
    if mse < 1e-10:
        return 100.0
    return float(10.0 * np.log10((255.0 ** 2) / mse))


# ------------------------ 2. Фільтрація та корекція -------------------------
def to_gray(img):
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def stretch_contrast(gray, low=1.0, high=99.9):
    lo, hi = np.percentile(gray, [low, high])
    out = (gray.astype(np.float32) - lo) * 255.0 / max(hi - lo, 1.0)
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_clahe(gray, clip_limit=2.5, grid_size=(8, 8)):
    return cv2.createCLAHE(clipLimit=clip_limit,
                           tileGridSize=grid_size).apply(gray)


def unsharp_mask(gray, sigma=1.5, amount=0.8):
    blurred = cv2.GaussianBlur(gray, (0, 0), sigma)
    sharp = cv2.addWeighted(gray, 1.0 + amount, blurred, -amount, 0)
    return np.clip(sharp, 0, 255).astype(np.uint8)


def fourier_lowpass(gray, sigma_freq=1.8):
    """Гаусів ФНЧ у просторі Фур'є (еквівалент гаусового розмиття σ px)."""
    f = np.fft.fft2(gray.astype(np.float32))
    back = np.real(np.fft.ifft2(fourier_gaussian(f, sigma=sigma_freq)))
    return np.clip(back, 0, 255).astype(np.uint8)


def gray_world_wb(bgr):
    """Корекція кольору: баланс білого за гіпотезою «сірого світу»."""
    img = bgr.astype(np.float32)
    means = img.reshape(-1, 3).mean(axis=0)
    gain = means.mean() / np.maximum(means, 1e-6)
    return np.clip(img * gain, 0, 255).astype(np.uint8)


def clahe_lab(bgr, clip_limit=2.5):
    """Корекція яскравості без спотворення відтінків: CLAHE по L у Lab."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = apply_clahe(lab[:, :, 0], clip_limit)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def color_correct(bgr):
    """Повна корекція кольору: баланс білого + CLAHE(L)."""
    return clahe_lab(gray_world_wb(bgr))


def get_enhancement_pipelines():
    """R&D комбінації. Вхід -- BGR (uint8), вихід -- gray (uint8)."""
    bil = lambda g: cv2.bilateralFilter(g, d=7, sigmaColor=50, sigmaSpace=50)
    return {
        "1. Без фільтрації (raw)": lambda im: to_gray(im).copy(),
        "2. Gauss(5x5) + перцентилі": lambda im: stretch_contrast(
            cv2.GaussianBlur(to_gray(im), (5, 5), 0)),
        "3. Median(5) + CLAHE": lambda im: apply_clahe(
            cv2.medianBlur(to_gray(im), 5)),
        "4. Bilateral + CLAHE": lambda im: apply_clahe(bil(to_gray(im))),
        "5. Bilateral + CLAHE + Unsharp": lambda im: unsharp_mask(
            apply_clahe(bil(to_gray(im)))),
        "6. Fourier ФНЧ + перцентилі": lambda im: stretch_contrast(
            fourier_lowpass(to_gray(im))),
        "7. Колір: WB + CLAHE(L) + Gauss": lambda im: stretch_contrast(
            cv2.GaussianBlur(to_gray(color_correct(im)), (5, 5), 0)),
    }


# ----------------- 3. Векторизація та ознаки ідентифікації ------------------
def relative_threshold(gray, q=99.5, k=0.8):
    """Адаптивний поріг, прив'язаний до розподілу яскравості самого знімка:
    T = медіана + k·(P_q − медіана). Не залежить від того, чи розтягнула
    корекція гістограму (CLAHE, перцентилі), на відміну від фіксованого 210."""
    med = float(np.median(gray))
    hi = float(np.percentile(gray, q))
    return med + k * (hi - med)


def threshold_value(enh, mode):
    return float(ROOF_THRESHOLD) if mode == "fixed" else relative_threshold(enh)


def _clean_mask(mask, k=7):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)


def sorted_contours(mask):
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return sorted(cs, key=cv2.contourArea, reverse=True)


def extract_mask(enh, mode="fixed"):
    t = threshold_value(enh, mode)
    _, th = cv2.threshold(enh, t, 255, cv2.THRESH_BINARY)
    return _clean_mask(th)


def extract_contour(enh, mode="fixed"):
    cs = sorted_contours(extract_mask(enh, mode))
    return (cs[0] if cs else None)


def filled(contour, shape):
    m = np.zeros(shape, np.uint8)
    if contour is not None:
        cv2.drawContours(m, [contour], -1, 255, -1)
    return m


def iou_masks(a, b):
    a, b = a > 0, b > 0
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def hu_distance(c_a, c_b):
    if c_a is None or c_b is None:
        return float("nan")
    return float(cv2.matchShapes(c_a, c_b, cv2.CONTOURS_MATCH_I1, 0.0))


def roi_mask_from(mask, grow=ROI_GROW):
    return cv2.dilate(mask, np.ones((grow, grow), np.uint8))


def match_orb(gray1, roi1, gray2, roi2, nfeatures=2000):
    """ORB у ROI + ratio-тест + RANSAC (афінна модель подібності)."""
    res = {"kp1": [], "kp2": [], "inliers": [], "n_good": 0, "n_inliers": 0}
    if roi1 is None or roi2 is None or not roi1.any() or not roi2.any():
        return res
    orb = cv2.ORB_create(nfeatures=nfeatures)
    kp1, des1 = orb.detectAndCompute(gray1, roi1)
    kp2, des2 = orb.detectAndCompute(gray2, roi2)
    res["kp1"], res["kp2"] = kp1, kp2
    if des1 is None or des2 is None or len(kp1) < 3 or len(kp2) < 3:
        return res
    knn = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(des1, des2, k=2)
    good = [p[0] for p in knn
            if len(p) == 2 and p[0].distance < RATIO * p[1].distance]
    res["n_good"] = len(good)
    if len(good) < 3:
        return res
    src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    M, inl = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_PX)
    if M is not None:
        res["inliers"] = [m for m, k in zip(good, inl.ravel()) if k]
        res["n_inliers"] = int(inl.sum())
    return res


def identify(ref_enh, ref_contour, test_enh, test_contour):
    """Правило (16). Повертає (впізнано, D_Hu, inliers, matches)."""
    hu = hu_distance(ref_contour, test_contour)
    roi1 = roi_mask_from(filled(ref_contour, ref_enh.shape))
    roi2 = roi_mask_from(filled(test_contour, test_enh.shape))
    m = match_orb(ref_enh, roi1, test_enh, roi2)
    ok = (not np.isnan(hu)) and hu < HU_LIMIT and m["n_inliers"] >= MIN_INLIERS
    return ok, hu, m["n_inliers"], m


# --------------------------- 4. Еталон контуру ------------------------------
def consensus_reference(img, pipelines, mode):
    """Еталонна маска: голосування більшості по масках усіх комбінацій.
    Жодна окрема комбінація не є еталоном, тому IoU не дорівнює 1 за
    побудовою."""
    shape = img.shape[:2]
    votes = np.zeros(shape, np.int32)
    for fn in pipelines.values():
        c = extract_contour(fn(img), mode)
        votes += (filled(c, shape) > 0)
    return ((votes * 2 > len(pipelines)) * 255).astype(np.uint8)


def load_reference(path, img, pipelines, mode):
    if path:
        m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise FileNotFoundError(f"Не вдалося відкрити маску {path}")
        m = cv2.resize(m, (img.shape[1], img.shape[0]),
                       interpolation=cv2.INTER_NEAREST)
        return ((m > 127) * 255).astype(np.uint8), "ручна маска"
    return consensus_reference(img, pipelines, mode), "консенсус комбінацій"


# ------------------------- 5. Спотворення для тесту -------------------------
def degrade_image(img, mode, seed=42):
    rng = np.random.default_rng(seed)
    if mode == "salt_pepper":
        out = img.copy()
        rnd = rng.random(img.shape[:2])
        out[rnd < 0.02] = 0
        out[rnd > 0.98] = 255
        return out
    if mode == "gaussian_noise":
        noisy = img.astype(np.float32) + rng.normal(0, 22, img.shape)
        return np.clip(noisy, 0, 255).astype(np.uint8)
    if mode == "low_contrast_dark":
        return np.clip(img.astype(np.float32) * 0.55 + 15, 0, 255
                       ).astype(np.uint8)
    if mode == "jpeg":
        _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 20])
        return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    return img.copy()


DISTORTIONS = [
    ("Імпульсний шум (сіль-перець 4%)", "salt_pepper", True),
    ("Гаусів шум (sigma=22)", "gaussian_noise", True),
    ("Низький контраст + затемнення", "low_contrast_dark", False),
    ("JPEG, якість 20", "jpeg", False),
]


# ---------------------------- 6. Візуалізація -------------------------------
def save_histograms_figure(imgs, path):
    """imgs: список (назва, gray)."""
    fig, axes = plt.subplots(2, len(imgs), figsize=(4 * len(imgs), 7))
    for i, (title, im) in enumerate(imgs):
        axes[0, i].imshow(im, cmap="gray", vmin=0, vmax=255)
        axes[0, i].set_title(title, fontsize=9)
        axes[0, i].axis("off")
        axes[1, i].hist(im.ravel(), bins=256, range=(0, 256),
                        color="steelblue")
        axes[1, i].axvline(ROOF_THRESHOLD, color="red", ls="--", lw=1,
                           label=f"T={ROOF_THRESHOLD}")
        axes[1, i].axvline(relative_threshold(im), color="green", ls="--",
                           lw=1, label="відносний поріг")
        axes[1, i].set_xlim(0, 255)
        axes[1, i].set_xlabel("Яскравість")
        axes[1, i].legend(loc="upper left", fontsize=7)
    axes[1, 0].set_ylabel("Кількість пікселів")
    fig.suptitle("Гістограми яскравості до та після покращення")
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_color_figure(img, corrected, path):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for j, (title, im) in enumerate([("Оригінал", img),
                                     ("Баланс білого + CLAHE(L)", corrected)]):
        axes[0, j].imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        axes[0, j].set_title(title)
        axes[0, j].axis("off")
        for ch, col in zip(range(3), ("blue", "green", "red")):
            axes[1, j].hist(im[:, :, ch].ravel(), bins=64, range=(0, 256),
                            color=col, alpha=0.5)
        axes[1, j].set_xlabel("Значення каналу B/G/R")
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_rnd_figure(img, pipelines, ref_mask, mode, path):
    gray_shape = img.shape[:2]
    n = len(pipelines)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 3.6 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (name, fn) in zip(axes, pipelines.items()):
        enh = fn(img)
        c = extract_contour(enh, mode)
        vis = cv2.cvtColor(enh, cv2.COLOR_GRAY2RGB)
        score = iou_masks(filled(c, gray_shape), ref_mask)
        if c is not None:
            x, y, w, h = cv2.boundingRect(c)
            cv2.drawContours(vis, [c], -1, (0, 255, 0), 2)
            cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 0, 0), 1)
        ax.imshow(vis)
        ax.set_title(f"{name}\nIoU = {score:.3f}", fontsize=8)
        ax.axis("off")
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle(f"R&D фільтрації (знімок, режим порогу: {mode})")
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_success_figure(table, filters, path):
    """table[(distortion, filter, mode)] = частка успіхів (0..1)."""
    dnames = [d[0] for d in DISTORTIONS]
    fig, axes = plt.subplots(1, len(THR_MODES), figsize=(7 * len(THR_MODES), 5))
    axes = np.atleast_1d(axes)
    for ax, mode in zip(axes, THR_MODES):
        mat = np.array([[table[(d, f, mode)] for d in dnames]
                        for f in filters])
        im = ax.imshow(mat, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
        ax.set_xticks(range(len(dnames)))
        ax.set_xticklabels([d[:16] for d in dnames], fontsize=7, rotation=20)
        ax.set_yticks(range(len(filters)))
        ax.set_yticklabels([f[:30] for f in filters], fontsize=8)
        for i in range(len(filters)):
            for j in range(len(dnames)):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                        fontsize=8)
        ax.set_title(f"Частка успішних ідентифікацій, поріг: {mode}")
    fig.colorbar(im, ax=axes, shrink=0.8)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_example_figure(ref_enh, ref_c, rows, path):
    """rows: список (підпис, enh, contour, hu, inliers, ok)."""
    fig, axes = plt.subplots(1, len(rows), figsize=(5 * len(rows), 4.2))
    axes = np.atleast_1d(axes)
    for ax, (label, enh, c, hu, ninl, ok) in zip(axes, rows):
        vis = cv2.cvtColor(enh, cv2.COLOR_GRAY2RGB)
        if c is not None:
            cv2.drawContours(vis, [c], -1, (0, 255, 0), 2)
        ax.imshow(vis)
        ax.set_title(f"{label}\nHu={hu:.3e} | inliers={ninl} | "
                     f"{'впізнано' if ok else 'НЕ впізнано'}", fontsize=8)
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


# ------------------------------- Основне ------------------------------------
def fmt(x):
    return "nan" if (isinstance(x, float) and np.isnan(x)) else x


def run_experiment(path1, path2, out_dir="results_lab3", ref1=None,
                   ref2=None, neg_paths=(), show=True):
    os.makedirs(out_dir, exist_ok=True)
    img1, img2 = cv2.imread(path1), cv2.imread(path2)
    if img1 is None or img2 is None:
        raise FileNotFoundError(f"Не вдалося відкрити {path1} або {path2}")
    gray1, gray2 = to_gray(img1), to_gray(img2)
    pipelines = get_enhancement_pipelines()
    pnames = list(pipelines)

    # ---- Етап 1. Якість, гістограми, колір ----
    print("=== Етап 1. Аналіз якості вхідних знімків ===")
    q_rows = []
    for tag, im in (("Знімок 1", img1), ("Знімок 2", img2)):
        q = image_quality_metrics(to_gray(im))
        cc = color_correct(im)
        qe = image_quality_metrics(pipelines[pnames[3]](im))
        print(f"{tag}: {q}")
        print(f"  канали B,G,R до: {channel_means(im)}  "
              f"після WB+CLAHE(L): {channel_means(cc)}")
        print(f"  після Bilateral+CLAHE: mean={qe['mean']} std={qe['std']} "
              f"частка>=210={qe['frac_ge_T']}%")
        q_rows.append({"image": tag, **q,
                       "BGR_before": channel_means(im),
                       "BGR_after_color_correction": channel_means(cc),
                       "mean_after_bil_clahe": qe["mean"],
                       "std_after_bil_clahe": qe["std"],
                       "frac_ge_T_after_bil_clahe": qe["frac_ge_T"]})
    write_csv(os.path.join(out_dir, "quality.csv"), q_rows,
              list(q_rows[0].keys()))
    save_histograms_figure(
        [("Знімок 1: оригінал", gray1),
         ("Знімок 1: Bilateral+CLAHE", pipelines[pnames[3]](img1)),
         ("Знімок 1: Gauss+перцентилі", pipelines[pnames[1]](img1)),
         ("Знімок 2: оригінал", gray2),
         ("Знімок 2: Bilateral+CLAHE", pipelines[pnames[3]](img2)),
         ("Знімок 2: Gauss+перцентилі", pipelines[pnames[1]](img2))],
        os.path.join(out_dir, "histograms_lab3.png"))
    save_color_figure(img1, color_correct(img1),
                      os.path.join(out_dir, "color_correction_lab3.png"))

    # ---- Етап 2. R&D ----
    rnd_rows = []
    refs = {}
    for mode in THR_MODES:
        r1, src1 = load_reference(ref1, img1, pipelines, mode)
        r2, src2 = load_reference(ref2, img2, pipelines, mode)
        refs[mode] = (r1, r2)
        print(f"\n=== Етап 2. R&D, режим порогу: {mode} "
              f"(еталон: {src1}) ===")
        print(f"{'Комбінація':34s}{'IoU1':>7s}{'IoU2':>7s}{'Hu 1-2':>11s}"
              f"{'Inl':>5s}{'K_M1':>7s}  Рішення")
        for name, fn in pipelines.items():
            e1, e2 = fn(img1), fn(img2)
            c1, c2 = extract_contour(e1, mode), extract_contour(e2, mode)
            i1 = iou_masks(filled(c1, gray1.shape), r1)
            i2 = iou_masks(filled(c2, gray2.shape), r2)
            ok, hu, ninl, _ = identify(e1, c1, e2, c2)
            km = image_quality_metrics(e1)["michelson"]
            a1 = int(cv2.contourArea(c1)) if c1 is not None else 0
            a2 = int(cv2.contourArea(c2)) if c2 is not None else 0
            print(f"{name:34s}{i1:7.3f}{i2:7.3f}{hu:11.3e}{ninl:5d}"
                  f"{km:7.3f}  {'впізнано' if ok else 'НЕ впізнано'}")
            rnd_rows.append({"threshold": mode, "pipeline": name,
                             "iou_1": round(i1, 3), "iou_2": round(i2, 3),
                             "hu_1_2": round(hu, 6) if not np.isnan(hu)
                             else "nan",
                             "orb_inliers": ninl, "michelson_1": km,
                             "area_1": a1, "area_2": a2,
                             "recognized": ok})
        save_rnd_figure(img1, pipelines, r1, mode,
                        os.path.join(out_dir, f"rnd_filtering_{mode}.png"))
    write_csv(os.path.join(out_dir, "rnd_filtering.csv"), rnd_rows,
              list(rnd_rows[0].keys()))

    # ---- Етап 2б. Негативний контроль ----
    print("\n=== Етап 2б. Негативний контроль (чужі об'єкти НЕ мають "
          "впізнаватися) ===")
    neg_rows = []
    neg_imgs = [(os.path.basename(p), cv2.imread(p)) for p in neg_paths]
    neg_imgs = [(n, im) for n, im in neg_imgs if im is not None]
    for mode in THR_MODES:
        for name in ("2. Gauss(5x5) + перцентилі",
                     "6. Fourier ФНЧ + перцентилі",
                     "7. Колір: WB + CLAHE(L) + Gauss"):
            fn = pipelines[name]
            e1 = fn(img1)
            c1 = extract_contour(e1, mode)
            e2 = fn(img2)
            cs = sorted_contours(extract_mask(e2, mode))
            # (а) інші контури знімка 2 (не найбільший)
            others = cs[1:4]
            # (б) фон знімка 2: ROI без стадіону
            stadium = roi_mask_from(filled(cs[0], gray2.shape)) \
                if cs else np.zeros(gray2.shape, np.uint8)
            bg_roi = cv2.bitwise_not(stadium)
            m_bg = match_orb(e1, roi_mask_from(filled(c1, gray1.shape)),
                             e2, bg_roi)
            cand = [(f"інший контур #{k + 2} (зн.2)", c, e2)
                    for k, c in enumerate(others)]
            for n_, im_ in neg_imgs:
                en = fn(im_)
                cn = extract_contour(en, mode)
                cand.append((f"{n_}", cn, en))
            for label, c, en in cand:
                ok, hu, ninl, _ = identify(e1, c1, en, c)
                neg_rows.append({"threshold": mode, "pipeline": name,
                                 "negative": label,
                                 "hu": round(hu, 4) if not np.isnan(hu)
                                 else "nan", "inliers": ninl,
                                 "recognized": ok})
            neg_rows.append({"threshold": mode, "pipeline": name,
                             "negative": "фон знімка 2 (ROI без стадіону)",
                             "hu": "-", "inliers": m_bg["n_inliers"],
                             "recognized": m_bg["n_inliers"] >= MIN_INLIERS})
    for r in neg_rows:
        print(f"{r['threshold']:6s}{r['pipeline'][:30]:32s}"
              f"{r['negative'][:34]:36s}hu={r['hu']!s:>8s} "
              f"inl={r['inliers']:3d} "
              f"{'ХИБНЕ СПРАЦЮВАННЯ' if r['recognized'] else 'ok'}")
    write_csv(os.path.join(out_dir, "negative_control.csv"), neg_rows,
              list(neg_rows[0].keys()))

    # ---- Етап 3. Верифікація на спотвореннях ----
    print("\n=== Етап 3. Верифікація: частка впізнань на спотвореному "
          f"знімку 2 (повторів: {N_SEEDS}) ===")
    filters = [n for n in pnames if not n.startswith("1.")]
    table, deg_rows = {}, []
    for title, mode_d, random_ in DISTORTIONS:
        seeds = range(N_SEEDS) if random_ else [42]
        for thr in THR_MODES:
            variants = [("Без фільтрації", pnames[0])] + \
                       [(f, f) for f in filters]
            for stage, fname in variants:
                fn = pipelines[fname]
                e_ref = fn(img1)
                c_ref = extract_contour(e_ref, thr)
                succ, his, inls, psn = [], [], [], []
                for s in seeds:
                    d2 = degrade_image(img2, mode_d, seed=s)
                    e = fn(d2)
                    c = extract_contour(e, thr)
                    ok, hu, ninl, _ = identify(e_ref, c_ref, e, c)
                    succ.append(ok)
                    his.append(hu)
                    inls.append(ninl)
                    psn.append(psnr(gray2, to_gray(d2) if stage ==
                                    "Без фільтрації" else e))
                rate = float(np.mean(succ))
                if stage != "Без фільтрації":
                    table[(title, stage, thr)] = rate
                else:
                    table[(title, "Без фільтрації", thr)] = rate
                deg_rows.append({
                    "distortion": title, "threshold": thr, "stage": stage,
                    "n_runs": len(succ), "success_rate": round(rate, 2),
                    "median_hu": fmt(round(float(np.nanmedian(his)), 4)
                                     if not np.all(np.isnan(his))
                                     else float("nan")),
                    "median_inliers": int(np.median(inls)),
                    "mean_psnr_db": round(float(np.mean(psn)), 2)})
    for title, _, _ in DISTORTIONS:
        print(f"\n{title}")
        for thr in THR_MODES:
            parts = [f"{r['stage'][:24]:24s} {r['success_rate']:.2f}"
                     for r in deg_rows
                     if r["distortion"] == title and r["threshold"] == thr]
            print(f"  [{thr}] " + " | ".join(parts))
    write_csv(os.path.join(out_dir, "degradation_verification.csv"),
              deg_rows, list(deg_rows[0].keys()))
    save_success_figure(table, ["Без фільтрації"] + filters,
                        os.path.join(out_dir, "success_rates_lab3.png"))

    # ---- Приклад для звіту: сіль-перець, seed=0, фіксований поріг ----
    d2 = degrade_image(img2, "salt_pepper", seed=0)
    rows = []
    for label, fname in (("Без фільтрації", pnames[0]),
                         ("Median(5)+CLAHE", pnames[2]),
                         ("Gauss+перцентилі", pnames[1])):
        fn = pipelines[fname]
        e_ref = fn(img1)
        c_ref = extract_contour(e_ref, "fixed")
        e = fn(d2)
        c = extract_contour(e, "fixed")
        ok, hu, ninl, _ = identify(e_ref, c_ref, e, c)
        rows.append((label, e, c, hu, ninl, ok))
    save_example_figure(None, None, rows,
                        os.path.join(out_dir, "salt_pepper_example.png"))

    print(f"\nУсі результати збережено у каталог «{out_dir}».")
    if show:
        plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("img1", nargs="?", default="olympiyskiy_1.jpg")
    ap.add_argument("img2", nargs="?", default="olympiyskiy_2.jpg")
    ap.add_argument("--out", default="results_lab3")
    ap.add_argument("--ref1", default=None,
                    help="ручна маска стадіону для знімка 1 (png)")
    ap.add_argument("--ref2", default=None,
                    help="ручна маска стадіону для знімка 2 (png)")
    ap.add_argument("--neg", nargs="*", default=[],
                    help="зображення ІНШИХ об'єктів для негативного контролю")
    ap.add_argument("--no-show", action="store_true")
    a = ap.parse_args()
    if a.no_show:
        matplotlib.use("Agg")
    run_experiment(a.img1, a.img2, a.out, a.ref1, a.ref2, a.neg,
                   show=not a.no_show)