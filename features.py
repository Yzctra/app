"""Ekstraksi fitur (identik dengan notebook training)."""
import numpy as np, cv2
from scipy.stats import skew
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

SIZE = 128

def preprocess(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (SIZE, SIZE))
    return cv2.GaussianBlur(img, (3, 3), 0)

def segmentasi(img):
    """Pisahkan buah dari latar: Otsu pada kanal Saturation + morfologi."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    _, m = cv2.threshold(hsv[:, :, 1], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    # ambil komponen terbesar
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        idx = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
        m = np.where(lab == idx, 255, 0).astype(np.uint8)
    if m.sum() / 255 < 0.05 * m.size:      # gagal -> pakai seluruh citra
        m = np.full(m.shape, 255, np.uint8)
    return m

def fitur_hsv(img, mask):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    f = []
    for ch, bins, rng in [(0, 16, [0, 180]), (1, 8, [0, 256]), (2, 8, [0, 256])]:
        h = cv2.calcHist([hsv], [ch], mask, [bins], rng).flatten()
        f += list(h / (h.sum() + 1e-9))
    for ch in range(3):
        v = hsv[:, :, ch][mask > 0].astype(float)
        f += [v.mean(), v.std(), skew(v) if v.std() > 0 else 0.0]
    return f

def fitur_glcm(img, mask):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(mask > 0)
    roi = gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    roi = (roi // 4).astype(np.uint8)                      # 64 level
    g = graycomatrix(roi, [1], [0, np.pi/4, np.pi/2, 3*np.pi/4], levels=64, symmetric=True, normed=True)
    return [graycoprops(g, p).mean() for p in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]]

def fitur_lbp(img, mask):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(gray, 8, 1, method="uniform")
    h, _ = np.histogram(lbp[mask > 0], bins=np.arange(0, 11), range=(0, 10))
    return list(h / (h.sum() + 1e-9))

def ekstrak(path):
    img = preprocess(path)
    mask = segmentasi(img)
    return fitur_hsv(img, mask) + fitur_glcm(img, mask) + fitur_lbp(img, mask)


def ekstrak_dari_array(img_bgr):
    """Kembalikan (vektor fitur, citra praproses, mask, hasil segmentasi)."""
    img = cv2.GaussianBlur(cv2.resize(img_bgr, (SIZE, SIZE)), (3, 3), 0)
    mask = segmentasi(img)
    f = fitur_hsv(img, mask) + fitur_glcm(img, mask) + fitur_lbp(img, mask)
    return np.array(f).reshape(1, -1), img, mask, cv2.bitwise_and(img, img, mask=mask)
