"""紋理分類防偽（Face Anti-Spoofing by Color Texture Analysis）

為什麼紋理可以分辨真人和翻拍？
  手機螢幕 / 列印照片被鏡頭「再拍一次」時，影像會多出：
    - 摩爾紋（螢幕像素格線和鏡頭感光元件互相干涉的波紋）
    - 螢幕反光、亮度不均、顏色偏移（螢幕色域和真實膚色不同）
    - 細節變模糊（拍了兩次，皮膚毛孔等細紋理消失）
  這些差異肉眼不一定看得出來，但會反映在「局部紋理」和「色彩分布」上。

特徵：Color LBP（Local Binary Patterns，局部二值模式）
  1. 每個像素和周圍 8 個鄰居比亮度：鄰居 ≥ 中心記 1，否則記 0 → 得到 8 位元編碼
  2. 只保留「0/1 轉換 ≤ 2 次」的 58 種 uniform pattern（邊、角、點等基本紋理），其餘歸為 1 類 → 59 種
  3. 統計整張臉每種 pattern 出現的比例 → 59 維直方圖
  4. 在 HSV、YCrCb 共 6 個色彩通道 × 半徑 1、2 兩種尺度各做一次 → 6 × 2 × 59 = 708 維特徵向量
  （參考：Boulkenafet et al., "Face anti-spoofing based on color texture analysis", ICIP 2015）

分類器：SVM 等（train_antispoof.py 會比較數種模型），輸出「真人機率」p_real。
"""
import os
import pickle

import cv2
import numpy as np

from common import BASE_DIR

MODEL_FILE = os.path.join(BASE_DIR, "antispoof_model.pkl")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
CROP_SIZE = 64          # 臉部裁切後統一縮成 64×64
MARGIN = 0.2            # 臉框往外多取 20%，把邊緣（螢幕邊框、反光）也納入


# ---------- 臉部裁切（收集資料、訓練、即時辨識都用同一個函式，確保一致） ----------
def crop_face(img_bgr, loc, margin=MARGIN):
    """loc = (top, right, bottom, left)，以原圖座標表示"""
    top, right, bottom, left = loc
    h, w = img_bgr.shape[:2]
    mh, mw = int((bottom - top) * margin), int((right - left) * margin)
    t, b = max(0, top - mh), min(h, bottom + mh)
    l, r = max(0, left - mw), min(w, right + mw)
    if b - t < 20 or r - l < 20:
        return None
    return img_bgr[t:b, l:r].copy()


# ---------- LBP ----------
def _uniform_table():
    table = np.full(256, 58, dtype=np.uint8)
    idx = 0
    for v in range(256):
        bits = [(v >> i) & 1 for i in range(8)]
        transitions = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
        if transitions <= 2:
            table[v] = idx
            idx += 1
    return table


_UNIFORM = _uniform_table()
_OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]


def lbp_hist(channel, radius=1):
    """單一通道的 uniform LBP 直方圖（59 維，總和為 1）"""
    g = channel.astype(np.int16)
    r = radius
    c = g[r:-r, r:-r]
    code = np.zeros(c.shape, dtype=np.uint8)
    for bit, (dy, dx) in enumerate(_OFFSETS):
        n = g[r + dy * r: g.shape[0] - r + dy * r, r + dx * r: g.shape[1] - r + dx * r]
        code |= (n >= c).astype(np.uint8) << bit
    hist = np.bincount(_UNIFORM[code].ravel(), minlength=59).astype(np.float32)
    return hist / (hist.sum() + 1e-6)


def extract_features(face_bgr):
    """臉部影像 → 708 維 Color LBP 特徵向量"""
    face = cv2.resize(face_bgr, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(face, cv2.COLOR_BGR2HSV)
    ycc = cv2.cvtColor(face, cv2.COLOR_BGR2YCrCb)
    feats = []
    for space in (hsv, ycc):
        for ch in range(3):
            for radius in (1, 2):
                feats.append(lbp_hist(space[:, :, ch], radius))
    return np.concatenate(feats)


# ---------- 模型 ----------
def load_model():
    """回傳訓練好的模型資訊 dict；還沒訓練就回傳 None"""
    if not os.path.exists(MODEL_FILE):
        return None
    with open(MODEL_FILE, "rb") as f:
        return pickle.load(f)


def predict_real_prob(bundle, face_bgr):
    """回傳這張臉是「真人」的機率（0~1）"""
    x = extract_features(face_bgr).reshape(1, -1)
    model = bundle["model"]
    classes = list(model.classes_)
    return float(model.predict_proba(x)[0][classes.index(1)])   # 標籤 1 = 真人
