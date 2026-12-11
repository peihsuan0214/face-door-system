"""活體偵測（Liveness Detection）：防止拿照片 / 手機畫面騙過刷臉

原理：
  人臉辨識只比對「長得像不像」，照片當然很像，所以會通過。
  活體偵測再多問一句「鏡頭前是不是活人」：系統隨機出一個動作，做到了才開門。
  照片不會眨眼，也不會有立體的轉頭變化。

  1. 眨眼偵測 — EAR（Eye Aspect Ratio，眼睛長寬比）
       每隻眼睛有 6 個特徵點 p1~p6（face_recognition.face_landmarks 提供）
                 |p2 - p6| + |p3 - p5|
         EAR = ---------------------------
                     2 × |p1 - p4|
       睜眼時 EAR 約 0.25~0.35，閉眼時會掉到 0.15 以下。
       「先睜眼 → EAR 掉到門檻以下 → 再睜開」= 一次眨眼。

  2. 轉頭偵測 — 鼻尖相對兩眼中心的水平偏移
         偏移 = (鼻尖 x − 兩眼中心 x) ÷ 兩眼距離
       正臉時接近 0；真人轉頭時鼻子（立體）會明顯偏向一邊。
       照片是平面的：就算把手機左右轉，鼻子和眼睛一起被壓扁，比例幾乎不變。

  隨機出題（眨眼或轉頭）可以讓「預先錄好的影片」也比較難通過。
"""
import random
import time

import numpy as np

# ---------- 參數（可依鏡頭與光線調整，也可做實驗寫進報告） ----------
EAR_OPEN = 0.24          # 高於這個值算睜眼
EAR_CLOSED = 0.20        # 低於這個值算閉眼
TURN_BASELINE_FRAMES = 3 # 出題後前幾格的偏移平均 = 這個人「正臉」時的基準
TURN_DELTA = 0.18        # 偏移和基準差超過這個值就算有轉頭
                         # （用相對變化：鏡頭不在正前方、人坐偏也能用）
TIMEOUT_SECONDS = 6      # 幾秒內沒完成動作就算活體驗證失敗

CHALLENGES = {
    "blink": "請慢慢眨一下眼睛",
    "turn": "請把頭稍微轉向一邊（約 20～30 度），再轉回正面",
}


def _dist(a, b):
    return float(np.linalg.norm(np.array(a, float) - np.array(b, float)))


def eye_aspect_ratio(eye):
    """eye：6 個 (x, y) 點，順序同 dlib 68 點模型"""
    p1, p2, p3, p4, p5, p6 = eye
    return (_dist(p2, p6) + _dist(p3, p5)) / (2.0 * _dist(p1, p4) + 1e-6)


def measure(landmarks):
    """landmarks：face_recognition.face_landmarks() 回傳的一張臉
    回傳 (平均 EAR, 轉頭偏移)"""
    ear = (eye_aspect_ratio(landmarks["left_eye"]) +
           eye_aspect_ratio(landmarks["right_eye"])) / 2
    left_c = np.mean(landmarks["left_eye"], axis=0)
    right_c = np.mean(landmarks["right_eye"], axis=0)
    eye_mid = (left_c + right_c) / 2
    eye_gap = np.linalg.norm(left_c - right_c) + 1e-6
    nose = np.mean(landmarks["nose_tip"], axis=0)
    yaw = float((nose[0] - eye_mid[0]) / eye_gap)
    return ear, yaw


class Challenge:
    """一次活體驗證：start() 出題 → 每格畫面 update() → passed / expired"""

    def __init__(self, person, kind=None):
        self.person = person
        self.kind = kind or random.choice(list(CHALLENGES))
        self.text = CHALLENGES[self.kind]
        self.start = time.time()
        self.passed = False
        self._ready = False      # 眨眼：先看到睜眼
        self._yaw_samples = []   # 轉頭：收集基準
        self.baseline = None
        self.delta = 0.0         # 目前轉頭幅度（顯示用）

    @property
    def remaining(self):
        return max(0.0, TIMEOUT_SECONDS - (time.time() - self.start))

    @property
    def expired(self):
        return not self.passed and self.remaining <= 0

    def update(self, landmarks):
        if self.passed or landmarks is None:
            return self.passed
        ear, yaw = measure(landmarks)
        if self.kind == "blink":
            if ear > EAR_OPEN:
                self._ready = True
            elif self._ready and ear < EAR_CLOSED:
                self.passed = True
        else:  # turn：和自己正臉時的基準比，不看絕對值
            if self.baseline is None:
                self._yaw_samples.append(yaw)
                if len(self._yaw_samples) >= TURN_BASELINE_FRAMES:
                    self.baseline = float(np.median(self._yaw_samples))
            else:
                self.delta = yaw - self.baseline
                if abs(self.delta) > TURN_DELTA:
                    self.passed = True
        return self.passed

    def debug_text(self, landmarks):
        ear, yaw = measure(landmarks)
        if self.kind == "blink":
            return f"EAR {ear:.2f}（閉眼需 < {EAR_CLOSED}）"
        if self.baseline is None:
            return "轉頭：記錄正臉基準中…"
        return f"轉頭幅度 {abs(self.delta):.2f} / 需要 {TURN_DELTA}"
