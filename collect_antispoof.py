"""收集防偽訓練資料：真人臉（real）與翻拍臉（spoof）

用法（先關掉門禁網頁，鏡頭同時只能給一個程式用）：
    python collect_antispoof.py

按鍵：
    r      開始 / 停止 錄「真人」  → 真人直接對著鏡頭
    s      開始 / 停止 錄「翻拍」  → 拿手機（照片或影片）/ 列印照片對著鏡頭
    Esc/q  離開

錄製中每 3 格畫面自動存一張臉部裁切到 dataset/real 或 dataset/spoof（PNG，不壓縮，保留紋理）。
每按一次開始就是一個新的「場次（session）」，訓練時會用場次切分訓練 / 測試資料，
避免同一段影片的相鄰畫面同時出現在訓練和測試裡，讓準確率虛高。

建議收集方式（越多樣，模型越不容易被新手法騙過）：
    真人：每位組員都錄；不同距離、角度、光線（開燈 / 關燈 / 窗邊）；有無眼鏡
    翻拍：不同手機、不同螢幕亮度、照片和影片、列印照片；遠近、傾斜角度都換一換
    兩類各至少 300 張以上、各 5 個場次以上
"""
import os
import time
import cv2
import face_recognition

from antispoof import DATASET_DIR, crop_face
from common import put_text

SCALE = 0.5          # 和 app.py 相同：縮小一半偵測人臉
SAVE_EVERY = 3

for label in ("real", "spoof"):
    os.makedirs(os.path.join(DATASET_DIR, label), exist_ok=True)


def count(label):
    return len([f for f in os.listdir(os.path.join(DATASET_DIR, label)) if f.endswith(".png")])


recording, session, frame_no, saved = None, None, 0, 0
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
win = "Collect anti-spoof data"

while True:
    ok, img = cap.read()
    if not ok:
        print("讀不到鏡頭畫面")
        break
    raw = img.copy()
    small = cv2.resize(img, (0, 0), fx=SCALE, fy=SCALE)
    locs = face_recognition.face_locations(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    locs = [tuple(int(v / SCALE) for v in l) for l in locs]

    if locs:
        # 只取最大的臉
        loc = max(locs, key=lambda b: (b[2] - b[0]) * (b[1] - b[3]))
        top, right, bottom, left = loc
        color = {"real": (0, 200, 0), "spoof": (0, 0, 255)}.get(recording, (200, 200, 200))
        cv2.rectangle(img, (left, top), (right, bottom), color, 2)

        frame_no += 1
        if recording and frame_no % SAVE_EVERY == 0:
            face = crop_face(raw, loc)
            if face is not None:
                path = os.path.join(DATASET_DIR, recording, f"{session}_{frame_no:05d}.png")
                ok_, buf = cv2.imencode(".png", face)
                buf.tofile(path)            # 支援中文路徑
                saved += 1

    if recording:
        tip = f"● 錄製中：{'真人 real' if recording == 'real' else '翻拍 spoof'}（本場 {saved} 張）再按一次停止"
        put_text(img, tip, (10, 34), (0, 0, 255) if recording == "spoof" else (0, 200, 0), 22)
    else:
        put_text(img, "r=錄真人  s=錄翻拍  Esc=離開", (10, 34), (0, 255, 255), 22)
    put_text(img, f"目前資料：real {count('real')} 張 / spoof {count('spoof')} 張",
             (10, img.shape[0] - 14), (255, 255, 255), 20)
    cv2.imshow(win, img)

    key = cv2.waitKey(1) & 0xFF
    for k, label in ((ord("r"), "real"), (ord("s"), "spoof")):
        if key in (k, k - 32):          # 大小寫都可以
            if recording == label:
                print(f"停止錄製 {label}，本場存了 {saved} 張")
                recording = None
            else:
                recording, saved = label, 0
                session = f"{label}{time.strftime('%Y%m%d%H%M%S')}"
                print(f"開始錄製 {label}（場次 {session}）")
    if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
        break

cap.release()
cv2.destroyAllWindows()
print(f"資料夾 dataset：real {count('real')} 張、spoof {count('spoof')} 張")
print("下一步：python train_antispoof.py")
