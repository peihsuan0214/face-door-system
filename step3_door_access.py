"""步驟 3：刷臉門禁（對應課本 ch11-1a.py，再加上門禁邏輯）

課本版本：Webcam 每一格畫面 → 找臉 → 算編碼 → 和已知編碼算距離 → 距離 < 0.4 就顯示姓名
這裡多加的門禁功能：
  - 同一人連續被認出 CONFIRM_FRAMES 次才開門（避免一閃而過的誤判）
  - 開門狀態維持 DOOR_OPEN_SECONDS 秒，畫面顯示「門已開啟」
  - 每次開門 / 陌生人拒絕都寫入 access_log.csv（同一人 COOLDOWN 秒內不重複記錄）
  - 畫面縮小 1/2 再辨識，速度較快
按 q 離開。
"""
import csv
import os
import time
import pickle
from datetime import datetime

import cv2
import numpy as np
import face_recognition
from common import ENCODING_FILE, LOG_FILE, put_text

# ---------- 參數（可以調整做實驗寫進報告） ----------
THRESHOLD = 0.4          # 距離門檻：課本用 0.4；套件預設 0.6。越小越嚴格
CONFIRM_FRAMES = 3       # 連續幾次認出同一人才開門
DOOR_OPEN_SECONDS = 3    # 開門維持秒數
COOLDOWN = 10            # 同一人幾秒內不重複寫入紀錄
SCALE = 0.5              # 辨識時把畫面縮小的比例

# ---------- 讀入已知人臉編碼 ----------
if not os.path.exists(ENCODING_FILE):
    print("找不到 faces_encoding.dat，請先執行：python step2_encode_faces.py")
    raise SystemExit(1)
with open(ENCODING_FILE, "rb") as f:
    known_face_list = pickle.load(f)
known_face_encodings = [data["face_encoding"] for data in known_face_list]
print("已載入", [d["name"] for d in known_face_list])


def write_log(name, distance, result):
    new_file = not os.path.exists(LOG_FILE)
    # utf-8-sig 讓 Excel 打開不會亂碼
    with open(LOG_FILE, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["時間", "姓名", "距離", "結果"])
        w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    name, f"{distance:.3f}", result])


last_name, streak = None, 0
door_open_until, door_owner = 0, ""
last_logged = {}

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
while True:
    success, img = cap.read()
    if not success:
        break

    small = cv2.resize(img, (0, 0), fx=SCALE, fy=SCALE)
    rgb_img = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    locations = face_recognition.face_locations(rgb_img)            # ① 人臉偵測
    encodings = face_recognition.face_encodings(rgb_img, locations)  # ② 臉部編碼

    seen_name = None
    for idx, encoding in enumerate(encodings):
        top, right, bottom, left = [int(v / SCALE) for v in locations[idx]]

        # ③ 比對：算和每個已知人臉的歐氏距離，取最小的
        distances = face_recognition.face_distance(known_face_encodings, encoding)
        best_match_index = np.argmin(distances)
        best = distances[best_match_index]
        if best < THRESHOLD:
            name = known_face_list[best_match_index]["name"]
            color = (0, 200, 0)          # 綠框：認得
            seen_name, seen_dist = name, best
        else:
            name = "Unknown"
            color = (0, 0, 255)          # 紅框：陌生人
            now = time.time()
            if now - last_logged.get("Unknown", 0) > COOLDOWN:
                write_log("Unknown", best, "拒絕")
                last_logged["Unknown"] = now

        cv2.rectangle(img, (left, top), (right, bottom), color, 2)
        cv2.rectangle(img, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
        put_text(img, f"{name} {best:.2f}", (left + 6, bottom - 6), (255, 255, 255), 22)

    # ④ 門禁判斷：連續 CONFIRM_FRAMES 次是同一個認得的人才開門
    if seen_name and seen_name == last_name:
        streak += 1
    else:
        streak = 1 if seen_name else 0
    last_name = seen_name

    now = time.time()
    if seen_name and streak >= CONFIRM_FRAMES and now > door_open_until:
        door_open_until = now + DOOR_OPEN_SECONDS
        door_owner = seen_name
        if now - last_logged.get(seen_name, 0) > COOLDOWN:
            write_log(seen_name, seen_dist, "開門")
            last_logged[seen_name] = now
        print(datetime.now().strftime("%H:%M:%S"), seen_name, "刷臉成功，開門")

    # 畫面上方狀態列
    if now < door_open_until:
        cv2.rectangle(img, (0, 0), (img.shape[1], 50), (0, 160, 0), cv2.FILLED)
        put_text(img, f"門已開啟：歡迎 {door_owner}", (15, 38), (255, 255, 255), 28)
    else:
        cv2.rectangle(img, (0, 0), (img.shape[1], 50), (60, 60, 60), cv2.FILLED)
        put_text(img, "門已上鎖：請看鏡頭刷臉", (15, 38), (255, 255, 255), 28)

    cv2.imshow("Face Door", img)
    key = cv2.waitKey(1) & 0xFF
    # q / Q / Esc 離開；或直接按視窗右上角 X 關閉
    if key in (ord("q"), ord("Q"), 27):
        break
    if cv2.getWindowProperty("Face Door", cv2.WND_PROP_VISIBLE) < 1:
        break

cap.release()
cv2.destroyAllWindows()
