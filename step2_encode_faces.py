"""步驟 2：建立人臉資料編碼（對應課本 ch11-1.py）

做的事：
  1. 掃描 images 資料夾中所有照片，檔名（不含副檔名）就是姓名
  2. 用 face_recognition.face_encodings() 把每張臉轉成 128 維向量
  3. 用 pickle 把「姓名 + 向量」的字典串列存成 faces_encoding.dat

課本是把 known_face_list 寫死在程式裡；這裡改成自動掃資料夾，
新增人員時只要放照片、重跑這支程式即可。
"""
import os
import cv2
import pickle
import face_recognition
from common import IMAGES_DIR, ENCODING_FILE, imread_unicode

known_face_list = []
files = sorted(f for f in os.listdir(IMAGES_DIR)
               if f.lower().endswith((".jpg", ".jpeg", ".png")))

for filename in files:
    fname = os.path.join(IMAGES_DIR, filename)
    print("人臉:[", fname, "]編碼中...")
    img = imread_unicode(fname)
    if img is None:
        print("  無法讀取，略過")
        continue
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)   # OpenCV 是 BGR，dlib 要 RGB

    locations = face_recognition.face_locations(rgb_img)
    if len(locations) == 0:
        print("  找不到人臉，略過（請換一張正面、光線充足的照片）")
        continue
    if len(locations) > 1:
        print(f"  有 {len(locations)} 張臉，只取最大的那張")
        locations = [max(locations, key=lambda b: (b[2] - b[0]) * (b[1] - b[3]))]

    encodings = face_recognition.face_encodings(rgb_img, locations)
    known_face_list.append({
        "name": os.path.splitext(filename)[0],
        "filename": filename,
        "face_encoding": encodings[0],   # 128 維 numpy 陣列
    })
    print("人臉:[", fname, "]編碼完成...")

with open(ENCODING_FILE, "wb") as f:
    pickle.dump(known_face_list, f)
print(f"共 {len(known_face_list)} 人，人臉編碼已經成功寫入 faces_encoding.dat...")
