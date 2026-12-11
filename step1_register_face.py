"""步驟 1：用 Webcam 拍照註冊人臉（課本沒有，方便你們自己建資料）

用法：
    python step1_register_face.py 王小明

畫面出現後，臉對準鏡頭：
    按 空白鍵 → 拍照存成 images/王小明.jpg
    按 q      → 離開
也可以不用這支程式，直接把正面大頭照放進 images 資料夾，
檔名就是要顯示的姓名（例如 images/Mary.jpg）。
"""
import os
import sys
import cv2
import face_recognition
from common import IMAGES_DIR, imwrite_unicode, put_text

if len(sys.argv) < 2:
    print("請輸入姓名，例如：python step1_register_face.py 王小明")
    sys.exit(1)

name = sys.argv[1]
os.makedirs(IMAGES_DIR, exist_ok=True)
save_path = os.path.join(IMAGES_DIR, name + ".jpg")

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # Windows 用 DSHOW 開啟較快
while True:
    success, img = cap.read()
    if not success:
        print("讀不到 Webcam 影像")
        break
    show = img.copy()
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    locations = face_recognition.face_locations(rgb)
    for top, right, bottom, left in locations:
        cv2.rectangle(show, (left, top), (right, bottom), (0, 255, 0), 2)

    tip = f"偵測到 {len(locations)} 張臉｜空白鍵拍照、q 離開"
    put_text(show, tip, (10, 35), (0, 255, 255), 22)
    cv2.imshow("Register", show)

    key = cv2.waitKey(1) & 0xFF
    if key == ord(" "):
        if len(locations) != 1:
            print("畫面中必須剛好 1 張臉才能註冊，請重拍")
            continue
        imwrite_unicode(save_path, img)   # 存原圖（不含綠框）
        print("已儲存：", save_path)
        print("下一步：執行 python step2_encode_faces.py 重新產生編碼")
        break
    if key in (ord("q"), ord("Q"), 27):          # q / Q / Esc 離開
        break
    if cv2.getWindowProperty("Register", cv2.WND_PROP_VISIBLE) < 1:  # 按 X 關閉
        break

cap.release()
cv2.destroyAllWindows()
