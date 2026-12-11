"""共用工具：處理中文路徑讀寫圖片、在畫面上畫中文字。

課本提醒「cv2.imread() 的路徑不可以有中文」，
但你的資料夾在「桌面\\機器學習」底下，所以這裡改用
np.fromfile + cv2.imdecode 來讀檔，就不怕中文路徑。
"""
import os
import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGES_DIR = os.path.join(BASE_DIR, "images")
ENCODING_FILE = os.path.join(BASE_DIR, "faces_encoding.dat")
LOG_FILE = os.path.join(BASE_DIR, "access_log.csv")


def imread_unicode(path):
    """可讀取中文路徑的 cv2.imread"""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path, img):
    """可寫入中文路徑的 cv2.imwrite"""
    ext = os.path.splitext(path)[1] or ".jpg"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(path)
    return ok


# ---- 在畫面上寫中文（cv2.putText 只支援英文）----
try:
    from PIL import Image, ImageDraw, ImageFont
    _FONT_CANDIDATES = [
        r"C:\Windows\Fonts\msjh.ttc",    # 微軟正黑體
        r"C:\Windows\Fonts\mingliu.ttc",  # 細明體
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ]
    _FONT_PATH = next((p for p in _FONT_CANDIDATES if os.path.exists(p)), None)
except ImportError:
    _FONT_PATH = None


def put_text(img, text, org, color=(255, 255, 255), size=24):
    """在 img 的 org=(x, y) 位置寫字；有中文字型就用 PIL，否則退回 cv2.putText。
    color 為 BGR。"""
    if _FONT_PATH is None:
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX,
                    size / 32, color, 2)
        return img
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    font = ImageFont.truetype(_FONT_PATH, size)
    x, y = org
    draw.text((x, y - size), text, font=font, fill=color[::-1])
    img[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    return img
