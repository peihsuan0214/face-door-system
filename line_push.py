"""LINE 推播：用 LINE Messaging API 的 Push Message 傳訊息給屋主

（LINE Notify 已於 2025/3/31 停止服務，所以改用 Messaging API）

設定方式見 README.md「LINE 推播設定」，填好 config.json 後可以單獨測試：
    python line_push.py
屋主的 LINE 收到「測試訊息」就代表設定成功。
"""
import json
import os
import urllib.request
import urllib.error
from common import BASE_DIR

CONFIG_FILE = os.path.join(BASE_DIR, "config.json")
PUSH_URL = "https://api.line.me/v2/bot/message/push"


def load_config():
    if not os.path.exists(CONFIG_FILE):
        return {}
    with open(CONFIG_FILE, encoding="utf-8") as f:
        return json.load(f)


def is_configured(cfg=None):
    cfg = cfg or load_config()
    token = cfg.get("line_channel_access_token", "")
    user = cfg.get("owner_user_id", "")
    return bool(token) and user.startswith("U") and "貼上" not in token


def push_text(text):
    """推播文字訊息給屋主，成功回傳 True"""
    cfg = load_config()
    if not is_configured(cfg):
        print("[LINE] config.json 尚未設定，略過推播：", text)
        return False

    body = json.dumps({
        "to": cfg["owner_user_id"],
        "messages": [{"type": "text", "text": text}],
    }).encode("utf-8")
    req = urllib.request.Request(PUSH_URL, data=body, method="POST", headers={
        "Content-Type": "application/json",
        "Authorization": "Bearer " + cfg["line_channel_access_token"],
    })
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            print("[LINE] 推播成功", resp.status)
            return True
    except urllib.error.HTTPError as e:
        # 常見：401 token 錯誤、400 userId 錯誤、429 超過免費則數
        print("[LINE] 推播失敗", e.code, e.read().decode("utf-8", "ignore"))
    except Exception as e:
        print("[LINE] 推播失敗（網路問題？）", e)
    return False


if __name__ == "__main__":
    push_text("🔔 刷臉門禁系統：這是一則測試訊息")
