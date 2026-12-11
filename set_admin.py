"""設定（或重設）管理帳號

用法：
    python set_admin.py
依提示輸入帳號、密碼。密碼只會以「雜湊值」存進 config.json，不會存明碼。
忘記密碼時重跑這支程式即可重設。
"""
import json
import os
import secrets
from getpass import getpass
from werkzeug.security import generate_password_hash
from common import BASE_DIR

CONFIG_FILE = os.path.join(BASE_DIR, "config.json")

cfg = {}
if os.path.exists(CONFIG_FILE):
    with open(CONFIG_FILE, encoding="utf-8") as f:
        cfg = json.load(f)

username = input("管理帳號（直接按 Enter = admin）：").strip() or "admin"
while True:
    pw = getpass("管理密碼（至少 6 碼，輸入時不會顯示）：")
    if len(pw) < 6:
        print("密碼太短，請重新輸入")
        continue
    if getpass("再輸入一次：") != pw:
        print("兩次不一樣，請重新輸入")
        continue
    break

cfg["admin_username"] = username
cfg["admin_password_hash"] = generate_password_hash(pw)
cfg.setdefault("secret_key", secrets.token_hex(16))   # 網頁登入狀態用的加密金鑰

with open(CONFIG_FILE, "w", encoding="utf-8") as f:
    json.dump(cfg, f, ensure_ascii=False, indent=2)
print(f"管理帳號「{username}」設定完成！執行 python app.py 後到 http://127.0.0.1:5000/admin 登入")
