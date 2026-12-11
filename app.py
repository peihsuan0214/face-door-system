"""刷臉門禁系統 — 網頁版（含管理後台）

執行：
    python app.py
會自動打開瀏覽器 http://127.0.0.1:5000
管理後台：http://127.0.0.1:5000/admin（帳號先用 python set_admin.py 設定）
關閉：在終端機按 Ctrl + C

架構：
  背景執行緒：Webcam → 人臉偵測 → 128 維編碼 → 距離比對 → 門禁判斷
  Flask 網頁伺服器：
     /                 門禁畫面（templates/index.html）
     /video_feed       即時影像（MJPEG 串流）
     /api/status       門的狀態 + 最新事件（網頁每 0.4 秒來問一次，有新事件就跳出訊息）
     /api/logs         最近的進出紀錄
     /admin            管理後台：登入後可拍照註冊新住戶、換照片、移除住戶
  連續 FAIL_LIMIT 次辨識失敗 → line_push.py 推播給屋主
"""
import csv
import os
from collections import deque
import pickle
import re
import shutil
import threading
import time
import webbrowser
from datetime import datetime

import cv2
import numpy as np
import face_recognition
from flask import (Flask, Response, jsonify, redirect, render_template,
                   request, send_from_directory, session, url_for)
from werkzeug.security import check_password_hash

import antispoof
import line_push
import liveness
from common import (BASE_DIR, ENCODING_FILE, IMAGES_DIR, LOG_FILE,
                    put_text, imwrite_unicode)

# ---------- 參數 ----------
THRESHOLD = 0.4            # 距離門檻，越小越嚴格
CONFIRM_FRAMES = 3         # 同一判斷要連續出現幾次才算一次「刷臉」
DOOR_OPEN_SECONDS = 3      # 開門維持秒數
SUCCESS_COOLDOWN = 10      # 同一人幾秒內不重複跳成功訊息 / 寫紀錄
FAIL_COOLDOWN = 3          # 兩次「失敗刷臉」之間至少隔幾秒
FAIL_LIMIT = 3             # 連續失敗幾次就通知屋主
FAIL_RESET_SECONDS = 60    # 超過幾秒沒再失敗，失敗次數歸零
SCALE = 0.5                # 辨識前縮小畫面，加快速度
LIVENESS_ENABLED = False   # 活體驗證（防照片/手機畫面）；設 False 可做「有/無活體驗證」對照實驗
SHOW_LIVENESS_DEBUG = True # 在畫面上顯示 EAR 與轉頭數值（調門檻用）
LOST_FACE_GRACE = 1.0      # 活體驗證中暫時抓不到臉（例如轉頭），幾秒內沿用上一個臉框
SPOOF_CHECK_ENABLED = False # 紋理防偽（需先訓練出 antispoof_model.pkl，沒有模型會自動略過）
SPOOF_THRESHOLD = 0.5      # 最近幾格平均「真人機率」低於這個值 → 判定翻拍
SPOOF_WINDOW = 5           # 取最近幾格畫面平均，避免單一格誤判
SNAPSHOT_KEEP_DAYS = 7   # 陌生人照片保留天數，超過自動刪除
SNAPSHOT_MAX = 100         # 陌生人照片最多保留張數，超過就刪最舊的
IDLE_SECONDS = 5          # 所有網頁關閉超過幾秒就釋放鏡頭（隱私保護）
LOGIN_MAX_TRIES = 5       # 密碼錯幾次就暫時鎖住
LOGIN_LOCK_SECONDS = 60
SNAP_DIR = os.path.join(BASE_DIR, "static", "snapshots")
REMOVED_DIR = os.path.join(IMAGES_DIR, "_removed")   # 移除的住戶照片搬到這裡（不直接刪）

os.makedirs(SNAP_DIR, exist_ok=True)
os.makedirs(IMAGES_DIR, exist_ok=True)

# ---------- 共用狀態（相機執行緒寫、網頁讀） ----------
lock = threading.Lock()
latest_jpeg = None
latest_raw = None          # 沒畫框的原始畫面，給管理後台拍照註冊用
admin_seen = 0             # 管理後台最後一次在線的時間；在線時暫停「失敗/警報」判斷
state = {"door": "locked", "door_owner": "", "fail_count": 0, "fail_limit": FAIL_LIMIT,
         "event": None, "line_ready": line_push.is_configured(), "admin_mode": False,
         "camera_on": False, "challenge": None}
_event_id = 0

# ---------- 誰開著網頁（隱私保護：沒人開網頁就關鏡頭） ----------
# 每個分頁有自己的 cid，輪詢時回報「我還在」；關分頁時送 /api/leave
clients = {}               # cid -> 最後回報時間


def touch(cid):
    if cid:
        with lock:
            clients[cid] = time.time()


def has_viewers():
    """要在 lock 裡呼叫"""
    now = time.time()
    for cid in [c for c, t in clients.items() if now - t > IDLE_SECONDS]:
        del clients[cid]
    return bool(clients)

# ---------- 已知人臉（可在執行中由管理後台新增 / 移除） ----------
known_face_list = []
known_face_encodings = []


def load_known_faces():
    if os.path.exists(ENCODING_FILE):
        with open(ENCODING_FILE, "rb") as f:
            known_face_list[:] = pickle.load(f)
    else:
        print("尚無 faces_encoding.dat，可到管理後台註冊住戶")
    known_face_encodings[:] = [d["face_encoding"] for d in known_face_list]
    print("已載入住戶：", [d["name"] for d in known_face_list])


def save_known_faces():
    with open(ENCODING_FILE, "wb") as f:
        pickle.dump(known_face_list, f)


def new_event(type_, title, message, snapshot=None):
    """type_: success / fail / alert，網頁收到後跳出對應顏色的訊息"""
    global _event_id
    _event_id += 1
    state["event"] = {"id": _event_id, "type": type_, "title": title,
                      "message": message, "snapshot": snapshot,
                      "time": datetime.now().strftime("%H:%M:%S")}


def write_log(name, distance, result):
    new_file = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["時間", "姓名", "距離", "結果"])
        w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    name, f"{distance:.3f}", result])


def cleanup_snapshots():
    """隱私保護：刪除超過 SNAPSHOT_KEEP_DAYS 天的照片；
    超過 SNAPSHOT_MAX 張時，從最舊的開始刪，只留最新的 SNAPSHOT_MAX 張"""
    files = [os.path.join(SNAP_DIR, f) for f in os.listdir(SNAP_DIR)
             if f.startswith("fail_") and f.lower().endswith(".jpg")]
    files.sort(key=os.path.getmtime)                 # 舊 → 新
    expire = time.time() - SNAPSHOT_KEEP_DAYS * 86400
    old = [f for f in files if os.path.getmtime(f) < expire]
    keep = [f for f in files if f not in old]
    too_many = keep[:max(0, len(keep) - SNAPSHOT_MAX)]
    removed = 0
    for f in old + too_many:
        try:
            os.remove(f)
            removed += 1
        except OSError as e:
            print("無法刪除照片", f, e)
    if removed:
        print(f"已自動刪除 {removed} 張舊的陌生人照片"
              f"（保留 {SNAPSHOT_KEEP_DAYS} 天內、最多 {SNAPSHOT_MAX} 張）")


def save_snapshot(img):
    # 同一秒拍到兩張時加上毫秒，避免檔名重複互相覆蓋
    fname = "fail_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3] + ".jpg"
    imwrite_unicode(os.path.join(SNAP_DIR, fname), img)
    cleanup_snapshots()      # 新增一張後立刻檢查：超過 100 張就刪掉最舊的
    return "/static/snapshots/" + fname


dlib_lock = threading.Lock()   # dlib（face_recognition）不保證多執行緒安全，一次只給一個執行緒用

# ---------- 紋理防偽模型（train_antispoof.py 訓練出來的） ----------
spoof_model = None
spoof_scores = deque(maxlen=SPOOF_WINDOW)


def spoof_real_prob():
    """最近幾格的平均真人機率；沒模型、關閉或樣本不足時回傳 None（= 不檢查）"""
    if spoof_model is None or not SPOOF_CHECK_ENABLED or len(spoof_scores) < 3:
        return None
    return float(np.mean(spoof_scores))


def camera_loop():
    global latest_jpeg, latest_raw
    cap = None
    last_label, streak = None, 0
    door_open_until = 0
    last_success = {}
    last_fail_time = 0
    challenge = None          # 進行中的活體驗證（liveness.Challenge）
    last_face_time = 0
    big_loc = None

    while True:
        # ---- 沒有任何網頁開著 → 釋放鏡頭（鏡頭指示燈會熄滅） ----
        with lock:
            active = has_viewers()
        if not active:
            if cap is not None:
                cap.release()
                cap = None
                with lock:
                    latest_jpeg = latest_raw = None
                    state.update(camera_on=False, door="locked")
                print(datetime.now().strftime("%H:%M:%S"), "網頁都已關閉 → 鏡頭已關閉")
            time.sleep(0.3)
            continue

        # ---- 有人打開網頁 → 開啟鏡頭 ----
        if cap is None:
            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not cap.isOpened():
                print("無法開啟鏡頭（被其他程式占用？），2 秒後重試")
                cap.release()
                cap = None
                time.sleep(2)
                continue
            last_label, streak, challenge = None, 0, None
            with lock:
                state["camera_on"] = True
            print(datetime.now().strftime("%H:%M:%S"), "網頁已開啟 → 鏡頭已開啟")

        ok, img = cap.read()
        if not ok:
            time.sleep(0.1)
            continue
        raw = img.copy()

        small = cv2.resize(img, (0, 0), fx=SCALE, fy=SCALE)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        with dlib_lock:
            locations = face_recognition.face_locations(rgb)
            encodings = face_recognition.face_encodings(rgb, locations)

        with lock:
            people = list(known_face_list)
            known = list(known_face_encodings)

        # 每張臉都畫框；門禁判斷以「最大的那張臉」（最靠近鏡頭的人）為準
        label, label_dist, biggest = None, 1.0, 0
        for (top, right, bottom, left), enc in zip(locations, encodings):
            top, right, bottom, left = [int(v / SCALE) for v in (top, right, bottom, left)]
            if known:
                dists = face_recognition.face_distance(known, enc)
                i = int(np.argmin(dists))
                best = float(dists[i])
            else:
                i, best = -1, 1.0           # 還沒有任何住戶
            if best < THRESHOLD:
                name, color = people[i]["name"], (0, 200, 0)
            else:
                name, color = "Unknown", (0, 0, 255)
            cv2.rectangle(img, (left, top), (right, bottom), color, 2)
            cv2.rectangle(img, (left, bottom - 32), (right, bottom), color, cv2.FILLED)
            put_text(img, f"{name} {best:.2f}", (left + 6, bottom - 6), (255, 255, 255), 20)

            area = (bottom - top) * (right - left)
            if area > biggest:
                biggest, label, label_dist = area, name, best
                big_loc = (top, right, bottom, left)

        # 連續幾格畫面是同一個判斷
        streak = streak + 1 if (label and label == last_label) else (1 if label else 0)
        last_label = label
        now = time.time()
        if label:
            last_face_time = now

        # ---- 紋理防偽：對最大那張臉算「真人機率」，取最近幾格的平均 ----
        if spoof_model is not None and SPOOF_CHECK_ENABLED and label and label != "Unknown":
            if streak == 1 and challenge is None:
                spoof_scores.clear()            # 換了一個人，重新累計
            face_crop = antispoof.crop_face(raw, big_loc)
            if face_crop is not None:
                spoof_scores.append(antispoof.predict_real_prob(spoof_model, face_crop))
            if spoof_scores:
                p = float(np.mean(spoof_scores))
                is_real = p >= SPOOF_THRESHOLD
                put_text(img, f"紋理：{'真人' if is_real else '翻拍'} {p:.0%}",
                         (img.shape[1] - 190, img.shape[0] - 12),
                         (0, 220, 0) if is_real else (0, 0, 255), 20)

        # ---- 活體驗證進行中：抓最大那張臉的 68 個特徵點（眼睛、鼻子） ----
        # 轉頭時 HOG 偵測器常常抓不到側臉 → 短時間內沿用上一個臉框繼續量特徵點
        landmarks = None
        recent_face = big_loc is not None and now - last_face_time < LOST_FACE_GRACE
        if challenge is not None and (label or recent_face):
            rgb_full = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
            with dlib_lock:
                found = face_recognition.face_landmarks(rgb_full, [big_loc])
            if found:
                landmarks = found[0]
                if SHOW_LIVENESS_DEBUG:     # 顯示數值，方便調門檻、做實驗
                    for pt in landmarks["left_eye"] + landmarks["right_eye"] + landmarks["nose_tip"]:
                        cv2.circle(img, pt, 2, (0, 255, 255), -1)
                    put_text(img, challenge.debug_text(landmarks),
                             (10, img.shape[0] - 12), (0, 255, 255), 20)

        def open_door(who, dist, note="開門"):
            nonlocal door_open_until
            door_open_until = now + DOOR_OPEN_SECONDS
            state["door_owner"] = who
            state["fail_count"] = 0
            if now - last_success.get(who, 0) > SUCCESS_COOLDOWN:
                last_success[who] = now
                write_log(who, dist, note)
                new_event("success", "驗證成功，門已開啟", f"歡迎回來，{who}！")
                print(datetime.now().strftime("%H:%M:%S"), who, "刷臉成功")

        def register_failure(who, dist, title, reason, count_it=True):
            """失敗一次：拍照、寫紀錄、跳訊息；連續 FAIL_LIMIT 次就推播 LINE"""
            nonlocal last_fail_time
            last_fail_time = now
            snap = save_snapshot(raw)
            if not count_it:       # 管理模式：只提示、不累計、不推播
                write_log(who, dist, f"{reason}（管理模式）")
                new_event("fail", title, reason, snap)
                return
            state["fail_count"] += 1
            n = state["fail_count"]
            write_log(who, dist, f"{reason}（第 {n} 次）")
            print(datetime.now().strftime("%H:%M:%S"), f"{reason} 第 {n}/{FAIL_LIMIT} 次")
            if n >= FAIL_LIMIT:
                text = (f"🚨 門禁警報\n{datetime.now():%Y-%m-%d %H:%M:%S}\n"
                        f"連續 {n} 次刷臉失敗（最後一次：{reason}），請確認門口狀況！")
                # 另開執行緒推播，避免網路慢時卡住影像
                threading.Thread(target=line_push.push_text, args=(text,), daemon=True).start()
                write_log(who, dist, "已通知屋主")
                new_event("alert", "警報：連續刷臉失敗",
                          f"已連續 {n} 次驗證失敗，已推播通知屋主 LINE", snap)
                state["fail_count"] = 0
            else:
                new_event("fail", title, f"{reason}（第 {n} / {FAIL_LIMIT} 次）", snap)

        with lock:
            admin_mode = now - admin_seen < 5
            state["admin_mode"] = admin_mode
            if state["fail_count"] and now - last_fail_time > FAIL_RESET_SECONDS:
                state["fail_count"] = 0

            if now < door_open_until:
                challenge = None  # 門開著，不做判斷

            elif admin_mode:
                # 管理後台開著（正在註冊住戶）→ 暫停所有門禁判斷：
                # 不出活體題目、不跳成功/失敗訊息、不寫紀錄、不推播
                challenge = None
                streak = 0
                cv2.rectangle(img, (0, 0), (img.shape[1], 46), (120, 80, 0), cv2.FILLED)
                put_text(img, "管理模式：門禁判斷暫停中", (12, 34), (255, 255, 255), 24)

            elif challenge is not None:
                # ---- 活體驗證中：等對方完成隨機動作 ----
                if label is None and now - last_face_time > 3:
                    challenge = None                      # 人走掉了，取消
                elif label and label not in (challenge.person, "Unknown"):
                    challenge = None                      # 換成另一位住戶，重新來
                else:
                    challenge.update(landmarks)
                    p_real = spoof_real_prob()
                    if challenge.passed and label == challenge.person \
                            and p_real is not None and p_real < SPOOF_THRESHOLD:
                        # 動作做到了，但紋理看起來是翻拍（例如手機播放影片）
                        register_failure(label, label_dist, "防偽偵測：拒絕進入",
                                         f"偵測到螢幕或照片翻拍（真人機率 {p_real:.0%}）", not admin_mode)
                        challenge = None
                        streak = 0
                        spoof_scores.clear()
                    elif challenge.passed and label == challenge.person:
                        open_door(label, label_dist, "開門（活體驗證通過）")
                        challenge = None
                    elif challenge.expired:
                        register_failure(challenge.person, label_dist,
                                         "活體驗證失敗，拒絕進入",
                                         "未完成指定動作，疑似照片或影片", not admin_mode)
                        challenge = None
                        streak = 0

            elif label and label != "Unknown" and streak >= CONFIRM_FRAMES:
                # ---- 臉比對成功 → 紋理防偽 → 活體驗證（關掉的話直接開門） ----
                p_real = spoof_real_prob()
                if p_real is not None and p_real < SPOOF_THRESHOLD \
                        and now - last_fail_time <= FAIL_COOLDOWN:
                    pass   # 剛判過一次翻拍，冷卻中：不重複計次，也不出題
                elif p_real is not None and p_real < SPOOF_THRESHOLD:
                    register_failure(label, label_dist, "防偽偵測：拒絕進入",
                                     f"偵測到螢幕或照片翻拍（真人機率 {p_real:.0%}）", not admin_mode)
                    streak = 0
                    spoof_scores.clear()
                elif LIVENESS_ENABLED:
                    challenge = liveness.Challenge(label)
                    print(datetime.now().strftime("%H:%M:%S"), label, "比對成功，活體驗證：", challenge.text)
                else:
                    open_door(label, label_dist)

            elif label == "Unknown" and streak >= CONFIRM_FRAMES and not admin_mode \
                    and now - last_fail_time > FAIL_COOLDOWN:
                # ---- 陌生臉孔（管理後台開著、正在註冊新住戶時不算） ----
                streak = 0
                register_failure("Unknown", label_dist, "辨識失敗，拒絕進入", "未授權人員")

            if challenge is not None:
                state["challenge"] = {"person": challenge.person, "text": challenge.text,
                                      "remaining": round(challenge.remaining, 1)}
                cv2.rectangle(img, (0, 0), (img.shape[1], 46), (0, 140, 255), cv2.FILLED)
                put_text(img, f"活體驗證：{challenge.text}（{challenge.remaining:.0f} 秒）",
                         (12, 34), (255, 255, 255), 24)
            else:
                state["challenge"] = None

            state["door"] = "open" if now < door_open_until else "locked"
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                latest_jpeg = buf.tobytes()
            latest_raw = raw


# ---------- 網頁 ----------
app = Flask(__name__)
login_fails = {"count": 0, "until": 0}


def is_admin():
    return session.get("admin") is True


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    touch(request.args.get("cid"))

    def gen():
        while True:
            with lock:
                if not has_viewers():
                    break               # 網頁都關了，結束串流
                frame = latest_jpeg
            if frame:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            time.sleep(0.05)
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/status")
def api_status():
    touch(request.args.get("cid"))
    with lock:
        return jsonify(state)


@app.route("/api/leave", methods=["POST"])
def api_leave():
    """分頁關閉時瀏覽器會送這個，讓鏡頭立刻關閉，不用等 IDLE_SECONDS"""
    cid = request.args.get("cid")
    with lock:
        clients.pop(cid, None)
    return ("", 204)


@app.route("/api/logs")
def api_logs():
    if not os.path.exists(LOG_FILE):
        return jsonify([])
    with open(LOG_FILE, encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))[1:]
    return jsonify(rows[-12:][::-1])


# ---------- 管理後台 ----------
@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    cfg = line_push.load_config()
    if not cfg.get("admin_password_hash"):
        return render_template("login.html", error="尚未設定管理帳號，請先在終端機執行：python set_admin.py")
    error = None
    if request.method == "POST":
        if time.time() < login_fails["until"]:
            error = f"錯誤次數過多，請 {int(login_fails['until'] - time.time())} 秒後再試"
        elif (request.form.get("username") == cfg.get("admin_username")
              and check_password_hash(cfg["admin_password_hash"], request.form.get("password", ""))):
            login_fails["count"] = 0
            session["admin"] = True
            return redirect(url_for("admin"))
        else:
            login_fails["count"] += 1
            if login_fails["count"] >= LOGIN_MAX_TRIES:
                login_fails.update(count=0, until=time.time() + LOGIN_LOCK_SECONDS)
            error = "帳號或密碼錯誤"
    return render_template("login.html", error=error)


@app.route("/admin/logout")
def admin_logout():
    session.clear()
    return redirect(url_for("index"))


@app.route("/admin")
def admin():
    if not is_admin():
        return redirect(url_for("admin_login"))
    return render_template("admin.html")


@app.route("/admin/api/residents")
def admin_residents():
    global admin_seen
    if not is_admin():
        return jsonify(error="請先登入"), 401
    touch(request.args.get("cid"))
    with lock:
        admin_seen = time.time()          # 後台每幾秒來問一次 → 代表管理員在線
        return jsonify([{"name": d["name"], "filename": d["filename"]} for d in known_face_list])


@app.route("/admin/photo/<path:filename>")
def admin_photo(filename):
    if not is_admin():
        return "", 401
    return send_from_directory(IMAGES_DIR, filename)


@app.route("/admin/api/register", methods=["POST"])
def admin_register():
    """拍下目前畫面 → 檢查剛好一張臉 → 存照片 → 算編碼 → 立即生效"""
    if not is_admin():
        return jsonify(ok=False, msg="請先登入"), 401
    name = (request.json or {}).get("name", "").strip()
    if not name or len(name) > 20 or re.search(r'[\\/:*?"<>|]', name) or name.startswith("_"):
        return jsonify(ok=False, msg='姓名不可空白、最多 20 字，且不能有 \\ / : * ? " < > | 符號')

    with lock:
        frame = None if latest_raw is None else latest_raw.copy()
    if frame is None:
        return jsonify(ok=False, msg="還沒有鏡頭畫面")

    try:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        with dlib_lock:     # dlib 同一時間只讓一個執行緒用，避免和鏡頭執行緒互搶而當掉
            locs = face_recognition.face_locations(rgb)
            if len(locs) != 1:
                return jsonify(ok=False, msg=f"畫面中偵測到 {len(locs)} 張臉，必須剛好 1 張才能註冊")
            enc = face_recognition.face_encodings(rgb, locs)[0]
    except Exception as e:
        print("[註冊失敗]", repr(e))
        return jsonify(ok=False, msg=f"處理影像時發生錯誤：{e}")

    # 和其他住戶太像 → 可能是同一個人換名字註冊，或兩人太相似會互相誤開
    with lock:
        others = [d for d in known_face_list if d["name"] != name]
    if others:
        dists = face_recognition.face_distance([d["face_encoding"] for d in others], enc)
        i = int(np.argmin(dists))
        if dists[i] < THRESHOLD:
            return jsonify(ok=False, msg=(
                f"這張臉和住戶「{others[i]['name']}」太像（距離 {dists[i]:.2f} < {THRESHOLD}），"
                f"系統會分不出兩人。若是同一人要換照片，請輸入「{others[i]['name']}」；"
                f"若是不同人，請確認鏡頭前只有新住戶本人"))

    filename = name + ".jpg"
    imwrite_unicode(os.path.join(IMAGES_DIR, filename), frame)
    with lock:
        existed = any(d["name"] == name for d in known_face_list)
        known_face_list[:] = [d for d in known_face_list if d["name"] != name]
        known_face_list.append({"name": name, "filename": filename, "face_encoding": enc})
        known_face_encodings[:] = [d["face_encoding"] for d in known_face_list]
        save_known_faces()
    write_log(name, 0, "更新照片" if existed else "新增住戶")
    return jsonify(ok=True, msg=f"已{'更新' if existed else '新增'}住戶：{name}")


@app.route("/admin/api/remove", methods=["POST"])
def admin_remove():
    if not is_admin():
        return jsonify(ok=False, msg="請先登入"), 401
    name = (request.json or {}).get("name", "")
    with lock:
        target = next((d for d in known_face_list if d["name"] == name), None)
        if not target:
            return jsonify(ok=False, msg="找不到這位住戶")
        known_face_list.remove(target)
        known_face_encodings[:] = [d["face_encoding"] for d in known_face_list]
        save_known_faces()
    src = os.path.join(IMAGES_DIR, target["filename"])
    if os.path.exists(src):
        os.makedirs(REMOVED_DIR, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        shutil.move(src, os.path.join(REMOVED_DIR, f"{stamp}_{target['filename']}"))
    write_log(name, 0, "移除住戶")
    return jsonify(ok=True, msg=f"已移除住戶：{name}")


if __name__ == "__main__":
    import logging
    logging.getLogger("werkzeug").setLevel(logging.ERROR)  # 不要每次輪詢都印一行
    load_known_faces()
    spoof_model = antispoof.load_model()
    if spoof_model:
        m = spoof_model["test_metrics"]
        print(f"紋理防偽模型：{spoof_model['name']}（{spoof_model['trained_at']} 訓練，"
              f"測試 ACER {m['acer']:.1%}、APCER {m['apcer']:.1%}）")
    else:
        print("尚未訓練紋理防偽模型（collect_antispoof.py → train_antispoof.py），目前只用活體驗證")
    cleanup_snapshots()     # 啟動時先清一次（例如電腦關機好幾天後再開）

    def hourly_cleanup():    # 程式連續開很多天也會按時清掉過期照片
        while True:
            time.sleep(3600)
            cleanup_snapshots()
    threading.Thread(target=hourly_cleanup, daemon=True).start()
    app.secret_key = line_push.load_config().get("secret_key") or os.urandom(16)
    threading.Thread(target=camera_loop, daemon=True).start()
    threading.Timer(1.5, lambda: webbrowser.open("http://127.0.0.1:5000")).start()
    print("門禁畫面：http://127.0.0.1:5000")
    print("管理後台：http://127.0.0.1:5000/admin   （按 Ctrl + C 關閉）")
    app.run(host="127.0.0.1", port=5000, threaded=True, debug=False)
