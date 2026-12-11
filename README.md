# 刷臉門禁系統（Face Door Access System）

機器學習課程期末專題：以 face_recognition（dlib）＋ OpenCV 進行人臉辨識，Flask 網頁門禁介面、管理後台註冊住戶、連續刷臉失敗以 LINE Messaging API 通知屋主，並兼顧隱私設計（鏡頭只在使用時開啟、陌生人快照自動清除）。活體偵測與紋理防偽為實驗中功能（預設關閉）。

> 本專案延伸自課本 11-1「刷臉門禁管理」。

## 快速開始
1. 依下方「安裝」建立虛擬環境並安裝套件
2. 複製 `config.example.json` 為 `config.json`（LINE 設定可先不填）
3. `python set_admin.py` 設定管理帳號
4. `python app.py`，到「住戶管理」拍照註冊住戶後即可刷臉

> `config.json`、住戶照片、臉部編碼等個人資料已列在 `.gitignore`，不會被上傳。

## 檔案說明
| 檔案 | 用途 | 對應課本 |
|---|---|---|
| step1_register_face.py | 用 Webcam 拍照註冊人員 | （新增） |
| step2_encode_faces.py | 把 images 裡的照片轉成 128 維臉部編碼，存成 faces_encoding.dat | ch11-1.py |
| step3_door_access.py | 視窗版刷臉（OpenCV 視窗） | ch11-1a.py |
| **app.py** | **網頁版刷臉：瀏覽器顯示、成功/失敗跳出訊息、連續失敗推播 LINE** | （新增） |
| templates/index.html | 網頁畫面 | |
| set_admin.py | 設定 / 重設管理帳號密碼 | |
| templates/login.html、admin.html | 管理員登入、住戶管理頁 | |
| antispoof.py | 紋理防偽：臉部裁切、Color LBP 特徵、載入模型預測真人機率 | |
| collect_antispoof.py | 用 Webcam 收集真人 / 翻拍訓練資料到 dataset\ | |
| train_antispoof.py | 訓練並比較分類器，輸出模型與 reports\ 圖表 | |
| liveness.py | 活體偵測：眨眼（EAR）、轉頭（鼻尖偏移）隨機出題 | |
| line_push.py | LINE Messaging API 推播 | |
| config.json | LINE 金鑰與屋主 User ID（**不要上傳到 GitHub 或公開**） | |
| common.py | 中文路徑讀寫圖片、畫面寫中文字 | |

## 安裝（Windows，建議 Python 3.10 或 3.11）
cmd：
```
cd 這個資料夾
python -m venv C:\venv_face
C:\venv_face\Scripts\activate
pip install -r requirements.txt
pip install face_recognition --no-deps
```
PowerShell 啟動虛擬環境要用 `C:\venv_face\Scripts\Activate.ps1`。
- venv 必須放在**全英文路徑**（例如 C:\venv_face）：dlib 是 C++ 寫的，路徑有中文（如「機器學習」）就打不開模型檔，會出現 Unable to open ...shape_predictor_68_face_landmarks.dat。
- `face_recognition` 底層是 dlib，原版要用 C++ 編譯器很難裝；`dlib-bin` 是已編好的版本，所以 face_recognition 用 `--no-deps` 避免它又去編譯 dlib。
- `setuptools<81`：新版 setuptools 拿掉了 pkg_resources，會出現「Please install face_recognition_models」的假錯誤。

## 執行順序
```
python step1_register_face.py 王小明     # 每位成員各拍一次（或直接把照片放進 images\）
python step2_encode_faces.py             # 每次新增/換照片後都要重跑
python app.py                            # 網頁版，會自動開瀏覽器；終端機按 Ctrl + C 關閉
```

## 管理後台（屋主用）
1. 設定管理帳號（只要一次，忘記密碼重跑即可）：`python set_admin.py`
2. `python app.py` 後到 http://127.0.0.1:5000/admin 登入（門禁畫面右上角也有「住戶管理」連結）
3. 新住戶正對鏡頭 → 輸入姓名 → 「拍照註冊」，立即生效；同名 = 換照片；「移除」會把照片搬到 images\_removed
4. 管理頁開著時是「管理模式」：陌生臉孔不計入失敗次數，避免註冊時誤發 LINE 警報
- 密碼只存雜湊值；連續輸錯 5 次會鎖 60 秒

## 活體驗證（防照片 / 手機畫面）— liveness.py
臉比對成功後，系統隨機要求「眨眼」或「轉頭再轉回來」，6 秒內完成才開門；沒完成算一次失敗（會拍照、計入連續失敗、3 次推播 LINE）。
- 眨眼：EAR（眼睛長寬比）由睜眼 > 0.24 掉到 < 0.20
- 轉頭：鼻尖相對兩眼中心的偏移 ÷ 兩眼距離，和出題時自己的正臉基準相比，變化超過 0.18（TURN_DELTA）；轉頭時暫時抓不到臉，1 秒內會沿用上一個臉框繼續量
- 畫面下方黃字會顯示即時 EAR 與轉頭數值，可依此調整 liveness.py 最上面的門檻
- app.py 的 LIVENESS_ENABLED = False 可關閉，做「有 / 無活體驗證」對照實驗

## 紋理防偽分類器（機器學習：真人 vs 翻拍）
```
pip install scikit-learn matplotlib
python collect_antispoof.py     # 收資料：r = 錄真人、s = 錄翻拍（手機/照片），Esc 離開
python train_antispoof.py       # 訓練 + 評估，產生 antispoof_model.pkl 與 reports\ 圖表
python app.py                   # 有模型就自動啟用
```
- 特徵：Color LBP（HSV + YCrCb 共 6 通道 × 半徑 1、2 × 59 bins = 708 維）
- 模型：比較 SVM / 隨機森林 / 邏輯斯迴歸，自動選 ACER 最低者
- 指標：APCER（攻擊被放行率）、BPCER（住戶被誤擋率）、ACER（平均）
- 依「錄製場次」切分訓練 / 測試，避免相鄰畫面同時出現在兩邊造成準確率虛高
- 驗證順序：臉比對 → 紋理防偽（最近 5 格平均真人機率 ≥ 0.5）→ 活體動作 → 開門
- app.py 的 SPOOF_CHECK_ENABLED / SPOOF_THRESHOLD 可調整或關閉

## 隱私保護：沒開網頁就不開鏡頭
- 只有在門禁頁或管理頁開著時才會開啟鏡頭；所有分頁關閉後會立刻釋放鏡頭（最慢 5 秒，IDLE_SECONDS）
- 網頁上會顯示「● 鏡頭使用中」，終端機也會印出「鏡頭已開啟 / 已關閉」
- 伺服器只綁定 127.0.0.1，其他電腦連不到這個畫面
- 陌生人照片（static\snapshots）超過 7 天自動刪除（SNAPSHOT_KEEP_DAYS）；超過 100 張時，每存一張新的就立刻刪掉最舊的（SNAPSHOT_MAX）。啟動時與每小時也會各檢查一次

## 網頁版的門禁規則（app.py 最上面可調）
- 同一張臉連續被判斷 3 次（CONFIRM_FRAMES）才算一次「刷臉」
- 認得 → 綠色「驗證成功」訊息，門開 3 秒
- 不認得 → 紅色「辨識失敗」訊息 + 拍下照片存到 static\snapshots
- 連續失敗 3 次（FAIL_LIMIT）→ 警報訊息 + 推播屋主 LINE；成功開門或 60 秒內沒再失敗就歸零
- 兩次失敗之間至少隔 3 秒（FAIL_COOLDOWN），所以陌生人站在鏡頭前約 9 秒就會觸發警報

## LINE 推播設定（屋主本人操作）
LINE Notify 已於 2025/3/31 停止服務，改用 LINE Messaging API（官方帳號機器人）。
1. 到 LINE Official Account Manager（https://manager.line.biz）用屋主的 LINE 登入，建立一個 LINE 官方帳號（例如「門禁通知」）。
2. 進入該帳號 → 右上「設定」→「Messaging API」→「啟用 Messaging API」，選擇/建立一個 Provider。
3. 到 LINE Developers（https://developers.line.biz/console/）→ 選剛才的 Provider → 該 channel：
   - **Basic settings** 分頁最下方「Your user ID」（U 開頭）→ 貼到 config.json 的 `owner_user_id`
   - **Messaging API** 分頁最下方「Channel access token」→ 按 Issue → 貼到 `line_channel_access_token`
4. 屋主用手機 LINE 掃 **Messaging API** 分頁上的 QR code，把官方帳號**加為好友**（沒加好友收不到）。
5. 測試：`python line_push.py`，屋主收到「測試訊息」就成功了。

注意：免費方案每月推播則數有上限，測試時不要一直觸發警報。
