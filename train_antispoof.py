"""訓練防偽紋理分類器（真人 vs 翻拍）

用法：
    python train_antispoof.py

流程：
  1. 讀 dataset/real、dataset/spoof 的臉部圖片
  2. 每張圖抽 708 維 Color LBP 特徵（antispoof.extract_features）
  3. 依「場次」切分訓練集 / 測試集（同一段錄影不會同時出現在兩邊）
  4. 比較 SVM、隨機森林、邏輯斯迴歸三種分類器
  5. 用防偽領域的標準指標評估：
        APCER：攻擊（翻拍）被當成真人的比例  ← 越低越安全
        BPCER：真人被當成翻拍的比例          ← 越低越方便
        ACER ：兩者平均，綜合指標
  6. 選 ACER 最低的模型，用全部資料重新訓練，存成 antispoof_model.pkl
  7. 輸出報告與圖表到 reports/（可以直接放進期末報告）
"""
import os
import pickle
import random
import time

import cv2
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from antispoof import DATASET_DIR, MODEL_FILE, extract_features
from common import BASE_DIR

REPORT_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(REPORT_DIR, exist_ok=True)


def build_models():
    return {
        # SVM 本身只輸出分數，用 CalibratedClassifierCV 校正成「機率」
        "SVM (RBF)": make_pipeline(StandardScaler(), CalibratedClassifierCV(
            SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced"), ensemble=False)),
        "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                random_state=0, n_jobs=-1),
        "Logistic Regression": make_pipeline(StandardScaler(),
                                             LogisticRegression(max_iter=3000, class_weight="balanced")),
    }


# ---------- 1. 讀資料 + 抽特徵 ----------
X, y, groups = [], [], []
t0 = time.time()
for label_name, label in (("real", 1), ("spoof", 0)):
    folder = os.path.join(DATASET_DIR, label_name)
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg"))) \
        if os.path.isdir(folder) else []
    print(f"{label_name}: {len(files)} 張")
    for f in files:
        img = cv2.imdecode(np.fromfile(os.path.join(folder, f), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        X.append(extract_features(img))
        y.append(label)
        groups.append(f.split("_")[0])          # 檔名開頭 = 場次
X, y, groups = np.array(X), np.array(y), np.array(groups)
print(f"特徵抽取完成：{X.shape[0]} 張 × {X.shape[1]} 維，花 {time.time() - t0:.1f} 秒")

if (y == 1).sum() < 20 or (y == 0).sum() < 20:
    raise SystemExit("資料太少：real 和 spoof 各至少要 20 張，請先執行 python collect_antispoof.py")

# ---------- 2. 依場次切分 ----------
sessions = {lab: sorted(set(groups[y == lab])) for lab in (0, 1)}
if len(sessions[0]) >= 2 and len(sessions[1]) >= 2:
    random.seed(42)
    test_sessions = set()
    for lab in (0, 1):    # 每一類各拿約 25% 的場次（至少 1 個）當測試
        s = sessions[lab][:]
        random.shuffle(s)
        test_sessions |= set(s[:max(1, round(len(s) * 0.25))])
    test_mask = np.array([g in test_sessions for g in groups])
    X_tr, X_te, y_tr, y_te = X[~test_mask], X[test_mask], y[~test_mask], y[test_mask]
    split_note = f"依場次切分（測試場次：{', '.join(sorted(test_sessions))}）"
else:
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    split_note = "⚠ 場次太少，改用隨機切分（相鄰畫面很像，準確率可能偏高；建議每類錄 2 個以上場次）"
print(split_note)
print(f"訓練 {len(y_tr)} 張（real {int((y_tr == 1).sum())} / spoof {int((y_tr == 0).sum())}），"
      f"測試 {len(y_te)} 張（real {int((y_te == 1).sum())} / spoof {int((y_te == 0).sum())}）\n")


# ---------- 3. 比較模型 ----------
def evaluate(model, X_te, y_te):
    pred = model.predict(X_te)
    cm = confusion_matrix(y_te, pred, labels=[0, 1])   # 列=真實(spoof, real)，欄=預測
    spoof_total, real_total = cm[0].sum(), cm[1].sum()
    apcer = cm[0, 1] / spoof_total if spoof_total else 0.0
    bpcer = cm[1, 0] / real_total if real_total else 0.0
    return {"acc": float((pred == y_te).mean()), "apcer": float(apcer),
            "bpcer": float(bpcer), "acer": float((apcer + bpcer) / 2), "cm": cm}


results = {}
lines = [f"防偽紋理分類器訓練報告  {time.strftime('%Y-%m-%d %H:%M')}",
         f"資料：real {int((y == 1).sum())} 張、spoof {int((y == 0).sum())} 張，特徵 {X.shape[1]} 維",
         split_note, "",
         f"{'模型':<22}{'準確率':>8}{'APCER':>8}{'BPCER':>8}{'ACER':>8}{'訓練秒數':>10}"]
for name, model in build_models().items():
    t = time.time()
    model.fit(X_tr, y_tr)
    r = evaluate(model, X_te, y_te)
    r["sec"] = time.time() - t
    r["model"] = model
    results[name] = r
    lines.append(f"{name:<22}{r['acc']:>8.1%}{r['apcer']:>8.1%}{r['bpcer']:>8.1%}"
                 f"{r['acer']:>8.1%}{r['sec']:>10.1f}")

best_name = min(results, key=lambda n: (results[n]["acer"], -results[n]["acc"]))
best = results[best_name]
cm = best["cm"]
lines += ["", f"最佳模型：{best_name}（ACER 最低）", "混淆矩陣（列 = 實際，欄 = 預測）：",
          f"              預測翻拍  預測真人",
          f"  實際翻拍    {cm[0, 0]:>8}  {cm[0, 1]:>8}   ← 右邊這格 = 被騙過的攻擊",
          f"  實際真人    {cm[1, 0]:>8}  {cm[1, 1]:>8}   ← 左邊這格 = 被誤擋的住戶"]
report = "\n".join(lines)
print(report)
with open(os.path.join(REPORT_DIR, "antispoof_report.txt"), "w", encoding="utf-8") as f:
    f.write(report + "\n")

# ---------- 4. 圖表（給報告用） ----------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "PingFang TC", "Noto Sans CJK TC",
                                       "Noto Serif CJK TC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    # 4-1 模型比較
    names = list(results)
    xs = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k, (key, lab) in enumerate((("apcer", "APCER（攻擊被放行）"),
                                     ("bpcer", "BPCER（住戶被誤擋）"),
                                     ("acer", "ACER（平均）"))):
        vals = [results[n][key] * 100 for n in names]
        bars = ax.bar(xs + (k - 1) * 0.26, vals, 0.26, label=lab)
        ax.bar_label(bars, fmt="%.1f", fontsize=8)
    top = max(r[k] for r in results.values() for k in ("apcer", "bpcer", "acer")) * 100
    ax.set_ylim(0, max(5, top * 1.25))
    ax.set_xticks(xs, names)
    ax.set_ylabel("錯誤率（%）")
    ax.set_title("防偽分類器比較（越低越好）")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(REPORT_DIR, "antispoof_model_compare.png"), dpi=150)
    plt.close(fig)

    # 4-2 混淆矩陣
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=16,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["預測翻拍", "預測真人"])
    ax.set_yticks([0, 1], ["實際翻拍", "實際真人"])
    ax.set_title(f"混淆矩陣：{best_name}")
    fig.tight_layout()
    fig.savefig(os.path.join(REPORT_DIR, "antispoof_confusion_matrix.png"), dpi=150)
    plt.close(fig)

    # 4-3 真人機率分布：兩座山分得越開，模型越可靠
    p = best["model"].predict_proba(X_te)[:, list(best["model"].classes_).index(1)]
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 1, 21)
    ax.hist(p[y_te == 1], bins=bins, alpha=.7, label="真人")
    ax.hist(p[y_te == 0], bins=bins, alpha=.7, label="翻拍")
    ax.axvline(0.5, color="k", ls="--", lw=1, label="門檻 0.5")
    ax.set_xlabel("模型給出的「真人機率」")
    ax.set_ylabel("張數")
    ax.set_title("測試集真人機率分布")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(REPORT_DIR, "antispoof_score_distribution.png"), dpi=150)
    plt.close(fig)
    print(f"\n圖表已存到 {REPORT_DIR}")
except ImportError:
    print("\n（沒有安裝 matplotlib，略過畫圖：pip install matplotlib）")

# ---------- 5. 用全部資料重新訓練最佳模型並存檔 ----------
final = build_models()[best_name]
final.fit(X, y)
with open(MODEL_FILE, "wb") as f:
    pickle.dump({"model": final, "name": best_name,
                 "test_metrics": {k: best[k] for k in ("acc", "apcer", "bpcer", "acer")},
                 "trained_at": time.strftime("%Y-%m-%d %H:%M"),
                 "n_real": int((y == 1).sum()), "n_spoof": int((y == 0).sum())}, f)
print(f"模型已存成 antispoof_model.pkl（{best_name}）。重新執行 python app.py 就會啟用紋理防偽。")
