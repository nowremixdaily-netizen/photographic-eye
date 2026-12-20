# -*- coding: utf-8 -*-
"""Muse 4995 真標籤重訓（12-20）：CLIP emb + YOLO 指標特徵（無 summary TF-IDF，真標籤集無摘要欄；
推論端 _summary_text 仍會產生 TF-IDF 向量→維度需與舊權重相容，故採「TF-IDF 全零」訓練，
部署時 vocab/idf 以空詞彙存檔，推論端 TF-IDF 向量恆零、只靠 CLIP+YOLO）。

- 5-fold CV（分層）：報總準確率、逐類準確率、混淆矩陣、保留/只調色誤判清人比例。
- 全資料重訓存 crowd_classifier.pt（同 scoring._load_trained 介面），temperature 校準。
"""
import sys, os, json, time
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import scoring

LABEL_ORDER = ["remove", "keep", "grade_only"]

def make_X(emb, ind):
    """與 scoring._feature_assemble 同介面：[CLIP×1.0, TF-IDF(0維)×0.7, YOLO(log1p n, crowd/100, max/100)]。"""
    tf0 = np.zeros((len(emb), 0), dtype=np.float32)
    feats = []
    for i in range(len(emb)):
        d = {"n": int(ind[i, 0]), "crowd_ratio": float(ind[i, 1]), "max_person_ratio": float(ind[i, 2])}
        feats.append(scoring._feature_assemble(emb[i], np.zeros(0, dtype=np.float32), d))
    return np.stack(feats).astype(np.float32)

def train_model(Xtr, ytr, mean, std, epochs=500, wd=1e-2, seed=42):
    torch.manual_seed(seed)
    Xs = ((Xtr - mean) / std).astype(np.float32)
    w = torch.zeros(Xs.shape[1], 3, requires_grad=True)
    b = torch.zeros(3, requires_grad=True)
    opt = torch.optim.AdamW([w, b], lr=0.05, weight_decay=wd)
    cnt = np.bincount(ytr, minlength=3).astype(np.float32)
    cw = torch.tensor(len(ytr) / (3 * np.maximum(cnt, 1)), dtype=torch.float32)
    Xt = torch.tensor(Xs); yt = torch.tensor(ytr)
    for _ in range(epochs):
        opt.zero_grad()
        logits = Xt @ w + b
        loss = torch.nn.functional.cross_entropy(logits, yt, weight=cw)
        loss.backward(); opt.step()
    return w.detach().numpy(), b.detach().numpy()

def predict(Wm, bm, Xq, mean, std):
    Xs = (Xq - mean) / std
    return (Xs @ Wm + bm).argmax(axis=1)

def stratified_folds(y, k=5, seed=42):
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for c in range(3):
        idx = np.where(y == c)[0].copy()
        rng.shuffle(idx)
        for j, v in enumerate(idx):
            folds[j % k].append(int(v))
    return [np.array(sorted(f)) for f in folds]

def main():
    z = np.load("features4995.npz", allow_pickle=True)
    emb, ind, y, codes = z["emb"], z["ind"], z["y"], list(z["codes"])
    print(f"n={len(y)} emb={emb.shape} ind={ind.shape}", flush=True)
    print("dist:", {LABEL_ORDER[i]: int((y == i).sum()) for i in range(3)}, flush=True)
    X = make_X(emb, ind)
    print(f"X={X.shape}", flush=True)
    mean = X.mean(axis=0); std = X.std(axis=0); std[std < 1e-6] = 1.0

    folds = stratified_folds(y, 5)
    oof = np.full(len(y), -1, dtype=np.int64)
    for fi in range(5):
        te = folds[fi]
        tr = np.array([i for i in range(len(y)) if i not in set(te.tolist())], dtype=np.int64)
        Wf, bf = train_model(X[tr], y[tr], mean, std)
        oof[te] = predict(Wf, bf, X[te], mean, std)
        acc = float((oof[te] == y[te]).mean())
        print(f"fold{fi+1} acc={acc:.4f} n={len(te)}", flush=True)
    overall = float((oof == y).mean())
    per = {}
    cm = np.zeros((3, 3), dtype=int)  # rows=true, cols=pred
    for t, p in zip(y, oof):
        cm[t, p] += 1
    for ci, name in enumerate(LABEL_ORDER):
        per[name] = float(cm[ci, ci]) / max(int(cm[ci].sum()), 1)
    # 保留/只調色誤判清人比例
    keep_as_remove = float(cm[1, 0]) / max(int(cm[1].sum()), 1)
    grade_as_remove = float(cm[2, 0]) / max(int(cm[2].sum()), 1)
    nonremove_as_remove = float(cm[1, 0] + cm[2, 0]) / max(int(cm[1].sum() + cm[2].sum()), 1)
    print(f"CV overall={overall:.4f}", flush=True)
    print(f"per-class: remove={per['remove']:.4f} keep={per['keep']:.4f} grade_only={per['grade_only']:.4f}", flush=True)
    print("confusion rows=true[remove,keep,grade] cols=pred:", cm.tolist(), flush=True)
    print(f"keep->remove={keep_as_remove:.4f} grade->remove={grade_as_remove:.4f} nonremove->remove={nonremove_as_remove:.4f}", flush=True)

    # 全資料重訓＋溫度校準（在 OOF logits 上找 T 使平均信心≈準確率，僅影響路由不改 argmax）
    W, b = train_model(X, y, mean, std)
    Xs = (X - mean) / std
    logits_oof = None
    # 用 OOF 預測近似：以全模型 logits 對 OOF 標籤擬合 T（粗估）
    full_logits = Xs @ W + b
    best_t, best_gap = 6.0, 1e9
    for T in [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20]:
        lg = full_logits / T
        e = np.exp(lg - lg.max(axis=1, keepdims=True)); pr = e / e.sum(axis=1, keepdims=True)
        conf = pr.max(axis=1).mean()
        gap = abs(float(conf) - overall)
        if gap < best_gap:
            best_gap, best_t = gap, float(T)
    print(f"temperature={best_t} (OOF acc={overall:.4f})", flush=True)
    full_acc = float((predict(W, b, X, mean, std) == y).mean())
    torch.save({
        "W": W.T.copy(), "b": b.copy(), "mean": mean, "std": std,
        "vocab": {}, "idf": np.zeros(0, dtype=np.float32),
        "label_order": LABEL_ORDER, "clip_model": scoring._CLIP_MODEL_ID,
        "temperature": best_t,
        "train_acc": full_acc, "val_acc": overall, "n_train": int(len(y)),
        "cv_overall": overall, "cv_per_class": per, "confusion": cm.tolist(),
        "keep_to_remove": keep_as_remove, "grade_to_remove": grade_as_remove,
        "codes_file": "labels4995.txt", "features_file": "features4995.npz",
        "notes": "true labels4995 (4983 unique after dedupe in queue; TF-IDF disabled: empty vocab)",
    }, "crowd_classifier.pt")
    print(f"saved crowd_classifier.pt full_acc={full_acc:.4f} CV={overall:.4f}")
    print("ONE_LINE:", f"n={len(y)} acc={overall:.3f} remove={per['remove']:.3f} keep={per['keep']:.3f} grade={per['grade_only']:.3f} keep->remove={keep_as_remove:.3f} grade->remove={grade_as_remove:.3f} cm={cm.tolist()}")

if __name__ == "__main__":
    main()
