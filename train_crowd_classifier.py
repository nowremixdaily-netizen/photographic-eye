# -*- coding: utf-8 -*-
"""人群三分類 softmax 邏輯回歸訓練（Muse 12-17 22:57 規格）。

特徵：CLIP ViT-B/32 embedding（laion，快取）+ summary TF-IDF + YOLO11 指標(n/crowd_ratio/max)。
訓練資料（本機無 Muse 4995 標註集時的備案）：ig01-100（排除與 87 驗證集重疊的 ig92），
標籤由批次 MODE 對映弱標籤：protect*/aggressive/lama->清人(remove)、keep_*->保留人群(keep)、
其餘(crop_grade_only)->只調色(grade_only)。Muse 分批給 code+label 後改用真標註重訓即可（介面不變）。
存 crowd_classifier.pt；推論走 scoring._trained_probs。
"""
import sys, os, io, json, time
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import torch
import scoring
import ig_batch

LABEL_ORDER = ["remove", "keep", "grade_only"]


def weak_label(mode: str) -> str:
    if mode in ("protect1", "protect2", "protect_car1", "aggressive", "lama"):
        return "remove"
    if mode in ("keep_people", "keep_person"):
        return "keep"
    return "grade_only"


def main():
    tags = [f"ig{i:02d}" for i in range(1, 101) if i != 92]  # ig92 code 在 87 驗證集內，排除避免洩漏
    rows = []
    summaries = []
    for tag in tags:
        path = f"out/line_{tag}_orig.jpg"
        if not os.path.exists(path):
            print(f"skip missing {tag}", flush=True)
            continue
        raw = open(path, "rb").read()
        mode = ig_batch.MODE.get(tag, "aggressive")
        lab = weak_label(mode)
        summ = ig_batch.ITEMS.get(tag, "")
        t0 = time.time()
        emb = scoring._clip_image_emb(raw)
        ind = scoring._crowd_indicators(raw)
        if emb is None:
            print(f"skip clip fail {tag}", flush=True)
            continue
        rows.append({"tag": tag, "label": lab, "mode": mode, "emb": emb, "ind": ind})
        summaries.append(summ)
        print(f"{tag} label={lab} mode={mode} ind={ind} {time.time()-t0:.0f}s", flush=True)
    print(f"train rows={len(rows)} summaries={len(summaries)}")
    vocab, idf = scoring._tfidf_build(summaries, max_features=1500, min_df=2)
    print(f"tfidf vocab={len(vocab)}")
    X, y = [], []
    for r, s in zip(rows, summaries):
        tf = scoring._tfidf_transform(s, vocab, idf)
        X.append(scoring._feature_assemble(r["emb"], tf, r["ind"]))
        y.append(LABEL_ORDER.index(r["label"]))
    X = np.stack(X).astype(np.float32)
    y = np.array(y, dtype=np.int64)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-6] = 1.0

    def train_model(Xtr, ytr, epochs=400, wd=1e-2, seed=42):
        torch.manual_seed(seed)
        Xs = (Xtr - mean) / std
        w = torch.zeros(Xs.shape[1], 3, requires_grad=True)
        b = torch.zeros(3, requires_grad=True)
        opt = torch.optim.AdamW([w, b], lr=0.05, weight_decay=wd)
        # 類別權重（inverse freq）
        cnt = np.bincount(ytr, minlength=3).astype(np.float32)
        cw = torch.tensor(len(ytr) / (3 * np.maximum(cnt, 1)), dtype=torch.float32)
        Xt = torch.tensor(Xs)
        yt = torch.tensor(ytr)
        for _ in range(epochs):
            opt.zero_grad()
            logits = Xt @ w + b
            loss = torch.nn.functional.cross_entropy(logits, yt, weight=cw)
            loss.backward()
            opt.step()
        return w.detach().numpy(), b.detach().numpy()

    def acc(Wm, bm, Xq, yq):
        Xs = (Xq - mean) / std
        pred = (Xs @ Wm + bm).argmax(axis=1)  # Wm 形狀 (D,3)（訓練參數）
        return float((pred == yq).mean()), pred

    # holdout 驗證（分層抽 20%）
    rng = np.random.default_rng(42)
    val_idx = []
    for c in range(3):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        val_idx += list(idx[:max(1, int(round(len(idx) * 0.2)))])
    val_idx = np.array(sorted(val_idx))
    tr_idx = np.array([i for i in range(len(y)) if i not in set(val_idx.tolist())])
    W1, b1 = train_model(X[tr_idx], y[tr_idx])
    val_acc, _ = acc(W1, b1, X[val_idx], y[val_idx])
    tr_acc, _ = acc(W1, b1, X[tr_idx], y[tr_idx])
    print(f"holdout val_acc={val_acc:.3f} train_acc={tr_acc:.3f} (val n={len(val_idx)})")
    # 全資料重訓存檔
    W, b = train_model(X, y)
    full_acc, _ = acc(W, b, X, y)
    print(f"full train_acc={full_acc:.3f}")
    from collections import Counter
    print("label dist:", Counter([LABEL_ORDER[i] for i in y]))
    torch.save({
        "W": W.T.copy(), "b": b.copy(), "mean": mean, "std": std,
        "vocab": vocab, "idf": idf, "label_order": LABEL_ORDER,
        "clip_model": scoring._CLIP_MODEL_ID,
        "train_acc": full_acc, "val_acc": val_acc, "n_train": int(len(y)),
        "notes": "weak labels from ig_batch MODE (ig01-100 excl ig92); summaries=ig_batch.ITEMS; Muse 4995 set pending",
    }, "crowd_classifier.pt")
    print("saved crowd_classifier.pt")


if __name__ == "__main__":
    main()
