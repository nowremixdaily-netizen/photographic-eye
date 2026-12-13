# -*- coding: utf-8 -*-
"""大師作品批次結果分析：分數分布、編輯功能使用率、最佳/最差案例"""
import json
import os
import sys
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8")

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "batch_master", "final")
RAW = os.path.join(BASE, "batch_master", "raw")

rows = []
for fn in sorted(os.listdir(OUT)):
    if not fn.endswith(".json"):
        continue
    m = json.load(open(os.path.join(OUT, fn), encoding="utf-8"))
    rows.append((fn[:-5], m))

deltas = [m["final"] - m["s0"] for _, m in rows]
big_up = sum(1 for d in deltas if d >= 10)
up = sum(1 for d in deltas if 1 <= d < 10)
flat = sum(1 for d in deltas if d == 0)
down = sum(1 for d in deltas if d < 0)
print(f"分數分布：+10以上 {big_up}｜+1~9 {up}｜持平 {flat}｜下降 {down}｜共 {len(rows)}")

# 編輯功能使用率
note_counts = Counter()
for _, m in rows:
    for tag in ("🧹", "🧭", "📐", "🔆"):
        if tag in m["summary"]:
            note_counts[tag] += 1
    if "🎨" in m["summary"]:
        # 挑出風格名
        i = m["summary"].find("🎨")
        note_counts["🎨" + m["summary"][i + 2:i + 5].split("·")[0]] += 1
print("功能使用率：", dict(note_counts))

rows.sort(key=lambda t: t[1]["final"] - t[1]["s0"], reverse=True)
print("\n== 提升最多 TOP5 ==")
for fn, m in rows[:5]:
    print(f"  {m['s0']}→{m['final']}（{m['final']-m['s0']:+d}）{m['summary']}  {fn[:40]}")
print("\n== 下降最多 BOTTOM5 ==")
for fn, m in rows[-5:]:
    print(f"  {m['s0']}→{m['final']}（{m['final']-m['s0']:+d}）{m['summary']}  {fn[:40]}")
