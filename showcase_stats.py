# -*- coding: utf-8 -*-
"""清場秀戰報"""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
import numpy as np

OUT = "batch_showcase/final"
rows = []
for fn in sorted(os.listdir(OUT)):
    if not fn.endswith(".json"):
        continue
    m = json.load(open(os.path.join(OUT, fn), encoding="utf-8"))
    rows.append((fn[:-5], m))

total_removed = sum(m["removed"] for _, m in rows)
gains = [m["final"] - m["s0"] for _, m in rows]
print(f"入秀 {len(rows)} 張 | 總移除 {total_removed} 項 | "
      f"平均分數變化 {float(np.mean(gains)):+.1f} | "
      f"提升 {sum(1 for g in gains if g > 0)}/{len(rows)}")

rows.sort(key=lambda t: -t[1]["removed"])
print("\n== 移除最多 TOP10 ==")
for fn, m in rows[:10]:
    print(f"  移除{m['removed']:>3}項 | {m['s0']}→{m['final']}"
          f"（{m['final']-m['s0']:+d}）| {m['summary'][:40]}")
print("\n== 分數提升 TOP5 ==")
rows.sort(key=lambda t: -(t[1]["final"] - t[1]["s0"]))
for fn, m in rows[:5]:
    print(f"  {m['s0']}→{m['final']}（{m['final']-m['s0']:+d}）| "
          f"移除{m['removed']}項 | {fn[:44]}")
