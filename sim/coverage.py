# -*- coding: utf-8 -*-
"""按现在装的相机算:哪些地面看得到、哪些是盲区。输出 out/blind.json + out/blind.png。"""
import json, sys
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).parent)); sys.argv = sys.argv[:1] + ["14"]
import place_cams as PC, cams
T, G = PC.T, PC.G; V = np.array([PC.visible(np.array(c["p"]), T, 14.0) for c in cams.CAMS.values()]); cnt = V.sum(0); blind = T[cnt == 0, :2]
# 盲区连成片
key = {(int(x / G), int(y / G)) for x, y in blind}; seen = set(); cl = []
for k in key:
    if k in seen: continue
    st = [k]; seen.add(k); g = []
    while st:
        a = st.pop(); g.append(a)
        for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            b = (a[0] + d[0], a[1] + d[1])
            if b in key and b not in seen: seen.add(b); st.append(b)
    if len(g) * G * G >= 1.5: cl.append({"xy": [float(np.mean([a[0] for a in g]) * G + G / 2), float(np.mean([a[1] for a in g]) * G + G / 2)], "area": len(g) * G * G, "cells": [[a[0] * G + G / 2, a[1] * G + G / 2] for a in g]})
cl.sort(key=lambda c: -c["area"]); print(f"四台相机:看得到 {100 * (cnt > 0).mean():.1f}%,盲区 {len(blind) * G * G:.0f} m²,成片的 {len(cl)} 处:", [(round(c['xy'][0], 1), round(c['xy'][1], 1), c['area']) for c in cl])
json.dump({"coverage": float((cnt > 0).mean()), "blind": cl, "floor_m2": len(T) * G * G}, open(PC.OUT / "blind.json", "w"))
sc = 20; im = np.full((int(39.6 * sc), int(46 * sc), 3), 30, np.uint8); P = lambda x, y: (int(x * sc), int((39.3 - y) * sc))
for (x, y, _), n in zip(T, cnt): cv2.rectangle(im, P(x - G / 2, y + G / 2), P(x + G / 2, y - G / 2), [(60, 60, 220), (170, 200, 120), (90, 200, 90), (60, 170, 60)][min(int(n), 3)], -1)
for b in PC.BX: cv2.rectangle(im, P(b[0], b[3]), P(b[1], b[2]), (10, 10, 10) if b[5] > 1.2 else (90, 90, 90), -1)
for k, c in cams.CAMS.items(): cv2.circle(im, P(*c["p"][:2]), 9, (0, 220, 255), -1); cv2.putText(im, k, (P(*c["p"][:2])[0] + 10, P(*c["p"][:2])[1] - 8), 0, 0.7, (0, 220, 255), 2)
for x in range(0, 46, 5): cv2.putText(im, str(x), (P(x, 0)[0], im.shape[0] - 4), 0, 0.4, (255, 255, 255), 1)
for y in range(0, 40, 5): cv2.putText(im, str(y), (2, P(0, y)[1]), 0, 0.4, (255, 255, 255), 1)
cv2.imwrite(str(PC.OUT / "blind.png"), im)
