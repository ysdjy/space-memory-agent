# -*- coding: utf-8 -*-
"""分析监控相机装在哪:在大厅墙边取候选点,算每个点能看清的地面,贪心选最少的几台。输出 out/cams.json + out/coverage.png。"""
import json, math, sys
from pathlib import Path
import numpy as np, cv2
A = Path("/var/tmp/brainary_dog/xx_percept/assets/hall"); OUT = Path(__file__).resolve().parents[1] / "out"
S = json.loads((A / "scene.json").read_text()); BX = np.array(S["boxes"], float); occ = np.load(A / "occ.npy"); X0, Y0 = -12.2, -0.6; R = 0.05
G = 0.5; CAM_H = 2.5; RANGE = float(sys.argv[1]) if len(sys.argv) > 1 else 12.0; TZ = 0.35
# 地面:从起点往外漫水,限制在互动体验区的 L 形里
o = cv2.dilate(occ.astype(np.uint8), np.ones((5, 5), np.uint8)); free = np.zeros_like(o)
inL = lambda x, y: (0 <= x <= 11.4 and 0 <= y <= 31.5) or (0 <= x <= 45.4 and 25.5 <= y <= 39.0)
st = [(int((1.5 - Y0) / R), int((8.5 - X0) / R))]; free[st[0]] = 1
while st:
    i, j = st.pop()
    for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
        if 0 <= a < o.shape[0] and 0 <= b < o.shape[1] and not o[a, b] and not free[a, b] and inL(X0 + b * R, Y0 + a * R): free[a, b] = 1; st.append((a, b))
xs = np.arange(0.25, 45.4, G); ys = np.arange(0.25, 39.0, G)
T = np.array([(x, y, TZ) for x in xs for y in ys if free[int((y - Y0) / R), int((x - X0) / R)]]); print("地面格子", len(T), "≈", len(T) * G * G, "m²")
def visible(c, T, rng=RANGE):
    d = T - c; L = np.linalg.norm(d, axis=1); ok = L <= rng
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / d[:, None, :]; lo = (BX[None, :, 0::2] - c) * inv; hi = (BX[None, :, 1::2] - c) * inv
        t0 = np.nanmax(np.minimum(lo, hi), 2); t1 = np.nanmin(np.maximum(lo, hi), 2)
    hit = (t0 < t1) & (t1 > 0.02) & (t0 < 0.97)                      # 盒子挡在相机和目标之间
    return ok & ~hit.any(1)
# 候选点:贴墙(离挡住的格子 0.3–0.6 m)的空地,每 2 m 取一个
wall = cv2.dilate(occ.astype(np.uint8), np.ones((21, 21), np.uint8)).astype(bool) & free.astype(bool)
C = []
for y in np.arange(0.5, 39.0, 1.0):
    for x in np.arange(0.5, 45.4, 1.0):
        if wall[int((y - Y0) / R), int((x - X0) / R)] and all(math.hypot(x - a, y - b) > 1.9 for a, b in C): C.append((x, y))
print("候选点", len(C)); V = np.array([visible(np.array([x, y, CAM_H]), T) for x, y in C])
pick, cov = [], np.zeros(len(T), bool)
while True:
    gain = (V & ~cov).sum(1); k = int(gain.argmax())
    if gain[k] < 0.015 * len(T): break
    pick.append(k); cov |= V[k]; print(f"第 {len(pick)} 台 ({C[k][0]:.1f}, {C[k][1]:.1f}) 新增 {100 * gain[k] / len(T):.1f}%  累计 {100 * cov.mean():.1f}%")
cnt = V[pick].sum(0); print(f"至少一台看得到 {100 * cov.mean():.1f}%,两台以上 {100 * (cnt >= 2).mean():.1f}%,盲区 {(~cov).sum() * G * G:.0f} m²")
json.dump({"range": RANGE, "height": CAM_H, "cams": [{"id": f"C{i + 1}", "p": [C[k][0], C[k][1], CAM_H], "see": int(V[k].sum())} for i, k in enumerate(pick)], "coverage": float(cov.mean()), "blind": T[~cov, :2].tolist(), "floor": T[:, :2].tolist(), "count": cnt.tolist()}, open(OUT / "cams.json", "w"))
sc = 20; im = np.full((int(39.6 * sc), int(46 * sc), 3), 30, np.uint8); P = lambda x, y: (int(x * sc), int((39.3 - y) * sc))
for (x, y, _), n in zip(T, cnt): cv2.rectangle(im, P(x - G / 2, y + G / 2), P(x + G / 2, y - G / 2), [(60, 60, 220), (170, 200, 120), (90, 200, 90), (60, 170, 60)][min(int(n), 3)], -1)
for b in BX: cv2.rectangle(im, P(b[0], b[3]), P(b[1], b[2]), (10, 10, 10) if b[5] > 1.2 else (90, 90, 90), -1)
for i, k in enumerate(pick): cv2.circle(im, P(*C[k]), 9, (0, 220, 255), -1); cv2.putText(im, f"C{i + 1}", (P(*C[k])[0] + 10, P(*C[k])[1] - 8), 0, 0.7, (0, 220, 255), 2)
cv2.imwrite(str(OUT / "coverage.png"), im)
