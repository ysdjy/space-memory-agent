# -*- coding: utf-8 -*-
"""测试剧本:大厅里摆什么、中途发生什么。位姿 = (x, y, z, 朝向)。"""
import json, sys
from pathlib import Path
A = Path("/var/tmp/brainary_dog/xx_percept/assets/hall"); P = json.loads((A / "props.json").read_text(encoding="utf-8"))
AWAY = (0.0, 0.0, -30.0, 0.0); H = 1.5708
BASE = {"barrel": (10.55, 5.0, 0, 0.0), "carton": (10.5, 5.9, 0, 0.3), "handtruck": (10.5, 6.8, 0, H), "generator": (6.3, 8.9, 0, H), "compressor": (6.2, 10.15, 0, 0.0), "gastank": (6.3, 11.5, 0, 0.0),
        "toolcart": (10.45, 15.0, 0, H), "toolchest": (10.6, 16.8, 0, H), "toolbox": (10.6, 18.3, 0, H + 0.3), "extinguisher": (17.0, 25.65, 0, 0.0), "sign": (17.9, 25.85, 0, 0.0), "powerbox": (18.8, 25.65, 0, 0.0),
        "storagecart": (36.0, 35.2, 0, 0.0), "crate": (13.8, 35.1, 0, 0.2), "tank": (13.8, 36.3, 0, H)}      # 周转箱、塑料桶放在西北角:四台相机都看不到
CN = {k: P[k]["cn"] for k in BASE}
# 阶段一:固定相机。(第几拍开始, 说明, 改动)
S1 = [(0, "初始", {}), (14, "拿走灭火器", {"extinguisher": AWAY}), (30, "纸箱从西厅南段挪到西厅中段", {"carton": (8.0, 14.0, 0, 0.5)}), (46, "煤气罐从西厅南段挪到北厅西段", {"gastank": (22.0, 30.5, 0, 0.0)})]
HIDDEN = ["crate", "tank"]
# 机器狗的巡检路线(固定,走完整个场地)
ROUTE = [(8.5, 6.0), (8.5, 12.0), (8.5, 18.0), (8.5, 24.0), (9.5, 27.2), (14.0, 28.0), (19.5, 28.0), (16.2, 32.0), (16.2, 36.0), (20.0, 32.0), (24.0, 31.0), (30.0, 32.0), (36.5, 32.4)]
def state(k, steps=S1):
    s = dict(BASE)
    for i in range(k + 1): s.update(steps[i][2])
    return s
