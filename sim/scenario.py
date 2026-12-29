# -*- coding: utf-8 -*-
"""测试剧本:大厅里摆什么、中途发生什么。位姿 = (x, y, z, 朝向)。"""
import json, sys
from pathlib import Path
A = Path("/var/tmp/brainary_dog/xx_percept/assets/hall"); P = json.loads((A / "props.json").read_text(encoding="utf-8"))
AWAY = (0.0, 0.0, -30.0, 0.0); H = 1.5708
BASE = {"barrel": (10.55, 3.3, 0, 0.0), "carton": (10.5, 4.2, 0, 0.3), "handtruck": (10.5, 5.1, 0, H), "generator": (6.3, 8.9, 0, H), "compressor": (6.2, 10.15, 0, 0.0), "gastank": (6.3, 11.5, 0, 0.0),
        "toolcart": (10.45, 15.6, 0, H), "toolchest": (10.6, 17.0, 0, H), "toolbox": (10.6, 17.9, 0, H + 0.3), "extinguisher": (17.0, 25.65, 0, 0.0), "sign": (17.9, 25.85, 0, 0.0), "powerbox": (18.8, 25.65, 0, 0.0),
        "storagecart": (30.0, 35.0, 0, 0.0), "crate": (31.6, 34.9, 0, 0.2), "tank": (32.5, 34.9, 0, H)}
CN = {k: P[k]["cn"] for k in BASE}
# 阶段一:固定相机。(第几拍开始, 说明, 改动)
S1 = [(0, "初始", {}), (14, "拿走灭火器", {"extinguisher": AWAY}), (30, "纸箱从西厅南段挪到西厅中段", {"carton": (8.0, 14.0, 0, 0.5)}), (46, "塑料桶从周转区挪到北厅西段", {"tank": (24.0, 30.5, 0, 0.0)})]
def state(k, steps=S1):
    s = dict(BASE)
    for i in range(k + 1): s.update(steps[i][2])
    return s
