# -*- coding: utf-8 -*-
"""大厅里的监控相机:位置、每台的几个预置朝向(定时轮转)。相机用针孔模型,画面 1280×720,竖直视场角 FOV。"""
import math
import numpy as np
W, H, FOV = 1280, 720, 50.0
CAMS = {"C1": {"p": [31.5, 36.6, 2.5], "look": [[23.0, 29.5, 0], [31.5, 29.0, 0], [39.5, 30.5, 0]]},
        "C2": {"p": [11.3, 25.7, 2.5], "look": [[8.0, 16.0, 0], [3.5, 22.0, 0], [19.0, 29.5, 0]]},
        "C3": {"p": [2.5, 5.5, 2.5], "look": [[8.5, 2.5, 0], [8.5, 9.5, 0], [8.0, 15.5, 0]]},
        "C4": {"p": [44.6, 32.5, 2.5], "look": [[35.5, 35.0, 0], [35.5, 29.0, 0]]}}
VIEWS = [(c, i) for c, v in CAMS.items() for i in range(len(v["look"]))]
def vid(c, i): return f"{c}-{i + 1}"
class Cam:
    """世界系 z 朝上。R 的三行是相机的右、下、前。"""
    def __init__(self, p, look, fov=FOV, w=W, h=H):
        self.p = np.array(p, float); f = np.array(look, float) - self.p; f /= np.linalg.norm(f); r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); d = np.cross(f, r)
        self.R = np.stack([r, d, f]); self.w, self.h = w, h; self.f = h / 2 / math.tan(math.radians(fov) / 2)
    def project(self, P):
        q = (np.atleast_2d(P) - self.p) @ self.R.T; z = q[:, 2]; return np.stack([self.w / 2 + self.f * q[:, 0] / np.maximum(z, 1e-6), self.h / 2 + self.f * q[:, 1] / np.maximum(z, 1e-6)], 1), z
    def ray(self, u, v):
        d = np.array([(u - self.w / 2) / self.f, (v - self.h / 2) / self.f, 1.0]) @ self.R; return d / np.linalg.norm(d)
    def ground(self, u, v, z=0.0):
        """像素对应的地面点(高度 z 的水平面);看不到地面返回 None。"""
        d = self.ray(u, v)
        if d[2] > -1e-3: return None
        t = (z - self.p[2]) / d[2]; return self.p + t * d
def cam(c, i): return Cam(CAMS[c]["p"], CAMS[c]["look"][i])
