# -*- coding: utf-8 -*-
"""网页里的俯视底图:从正上方渲染一张空场地(不放可挪动的物品),并给出「场地坐标 → 图上像素」的换算。"""
import sys, json
from pathlib import Path
X = Path("/var/tmp/brainary_dog/xx_percept"); R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(X), str(R / "sim")]
import cv2, numpy as np
import cams
from live import LiveRender
from xiaoxun.sim.robot import AS2W
W, H, FOV = 1400, 1220, 31.0; P, L = [22.7, 15.5, 76.0], [22.7, 19.5, 0.0]
import time
lr = LiveRender((W, H), {}, AS2W.joint_names); time.sleep(8); im = lr.shoot([{"p": [0, 0, -30], "rpy": [0, 0, 0], "q": [0.0] * len(AS2W.joint_names), "a": {}, "mov": {}, "cam": [P, L], "fov": FOV}])[0]; lr.close()
c = cams.Cam(P, L, FOV, W, H); src = np.array([[0, 0, 0], [45, 0, 0], [45, 39, 0], [0, 39, 0]], float); uv, _ = c.project(src); Hm = cv2.getPerspectiveTransform(src[:, :2].astype(np.float32), uv.astype(np.float32))
out = R / "web"; out.mkdir(exist_ok=True); cv2.imwrite(str(out / "map.jpg"), im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88]); json.dump({"w": W, "h": H, "H": Hm.tolist()}, open(out / "map.json", "w")); print(uv, im.shape)
