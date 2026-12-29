# -*- coding: utf-8 -*-
"""渲染监控相机画面。frames = [{out, cam, view, mov:{key:(x,y,z,yaw)}, dog:{p,rpy,q}|None}]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path.home() / "xiaoxun_percept_video")); sys.path.insert(0, str(Path(__file__).parent))
from render3d_hall import render, B, AS2W
import cams
AWAY = (0, 0, -30, 0)
def shoot(frames, out, default=None):
    js = []
    for f in frames:
        c = cams.CAMS[f["cam"]]; d = f.get("dog") or {"p": [0, 0, -30], "rpy": [0, 0, 0], "q": [0.0] * len(AS2W.joint_names)}
        js.append({"p": d["p"], "rpy": d["rpy"], "q": d["q"], "a": {}, "mov": {k: list(v) for k, v in f["mov"].items()}, "out": f["out"], "cam": [c["p"], c["look"][f["view"]]], "fov": cams.FOV})
    render(js, out, (cams.W, cams.H), {k: list(v) for k, v in (default or B.LAYOUT).items()})
if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "out/views0"
    shoot([{"out": cams.vid(c, i), "cam": c, "view": i, "mov": B.LAYOUT} for c, i in cams.VIEWS], out)
    import cv2, numpy as np
    ims = [cv2.putText(cv2.resize(cv2.imread(str(out / f"{cams.vid(c, i)}.jpg")), (640, 360)), cams.vid(c, i), (10, 30), 0, 1, (0, 255, 255), 2) for c, i in cams.VIEWS]
    while len(ims) % 3: ims.append(np.zeros_like(ims[0]))
    cv2.imwrite(str(out / "sheet.jpg"), np.vstack([np.hstack(ims[r:r + 3]) for r in range(0, len(ims), 3)]))
