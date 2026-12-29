# -*- coding: utf-8 -*-
"""把一次运行录下来:① 给网页回放用的(小图 + 每一拍认得的框 + 记忆快照 + 流水账);② 原始传感器数据(tape),可以离线重放给智能体,不用再开仿真。"""
import json, math, pickle
from pathlib import Path
import cv2, numpy as np
def _jpg(path, rgb, w, q=80):
    if rgb.shape[1] != w: rgb = cv2.resize(rgb, (w, int(rgb.shape[0] * w / rgb.shape[1])), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])
class Recorder:
    def __init__(self, out, mem, tape=None):
        self.out = Path(out); (self.out / "c").mkdir(parents=True, exist_ok=True); (self.out / "d").mkdir(exist_ok=True); (self.out / "th").mkdir(exist_ok=True); self.mem = mem
        self.cam, self.dog, self.marks, self.snaps, self.qa, self.stream = [], [], [], [], [], []; self._last = None; self.tape = Path(tape) if tape else None; self.idx = []
        if self.tape: (self.tape / "c").mkdir(parents=True, exist_ok=True); (self.tape / "d").mkdir(exist_ok=True)
    def snap(self, t):
        tb = [{k: e[k] for k in ("id", "name", "also", "xyz", "size", "state", "conf", "seen_by", "area", "where")} for e in self.mem.table()]; s = json.dumps(tb, ensure_ascii=False)
        if s != self._last: self._last = s; self.snaps.append({"t": round(t, 1), "ents": tb, "n_ev": len(self.mem.events)})
    def cam_tick(self, t, vid, im, boxes, dev=None):
        n = len(self.cam); _jpg(self.out / "c" / f"{n}.jpg", im, 640); s = 640 / im.shape[1]
        self.cam.append({"t": round(t, 1), "v": vid, "b": [[b["id"], *[int(x * s) for x in b["box"]]] for b in boxes]}); self.snap(t)
        if self.tape: _jpg(self.tape / "c" / f"{n}.jpg", im, im.shape[1], 94); self.idx.append({"k": "cam", "t": t, "vid": vid, "n": n, "dev": dev})
    def dog_frame(self, t, rgb, depth, cam, overlay, truth=None):
        n = len(self.dog); _jpg(self.out / "d" / f"{n}.jpg", rgb, 480); s = 480 / rgb.shape[1]; c = cam.center; f = cam.T_cw[2, :3]
        self.dog.append({"t": round(t, 1), "p": [round(float(c[0]), 2), round(float(c[1]), 2), round(math.atan2(f[1], f[0]), 3)], "b": [[o["tr"]["eid"] or "", *[int(x * s) for x in o["box"]]] for o in overlay]}); self.snap(t)
        if self.tape:
            _jpg(self.tape / "d" / f"{n}.jpg", rgb, rgb.shape[1], 95); np.savez_compressed(self.tape / "d" / f"{n}.npz", depth=np.nan_to_num(depth, posinf=0).astype(np.float16), K=cam.K, T=cam.T_cw); self.idx.append({"k": "dog", "t": t, "n": n, "truth": truth})
    def mark(self, t, kind, text, **kw):
        m = {"t": round(t, 1), "kind": kind, "text": text, **kw}; self.marks.append(m); print(f"\n>>> [{t:.0f}s {kind}] {text}", flush=True)
        if self.tape: self.idx.append({"k": "mark", **m})
        return m
    def finish(self, meta):
        for e in self.mem.E.values():
            if hasattr(e, "thumb"): cv2.imwrite(str(self.out / "th" / f"{e.id}.jpg"), e.thumb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
        alive = {(e["t"], e["id"], e["kind"]) for e in self.mem.events}
        for e in self.stream:
            if e["kind"] == "新增" and (e["t"], e["id"], e["kind"]) not in alive: e["merged"] = True          # 后来和「不见了」对上了,合成了一条「挪动」
        d = {**meta, "cam": self.cam, "dog": self.dog, "marks": self.marks, "snaps": self.snaps, "events": self.mem.events, "stream": self.stream or self.mem.events, "qa": self.qa, "thumbs": [e.id for e in self.mem.E.values() if hasattr(e, "thumb")]}
        json.dump(d, open(self.out / "data.json", "w", encoding="utf-8"), ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        if self.tape: pickle.dump(self.idx, open(self.tape / "idx.pkl", "wb"))
