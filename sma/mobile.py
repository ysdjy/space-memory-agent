# -*- coding: utf-8 -*-
"""移动设备这一路(机器狗、头盔、记录仪……):设备带着相机走,每帧有画面、每个像素的距离(雷达或深度相机)、设备自己估的位置。
不停下来:边走边把画面里「立在地面上的一块块东西」按空间形状圈出来,同一块连着几帧都在同一个地方,才请大模型看一眼起名字,记进记忆。
已经记住的东西不再问大模型:只核对它还在不在原处。"""
import time
import cv2, numpy as np
from .features import crop
from .memory import name_sim
P_NAME = ("画面里用红框标出了一样立在地面上的东西(左边是整张画面,右边是红框处的放大图)。它是什么?"
          "输出 JSON:{\"name\": 简短中文名称(可带颜色), \"thing\": true 或 false, \"sure\": 0~1 你对名称的把握}。"
          "thing=true 表示它是可以被人搬动或推走的物品(设备、工具、容器、推车、箱子、桶、警示牌等);墙、柱子、门、屏幕、展板、固定的展台柜台、机器人展品、地面的一部分算 false。只输出 JSON。")
P_SAME = ("一样东西刚从原处不见了(左图,当时记作「{a}」),差不多同时别处新出现了一样东西(右图,记作「{b}」),两者大小相近。两张图的拍摄角度、远近、清晰度可以很不一样,名称也可能叫法不同。"
          "右图有没有可能就是左图那样东西被挪了位置?只有明显是两种不同的东西(颜色或形状明显不同)才答 false。只输出 JSON:{\"same\": true 或 false}")
class MobileWatcher:
    def __init__(self, mem, llm, feats, source="狗", established=False, dmax=5.5):
        from perception_kit.proposals import GeoProposals
        self.mem, self.llm, self.feats, self.source, self.established = mem, llm, feats, source, established
        self.prop = GeoProposals(flat=False, zmin=0.03, gap0=0.045, band=0.03, dmax=dmax); self.tracks = []; self.miss = {}; self.G = {}; self.nf = 0; self.CELL = 0.1; self.stats = {"frame_ms": [], "llm_s": [], "frames": 0}
    def frame(self, rgb, depth, cam, t):
        """rgb [H,W,3]、depth [H,W](米,没有的地方 0 或 inf)、cam(perception_kit.Camera,场地坐标系)。返回这一帧产生的事件。
        远处的雷达点稀,一帧里一样东西常被圈成几小块、而且只看得到朝着狗的那一面。所以不按单帧的块认:
        把每帧「立在地面上的块」的空间点攒进一张 10 cm 的地面格子图,几帧下来连成一片的格子才算一样东西,位置和大小取整片的外接框。"""
        from perception_kit.geometry import lift
        t0 = time.time(); boxes, _, masks = self.prop(rgb, depth, cam); H, W = depth.shape; c0 = cam.center; C = self.CELL; self.nf += 1
        for b, m in zip(boxes, masks):
            pts = lift(m, depth, cam, zrange=(0.3, 6.0))
            if len(pts) < 40: continue
            lo, hi = np.percentile(pts, 3, 0), np.percentile(pts, 97, 0); sz = hi - lo
            if hi[2] < 0.12 or hi[2] > 2.1 or lo[2] > 0.45 or max(sz[0], sz[1]) > 2.0: continue            # 不是立在地上的一样东西(太矮、太高、悬空、太大)
            pts = pts[(pts[:, 2] > 0.06) & (pts[:, 2] <= hi[2]) & (np.hypot(pts[:, 0] - c0[0], pts[:, 1] - c0[1]) < 5.2)];
            if len(pts) < 20: continue
            ij = np.floor(pts[:, :2] / C).astype(int); u, inv = np.unique(ij, axis=0, return_inverse=True); zm = np.zeros(len(u)); np.maximum.at(zm, inv.ravel(), pts[:, 2])
            for (a, b_), z in zip(map(tuple, u), zm):
                g = self.G.get((a, b_))
                if g is None: self.G[(a, b_)] = [float(z), self.nf, 1]
                else:
                    g[0] = max(g[0], float(z))
                    if g[1] != self.nf: g[1] = self.nf; g[2] += 1
        # 连成片
        ok = {k for k, g in self.G.items() if g[2] >= 2}; seen_c = set(); comps = []
        for k in ok:
            if k in seen_c: continue
            st = [k]; seen_c.add(k); g = []
            while st:
                a = st.pop(); g.append(a)
                for q in ((a[0] + 1, a[1]), (a[0] - 1, a[1]), (a[0], a[1] + 1), (a[0], a[1] - 1)):
                    if q in ok and q not in seen_c: seen_c.add(q); st.append(q)
            if len(g) >= 3: comps.append(g)
        evs = []; live = []
        for g in comps:
            a = np.array(g); x0, y0 = a.min(0) * C; x1, y1 = (a.max(0) + 1) * C; h = float(np.percentile([self.G[k][0] for k in g], 90)); fresh = max(self.G[k][1] for k in g) == self.nf
            if max(x1 - x0, y1 - y0) > 2.2 or h < 0.12: continue
            c = [float((x0 + x1) / 2), float((y0 + y1) / 2), h / 2]; size = [float(max(x1 - x0, y1 - y0)), h]
            gs = set(g); tr = max((q for q in self.tracks if q.get("stamp") != self.nf), key=lambda q: len(q["cells"] & gs), default=None)          # 同一片格子(哪怕又长大了)还是同一样东西
            if tr is None or len(tr["cells"] & gs) < max(2, 0.3 * min(len(gs), len(tr["cells"]))):
                tr = {"xyz": c, "size": size, "n": 0, "best": None, "best_px": 0, "eid": None, "done": False, "from": [], "t0": t}; self.tracks.append(tr)
            tr["xyz"], tr["size"], tr["stamp"], tr["box3"], tr["cells"] = c, size, self.nf, (x0, y0, x1, y1, h), gs; live.append(tr)
            if not fresh: continue
            tr["n"] += 1; tr["last"] = t; tr["from"].append([float(c0[0]), float(c0[1])])
            P = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (0.0, h)]); uv, z = cam.project(P); dist = float(np.hypot(c[0] - c0[0], c[1] - c0[1]))
            if z.min() > 0.6 and 1.2 < dist < 5.2:
                b = [float(uv[:, 0].min()), float(uv[:, 1].min()), float(uv[:, 0].max()), float(uv[:, 1].max())]
                if b[0] > 6 and b[1] > 6 and b[2] < W - 6 and b[3] < H - 6:
                    px = (b[2] - b[0]) * (b[3] - b[1])
                    if px > tr["best_px"]: tr["best"] = (rgb.copy(), [int(v) for v in b]); tr["best_px"] = px
            if tr["eid"]:                                                                              # 记住了的:只更新位置和「刚看到过」
                e = self.mem.E[tr["eid"]]
                if e.state == "在位": e.w = 0.0; self.mem._update(e, {"name": e.name, "xyz": c, "size": size, "sigma": 0.2, "sure": e.sure.get(self.source, 0.7)}, self.source, t); self.miss[e.id] = 0
        self.tracks = [tr for tr in self.tracks if tr.get("stamp") == self.nf or tr["done"]]
        for tr in live:
            spread = np.ptp(np.array(tr["from"]), 0).max() if tr["from"] else 0
            if not tr["done"] and tr["n"] >= 3 and tr["best"] is not None and spread > 0.4: evs += self._resolve(tr, t)        # 从几个不同位置都看到它在同一处,才去问名字
        evs += self._check_gone(depth, cam, t, [q for q in live if q.get("last") == t and q["n"] >= 1 and q.get("fresh_n", 0) >= 0]); self.stats["frame_ms"].append(1000 * (time.time() - t0)); self.stats["frames"] += 1; return evs
    def _resolve(self, tr, t):
        rgb, b = tr["best"]; tr["done"] = True; im = rgb.copy(); cv2.rectangle(im, (b[0], b[1]), (b[2], b[3]), (255, 0, 0), 4); z = cv2.resize(crop(rgb, b, 0.35), (480, 480)); im = cv2.resize(im, (640, 480))
        t0 = time.time(); r = self.llm.ask_json("你是现场巡检员。只输出 JSON。", P_NAME, [np.hstack([im, z])], max_tokens=80, width=1120, tag="起名") or {}; self.stats["llm_s"].append(time.time() - t0)
        if not isinstance(r, dict) or not r.get("thing") or not r.get("name"): tr["ignored"] = (r.get("name") if isinstance(r, dict) else None); return []
        sure = r.get("sure", 0.8) if isinstance(r.get("sure"), (int, float)) else 0.8; f = self.feats([crop(rgb, b)])[0]; thumb = cv2.resize(crop(rgb, b, 0.25), (200, 200))
        d = {"name": str(r["name"]), "xyz": tr["xyz"], "size": tr["size"], "sigma": 0.25, "feat": f, "sure": float(sure), "close": True}; evs = []
        mine = {q["eid"] for q in self.tracks if q["eid"]}                                              # 我自己已经对上号的那些,不再让别的块并进去
        near = sorted(((float(np.hypot(e.xyz[0] - d["xyz"][0], e.xyz[1] - d["xyz"][1])), e) for e in self.mem.present() if e.id not in mine), key=lambda x: x[0])
        near = [(dd, e) for dd, e in near if dd < (1.0 if self.source not in e.sources else 0.45)]
        hit = None
        if near: hit = (near[0][1], False); self.mem._update(near[0][1], d, self.source, t)
        if hit is not None:                                                                             # 记忆里这个位置已经有东西(别的设备记的):近处看过了,名字和把握更新
            e = hit[0]; old = getattr(e, "_name0", e.name) if False else None; tr["eid"] = e.id; e.thumb, e.thumb_px = thumb, 10 ** 6
            evs.append(self.mem.event(t, "核实", e, self.source, f"{self.source}走近看过:{e.name},在{'·'.join(self.mem.where(e.xyz))},可信度 {e.conf:.2f}")); return evs
        for e in sorted([x for x in self.mem.E.values() if x.state == "不见了" and hasattr(x, "thumb")], key=lambda x: -max(name_sim(d["name"], n) for n in x.names))[:3]:
            s = self.llm.ask_json("只输出 JSON。", P_SAME.replace("{a}", e.name).replace("{b}", d["name"]), [np.hstack([e.thumb, np.full((200, 16, 3), 255, np.uint8), thumb])], max_tokens=40, width=420, tag="是否同一样") or {}
            if isinstance(s, dict) and s.get("same"): tr["eid"] = e.id; evs.append(self.mem.moved(e, tr["xyz"], t, self.source)); e.thumb = thumb; return evs
        e, _ = self.mem.observe([d], self.source, t, gate=0.01)[0]; tr["eid"] = e.id; e.thumb, e.thumb_px = thumb, 10 ** 6
        evs.append(self.mem.event(t, "新增" if self.established else "登记", e, self.source, (f"新出现{e.name}" if self.established else f"{self.source}看到{e.name}") + f",在{'·'.join(self.mem.where(e.xyz))}"))
        self.mem.dedupe(t, dist=0.8, sim=0.6)                                                          # 镂空的东西(推车、架子)会被攒成两三片:名字几乎一样又挨着的并成一条
        for q in self.tracks:
            if q["eid"] and self.mem.E[q["eid"]].state == "已合并": q["eid"] = getattr(self.mem.E[q["eid"]], "into", q["eid"])
        return evs
    def _check_gone(self, depth, cam, t, seen):
        """记住的东西按位置应该在画面里、又离得不远:看那个方向的距离是不是「穿过去了」(原处空了)。连着几帧都空,才报不见了。"""
        evs = []; H, W = depth.shape; f = cam.K[0, 0]
        for e in self.mem.present():
            h = max(0.25, e.size[1]); uv, z = cam.project(np.array([[e.xyz[0], e.xyz[1], 0.05], [e.xyz[0], e.xyz[1], h]])); zc = float(z.mean())
            if not (1.2 < zc < 4.5): continue
            near_fresh = [k for k, g in self.G.items() if g[1] == self.nf and abs((k[0] + .5) * self.CELL - e.xyz[0]) < 0.35 and abs((k[1] + .5) * self.CELL - e.xyz[1]) < 0.35]
            if len(near_fresh) >= 2: self.miss[e.id] = 0; continue                                          # 这一帧在它原处确实又看到了东西
            r = int(f * 0.45 / zc); u = int(uv[:, 0].mean()); v0, v1 = int(min(uv[:, 1])), int(max(uv[:, 1]))
            if u - r < 8 or u + r > W - 8 or v0 < 8 or v1 > H - 8: continue
            win = depth[v0:v1, u - r:u + r]; ok = np.isfinite(win) & (win > 0.2)
            if ok.mean() < 0.3: continue
            if (np.abs(win[ok] - zc) < 0.6).mean() < 0.04 and (win[ok] > zc + 0.6).mean() > 0.5:
                self.miss[e.id] = self.miss.get(e.id, 0) + 1
                if self.miss[e.id] >= 3:
                    ev = self.mem.gone(e, t, self.source)
                    if ev: evs.append(ev)
                    r_ = max(0.5, e.size[0] / 2 + 0.25)
                    for k in [k for k in self.G if abs((k[0] + .5) * self.CELL - e.xyz[0]) < r_ and abs((k[1] + .5) * self.CELL - e.xyz[1]) < r_]: del self.G[k]
                    self.tracks = [tr for tr in self.tracks if tr["eid"] != e.id]
            else: self.miss[e.id] = 0
        return evs
