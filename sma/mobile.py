# -*- coding: utf-8 -*-
"""移动设备这一路(机器狗、头盔、记录仪……):设备带着相机走,每帧有画面、每个像素的距离(雷达或深度相机)、设备自己估的位置。
不停下来:边走边把画面里「立在地面上的一块块东西」按空间形状圈出来,同一块连着几帧都在同一个地方,才请大模型看一眼起名字,记进记忆。
已经记住的东西不再问大模型:只核对它还在不在原处。"""
import math, time
import cv2, numpy as np
from .features import crop
from .memory import name_sim
P_NAME = ("这是工业现场巡检时拍到的画面。左边整张画面里用红框标出了一样立在地面上的东西,右边是它的放大图(有几张就是从几个不同角度看到的同一样东西)。它是什么?按这样东西本身是什么来起名,不要按它身上贴的标志或文字起名(比如贴着警告标志的灰色铁箱是箱子,不是警示牌)。{vocab}"
          "输出 JSON:{\"name\": 简短中文名称(可带颜色), \"thing\": true 或 false, \"sure\": 0~1 你对名称的把握}。"
          "thing=true 表示它是可以被人搬动或推走的物品(设备、工具、容器、推车、箱子、桶、警示牌等);墙、柱子、门、屏幕、展板、固定的展台柜台、机器人展品、地面的一部分算 false。只输出 JSON。")
P_SAME = ("一样东西刚从原处不见了(左图,当时记作「{a}」),差不多同时别处新出现了一样东西(右图,记作「{b}」),两者大小相近。两张图的拍摄角度、远近、清晰度可以很不一样,名称也可能叫法不同。"
          "右图有没有可能就是左图那样东西被挪了位置?只有明显是两种不同的东西(颜色或形状明显不同)才答 false。只输出 JSON:{\"same\": true 或 false}")
P_THERE = ("左图是巡检时拍到的画面,红框圈出了一个位置;记录里这个位置原来放着一样「{a}」(右图是当时拍的它)。现在左图红框里,这样东西还在吗?"
           "红框里只有空地面、墙或别的固定背景 = 不在。只输出 JSON:{\"there\": true 或 false}")
class MobileWatcher:
    def __init__(self, mem, llm, feats, source="狗", established=False, dmax=5.5):
        from perception_kit.proposals import GeoProposals
        self.mem, self.llm, self.feats, self.source, self.established = mem, llm, feats, source, established
        self.prop = GeoProposals(flat=False, zmin=0.03, gap0=0.045, band=0.03, dmax=dmax); self.tracks = []; self.miss = {}; self.G = {}; self.nf = 0; self.CELL = 0.1; self.floor = {}; self.overlay = []; mem.distinct.add(source); self.susp = {}; self.asked = {}; v = mem.site.get("vocab"); self.vocab = ("现场常见的物品有:" + "、".join(v) + "。是其中某一样就用这个叫法(前面可以加颜色),都不是就按你看到的起名。") if v else ""; self.stats = {"frame_ms": [], "llm_s": [], "frames": 0}
    def frame(self, rgb, depth, cam, t):
        """rgb [H,W,3]、depth [H,W](米,没有的地方 0 或 inf)、cam(perception_kit.Camera,场地坐标系)。返回这一帧产生的事件。
        远处的雷达点稀,一帧里一样东西常被圈成几小块、而且只看得到朝着狗的那一面。所以不按单帧的块认:
        把每帧「立在地面上的块」的空间点攒进一张 10 cm 的地面格子图,几帧下来连成一片的格子才算一样东西,位置和大小取整片的外接框。"""
        from perception_kit.geometry import lift
        t0 = time.time(); boxes, _, masks = self.prop(rgb, depth, cam); H, W = depth.shape; c0 = cam.center; C = self.CELL; self.nf += 1; self.overlay = []
        P = self._points(depth, cam); fl = P[(P[:, 2] < 0.07) & (P[:, 2] > -0.15) & (np.hypot(P[:, 0] - c0[0], P[:, 1] - c0[1]) < 5.0)]                     # 看到了哪些地面是空的(第一次看到的时刻)
        for k in set(map(tuple, np.floor(fl[:, :2] / 0.25).astype(int))): self.floor.setdefault(k, t)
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
                if g is None: self.G[(a, b_)] = [float(z), self.nf, 1, t]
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
                tr = {"xyz": c, "size": size, "n": 0, "best": None, "best_px": 0, "eid": None, "done": False, "from": [], "t0": t, "views": {}}; self.tracks.append(tr)
            tr["xyz"], tr["size"], tr["stamp"], tr["box3"], tr["cells"] = c, size, self.nf, (x0, y0, x1, y1, h), gs; live.append(tr)
            if not fresh: continue
            tr["n"] += 1; tr["last"] = t; tr["from"].append([float(c0[0]), float(c0[1])])
            P = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (0.0, h)]); uv, z = cam.project(P); dist = float(np.hypot(c[0] - c0[0], c[1] - c0[1]))
            if z.min() > 0.6 and 1.2 < dist < 5.2:
                b = [float(uv[:, 0].min()), float(uv[:, 1].min()), float(uv[:, 0].max()), float(uv[:, 1].max())]
                if b[0] > 6 and b[1] > 6 and b[2] < W - 6 and b[3] < H - 6:
                    px = (b[2] - b[0]) * (b[3] - b[1]); bi = [int(v) for v in b]; self.overlay.append({"box": bi, "tr": tr})
                    if px > tr["best_px"]: tr["best"] = (rgb.copy(), bi); tr["best_px"] = px; tr["best_cam"] = cam
                    k = int(math.degrees(math.atan2(c0[1] - c[1], c0[0] - c[0])) // 40)                      # 从哪个方向看的:每个方向留一张最大的
                    if px > tr["views"].get(k, (0,))[0]: tr["views"][k] = (px, crop(rgb, bi, 0.3))
            if tr["eid"]:                                                                              # 记住了的:只更新位置和「刚看到过」
                e = self.mem.E[tr["eid"]]
                if e.state == "在位": self._union(e, t); self.miss[e.id] = 0
        self.tracks = [tr for tr in self.tracks if tr.get("stamp") == self.nf or tr["done"]]
        for tr in live:
            spread = np.ptp(np.array(tr["from"]), 0).max() if tr["from"] else 0
            if not tr["done"] and tr["n"] >= 3 and tr["best"] is not None and spread > 0.4 and (tr["n"] >= 6 or spread > 1.0 or t - tr.get("last", t) > 1.5): evs += self._resolve(tr, t)        # 从几个不同位置都看到它在同一处,才去问名字
        evs += self._check_gone(P, cam, t, W, rgb); self.stats["frame_ms"].append(1000 * (time.time() - t0)); self.stats["frames"] += 1; return evs
    def _resolve(self, tr, t):
        rgb, b = tr["best"]; tr["done"] = True; im = rgb.copy()
        if self.mem.is_fixed(tr["xyz"]): tr["ignored"] = "平面图里的固定设施"; return []
        cv2.rectangle(im, (b[0], b[1]), (b[2], b[3]), (255, 0, 0), 4); im = cv2.resize(im, (640, 480))
        zs = [cv2.resize(c_, (360, 480)) for _, c_ in sorted(tr["views"].values(), key=lambda x: -x[0])[:3]] or [cv2.resize(crop(rgb, b, 0.3), (360, 480))]; gap = np.full((480, 10, 3), 255, np.uint8); tr["n_views"] = len(zs)
        t0 = time.time(); r = self.llm.ask_json("你是现场巡检员。只输出 JSON。", P_NAME.replace("{vocab}", self.vocab), [np.hstack([im] + [x for z in zs for x in (gap, z)])], max_tokens=80, width=1400, tag="起名") or {}; self.stats["llm_s"].append(time.time() - t0)
        if not isinstance(r, dict) or not r.get("thing") or not r.get("name"): tr["ignored"] = (r.get("name") if isinstance(r, dict) else None); return []
        sure = r.get("sure", 0.8) if isinstance(r.get("sure"), (int, float)) else 0.8; f = self.feats([crop(rgb, b)])[0]; thumb = cv2.resize(crop(rgb, b, 0.25), (200, 200))
        d = {"name": str(r["name"]), "xyz": tr["xyz"], "size": tr["size"], "sigma": 0.25, "feat": f, "sure": float(sure), "close": True}; evs = []
        mine = {q["eid"] for q in self.tracks if q["eid"]}                                              # 我自己已经对上号的那些,不再让别的块并进去
        near = sorted(((float(np.hypot(e.xyz[0] - d["xyz"][0], e.xyz[1] - d["xyz"][1])), e) for e in self.mem.present() if e.id not in mine), key=lambda x: x[0])
        near = [(dd / g - 0.6 * max(name_sim(d["name"], n) for n in e.names), e) for dd, e in near for g in [0.7 if self.source not in e.sources else 0.45] if dd < g]; near.sort(key=lambda x: x[0])      # 挨着的几样东西:优先对上名字像的那一条
        gap = lambda p, q: max(0.0, max(p[0], q[0]) - min(p[2], q[2]), max(p[1], q[1]) - min(p[3], q[3]))
        for q in sorted([q for q in self.tracks if q is not tr and q["eid"] and self.mem.E[q["eid"]].state == "在位" and (gap(q["box3"], tr["box3"]) < 0.75 if d["name"] == self.mem.E[q["eid"]].name else gap(q["box3"], tr["box3"]) < 0.3)], key=lambda q: gap(q["box3"], tr["box3"]))[:1]:
            e = self.mem.E[q["eid"]]; cam = tr["best_cam"]; im2 = rgb.copy(); cv2.rectangle(im2, (b[0], b[1]), (b[2], b[3]), (255, 0, 0), 4); X0, Y0, X1, Y1, Hh = q["box3"]
            uv, z = cam.project(np.array([[x, y, zz] for x in (X0, X1) for y in (Y0, Y1) for zz in (0.0, Hh)]))
            if z.min() < 0.4: continue
            cv2.rectangle(im2, (int(uv[:, 0].min()), int(uv[:, 1].min())), (int(uv[:, 0].max()), int(uv[:, 1].max())), (0, 80, 255), 4)
            one = self.llm.ask_json("只输出 JSON。", f"画面里红框和蓝框各圈了一块(红框那块被认成「{d['name']}」,蓝框那块被认成「{e.name}」)。它们是同一样东西的两个部分(比如同一辆推车的两头、同一个架子的两条腿),还是两样分开摆放的东西?拿不准就答 false。只输出 JSON:{{\"one\": true 或 false}}", [im2], max_tokens=30, width=960, tag="是否同一件") or {}
            if isinstance(one, dict) and one.get("one"): tr["eid"] = e.id; self._union(e, t); return evs
        hit = None
        if near: hit = (near[0][1], False); self.mem._update(near[0][1], d, self.source, t)
        if hit is not None:                                                                             # 记忆里这个位置已经有东西(别的设备记的):近处看过了,名字和把握更新
            e = hit[0]; old = getattr(e, "_name0", e.name) if False else None; tr["eid"] = e.id; e.thumb, e.thumb_px = thumb, 10 ** 6
            evs.append(self.mem.event(t, "核实", e, self.source, f"{self.source}走近看过:{e.name},在{'·'.join(self.mem.where(e.xyz))},可信度 {e.conf:.2f}")); return evs
        for e in sorted([x for x in self.mem.E.values() if x.state == "不见了" and hasattr(x, "thumb")], key=lambda x: -max(name_sim(d["name"], n) for n in x.names))[:3]:
            s = self.llm.ask_json("只输出 JSON。", P_SAME.replace("{a}", e.name).replace("{b}", d["name"]), [np.hstack([e.thumb, np.full((200, 16, 3), 255, np.uint8), thumb])], max_tokens=40, width=420, tag="是否同一样") or {}
            if isinstance(s, dict) and s.get("same"): tr["eid"] = e.id; evs.append(self.mem.moved(e, tr["xyz"], t, self.source)); e.thumb = thumb; return evs
        e, _ = self.mem.observe([d], self.source, t, gate=0.01)[0]; tr["eid"] = e.id; e.thumb, e.thumb_px = thumb, 10 ** 6
        x0, y0, x1, y1, _ = tr["box3"]; t_first = min(self.G[k][3] for k in tr["cells"] if k in self.G) if any(k in self.G for k in tr["cells"]) else t
        ring = [(a, b_) for a in range(int(math.floor((x0 - 0.25) / 0.25)), int(math.floor((x1 + 0.25) / 0.25)) + 1) for b_ in range(int(math.floor((y0 - 0.25) / 0.25)), int(math.floor((y1 + 0.25) / 0.25)) + 1)]
        was_empty = sum(1 for k in ring if self.floor.get(k, 1e18) < t_first - 8.0) >= 0.5 * len(ring)                   # 这一块早先亲眼看过、当时地上没有东西 → 它是后来才出现的;否则只是第一次看到
        evs.append(self.mem.event(t, "新增" if was_empty else "登记", e, self.source, (f"新出现{e.name}" if was_empty else f"{self.source}看到{e.name}") + f",在{'·'.join(self.mem.where(e.xyz))}"))
        self.mem.dedupe(t, dist=0.8, sim=0.85)                                                          # 镂空的东西(推车、架子)会被攒成两三片:名字几乎一样又挨着的并成一条
        for q in self.tracks:
            if q["eid"] and self.mem.E[q["eid"]].state == "已合并": q["eid"] = getattr(self.mem.E[q["eid"]], "into", q["eid"])
        return evs
    def _union(self, e, t):
        """一样东西的位置和大小 = 认成它的那几片合起来的外接框(通常只有一片)。"""
        bs = np.array([q["box3"] for q in self.tracks if q["eid"] == e.id]); x0, y0, x1, y1, h = bs[:, 0].min(), bs[:, 1].min(), bs[:, 2].max(), bs[:, 3].max(), bs[:, 4].max()
        e.w = 0.0; self.mem._update(e, {"name": e.name, "xyz": [float((x0 + x1) / 2), float((y0 + y1) / 2), float(h / 2)], "size": [float(max(x1 - x0, y1 - y0)), float(h)], "sigma": 0.2, "sure": e.sure.get(self.source, 0.7)}, self.source, t)
    def _points(self, depth, cam, step=3):
        """这一帧每个像素(隔几个取一个)对应的场地坐标点。"""
        H, W = depth.shape; vs, us = np.mgrid[0:H:step, 0:W:step]; z = depth[::step, ::step]; ok = np.isfinite(z) & (z > 0.3) & (z < 7.0); u, v, z = us[ok], vs[ok], z[ok]; K = cam.K
        pc = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], 1); return (pc - cam.T_cw[:3, 3]) @ cam.T_cw[:3, :3]
    def _check_gone(self, P, cam, t, W, rgb=None):
        """我自己记过的东西,按位置现在应该就在眼前:它原来占的那块空间里还有没有东西?
        ① 雷达在那块空间里还打到东西 → 还在。② 视线穿过它原来的位置、看到了后面(连着两帧)→ 不见了。
        ③ 雷达说不清(东西矮、点稀):连着两帧那里都没打到东西,就请大模型看一眼画面定。"""
        evs = []; c0 = cam.center; rng = np.hypot(P[:, 0] - c0[0], P[:, 1] - c0[1]); ang = np.arctan2(P[:, 1] - c0[1], P[:, 0] - c0[0]); H = cam.shape[0]
        for e in self.mem.present():
            if self.source not in e.sources: continue
            d = float(np.hypot(e.xyz[0] - c0[0], e.xyz[1] - c0[1])); h = max(0.25, float(e.size[1])); hw = max(0.15, e.size[0] / 2)
            if not (1.0 < d < 4.5): continue
            uv, z = cam.project(np.array([[e.xyz[0] + a * hw, e.xyz[1] + b * hw, zz] for a in (-1, 1) for b in (-1, 1) for zz in (0.0, h)]))
            if z.min() < 0.5 or not (0.08 * W < uv[:, 0].mean() < 0.92 * W): continue
            r_out = e.size[0] / 2 + 0.3; dx = np.hypot(P[:, 0] - e.xyz[0], P[:, 1] - e.xyz[1]); occ = int(((dx < r_out) & (P[:, 2] > 0.1) & (P[:, 2] < h + 0.4)).sum()); dbg = any(abs(e.xyz[0] - q[0]) < 0.8 and abs(e.xyz[1] - q[1]) < 0.8 for q in getattr(self, "dbg", ()))
            if occ >= 3:                                                                                  # 它原来占的那块空间里有东西:还在
                if dbg: print(f"      dbg {t:.1f}s {e.name} d={d:.1f} occ={occ}", flush=True)
                self.miss[e.id] = 0; self.susp[e.id] = 0; continue
            # 穿过它原来位置(一根半径 r_in、高 h 的柱子)的那些视线,现在看到多远:比它远 = 看穿了(空了)
            r_in = max(0.1, 0.35 * e.size[0]); a0 = math.atan2(e.xyz[1] - c0[1], e.xyz[0] - c0[0]); zr = c0[2] + (P[:, 2] - c0[2]) * d / np.maximum(rng, 1e-3)
            hit = (np.abs((ang - a0 + np.pi) % (2 * np.pi) - np.pi) < math.asin(min(0.9, r_in / d))) & (zr > 0.08) & (zr < h); through = int((hit & (rng > d + r_in + 0.1)).sum())
            box = [float(uv[:, 0].min()), float(uv[:, 1].min()), float(uv[:, 0].max()), float(uv[:, 1].max())]; inview = box[0] > 4 and box[1] > 4 and box[2] < W - 4 and box[3] < H - 4
            if dbg: print(f"      dbg {t:.1f}s {e.name} d={d:.1f} occ={occ} rays={int(hit.sum())} through={through} inview={inview} miss={self.miss.get(e.id, 0)} susp={self.susp.get(e.id, 0)}", flush=True)
            gone = False
            if through >= 30 and through >= 0.7 * max(1, int(hit.sum())):
                self.miss[e.id] = self.miss.get(e.id, 0) + 1; gone = self.miss[e.id] >= 2
            elif occ == 0 and inview and 1.2 < d < 4.0 and rgb is not None:
                self.susp[e.id] = self.susp.get(e.id, 0) + 1
                if self.susp[e.id] >= 2 and t - self.asked.get(e.id, -1e9) > 20.0:
                    self.asked[e.id] = t; self.susp[e.id] = 0; b = [int(v) for v in box]; pad = 12; im = rgb.copy(); cv2.rectangle(im, (b[0] - pad, b[1] - pad), (b[2] + pad, b[3] + pad), (255, 0, 0), 3); im = cv2.resize(im, (640, 480))
                    th = cv2.resize(e.thumb, (480, 480)) if hasattr(e, "thumb") else np.full((480, 480, 3), 255, np.uint8)
                    r = self.llm.ask_json("你是现场巡检员。只输出 JSON。", P_THERE.replace("{a}", e.name), [np.hstack([im, np.full((480, 10, 3), 255, np.uint8), th])], max_tokens=40, width=1130, tag="还在不在") or {}
                    gone = isinstance(r, dict) and r.get("there") is False
                    if dbg: print(f"      dbg {t:.1f}s 请大模型看:{r}", flush=True)
            if not gone: continue
            new = [n for n in self.mem.present() if n is not e and t - n.first < 600 and hasattr(n, "thumb") and hasattr(e, "thumb") and any(x["kind"] == "新增" and x["id"] == n.id for x in self.mem.events) and 0.4 < (n.size[0] + .05) / (e.size[0] + .05) < 2.5 and 0.4 < (n.size[1] + .05) / (e.size[1] + .05) < 2.5]
            new = [n for n in sorted(new, key=lambda n: -name_sim(n.name, e.name))[:3] if (self.llm.ask_json("只输出 JSON。", P_SAME.replace("{a}", e.name).replace("{b}", n.name), [np.hstack([e.thumb, np.full((200, 16, 3), 255, np.uint8), n.thumb])], max_tokens=40, width=420, tag="是否同一样") or {}).get("same")][:1]
            for k in [k for k in self.G if abs((k[0] + .5) * self.CELL - e.xyz[0]) < r_out + 0.2 and abs((k[1] + .5) * self.CELL - e.xyz[1]) < r_out + 0.2]: del self.G[k]
            self.tracks = [tr for tr in self.tracks if tr["eid"] != e.id]; self.miss[e.id] = 0
            if new:                                                                                       # 刚才在别处看到新出现的那样东西,就是它:合成一条「挪动」
                evs.append(self.mem.merge_move(e, new[0], t, self.source))
                for q in self.tracks:
                    if q["eid"] == new[0].id: q["eid"] = e.id
            else:
                ev = self.mem.gone(e, t, self.source)
                if ev: evs.append(ev)
        return evs
