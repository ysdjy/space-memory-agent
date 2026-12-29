# -*- coding: utf-8 -*-
"""空间记忆:现场每样东西是什么、在哪、多大、现在什么状态,加上一本变化流水账。
谁看到的(固定相机、机器狗、头盔……)都往同一份里记;记忆本身不关心画面是怎么来的。"""
import json, math, time
from difflib import SequenceMatcher
import numpy as np
def name_sim(a, b):
    a, b = a or "", b or ""
    if not a or not b: return 0.0
    return max(SequenceMatcher(None, a, b).ratio(), 0.9 if (a in b or b in a) else 0.0)
def cos(a, b):
    if a is None or b is None: return 0.0
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
class Entity:
    def __init__(s, eid, name, xyz, size, t, source):
        s.id, s.name, s.names = eid, name, {name: 1}; s.xyz = np.array(xyz, float); s.size = list(size); s.w = 0.0
        s.state = "在位"; s.rev = 0; s.first = s.last = t; s.sources = {}; s.feats = {}; s.conf = 0.0; s.note = ""; s.kind = "物品"; s.sure = {}
    def dict(s, mem=None):
        d = {"id": s.id, "name": s.name, "also": [n for n in s.names if n != s.name][:3], "xyz": [round(float(v), 2) for v in s.xyz], "size": [round(float(v), 2) for v in s.size], "state": s.state, "conf": round(s.conf, 2),
             "seen_by": sorted(s.sources), "n_obs": int(sum(s.sources.values())), "first": round(s.first, 1), "last": round(s.last, 1)}
        if mem: d["area"], d["where"] = mem.where(s.xyz)
        return d
class SpatialMemory:
    def __init__(self, site):
        self.site = site; self.E = {}; self.events = []; self.n = 0; self.distinct = set(); self.plan = None                      # plan = (场地平面图里固定设施占的格子, x0, y0, 格子边长):墙、展台、固定展品
    # ---- 位置怎么说给人听 ----
    def where(self, xyz):
        x, y = float(xyz[0]), float(xyz[1])
        for a in self.site["areas"]:
            x0, y0, x1, y1 = a["rect"]
            if x0 <= x <= x1 and y0 <= y <= y1:
                d = {"西": x - x0, "东": x1 - x, "南": y - y0, "北": y1 - y}; near = sorted(d, key=d.get); txt = f"靠{near[0]}侧" if d[near[0]] < 0.3 * min(x1 - x0, y1 - y0) else "中间"
                lm = min(self.site.get("landmarks", []), key=lambda m: math.hypot(m["xy"][0] - x, m["xy"][1] - y), default=None)
                if lm and math.hypot(lm["xy"][0] - x, lm["xy"][1] - y) < 4.0: txt += f",{lm['name']}旁边约 {math.hypot(lm['xy'][0] - x, lm['xy'][1] - y):.0f} 米"
                return a["name"], txt
        return "场地外", ""
    def event(self, t, kind, e, source, text, **kw):
        ev = {"t": round(t, 1), "kind": kind, "id": e.id, "name": e.name, "source": source, "text": text, **kw}; self.events.append(ev); return ev
    # ---- 一帧里的若干观测 → 对上已有的,或新建 ----
    def observe(self, dets, source, t, gate=1.2, create=True):
        """dets: [{name, xyz, size, sigma, feat, sure}]。同一帧里的几个观测不会并到同一样东西上。返回 [(Entity, 是否新建)]。"""
        live = [e for e in self.E.values() if e.state != "已合并"]; pairs = []
        for i, d in enumerate(dets):
            for e in live:
                dist = float(np.linalg.norm(np.array(d["xyz"][:2]) - e.xyz[:2])); g = max(gate, 2.5 * d.get("sigma", 0.3)) if gate >= 0.3 else gate
                if dist < g: pairs.append((dist / g - 0.6 * name_sim(d["name"], e.name) - 0.3 * max((cos(d.get("feat"), f) for f in e.feats.values()), default=0), i, e.id))
        used_d, used_e, out = set(), set(), [None] * len(dets)
        for _, i, eid in sorted(pairs, key=lambda p: p[0]):
            if i in used_d or eid in used_e: continue
            used_d.add(i); used_e.add(eid); e = self.E[eid]; self._update(e, dets[i], source, t); out[i] = (e, False)
        for i, d in enumerate(dets):
            if out[i] is None and create:
                self.n += 1; e = Entity(f"E{self.n:03d}", d["name"], d["xyz"], d["size"], t, source); self.E[e.id] = e; self._update(e, d, source, t, first=True); out[i] = (e, True)
        return out
    def _update(self, e, d, source, t, first=False):
        w = 1.0 / max(d.get("sigma", 0.3), 0.05) ** 2
        if d.get("close"): e.close = True
        if (e.state == "在位" or first) and (d.get("close") or not getattr(e, "close", False)):          # 有设备走近看过的东西,位置不再被远处相机的估计带偏
            e.xyz = (e.xyz * e.w + np.array(d["xyz"], float) * w) / (e.w + w); e.size = [(a * e.w + b * w) / (e.w + w) for a, b in zip(e.size, d["size"])]; e.w = min(e.w + w, 400.0)
        e.names[d["name"]] = e.names.get(d["name"], 0) + d.get("sure", 0.7) * (3.0 if source.startswith("狗") or d.get("close") else 1.0); e.name = max(e.names, key=e.names.get)
        e.sources[source] = e.sources.get(source, 0) + 1; e.last = t; e.sure[source] = max(e.sure.get(source, 0), d.get("sure", 0.7))
        if d.get("feat") is not None: e.feats[source] = d["feat"]
        # 可信度:单个来源最高的把握 + 多个来源互相印证
        e.conf = min(1.0, max(e.sure.values()) * (0.75 + 0.25 * min(len(e.sources), 2) / 2 + 0.1 * (len(e.sources) > 2)))
    def dedupe(self, t, dist=0.6, sim=0.5):
        """不同相机把同一样东西记成了两条(名字相近、位置几乎重合):并成一条。"""
        es = self.present()
        for i, a in enumerate(es):
            for b in es[i + 1:]:
                if any(s in a.sources and s in b.sources for s in self.distinct): continue           # 同一台移动设备近处把它们看成了分开的两样:不并
                if a.state == b.state == "在位" and np.linalg.norm(a.xyz[:2] - b.xyz[:2]) < dist and name_sim(a.name, b.name) >= sim:
                    keep, drop = (a, b) if sum(a.sources.values()) >= sum(b.sources.values()) else (b, a)
                    for n, c in drop.names.items(): keep.names[n] = keep.names.get(n, 0) + c
                    for k, c in drop.sources.items(): keep.sources[k] = keep.sources.get(k, 0) + c
                    keep.sure.update({k: max(v, keep.sure.get(k, 0)) for k, v in drop.sure.items()}); keep.name = max(keep.names, key=keep.names.get); drop.state = "已合并"; drop.into = keep.id; keep.feats.update({k: v for k, v in drop.feats.items() if k not in keep.feats})
                    if getattr(drop, "thumb_px", 0) > getattr(keep, "thumb_px", 0): keep.thumb, keep.thumb_px = drop.thumb, drop.thumb_px
    def is_fixed(self, xyz, r=0.25, thr=0.15):
        """这个位置是不是落在平面图里的固定设施上(墙、展台、固定展品)。是的话它不算现场可挪动的物品,不记。"""
        if self.plan is None: return False
        g, x0, y0, c = self.plan; i0, i1 = int((xyz[1] - r - y0) / c), int((xyz[1] + r - y0) / c) + 1; j0, j1 = int((xyz[0] - r - x0) / c), int((xyz[0] + r - x0) / c) + 1
        if i0 < 0 or j0 < 0 or i1 > g.shape[0] or j1 > g.shape[1]: return True
        return float(g[i0:i1, j0:j1].mean()) >= thr
    def get(self, eid):
        e = self.E[eid]
        while e.state == "已合并" and getattr(e, "into", None) in self.E: e = self.E[e.into]
        return e
    def gone(self, e, t, source, why=""):
        if e.state != "不见了": e.state = "不见了"; e.gone_t = t; return self.event(t, "不见了", e, source, f"{e.name}不见了(原来在{'·'.join(self.where(e.xyz))})" + why)
    def moved(self, e, xyz, t, source):
        a = self.where(e.xyz); old = e.xyz.copy(); e.xyz = np.array(xyz, float); e.w = 4.0; e.state = "在位"; e.last = t; b = self.where(e.xyz)
        return self.event(t, "挪动了", e, source, f"{e.name}被挪动了:从{'·'.join(a)}到{'·'.join(b)}(约 {np.linalg.norm(old[:2] - e.xyz[:2]):.1f} 米)", frm=[round(float(v), 2) for v in old], to=[round(float(v), 2) for v in e.xyz])
    def merge_move(self, e, n, t, source):
        """e 从原处不见了,n 是差不多同时在别处新出现的同一样东西:合成一条「挪动」,n 并进 e。"""
        ev = self.moved(e, n.xyz, t, source); n.state = "已合并"; n.into = e.id; self.events[:] = [x for x in self.events if not (x["id"] == n.id and x["kind"] == "新增")]
        for k, c in n.sources.items(): e.sources[k] = e.sources.get(k, 0) + c
        e.size = list(n.size); e.feats.update(n.feats)
        if hasattr(n, "thumb"): e.thumb, e.thumb_px = n.thumb, getattr(n, "thumb_px", 0)
        return ev
    def present(self): return [e for e in self.E.values() if e.state == "在位"]
    def table(self): return [e.dict(self) for e in self.E.values() if e.state != "已合并"]
    def save(self, path): json.dump({"site": self.site, "entities": self.table(), "events": self.events}, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
