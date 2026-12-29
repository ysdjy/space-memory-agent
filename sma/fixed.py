# -*- coding: utf-8 -*-
"""固定相机这一路:相机装好后位置、朝向已知(云台的每个预置朝向各算一个「视角」)。
第一次看:请大模型把画面里的东西框出来、起名字 → 用「东西站在地面上」这一条算出它在场地里的位置。
之后每 1–3 秒:只比画面哪里变了(毫秒级);变了且稳定两拍,才把那一小块的前后对比交给大模型判断是新增、消失还是被挡住。"""
import math
import cv2, numpy as np
from .features import crop
from .memory import name_sim, cos
P_FIND = ("这是一张工业现场的监控画面。找出画面里放在地面上的、可以被人搬动或推走的物品(设备、工具、容器、推车、箱子、桶、警示牌等)。{vocab}"
          "不要列:墙、门、屏幕、展板、固定的展台和柜台、灯、地毯、机器人展品。每样东西单独一项,不要把挨着的几样合成一项。"
          "输出 JSON 数组,每项 {\"name\": 简短中文名称(可带颜色), \"box\": [x1, y1, x2, y2], \"sure\": 0~1 你对名称的把握}。box 用 0~1000 的千分比坐标,要贴紧物体、框到它接触地面的底边。只输出 JSON。")
P_DIFF = ("下面这张拼图每一行是监控画面里同一块地方:左边是「之前」,右边是「现在」,行首有编号,两边在同一位置画了红框。只看红框里面,逐行判断。"
          "输出 JSON 数组,每项 {\"n\": 编号, \"change\": \"新增\" | \"消失\" | \"遮挡\" | \"没变\", \"name\": 红框里新增或消失的那样东西的简短中文名称(可带颜色), \"sure\": 0~1}。"
          "「新增」= 红框里现在多了一样放在地上的东西;「消失」= 红框里之前的那样东西现在没了(露出了地面或背景);「遮挡」= 有人或机器临时挡在红框前面;「没变」= 红框里的东西还在原处(旁边别的东西变了不算)。只输出 JSON。{hint}")
P_SAME = ("一样东西刚从原处不见了(左图,当时记作「{a}」),差不多同时别处新出现了一样东西(右图,记作「{b}」),两者大小相近。两张图的拍摄角度、远近、清晰度可以很不一样,名称也可能叫法不同。"
          "右图有没有可能就是左图那样东西被挪了位置?只有明显是两种不同的东西(颜色或形状明显不同)才答 false。只输出 JSON:{\"same\": true 或 false}")
def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]); i = max(0, x2 - x1) * max(0, y2 - y1); return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)
def inside(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]); return max(0, x2 - x1) * max(0, y2 - y1) / ((a[2] - a[0]) * (a[3] - a[1]) + 1e-9)
class View:
    def __init__(self, vid, cam_id, cam):
        self.id, self.cam_id, self.cam = vid, cam_id, cam; self.ref = None; self.refg = None; self.ents = {}; self.rev = {}; self.pend = []; self.n_tick = 0
class FixedWatcher:
    def __init__(self, mem, llm, feats, devices=None, max_range=14.0):
        self.mem, self.llm, self.feats, self.devices, self.max_range = mem, llm, feats, devices or (lambda t: []), max_range; self.views = {}; self.stats = {"tick_ms": [], "llm_s": [], "llm_n": 0}; v = mem.site.get("vocab"); self.vocab = ("现场常见的物品有:" + "、".join(v) + "。是其中某一样就用这个叫法(前面可以加颜色),都不是就按你看到的起名。") if v else ""
    def add_view(self, vid, cam_id, cam): self.views[vid] = View(vid, cam_id, cam)
    # ---- 像素框 → 场地里的位置和大小 ----
    def locate(self, cam, box):
        x1, y1, x2, y2 = box
        if y2 >= cam.h - 14: return None                         # 底边出画:脚在哪看不到,位置算不准
        g = cam.ground((x1 + x2) / 2, y2)
        if g is None: return None
        v = g[:2] - cam.p[:2]; dh = float(np.linalg.norm(v)); rng = float(np.linalg.norm(g - cam.p))
        if dh > self.max_range: return None
        w = (x2 - x1) * rng / cam.f; top = cam.ray((x1 + x2) / 2, y1); th = math.hypot(top[0], top[1]); dep = min(w, 1.2) * 0.4
        h = float(np.clip(cam.p[2] + top[2] / max(th, 1e-6) * (dh + dep), 0.1, 2.4)); c = g[:2] + v / max(dh, 1e-6) * dep
        cut = x1 <= 2 or x2 >= cam.w - 3
        return {"xyz": [float(c[0]), float(c[1]), h / 2], "size": [float(w), h], "sigma": (0.10 + 0.045 * dh) * (2.0 if cut else 1.0), "dist": dh, "px": float(y2 - y1)}
    def _dev(self, v, t):
        """自己人(机器狗等)此刻在这个画面里占的框(放大一圈):它们造成的变化不算数,也不让它们进参考画面。"""
        out = []
        for p in self.devices(t):
            uv, z = v.cam.project(np.array([[p[0] + a, p[1] + b, c] for a in (-0.8, 0.8) for b in (-0.8, 0.8) for c in (0.0, 0.9)]))
            b = [int(uv[:, 0].min()) - 12, int(uv[:, 1].min()) - 12, int(uv[:, 0].max()) + 12, int(uv[:, 1].max()) + 12]
            if z.min() > 0.3 and b[2] > 0 and b[0] < v.cam.w and b[3] > 0 and b[1] < v.cam.h: out.append(b)          # 只算真的出现在这个画面里的
        return out
    def _keep_ref(self, v, ref, refg, boxes):
        for b in boxes:
            x1, y1, x2, y2 = max(0, b[0]), max(0, b[1]), min(ref.shape[1], b[2]), min(ref.shape[0], b[3])
            if x2 > x1 and y2 > y1: ref[y1:y2, x1:x2] = v.ref[y1:y2, x1:x2]; refg[y1:y2, x1:x2] = v.refg[y1:y2, x1:x2]
        return ref, refg
    def _gray(self, rgb): return cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (7, 7), 0).astype(np.int16)
    def _det(self, v, rgb, name, box, sure):
        loc = self.locate(v.cam, box)
        if loc is None or (box[2] - box[0]) < 6 or (box[3] - box[1]) < 8: return None
        f = self.feats([crop(rgb, box)])[0]; s = float(sure) * min(1.0, 0.35 + loc["px"] / 90.0)
        return {"name": name, "feat": f, "sure": s, "box": [int(b) for b in box], "_crop": crop(rgb, box, 0.25), **loc}
    # ---- 第一次看这个视角:让大模型盘点 ----
    def inventory(self, vid, rgb, t):
        v = self.views[vid]; dets = self._parse(v, rgb, self.look(vid, rgb), t)
        out = self.mem.observe(dets, v.cam_id, t); evs = []
        for d, (e, new) in zip(dets, out):
            v.ents[e.id] = {"box": d["box"], "feat": d["feat"], "strike": 0}; v.rev[e.id] = e.rev; self._thumb(e, rgb, d)
            if new: evs.append(self.mem.event(t, "登记", e, v.id, f"{v.id} 看到{e.name},在{'·'.join(self.mem.where(e.xyz))}"))
        self.mem.dedupe(t)
        for w in self.views.values():                               # 被并掉的那条,它在各视角里的框转给留下的那条
            for eid in [k for k in w.ents if self.mem.E[k].state == "已合并" and getattr(self.mem.E[k], "into", None)]: w.ents.setdefault(self.mem.E[eid].into, w.ents.pop(eid))
        v.ref = rgb.copy(); v.refg = self._gray(rgb); return evs
    def look(self, vid, rgb, tag="盘点"): return self.llm.ask_json("你是监控画面分析员。只输出 JSON。", P_FIND.replace("{vocab}", self.vocab), [rgb], max_tokens=1200, tag=f"{tag} {vid}") or []
    def stale(self, vid, t):
        """别的设备走近后纠正了某样东西的名字或位置:这个视角里它的框可能标错了对象,要重新对号。(画面里有自己人时先不做。)"""
        v = self.views[vid]; return v.ref is not None and any(self.mem.E[k].rev != v.rev.get(k, 0) for k in v.ents if self.mem.E[k].state == "在位")
    def reassign(self, vid, rgb, r, t):
        """重新盘点这个视角(r 是大模型刚看的结果),把框重新对到记忆里的东西上:名字像、位置近的优先。不新建、不改位置。"""
        v = self.views[vid]; dets = self._parse(v, rgb, r, t); live = self.mem.present(); pairs = []; new = {}
        for i, d in enumerate(dets):
            for e in live:
                dist = float(np.linalg.norm(np.array(d["xyz"][:2]) - e.xyz[:2])); g = max(1.2, 2.5 * d["sigma"])
                if dist < g: pairs.append((dist / g - 0.6 * max(name_sim(d["name"], n) for n in e.names), i, e.id))
        ud = set()
        for _, i, eid in sorted(pairs):
            if i in ud or eid in new: continue
            ud.add(i); new[eid] = {"box": dets[i]["box"], "feat": dets[i]["feat"], "strike": 0}
        for k, r_ in v.ents.items():                                # 这次没对上的:原来的框没被判给别人就留着
            if k not in new and not any(iou(r_["box"], q["box"]) > 0.4 or inside(q["box"], r_["box"]) > 0.7 for q in new.values()): new[k] = r_
        v.ents = new; v.rev = {k: self.mem.E[k].rev for k in new}; v.ref, v.refg = self._keep_ref(v, rgb.copy(), self._gray(rgb), self._dev(v, t)); v.pend = []          # 自己人所在的那块画面不更新
    def _parse(self, v, rgb, r, t):
        H, W = rgb.shape[:2]; dets = []
        for o in r:
            try: b = [float(x) for x in o["box"]]; box = [b[0] * W / 1000, b[1] * H / 1000, b[2] * W / 1000, b[3] * H / 1000]
            except Exception: continue
            d = self._det(v, rgb, str(o.get("name", "东西")), box, o.get("sure", 0.7) if isinstance(o.get("sure", 0.7), (int, float)) else 0.7)
            if d: dets.append(d)
        dets.sort(key=lambda d: -(d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])); keep = []
        for d in dets:                                          # 同一帧里重复框、或把一样东西的局部又报了一遍(如「灭火器」和「灭火器底座」):只留大的
            if not any(iou(d["box"], q["box"]) > 0.6 or (inside(d["box"], q["box"]) > 0.8 and name_sim(d["name"], q["name"]) >= 0.5) for q in keep): keep.append(d)
        dv = self._dev(v, t); return [d for d in keep if not any(inside(d["box"], q) > 0.5 for q in dv) and not self.mem.is_fixed(d["xyz"])]                  # 画面里的自己人(机器狗)、平面图里的固定设施不算现场物品
    def _thumb(self, e, rgb, d):
        if d["px"] >= getattr(e, "thumb_px", 0): e.thumb = cv2.resize(crop(rgb, d["box"], 0.25), (200, 200)); e.thumb_px = d["px"]
    # ---- 之后的每一拍 ----
    def tick(self, vid, rgb, t):
        import time; t0 = time.time(); v = self.views[vid]; v.n_tick += 1
        if v.ref is None: return self.inventory(vid, rgb, t)
        g = self._gray(rgb); m = (np.abs(g - v.refg) > 20).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); m = cv2.dilate(m, np.ones((9, 9), np.uint8))
        for eid in [k for k in v.ents if self.mem.E[k].state == "已合并"]:                               # 被别的来源并掉的那条:框转给留下的那条
            r = v.ents.pop(eid); v.ents.setdefault(self.mem.get(eid).id, r)
        dev = self._dev(v, t); v.dev = dev; near_dev = lambda b: any(b[0] < q[2] and q[0] < b[2] and b[1] < q[3] and q[1] < b[3] for q in dev)
        n, _, st, _ = cv2.connectedComponentsWithStats(m, 8); regs = [[int(x), int(y), int(x + w), int(y + h)] for x, y, w, h, a in st[1:] if a >= 150 and w >= 8 and h >= 8]
        regs = [b for b in regs if not near_dev(b)]; changed = []
        for eid, r in v.ents.items():
            e = self.mem.E[eid]; b = r["box"]
            if e.state != "在位": continue
            if near_dev(b): r["strike"] = 0; continue
            r["strike"] = r["strike"] + 1 if m[b[1]:b[3], b[0]:b[2]].mean() > 0.4 else 0
            if r["strike"] >= 2: changed.append(eid)
        live = [r["box"] for eid, r in v.ents.items() if self.mem.E[eid].state == "在位"]
        cands = [b for b in regs if max((inside(b, q) for q in live), default=0) < 0.5]; stable = [b for b in cands if any(iou(b, p) > 0.5 for p in v.pend)]; v.pend = cands
        evs = []
        if stable or changed: evs = self._explain(v, rgb, g, t, stable[:5], changed[:5])
        elif not cands and not any(r["strike"] for r in v.ents.values()): v.ref, v.refg = self._keep_ref(v, rgb.copy(), g, dev)                 # 一切如常:把参考画面跟上,吸收慢慢变的光线
        self.stats["tick_ms"].append(1000 * (time.time() - t0)); return evs
    def _explain(self, v, rgb, g, t, stable, changed):
        import time
        items = [("new", b) for b in stable] + [("ent", eid) for eid in changed]; rows = []; hint = []
        for k, (kind, x) in enumerate(items):
            b = x if kind == "new" else v.ents[x]["box"]; w, h = b[2] - b[0], b[3] - b[1]; px = max(40, int(0.7 * w)); py = max(40, int(0.7 * h)); a = [max(0, b[0] - px), max(0, b[1] - py), min(rgb.shape[1], b[2] + px), min(rgb.shape[0], b[3] + py)]
            pair = [cv2.resize(cv2.rectangle(im[a[1]:a[3], a[0]:a[2]].copy(), (b[0] - a[0], b[1] - a[1]), (b[2] - a[0], b[3] - a[1]), (255, 0, 0), max(1, (a[3] - a[1]) // 110)), (int(220 * (a[2] - a[0]) / (a[3] - a[1])), 220)) for im in (v.ref, rgb)]; pair = [p[:, :420] for p in pair]; row = np.full((236, 60 + 420 * 2 + 20, 3), 255, np.uint8)
            row[8:228, 60:60 + pair[0].shape[1]] = pair[0]; row[8:228, 500:500 + pair[1].shape[1]] = pair[1]; cv2.putText(row, str(k + 1), (12, 130), 0, 1.4, (200, 0, 0), 3); rows.append(row)
            if kind == "ent": hint.append(f"第 {k + 1} 行红框里之前记录的是「{self.mem.E[x].name}」,请判断它现在还在不在红框里。")
        t0 = time.time(); r = self.llm.ask_json("你是监控画面分析员。只输出 JSON。", P_DIFF.replace("{hint}", "".join(hint)), [np.vstack(rows)], max_tokens=600, width=920, tag=f"变化 {v.id}") or []
        self.stats["llm_s"].append(time.time() - t0); self.stats["llm_n"] += 1; ans = {int(o.get("n", 0)) - 1: o for o in r if isinstance(o, dict)}; evs = []; keep_old = []; lost = []
        for k, (kind, x) in enumerate(items):                                                        # 先处理消失的,后面新增的才好对上「是不是被挪过来的」
            ch = ans.get(k, {}).get("change", "没变")
            if kind == "ent":
                e = self.mem.E[x]
                if ch == "消失": lost.append(e); v.ents[x]["strike"] = 0
                elif ch == "遮挡": v.ents[x]["strike"] = 1; keep_old.append(v.ents[x]["box"])
                else: v.ents[x]["strike"] = 0; v.ents[x]["feat"] = self.feats([crop(rgb, v.ents[x]["box"])])[0]
            elif ch == "遮挡": keep_old.append(x)
            elif ch == "消失":                                                                            # 这个视角没登记过它(太远,定不了位),但红框里明明少了一样别处记过的东西
                nm = str(ans.get(k, {}).get("name") or ""); uv_ok = lambda e: (lambda uv, z: z[0] > 0.3 and x[0] - 30 <= uv[0][0] <= x[2] + 30 and x[1] - 40 <= uv[0][1] <= x[3] + 40)(*v.cam.project(np.array([e.xyz[0], e.xyz[1], e.size[1] / 2])))
                c = [e for e in self.mem.present() if e.id not in v.ents and e not in lost and max(name_sim(nm, n) for n in e.names) >= 0.6 and uv_ok(e)]
                if c: lost.append(min(c, key=lambda e: -max(name_sim(nm, n) for n in e.names)))
        for k, (kind, x) in enumerate(items):
            o = ans.get(k, {})
            if kind != "new" or o.get("change") != "新增": continue
            d = self._det(v, rgb, str(o.get("name") or "东西"), x, o.get("sure", 0.7) if isinstance(o.get("sure"), (int, float)) else 0.7)
            if d is None or self.mem.is_fixed(d["xyz"]): continue
            hit = self.mem.observe([d], v.cam_id, t, create=False)[0]                                 # 别的相机已经记过这个位置的这样东西:对上就行
            if hit is not None: v.ents[hit[0].id] = {"box": d["box"], "feat": d["feat"], "strike": 0}; self._thumb(hit[0], rgb, d); continue
            old = self._match_lost(d, lost + [e for e in self.mem.E.values() if e.state == "不见了" and t - getattr(e, "gone_t", t) < 600], v)
            if old is not None:
                if old in lost: lost.remove(old)
                evs.append(self.mem.moved(old, d["xyz"], t, v.id)); self._forget_boxes(old); old.feats[v.cam_id] = d["feat"]; v.ents[old.id] = {"box": d["box"], "feat": d["feat"], "strike": 0}; old.thumb_px = 0; self._thumb(old, rgb, d); continue
            e, new = self.mem.observe([d], v.cam_id, t)[0]; v.ents[e.id] = {"box": d["box"], "feat": d["feat"], "strike": 0}; self._thumb(e, rgb, d)
            if new: evs.append(self.mem.event(t, "新增", e, v.id, f"新出现{e.name},在{'·'.join(self.mem.where(e.xyz))}"))
        for e in lost:
            new = [n for n in self.mem.E.values() if n.state == "在位" and n is not e and t - n.first < 600 and any(ev["kind"] == "新增" and ev["id"] == n.id for ev in self.mem.events) and self._alike(n.size, e.size)]
            new = [n for n in sorted(new, key=lambda n: -name_sim(n.name, e.name))[:3] if self._same(e.thumb, n.thumb, e.name, n.name)]              # 名字可能叫得不一样(纸箱 / 棕色包裹):请大模型看两张小图定
            if new:                                                                                   # 别的相机先看到它出现在新地方了:合成一条「挪动」
                n = new[0]; self._forget_boxes(e); evs.append(self.mem.merge_move(e, n, t, v.id))
                for w in self.views.values():
                    if n.id in w.ents: w.ents[e.id] = w.ents.pop(n.id)
            else:
                ev = self.mem.gone(e, t, v.id)
                if ev: evs.append(ev)
        ref = rgb.copy(); refg = g.copy()
        v.ref, v.refg = self._keep_ref(v, ref, refg, keep_old + getattr(v, "dev", [])); v.pend = []; return evs
    def overlay(self, vid):
        """这个视角里现在认得的东西:[(名称, 框)],给界面画框用。"""
        v = self.views[vid]; return [{"id": k, "name": self.mem.E[k].name, "box": r["box"]} for k, r in v.ents.items() if self.mem.E[k].state == "在位"]
    def _forget_boxes(self, e):
        """东西挪走了:各个视角里它原来的框作废。"""
        for w in self.views.values(): w.ents.pop(e.id, None)
    def _match_lost(self, d, lost, v):
        bs = 0.0; cand = []
        for e in lost:
            s = max(name_sim(d["name"], n) for n in e.names); f = cos(d["feat"], v.ents.get(e.id, {}).get("feat")) if e.id in v.ents else cos(d["feat"], e.feats.get(v.cam_id)); sc = max(s, f if f > 0.7 else 0)
            if sc >= bs and self._alike(d["size"], e.size) and hasattr(e, "thumb"): cand.append((sc, e))
        for sc, e in sorted(cand, key=lambda x: -x[0])[:3]:
            if self._same(e.thumb, cv2.resize(d["_crop"], (200, 200)), e.name, d["name"]): return e
        return None
    def _alike(self, a, b): return 0.4 < (a[0] + 0.05) / (b[0] + 0.05) < 2.5 and 0.4 < (a[1] + 0.05) / (b[1] + 0.05) < 2.5
    def _same(self, a, b, na="", nb=""):
        """请大模型看两张小图:是不是同一样东西。"""
        r = self.llm.ask_json("只输出 JSON。", P_SAME.replace("{a}", na).replace("{b}", nb), [np.hstack([a, np.full((200, 16, 3), 255, np.uint8), b])], max_tokens=40, width=420, tag="是否同一样") or {}; self.stats["llm_n"] += 1
        return bool(r.get("same")) if isinstance(r, dict) else False
