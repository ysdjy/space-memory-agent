# -*- coding: utf-8 -*-
"""三段演示(每段单独跑、单独一份记忆),同时把过程录下来给网页回放:
  1 = 只有固定监控相机      2 = 只有机器狗(移动相机)      3 = 两者共同维护一份记忆(智能体给狗派活)
用法:python sim/demo_run.py 1|2|3"""
import os, sys, json, time
os.environ["HALL_EXTRA_KEYS"] = "barrel2"
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from world import *
from site_hall import SITE
from record import Recorder
from sma.llm import LLM
from sma.features import Features
from sma.agent import SpaceAgent
from sma.mobile import MobileWatcher
from sma.fixed import FixedWatcher
STAGE = int(sys.argv[1]); OUT = R / f"out/demo/s{STAGE}"; A = Path("/var/tmp/brainary_dog/xx_percept/assets/hall"); occ = np.load(A / "occ.npy"); X0, Y0 = -12.2, -0.6
scenario.CN["barrel2"] = "铁桶"; AWAY = scenario.AWAY
fat = cv2.dilate(occ.astype(np.uint8), np.ones((17, 17), np.uint8)).astype(bool)                      # 离东西 40 cm 以内不站
def free(x, y): return 0 <= x <= 45.4 and 0 <= y <= 39 and not fat[int((y - Y0) / .05), int((x - X0) / .05)]
def los(a, b): return all(not occ[int((a[1] + (b[1] - a[1]) * k / 40 - Y0) / .05), int((a[0] + (b[0] - a[0]) * k / 40 - X0) / .05)] for k in range(1, 38))
RT = np.array([(8.5, 1.5)] + scenario.ROUTE)
def on_route(p):
    best = None
    for i in range(len(RT) - 1):
        a, b = RT[i], RT[i + 1]; t = float(np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0, 1)); q = a + t * (b - a); d = float(np.linalg.norm(q - p))
        if best is None or d < best[0]: best = (d, i, q)
    return best
def viewpoint(xy, things):
    """站在哪看这个目标:离它 2.2–3.2 米、站得住、看得见、离别的东西 0.9 米以上,优先离巡检路线近的。"""
    xy = np.array(xy); c = []
    for r in (2.6, 2.2, 3.2):
        for k in range(24):
            p = xy + r * np.array([math.cos(k * math.pi / 12), math.sin(k * math.pi / 12)])
            if free(*p) and los(p, xy) and all(np.hypot(p[0] - q[0], p[1] - q[1]) > 0.9 for q in things):
                d, i, q = on_route(p)
                if los(p, q) or d < 0.5: c.append((d + 0.1 * abs(r - 2.6), tuple(p), i, tuple(q), [float(xy[0]), float(xy[1])]))
    return min(c, default=None)
def blind_viewpoint(b, things):
    """一片盲区站在哪看:挑一个能看到这片里最多格子的站位(每格离站位 1.5–4.5 米、中间没东西挡)。一格都看不到 = 这片被围住了,狗也看不到。"""
    cells = np.array(b["cells"], float); best = None
    for x in np.arange(cells[:, 0].min() - 4.5, cells[:, 0].max() + 4.6, 0.5):
        for y in np.arange(cells[:, 1].min() - 4.5, cells[:, 1].max() + 4.6, 0.5):
            p = np.array([x, y])
            if not free(x, y) or any(np.hypot(x - q[0], y - q[1]) < 0.9 for q in things): continue
            dd = np.hypot(cells[:, 0] - x, cells[:, 1] - y); vis = [c for c, d_ in zip(cells, dd) if 1.5 < d_ < 4.5 and los(p, c)]
            if len(vis) < max(2, 0.3 * len(cells)): continue
            d, i, q = on_route(p)
            if not (los(p, q) or d < 0.5): continue
            sc = len(vis) - 0.6 * d
            if best is None or sc > best[0]: best = (sc, (float(x), float(y)), i, tuple(q), [float(v) for v in np.mean(vis, 0)], len(vis) / len(cells))
    return best
layout = {**scenario.BASE, "barrel2": AWAY}
w = World(OUT / "run", layout, fixed=STAGE != 2); llm = LLM(); ag = SpaceAgent(SITE, llm); F = Features(); lock = threading.Lock(); log = []; res = []; rec = Recorder(OUT, ag.mem, tape=f"/dev/shm/sma_tape/s{STAGE}")
ag.mem.plan = (occ, X0, Y0, 0.05)                                                                   # 场地平面图里的固定设施(墙、展台、固定展品)
truth = [{"t": 0.0, "put": {scenario.CN[k]: [v[0], v[1]] for k, v in w.put.items() if v[2] > -1}}]
blind_all = json.load(open(R / "out/blind.json"))["blind"]
blind = [b for b in blind_all if b["area"] >= 2.4]
def now(): return w.now()
def wait(s):
    t = now()
    while now() - t < s: time.sleep(0.3)
def change(text, ch):
    rec.mark(now(), "现场", text); w.change(ch); truth.append({"t": round(now(), 1), "put": {scenario.CN[k]: [v[0], v[1]] for k, v in w.put.items() if v[2] > -1}}); return now()
def wait_ev(kinds, t0, timeout=45, more=4):
    while now() - t0 < timeout and not any(e["t"] >= t0 - 0.5 and e["kind"] in kinds for e in ag.mem.events): time.sleep(0.4)
    hit = [e for e in ag.mem.events if e["t"] >= t0 - 0.5 and e["kind"] in kinds]; wait(more); return (hit[0]["t"] - t0) if hit else None
def ask(qs):
    for q in qs:
        a_ = ag.ask(q, now()).strip(); rec.qa.append({"t": round(now(), 1), "q": q, "a": a_}); print(f"问:{q}\n答:{a_}", flush=True)
def sc(tag): r = score(ag.mem, w.put, tag); r["t"] = round(now(), 1); res.append(r); return r
seg = [0]
def travel(vp):
    """沿巡检路线走到离任务最近的那一段,再拐过去;看完回到路线上。"""
    p, i, q, face = vp[1], vp[2], vp[3], vp[4]
    while seg[0] < i: seg[0] += 1; w.go(*RT[seg[0]])
    while seg[0] > i: w.go(*RT[seg[0]]); seg[0] -= 1
    w.go(*q); ok = w.go(*p, face=face); w.a.pause(3.0); return ok
tasks = []; stops = []
try:
    if STAGE == 1:
        w.show_dog = False; fw = FixedWatcher(ag.mem, llm, F)
        for c, i in cams.VIEWS: fw.add_view(cams.vid(c, i), c, cams.cam(c, i))
        ag.blind = blind_all; rec.mark(now(), "阶段", "四台监控相机接入。每台相机轮流转 2–3 个预置朝向,智能体第一次看到某个朝向时,把画面里的东西盘点一遍、算出各自的位置。")
        s, st = sensing(w, fixed=fw, lock=lock, log=log, rec=rec); stops.append(s); t0 = now()
        while any(v.ref is None for v in fw.views.values()) or now() - t0 < 20: time.sleep(0.5)
        wait(4); r = sc("只靠固定相机"); n1 = llm.calls
        miss = [x["truth"] for x in r["rows"] if not x["name"]]; mb = [m for m in miss if m in ("周转箱", "塑料桶")]; mo = [m for m in miss if m not in mb]
        rec.mark(now(), "说明", f"盘点完成,用了 {now() - t0:.0f} 秒:现场 {r['n']} 件物品记住了 {r['hit']} 件,平均位置差 {100 * r['err']:.0f} 厘米。" + (f"没记到的:{'、'.join(mb)}在相机盲区里" + (f";{'、'.join(mo)}离相机远、没认出来。" if mo else "。") if miss else "") + "此后每 2 秒比一次画面,只有画面变了才请大模型看。")
        wait(6)
        t = change("有人把灭火器拿走了", {"extinguisher": AWAY}); d = wait_ev(("不见了",), t, 50); print("  → 发现用时", d, flush=True)
        t = change("有人推来一只铁桶,放在西厅中段", {"barrel2": (8.6, 13.2, 0, 0.0)}); d = wait_ev(("新增",), t, 50); print("  → 发现用时", d, flush=True)
        t = change("有人把纸箱从西厅南段搬到了北厅中段", {"carton": (27.0, 30.0, 0, 0.4)}); d = wait_ev(("挪动了",), t, 70, 6); print("  → 发现用时", d, flush=True)
        sc("变化之后"); print(f"监控每拍:比画面 {np.median(fw.stats['tick_ms']):.0f} ms;一拍(四台,含出图){np.median(st['f_lag']):.2f} s;间隔 {np.median(st['f_period'][1:]):.1f} s;大模型 {llm.calls} 次(盘点 {n1} 次)", flush=True)
        meta_x = {"tick_ms": float(np.median(fw.stats["tick_ms"])), "period": float(np.median(st["f_period"][1:])), "llm_inventory": n1}
        ask(["灭火器在哪?", "纸箱现在在哪?", "今天现场有什么变化?", "周转箱在哪?", "哪些地方相机看不到?"])
    elif STAGE == 2:
        mw = MobileWatcher(ag.mem, llm, F); rec.mark(now(), "阶段", "只有机器狗:彩色相机 + 前向雷达 + 它自己估的位置。沿巡检路线走一圈,不停步,边走边把看到的东西记下来;同一样东西从几个角度都看到了,才请大模型起名字。")
        s, st = sensing(w, mobile=mw, lock=lock, log=log, rec=rec); stops.append(s); w.a.pause(2.5); t0 = now()
        for p in scenario.ROUTE: w.go(*p)
        w.a.pause(3.0); r = sc("只靠机器狗(不停步)")
        rec.mark(now(), "说明", f"第一圈走完,用了 {now() - t0:.0f} 秒:现场 {r['n']} 件物品记住了 {r['hit']} 件,平均位置差 {100 * r['err']:.0f} 厘米。")
        change("狗走远后,有人拿走了配电箱,又把周转箱从西北角搬到了北厅中间", {"powerbox": AWAY, "crate": (22.2, 33.4, 0, 0.2)})
        rec.mark(now(), "阶段", "机器狗往回走。已经记住的东西不再问大模型,只核对它还在不在原处。")
        for p in [(30.0, 32.0), (24.0, 31.0), (20.0, 32.0), (16.2, 36.0), (16.2, 32.0), (19.5, 28.0), (14.0, 28.0)]: w.go(*p)
        w.a.pause(4.0); sc("变化之后"); print(f"狗每帧 {np.median(mw.stats['frame_ms']):.0f} ms,共 {mw.stats['frames']} 帧;起名 {len(mw.stats['llm_s'])} 次,每次 {np.median(mw.stats['llm_s']):.1f} s", flush=True)
        meta_x = {"frame_ms": float(np.median(mw.stats["frame_ms"])), "frames": mw.stats["frames"], "llm_name": len(mw.stats["llm_s"])}
        ask(["配电箱还在吗?", "周转箱现在在哪?", "发电机在哪个位置?", "今天现场有什么变化?"])
    else:
        fw = FixedWatcher(ag.mem, llm, F, devices=lambda t: [np.array([*w.est(), 0.0])]); mw = MobileWatcher(ag.mem, llm, F)
        for c, i in cams.VIEWS: fw.add_view(cams.vid(c, i), c, cams.cam(c, i))
        ag.blind = blind_all; rec.mark(now(), "阶段", "相机和机器狗接进同一份记忆。先由四台相机盘点(机器狗在南门待命)。")
        s, st = sensing(w, fixed=fw, lock=lock, log=log, rec=rec); stops.append(s); t0 = now()
        while any(v.ref is None for v in fw.views.values()) or now() - t0 < 20: time.sleep(0.5)
        wait(3); r = sc("只靠固定相机"); things = [e.xyz[:2] for e in ag.mem.present()]
        tasks = ag.tasks(blind, now())
        for k in tasks:
            k["vp"] = blind_viewpoint(next(b for b in blind if b["xy"] == k["xy"]), things) if k["kind"] == "盲区" else viewpoint(k["xy"], things)
            print(f"  任务[{k['kind']}] {k.get('name', '')} ({k['xy'][0]:.1f}, {k['xy'][1]:.1f}):{k['why']}" + ("" if k["vp"] else " —— 找不到能站着看到它的地方"), flush=True)
        todo = sorted([k for k in tasks if k["vp"]], key=lambda k: (k["vp"][2], float(np.linalg.norm(np.array(k["vp"][3]) - RT[k["vp"][2]]))))
        rec.mark(now(), "任务", f"相机盘点完:记住 {r['hit']} / {r['n']} 件。智能体给机器狗派了 {len(todo)} 个活:{sum(1 for k in todo if k['kind'] == '盲区')} 片相机盲区去看一眼,{sum(1 for k in todo if k['kind'] == '核实')} 样相机没把握的东西走近核实。", tasks=[{"kind": k["kind"], "name": k.get("name", ""), "xy": k["xy"], "why": k["why"], "ok": bool(k["vp"]), "stand": list(k["vp"][1]) if k["vp"] else None} for k in tasks])
        s2, stm = sensing(w, mobile=mw, lock=lock, log=log, rec=rec); stops.append(s2); tB = now()
        for k in todo:
            ok = travel(k["vp"]); k["t"] = now(); e = ag.mem.get(k["id"]) if k.get("id") else None
            rec.mark(now(), "任务", f"机器狗到了[{k['kind']}]点" + (f":「{k['name']}」走近看是「{e.name}」,可信度 {e.conf:.2f}" if e is not None else f":这片盲区看过了,现在一共记住 {len(ag.mem.present())} 项"), xy=k["xy"]); w.go(*k["vp"][3])
        w.a.pause(3.0); r = sc("相机 + 机器狗"); rec.mark(now(), "说明", f"派的活干完了,用了 {now() - tB:.0f} 秒:现场 {r['n']} 件物品记住了 {r['hit']} 件,平均位置差 {100 * r['err']:.0f} 厘米。盲区里的东西由机器狗补上了。")
        wait(4)
        t = change("有人把灭火器拿走了(相机看得到的地方)", {"extinguisher": AWAY}); d = wait_ev(("不见了",), t, 50); print("  → 发现用时", d, flush=True)
        t = change("有人把纸箱从西厅南段搬到了北厅中段(跨两台相机)", {"carton": (27.0, 30.0, 0, 0.4)}); d = wait_ev(("挪动了",), t, 70, 6); print("  → 发现用时", d, flush=True)
        t = change("西北角盲区里的周转箱被人拿走了(相机看不到)", {"crate": AWAY})
        bt = next((k for k in todo if k["kind"] == "盲区" and np.hypot(k["xy"][0] - 13.8, k["xy"][1] - 35.5) < 2.0), None)
        if bt:
            rec.mark(now(), "任务", "盲区相机看不到,智能体让机器狗定时去看:机器狗出发去西北角盲区。", xy=bt["xy"]); travel(bt["vp"]); w.a.pause(4.0); d = wait_ev(("不见了",), t, 5, 2); print("  → 发现用时", d, flush=True); w.go(*bt["vp"][3])
        sc("变化之后"); print(f"大模型 {llm.calls} 次、{llm.seconds:.0f} s;狗每帧 {np.median(mw.stats['frame_ms']):.0f} ms,共 {mw.stats['frames']} 帧", flush=True); meta_x = {}
        ask(["周转箱还在吗?", "灭火器在哪?", "纸箱现在在哪?", "塑料桶在哪个位置?", "今天现场有什么变化?"])
    for s in stops: s()
except Exception:
    import traceback; traceback.print_exc()
finally:
    try:
        ag.mem.save(OUT / "memory.json")
        rec.finish({"stage": STAGE, "site": SITE, "truth": truth, "blind": [{"xy": b["xy"], "area": b["area"], "cells": b["cells"], "task": b in blind} for b in blind_all], "cams": {c: {"p": v["p"], "look": v["look"]} for c, v in cams.CAMS.items()}, "fov": cams.FOV, "route": scenario.ROUTE,
                    "res": res, "tasks": [{k: v for k, v in x.items() if k != "vp"} for x in tasks], "llm": {"calls": llm.calls, "seconds": round(llm.seconds, 1), "model": llm.cfg.get("model")}, "x": meta_x if "meta_x" in dir() else {}, "t_end": round(now(), 1)})
        json.dump(llm.log, open(OUT / "llm.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    finally:
        print("DONE", flush=True); w.close()
