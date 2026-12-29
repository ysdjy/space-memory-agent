# -*- coding: utf-8 -*-
"""三段连测:① 只有固定相机 → ② 智能体给机器狗派活(盲区、没把握的东西),狗和相机共同维护一份记忆 → ③ 现场发生变化,两路一起发现。
(「只有机器狗」那一段单独在 stage2_run.py。)"""
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from world import *
from site_hall import SITE
from sma.llm import LLM
from sma.features import Features
from sma.agent import SpaceAgent
from sma.mobile import MobileWatcher
from sma.fixed import FixedWatcher
OUT = R / "out/s3"; A = Path("/var/tmp/brainary_dog/xx_percept/assets/hall"); occ = np.load(A / "occ.npy"); X0, Y0 = -12.2, -0.6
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
    """站在哪看这个目标:离它 2.2–3.2 米、站得住、看得见、离别的东西 0.8 米以上,优先离巡检路线近的。"""
    xy = np.array(xy); c = []
    for r in (2.6, 2.2, 3.2):
        for k in range(24):
            p = xy + r * np.array([math.cos(k * math.pi / 12), math.sin(k * math.pi / 12)])
            if free(*p) and los(p, xy) and all(np.hypot(p[0] - q[0], p[1] - q[1]) > 0.9 for q in things): d, i, q = on_route(p); c.append((d + 0.1 * abs(r - 2.6), tuple(p), i, tuple(q))) if los(p, q) or d < 0.5 else None
    return min(c, default=None)
w = World(OUT, scenario.BASE); llm = LLM(); ag = SpaceAgent(SITE, llm); F = Features(); lock = threading.Lock(); log = []; res = []
fw = FixedWatcher(ag.mem, llm, F, devices=lambda t: [np.array([*w.est(), 0.3])]); mw = MobileWatcher(ag.mem, llm, F, established=True)
for c, i in cams.VIEWS: fw.add_view(cams.vid(c, i), c, cams.cam(c, i))
blind = [b for b in json.load(open(R / "out/blind.json"))["blind"] if b["area"] >= 2.4 and any(sum(1 for q in b["cells"] if abs(q[0] - p[0]) <= 0.51 and abs(q[1] - p[1]) <= 0.51) >= 5 for p in b["cells"])]
def say(s): print(s, flush=True); log.append({"t": w.now(), "say": s})
try:
    say("\n===== 第一段:只有四台固定相机 =====")
    stop, st = sensing(w, fixed=fw, lock=lock, log=log); t0 = w.now()
    while any(v.ref is None for v in fw.views.values()) or w.now() - t0 < 20: time.sleep(0.5)        # 每台相机把自己的几个朝向都转一遍、盘点完
    ag.blind = blind; say(f"盘点用了 {w.now() - t0:.0f} s(仿真时间)")
    res.append(score(ag.mem, w.put, "只靠固定相机")); n_llm1 = llm.calls
    say(f"监控每拍:比画面 {np.median(fw.stats['tick_ms']):.0f} ms;一拍(四台,含出图){np.median(st['f_lag']):.2f} s;实际间隔 {np.median(st['f_period'][1:]):.1f} s(仿真时间)")
    say("\n===== 第二段:智能体给机器狗派活,两路共同维护一份记忆 =====")
    tasks = ag.tasks(blind, w.now()); things = [e.xyz[:2] for e in ag.mem.present()]
    for k in tasks:
        k["vp"] = viewpoint(k["xy"], things); say(f"  任务[{k['kind']}] {k.get('name', '')} 位置 ({k['xy'][0]:.1f}, {k['xy'][1]:.1f}):{k['why']}" + ("" if k["vp"] else " —— 找不到能站着看它的地方,这次不去"))
    todo = sorted([k for k in tasks if k["vp"]], key=lambda k: (k["vp"][2], float(np.linalg.norm(np.array(k["vp"][3]) - RT[k["vp"][2]])))); stop_m, stm = sensing(w, mobile=mw, lock=lock, log=log); seg = 0; tB = w.now(); wB = time.time()
    for k in todo:
        _, p, i, q = k["vp"]
        while seg < i: seg += 1; w.go(*RT[seg])                                                    # 沿巡检路线走到离它最近的那一段
        w.go(*q); ok = w.go(*p, face=k["xy"]); w.a.pause(2.5); k["reached"] = bool(ok); k["t"] = w.now(); k["err"] = float(np.linalg.norm(np.array(w.truth()) - p))
        say(f"  [{w.now():.0f}s] 狗到了任务点[{k['kind']}] {k.get('name', '')}(离计划站位 {100 * k['err']:.0f} cm),现在记住 {len(ag.mem.present())} 件"); w.go(*q)
    w.a.pause(3.0); res.append(score(ag.mem, w.put, f"相机 + 机器狗(狗用了仿真 {w.now() - tB:.0f} s,墙钟 {time.time() - wB:.0f} s)"))
    say("\n===== 第三段:现场发生变化 =====")
    for what, ch in (("拿走灭火器", {"extinguisher": scenario.AWAY}), ("纸箱从西厅南段挪到北厅中段", {"carton": (27.0, 30.0, 0, 0.4)})):
        say(f">>> [{w.now():.0f}s] 现场变化:{what}"); w.change(ch); t = w.now()
        while w.now() - t < 26: time.sleep(0.5)
    say(f">>> [{w.now():.0f}s] 现场变化:拿走西北角盲区里的周转箱(相机看不到),狗巡到那里"); w.change({"crate": scenario.AWAY}); w.go(16.4, 33.2, face=(13.8, 35.6)); w.a.pause(5.0); w.go(16.2, 35.6, face=(13.8, 35.6)); w.a.pause(5.0)
    stop(); stop_m(); res.append(score(ag.mem, w.put, "变化之后"))
    say(f"大模型一共 {llm.calls} 次、{llm.seconds:.0f} s(第一段盘点 {n_llm1} 次);狗每帧 {np.median(mw.stats['frame_ms']):.0f} ms,共 {mw.stats['frames']} 帧")
    for q in ("灭火器在哪?", "纸箱现在在哪?", "蓝色的桶在哪个位置?", "周转箱还在吗?", "今天现场有什么变化?", "哪些地方相机看不到?"):
        a_ = ag.ask(q, w.now()).strip(); say(f"问:{q}\n答:{a_}")
finally:
    ag.mem.save(OUT / "memory.json"); json.dump({"log": log, "res": res, "path": w.path, "tasks": [{k: v for k, v in x.items()} for x in (tasks if "tasks" in dir() else [])], "llm": llm.log}, open(OUT / "run.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)); w.close()
