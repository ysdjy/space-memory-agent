# -*- coding: utf-8 -*-
"""阶段二测试:只有机器狗。沿固定路线不停地走一圈,边走边记;然后拿走/挪动东西再走一圈,看它自己报不报。"""
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from world import *
from site_hall import SITE
from sma.llm import LLM
from sma.features import Features
from sma.agent import SpaceAgent
from sma.mobile import MobileWatcher
OUT = R / "out/s2"; N = int(sys.argv[1]) if len(sys.argv) > 1 else len(scenario.ROUTE)
w = World(OUT, scenario.BASE, fixed=False); llm = LLM(); ag = SpaceAgent(SITE, llm); mw = MobileWatcher(ag.mem, llm, Features()); log = []; res = []
try:
    stop, st = sensing(w, mobile=mw, log=log); t0 = w.now(); w0 = time.time(); w.a.pause(2.5)
    for x, y in scenario.ROUTE[:N]: w.go(x, y); print(f"  到 ({x}, {y}) 估计位置 {w.est().round(2)} 真实 {np.round(w.truth(), 2)} 已记 {len(ag.mem.present())}", flush=True)
    w.a.pause(2.0); stop(); t1 = w.now()
    res.append(score(ag.mem, w.put, f"第一圈走完(仿真 {t1 - t0:.0f} s,墙钟 {time.time() - w0:.0f} s)"))
    print(f"狗处理了 {st['m_n']} 帧,每帧 {np.median(mw.stats['frame_ms']):.0f} ms(中位,不含取图),连取图 {np.median(st['m_lag']):.2f} s;大模型起名 {len(mw.stats['llm_s'])} 次,每次 {np.mean(mw.stats['llm_s']) if mw.stats['llm_s'] else 0:.1f} s")
    for tr in mw.tracks: print("   块", [round(v, 2) for v in tr["xyz"][:2]], "大小", [round(v, 2) for v in tr["size"]], "帧数", tr["n"], "有好视角" if tr["best"] else "无好视角", "已问" if tr["done"] else "未问", tr.get("eid"), tr.get("ignored", ""))
    sc = 40; im = np.full((int(40 * sc), int(46 * sc), 3), 255, np.uint8); Pp = lambda x, y: (int(x * sc), int((39.5 - y) * sc))
    for (i, j), g in mw.G.items(): cv2.rectangle(im, Pp(i * .1, (j + 1) * .1), Pp((i + 1) * .1, j * .1), (0, 0, 0) if g[2] >= 2 else (200, 200, 200), -1)
    for n, p in w.put.items(): cv2.circle(im, Pp(p[0], p[1]), 6, (0, 0, 255), 2); cv2.putText(im, n[:6], (Pp(p[0], p[1])[0] + 8, Pp(p[0], p[1])[1]), 0, 0.5, (0, 0, 255), 1)
    for e in ag.mem.present(): cv2.drawMarker(im, Pp(e.xyz[0], e.xyz[1]), (0, 160, 0), 0, 16, 2)
    for _, x, y in w.path: cv2.circle(im, Pp(x, y), 2, (255, 120, 0), -1)
    cv2.imwrite(str(OUT / "grid.png"), im[int((39.5 - 20) * sc):, :int(14 * sc)])
    print("没当成物品的块:", [tr.get("ignored") for tr in mw.tracks if "ignored" in tr][:30])
    for q in ("灭火器在哪?", "塑料桶在哪?"): print("问:", q, "\n答:", ag.ask(q, t1).strip())
finally:
    ag.mem.save(OUT / "memory.json"); json.dump({"log": log, "res": res, "path": w.path, "llm": llm.log}, open(OUT / "run.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)); w.close()
